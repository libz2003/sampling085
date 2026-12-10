"""Interleaved single-threaded comparison of two releases and a direct C++ caller."""
import argparse
import csv
import ctypes as ct
import gc
import importlib.util
import math
import random
import statistics
import sys
import time
from array import array
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_interface(directory, name):
    spec = importlib.util.spec_from_file_location(name, directory / "sampling085.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def policies(size, seed, count):
    rng = random.Random(seed)
    bank = []
    for _ in range(count):
        p = [math.exp(rng.gauss(0, 1)) for _ in range(size)]
        total = sum(p)
        bank.append(array("f", (x / total for x in p)))
    return bank


def batch(call, repeats):
    begin = time.perf_counter_ns()
    for i in range(repeats):
        call(i)
    return (time.perf_counter_ns() - begin) / (1000 * repeats)


def load_cpp_timer(native):
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    lib = ct.CDLL(str(ROOT / "build" / ("step_timer" + suffix)))
    timer = lib.s85_time_steps
    timer.argtypes = [ct.c_void_p, ct.c_void_p, ct.POINTER(ct.POINTER(ct.c_float)), ct.c_int, ct.c_int, ct.c_int,
                      ct.c_int, ct.c_int, ct.POINTER(ct.c_int32), ct.POINTER(ct.c_double)]
    timer.restype = ct.c_double
    return partial(timer, ct.cast(native._lib.s85_step, ct.c_void_p))


def compare(writer, samplers, timer, n, m, rounds):
    # Rotating the bank once over all rounds gives both backends each policy
    # equally often, including when batch sizes differ by orders of magnitude.
    bank = policies(m, 20261210 + m, rounds)
    ptr = ct.POINTER(ct.c_float)
    buffers = [(ct.c_float*m).from_buffer(p) for p in bank]
    pointers = (ptr*rounds)(*buffers)
    out_ids, out_weights = (ct.c_int32*n)(), (ct.c_double*n)()
    engines = [cls(n, 3701) for cls in samplers]
    cpp = samplers[1](n, 3701)
    try:
        first = []
        for engine in engines:
            first.append(batch(lambda _: engine.step(bank[0], "D"), 1))
        writer.writerow([n, m, "first_step_D", "yes", 1, 1, 1, *map(lambda v: round(v, 3), first),
                         round(first[0] / first[1], 3), "", ""])
        cases = [("step_C", True), ("step_D", True), ("draw_D", True)]
        if m >= n:
            cases.extend([("step_C", False), ("step_D", False)])
        if n in (21, 83, 139, 1024):
            cases.extend([("given_first_D", False), ("query_D", False)])
        for op, allow in cases:
            for engine in engines:
                engine.prepare(bank[0])
            query_input = engines[0].draw("D", allow_repeats=allow)[0] if op == "query_D" else None

            def bind(s):
                if op.startswith("step_"):
                    return lambda i: s.step(bank[i % len(bank)], op[-1], allow_repeats=allow)
                if op == "draw_D":
                    return lambda i: s.draw("D", allow_repeats=allow)
                if op == "given_first_D":
                    return lambda i: s.draw_given_first((17*(i % len(bank))+7) % m, allow_repeats=allow)
                return lambda i: s.query(query_input, "D", allow_repeats=allow)

            calls = [bind(s) for s in engines]
            timers = [(lambda r, k, call=call: batch(lambda i: call(i+r), k)) for call in calls]
            if op.startswith("step_"):
                mode = int(op[-1] == "D") + 2 * int(not allow)
                def native_step(r, k):
                    t = timer(cpp._handle, pointers, len(bank), m, mode, r, k, out_ids, out_weights)
                    if t < 0:
                        raise RuntimeError("native benchmark step failed")
                    return t
                native_step(0, 1)  # load geometry before timing the warmed loop
                timers.append(native_step)
            pilot = [measure(0, 1) for measure in timers]
            # Independent batching keeps short calls measurable without forcing an
            # equal number of expensive reference draws. Fresh steps cycle the same bank.
            counts = [min(5000, max(1, round(25_000 / max(1, t)))) for t in pilot]
            times = [[] for measure in timers]
            for r in range(rounds):
                for offset in range(len(timers)):
                    j = (r + offset) % len(timers)
                    times[j].append(timers[j](r, counts[j]))
            old, new = map(statistics.median, times[:2])
            direct = round(statistics.median(times[2]), 3) if len(times) == 3 else ""
            writer.writerow([n, m, op, "yes" if allow else "no", rounds, *counts[:2],
                             round(old, 3), round(new, 3), round(old / new, 3),
                             counts[2] if direct != "" else "", direct])
            sys.stdout.flush()
    finally:
        for engine in engines:
            engine.close()
        cpp.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="built checkout of cee3a5b")
    parser.add_argument("--case", action="append", help="one n,M pair, repeatable")
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    baseline = args.baseline.resolve()
    sys.path.insert(0, str(baseline))
    old = load_interface(baseline, "old_sampling085")
    native = load_interface(ROOT, "native_sampling085")
    samplers = [old.Sampler, native.Sampler]
    timer = load_cpp_timer(native)
    cases = ([(int(n), int(m)) for n, m in (s.split(",") for s in args.case)] if args.case else
             [(2,100), (16,100), (21,100), (64,128), (83,192), (139,320), (512,1024), (1024,2048),
              (4096,8192), (128,32), (100000,100003)])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["slots","actions","operation","allow_repeats","rounds","old_calls_per_round",
                     "new_calls_per_round","old_median_us","new_median_us","speedup",
                     "cpp_calls_per_round","cpp_median_us"])
    gc.disable()
    for n, m in cases:
        compare(writer, samplers, timer, n, m, args.rounds)
        gc.collect()
