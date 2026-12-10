# 0.85 sampling

Obtain a weighted group of actions from one discrete policy evaluation. The native sampler accepts float32 masses and returns action IDs and double-precision weights conditional on the entire ordered group. For a deterministic function `f`, use `sum(w * f(a) for a, w in zip(actions, weights))`.

- **C** uses the fixed-budget strategy for the requested number of slots.
- **D** draws the first action from the policy `p`. The first action can also be supplied by an environment or a policy runner.
- A fresh `p` and an optional value ranking are allowed at each state. Actions can repeat by default. Set `allow_repeats=False` to request distinct positive-mass actions. IDs are zero-based indices into the original probability vector. By default, the sampler ranks by descending mass and breaks ties by input order.

## Build and run

Build with Make and a C++17 compiler supporting unsigned 128-bit integers, such as Apple Clang, Clang or GCC. Every budget runs in C++, including preparation, sampling with a prescribed first action and tuple queries. All coefficients are embedded in the shared library (about 47 MiB on macOS arm64). A C or C++ application can deploy that library by itself. Python 3.9+ is optional for the Python interface, reference tests and certificate verification.

```sh
make
make test-native                # standalone client with an empty executable search path
```

The native build produces `build/libsampling085.dylib` on macOS or `build/libsampling085.so` on Linux. Link with `-Lbuild -lsampling085` and include the public header with `-Iinclude`. When shipping the library beside your executable, set its runtime search path to `@loader_path` on macOS or `$ORIGIN` on Linux. Each handle can be reused as the policy changes. For example, this C++ function draws 64 distinct actions and computes their conditional weights.

```cpp
#include "sampling085.h"
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

void sample_example() {
    constexpr int n = 64;
    std::vector<float> policy(128, 1.0f);
    std::vector<int32_t> actions(n);
    std::vector<double> weights(n);
    std::unique_ptr<s85_sampler, decltype(&s85_destroy)> sampler(s85_create(n, 57), s85_destroy);
    if (!sampler || s85_step(sampler.get(), policy.data(), int(policy.size()),
                             S85_D_DISTINCT, actions.data(), weights.data()) != 0)
        throw std::runtime_error("sampling failed");
    // actions[0] has law p. Each weights[i] belongs to actions[i].
}
```

The Python interface calls the same library.

```python
from array import array
from sampling085 import Sampler

with Sampler(n=4, seed=57) as s:
    p = array("f", [0.45, 0.25, 0.17, 0.09, 0.04])
    actions, weights = s.step(p, mode="C")
    actions, weights = s.step(p, mode="D")   # actions[0] has law p

    s.prepare(p)                             # reuse this p for further draws
    actions, weights = s.draw_given_first(2) # remaining slots conditional on actions[0] == 2
    probability, same_weights = s.query(actions, mode="D")
```

With PyTorch, pass `p.detach().contiguous().numpy()` for a one-dimensional float32 CPU tensor. The wrapper borrows the buffer during the call. The handle retains the prepared sorted action intervals and owns its RNG. Use one handle per worker thread. The small-n strategy index is initialized once per process and budget and can be shared. The public C interface is in [include/sampling085.h](include/sampling085.h). `s85_step` combines preparation, sampling and conditional weighting in one call.

If the caller fixes the first action, `draw_given_first` samples the remaining slots conditionally and returns the ordinary D weights. Averaging these draws over a first action with law `p` recovers the unconditional D estimator. A single prescribed first action generally has a different conditional mean. A group's D joint probability can be queried with `query`. Divide by the normalized mass of its first action to obtain the conditional probability given that action.

## Sampling distinct actions

```python
from sampling085 import Sampler

with Sampler(2, seed=57, allow_repeats=False) as s:
    s.prepare([0.6, 0.3, 0.1])
    actions, weights = s.draw("C")
    actions, weights = s.draw_given_first(0)  # D with an external first action
    probability, weights = s.query(actions, "D")
    actions, weights = s.step([0.6, 0.3, 0.1], "D", allow_repeats=True)
```

The sampler setting applies to every budget. A keyword on `step`, `draw`, `draw_given_first`, or `query` overrides it for that call. Use the same setting when querying a draw. Both C and D return exactly `n` distinct IDs in this mode. D retains the first action and its policy marginal. With fewer than `n` positive-mass actions, drawing or querying the distinct law raises `ValueError`. On a feasible policy, a tuple containing a repeated ID has zero probability and zero query weights.

For two slots, let `r` be the original conditional repeat probability given the first action. The new second action follows the original conditional law restricted to a different action. Its original weight is multiplied by `1-r`, and the first action gets the remaining weight. If the original row always repeats, choose uniformly among the other positive-mass actions and give the second slot weight zero.

For 3 through 20 slots, scan an original draw in order. Each time an action has already appeared in the output, replace it uniformly from the remaining positive-mass IDs. Every original action is present in the final tuple. The returned weight for each ID is its expected total original weight conditional on that final ordered tuple. A replacement can receive zero weight. For a deterministic function, the resulting estimate is the conditional expectation of the original estimate given the output. This preserves unbiasedness and can only decrease variance for each function, so the existing bounds also apply.

From 21 slots onward, the sampler retains every contributing action, combines the weights of equal IDs and fills unused slots from the positive support. The final order lets `query` recover the original multiplicities and the selected layout. Fillers receive zero weight. D keeps the sampled or externally supplied anchor first.

Native callers use `S85_C_DISTINCT` or `S85_D_DISTINCT` in the draw, step and query APIs, and `s85_draw_given_first_distinct` for an external first action. An infeasible budget returns `S85_INSUFFICIENT_SUPPORT`.

## When the ranking of f is known

Pass `order=[σ[0], …, σ[M-1]]` to `step` or `prepare`, with the action of highest target value first. Keep `p` in its original action-ID order. Supply every action ID once, including zero-mass actions. Equal target values may appear in either order. A writable, contiguous int32 buffer lets Python pass a precomputed ranking directly to the native sampler.

```python
from sampling085 import Sampler

p = [0.6, 0.3, 0.1]
order = [2, 0, 1]  # f(2) >= f(0) >= f(1)
with Sampler(2, seed=17) as s:
    actions, weights = s.step(p, mode="C", order=order)
    s.prepare(p, order=order)
    actions, weights = s.draw("D")          # first action has law p
    actions, weights = s.draw_given_first(2)
```

The C entry points are `s85_prepare_ranked` and `s85_step_ranked`. After preparation, the existing draw, query and conditional-first calls use the supplied ranking. Preparing a new policy without `order` restores the default.

**Why the same bounds apply.** Assign consecutive intervals to the labels in the supplied order, giving action i an interval of length p[i]. For U uniform on [0,1), the resulting action has law p. The step function F(U) equal to f(i) on interval i is decreasing whenever the supplied ranking is correct. Its variance is precisely the policy variance of f. The table, phase-chain and continuous-grid certificates bound the estimator for every decreasing step function on the interval, for every set of cut points. Consequently every upper bound below applies to the ranked interface, even when probability order and value order disagree. The expected weighted mass of each interval equals its length for *any* fixed ranking, which gives unbiasedness for every test function. D's first-action law p also holds for every ranking.

For p=(0.6,0.3,0.1), f=(2,-1,5) and n=2, summing over all nine ordered action pairs gives variance ratios 0.21582 for ranked C and 0.19178 for ranked D. With the default probability ranking the same two ratios are 0.47141 and 0.45323. IID averaging gives 0.5.

## Implemented bounds

The theoretical conditions are unbiasedness for every real function and a variance bound for deterministic functions monotone in the prepared action order. With a known value ranking, `f[order[0]] >= … >= f[order[M-1]]` is sufficient. The estimator has variance at most the listed constant times the policy variance of `f`. The entries are constructive upper bounds. The coefficient of the 0.85 sampling family depends on the slot count.

**For every integer n ≥ 6 the published C and D samplers, in both repetition modes, satisfy**

$$
\operatorname{Var}\!\left(\sum_{j=1}^n W_j f(A_j)\right)
\le \frac{17}{20n^2}\operatorname{Var}_p(f).
$$

| Slots | Certified upper bound on n² times the variance ratio, for C and D | Strategy |
|---:|---:|---|
| 1 | 1 | One policy draw |
| 2, 3 | 0.9547624, 0.8916876 | Finite tables |
| 4, 5 | 0.867424, 0.8595525 | Finite tables |
| 6, 7, 8 | 0.84949704, 0.84922194, 0.84954176 | Optimized finite tables |
| 9–16 | 0.849332 | Reflected finite tables |
| 17–20 | 0.84962433 | Reflected finite tables |
| 21–58 | 0.849857 | Adjacent-bin tables |
| 59–82 | 0.849900 | Adjacent-bin tables with a corrected covariance certificate |
| 83–138 | 0.849800 | Phase chains with joint tail tables |
| 139–658 | 0.85 | Finite phase chains |
| 659–99,999 | 0.85 | Shifted phase grids |
| ≥100,000 | 0.85 | Quartic construction |

`bound(mode)` returns the variance-ratio bound before multiplication by n². The lower witness at five slots gives 25 C₅ > 0.85045, so six is the smallest starting budget for a uniform 0.85 guarantee. [Small-budget proofs](reference/small_budget.md) · [21–138 certificates](reference/gap.md) · [Finite chains](reference/phase_chain.md) · [Shifted grids](reference/phase_grid.md) · [Infinite-range proof](reference/large_budget.md)

### Why the same certificate applies to D

Given a C draw with nonnegative weights summing to one, pick slot J with conditional probability W[J] and move its action to the front. For every action a,

$$
\Pr(A_J=a)=\mathbb E\!\left[\sum_j W_j\mathbf 1_{A_j=a}\right]=p_a.
$$

Moving the weights with their slots preserves the estimate on each draw. Taking its conditional expectation given the visible result preserves its mean and can only decrease its variance. For an external first action, the implementation samples from this same size-biased joint law conditional on that action. Replacing repeated labels while retaining the corresponding total weights gives the same guarantee in distinct mode whenever at least n actions have positive mass.

### Finite tables for C and D (2–20)

The integer parameters and the original arbitrary-precision Python reference for the C strategy are under [reference](reference/). Each mixture component picks a row and its reflection. A row has one cell and one positive weight per slot, with weights summing to one. Jitter is uniform and independent inside the selected cells. Action intervals in the chosen order turn jitters into labels. Cell lengths are the expected total weight assigned to those cells. As a result, each component reproduces the target probability measure in expectation. The returned slot weights are the conditional mean of the row weights given all the output labels.

For D with 2–20 slots, start with the same latent row and samples. Choose a slot K with probabilities equal to its row weights and rotate the tuple cyclically until K is first. The rotated raw estimate is the same scalar on every realization. For every label i, the probability of selecting i as the first equals its expected total raw weight, which is p[i]. Conditional expectation given the rotated labels preserves unbiasedness and can only reduce variance. This proves the stated D upper bound for these budgets.

In the implementation D can sample the first label before the other actions. The weighted anchor position is uniform in each mixture component. Draw a uniform anchor position on the unit interval (or within the supplied first action's CDF interval), locate its cell, and choose a row-slot entry in that cell with probability proportional to row probability times slot weight. Draw the other positions and rotate the slots. This factorization also works when multiple slots return the same action.

For an output tuple a, a row r and rotation k contribute probability proportional to the row probability, its anchor weight at k, and the product of the action-to-cell overlap fractions at the rotated slots. For C, use only rotation zero with anchor factor one. Sum the contributions for the joint probability. Multiply each contribution by its output slot weight and sum again to get that slot's weighted mass. Dividing by the joint probability yields the label-only weights.

### Indexing and numerical arithmetic

- **Two slots.** Each mixture component stores rectangular prefix sums of grid-cell masses. C uses mass and first weighted mass. D uses the size-biased, rotated mass and the corresponding first weighted mass, including the squared anchor weights. Prefix sums and their rectangular differences use unsigned 128-bit integers. Only covered rectangles are converted to double. Two action intervals have at most nine rectangular overlap pieces.
- **Table lookup for three or more slots.** Each slot has an index from a grid cell to the rows containing it. Find each label's consecutive range of overlapping cells and enumerate the shortest candidate list. Check other slots only in these rows. Table-based D sums over cyclic rotations. For C with 9–20 slots, repeated draws on one prepared policy reuse label-to-cell overlaps. Distinct draws index which previously emitted labels overlap each cell to skip impossible rows. Storage grows with the parameter rows and slots. There is no dense n-dimensional tensor or table over action tuples.
- **A changed policy.** A supplied permutation is validated and traversed in O(M). The default constructs the order by sorting positive actions. Smaller policies use comparison sorting on packed keys. At 64 or more positive actions, a stable radix sort uses up to four byte passes on the float32 keys, giving O(M) preparation time for large policies. Jitter-to-action lookup is logarithmic. The higher-dimensional candidate lists cost more when an action covers many cells. A concentrated policy can therefore take longer for the same M.
- **Precision.** The mathematical certificate uses rational arithmetic. The default builds the CDF from the low-probability end in double precision. A supplied order can place a float32 subnormal mass between two large intervals. When double endpoints would give an inaccurate interval width, the ranked path constructs a common integer lattice for the policy and the grid, samples integer positions, and converts interval differences to double for posterior weights. Scaled accumulation retains the conditional weights even when a possible tuple’s joint probability rounds to zero. Slot weights and reported probabilities are floating-point outputs. A dense action domain or additional stochastic rollout noise requires separate analysis to relate these bounds to returns.

### Large-budget draws, probabilities and weights

When n ≥ 21 and the positive support fits in the budget, the sampler visits every positive action and gives it total weight p[a]. Every draw then returns the exact policy expectation for every deterministic function. D chooses its first action from p. Surplus slots are filled with repeated visits in repeats-allowed mode.

When the support exceeds the budget, sampling uses the indicated certified law. For 21–82, a label likelihood is the product of its slot overlaps within a row, summed over rows. For 83–658, forward and backward messages condition the transition and end weights on the labels. For continuous phase blocks, the labels restrict a common uniform phase to an interval. Its midpoint gives the conditional mean of each affine slot weight. C++ accumulates float32 policy masses exactly as integers and draws the D anchor from those integer masses. Geometry normally uses double-double arithmetic. When the smallest action has less than 2⁻⁵⁰ of the total mass, it uses 448 fractional bits to resolve narrow intervals anywhere in a caller-supplied order. Logarithmic likelihoods retain the conditional weights even when the joint probability rounds to zero in double precision. The native engine has its own seeded random stream for n ≥ 21.

For D let T be the sorted sampled ranks and c the layout. Write b[a] for the total conditional C weight of rank a. Its joint mass with anchor a is q(T,c) b[a]. Conditional generation draws a uniform quantile inside the supplied action's interval. In a finite table the anchor row and slot are chosen by weighted bin mass. In a chain the remaining transitions are sampled forward and backward from the anchor, using reversibility. In a continuous block the raw weight equals the derivative of the slot position with respect to its phase, so inverting the position gives the size-biased conditional draw.

In distinct mode the sampler adds the first missing ranks as fillers. The returned permutation records the multiplicities and optional random layout using groups of at most 20 ranks. This makes the original observation recoverable from the ordered IDs and keeps tuple queries deterministic. In repeats-allowed mode, the shifted grids rotate the sorted slots to record the layout. D applies the rotation after the anchor. If all slots to be rotated are identical, two positions carry a deterministic zero-weight marker instead. Across the public APIs, `query` uses only the policy, the ordered tuple and the selected mode. [Native implementation](src/certified_sampler.cpp) · [Independent Python reference](reference/runtime.py)

## Benchmarks

### Native C and D draws for all budgets

The table measures one D step with repeats allowed and a fresh float32 policy already on the CPU. Each call ranks the actions, draws all n slots and computes their conditional weights. The first two timing columns use the public Python interface, including construction of the returned tuples. The last runs the loop in C++ and writes directly to caller-owned arrays. The speedup compares the two Python columns. The baseline is the previous release, which already used C++ for n ≤ 20. [Baseline revision](https://github.com/libz2003/sampling085/commit/cee3a5b33866ee2676916f2320ba7a7e6e2b3330)

| Slots n | Actions M | Previous via Python (µs) | Native via Python (µs) | Speedup | Direct C++ (µs) |
|---:|---:|---:|---:|---:|---:|
| 2 | 100 | 2.43 | 2.38 | 1.02× | 1.10 |
| 16 | 100 | 4.66 | 4.49 | 1.04× | 2.13 |
| 21 | 100 | 16,979 | 27.31 | 621.74× | 23.96 |
| 64 | 128 | 42,503 | 57.27 | 742.20× | 50.75 |
| 83 | 192 | 184,078 | 419.5 | 438.80× | 410.2 |
| 139 | 320 | 205,591 | 1,405 | 146.37× | 1,386 |
| 512 | 1,024 | 80,166 | 526.9 | 152.14× | 479.3 |
| 1,024 | 2,048 | 27,637 | 215.0 | 128.57× | 126.4 |
| 4,096 | 8,192 | 77,931 | 769.2 | 101.31× | 415.5 |
| 100,000 | 100,003 | 893,777 | 17,346 | 51.53× | 8,317 |

With 128 slots and 32 positive actions the sampler can visit every action. That exact-expectation case took 165.5 µs in the previous Python interface, 11.77 µs through the new binding and 0.472 µs directly from C++.

Timings are median microseconds per call over seven interleaved rounds on an Apple M5 Pro, macOS 26.6.2, Apple Clang 21 and Python 3.14.7. Each implementation sees the same seven seeded softmax policies equally often. Handles and their strategy tables are warmed. The CSV also records the first D step, C and D with distinct actions, repeated draws, and selected conditional-first and query measurements. Network inference, environment simulation and PPO updates are outside the timed region. [Full timings](bench/m5-pro-native-large.csv) · [Benchmark driver](bench/large_native.py) · [C++ timing loop](bench/step_timer.cpp)

To reproduce, build the baseline revision in a separate checkout and run the following in this checkout.

```sh
make bench-step-timer
python3 bench/large_native.py --baseline /path/to/built-baseline
```

### Sampling a policy that is already on the CPU

[Paired C sampler timings for 9–16 slots (CSV)](bench/m5-pro-c9-16-sampler.csv) compare the current tables with the Fisher implementation in commit `c1e0f59`. Each call returns all action IDs and conditional weights. For each action count (16, 100, or 1,000), the benchmark uses 1,024 float32 softmax policies from seeded independent standard normal logits. A `draw` round repeatedly samples the same prepared policy. A `step` round cycles through the vectors, including probability ranking, preparation and sampling. The CSV separates both repetition settings and gives median and quartiles of batch times per call. Each library's first handle creation for each budget is timed once before warmup. Model inference, Python and environment simulation are outside these timings.

```sh
make bench-sampler
# Build c1e0f59 separately, then supply both library paths in the same process.
./build/benchmark_sampler --library ./build/libsampling085.dylib \
    --baseline /path/to/baseline/build/libsampling085.dylib --actions 100 --steps 5000 --rounds 11
```

On Linux use `.so` for the shared libraries. Both versions see the same policy sequence and are interleaved across rounds. Concentrated policies, different action counts, and small batches can give different timings.

The table shows median microseconds per group of n actions on the M5 Pro at M=100, with 5,000 calls per round and 11 rounds.

| n | New draw, fixed policy | Old step, fresh policy | New step, fresh policy | New distinct step, fresh policy |
|---:|---:|---:|---:|---:|
| 9 | 0.352 | 0.968 | 1.364 | 1.880 |
| 10 | 0.406 | 0.980 | 1.437 | 2.085 |
| 11 | 0.427 | 0.990 | 1.480 | 2.180 |
| 12 | 0.484 | 0.998 | 1.618 | 2.389 |
| 13 | 0.544 | 1.009 | 1.755 | 2.609 |
| 14 | 0.571 | 1.024 | 1.858 | 2.743 |
| 15 | 0.640 | 1.034 | 1.934 | 2.914 |
| 16 | 0.654 | 1.048 | 1.956 | 3.093 |

The first creation of a handle for each new budget took 34–69 µs in this process. The process shares that budget’s table across subsequent handles. The ordinary draw and step columns allow repeated actions.

[A second paired run at M=100](bench/m5-pro-c9-16-transition.csv) compares these tables directly with the previous optimized C tables (coefficients 0.8519–0.8700). In this run a fresh-policy step allowing repeats took 1.38–1.96 µs with the 0.85 tables. Compared budget by budget, n=9 took 2.9% less time and n=10–16 took 5.0%–13.1% more. The exact [previous table file](bench/baselines/c9-16-before-085.json.gz) is kept for reproducing this comparison. To build that baseline, decompress the file as `reference/strategies.json` in a separate copy of this source tree and run `make` there.

### Sampling after a policy-network forward pass

Each step evaluates a fresh state, runs one float32 MLP and softmax, then returns the requested action(s). **One** samples one action, **IID** samples n independent actions with replacement from the same forward pass, and **C/D** prepare the new policy and return all n label-only weights. The MLP-only measurement is also recorded. Timing starts with a CPU observation and ends when the policy step has produced host action labels and, for C/D, their weights.

The recorded D timings for n ≥ 9 used the earlier Fisher rule. The default architecture is 64 inputs, two hidden layers of width 128 with ReLU, and 100 output actions. The timed path uses batch one, CPU, fixed model parameters, a deterministic stream of 1,024 different observations, and warmed strategy tables. Methods rotate measurement order between rounds. Every CSV reports the median, 25th and 75th percentiles of round-average time per **state**, in microseconds.

- [Native MLP with the new C tables, M=100, n=9–16](bench/m5-pro-c9-16-mlp.csv). Earlier [native MLP, M=100](bench/m5-pro-native.csv), [M=16](bench/m5-pro-m16.csv), and [M=1000](bench/m5-pro-m1000.csv) runs predate the extended tables. In particular, their n=16 C entry used Fisher stratification. The native baseline builds a CDF in the input order. The native samplers also perform the probability ranking needed by the variance strategy.
- [PyTorch MLP with the new C tables, M=100, n=9–16](bench/m5-pro-c9-16-torch.csv). The [earlier PyTorch run](bench/m5-pro-torch.csv) used Fisher stratification for C at n=16. The ordinary method uses torch.multinomial with replacement and converts its labels to a Python list. C and D expose the CPU policy buffer to the native sampler and return Python action and weight tuples. The native and Torch runners use the same architecture and independently seeded weights.
- The recorded host was a MacBook Pro with Apple M5 Pro, macOS 26.6.2, Apple Clang 21 and Accelerate. The 9–16 run used PyTorch 2.15.0 and the earlier run used 2.13.0. The benchmarks request one CPU thread.

```sh
make bench
./build/benchmark --actions 1000 --n 4 --n 8 --n 16
python bench/torch_policy.py --actions 100 --n 4
```

To reproduce the network benchmarks, export `VECLIB_MAXIMUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. Pass `--steps 4000 --rounds 13` to the native program and `--steps 900 --rounds 11` to the PyTorch runner. Append one `--n` argument per budget, 9 through 16 for the new runs. The earlier M=100 runs covered 2 through 8 plus 16 and 32. The earlier M=16 and M=1000 native runs covered 2 through 8, with 1,800 steps / 7 rounds and 1,100 steps / 7 rounds respectively.

## Verification

`make certify` checks the released C tables through 20, every budget through 658, the finite interval cover through 99,999 and the infinite-range slot proof. It regenerates the embedded data from the reference parameters and checks the released copies byte for byte. The transfer above applies those certificates to D and to both repetition settings. `make certify-small` also checks the minimax lower witnesses for four and five slots. `make test` runs the standalone client and exercises both interfaces, comparisons against the independent Python law, supplied anchors, queries, distinct draws and extreme action masses.

For 9–16 we searched one reflected mixture per budget. The final grid has 126 cells for n=9 and 12n cells for n=10 through 16. [The optional search program](tools/search_c.py) starts with Fisher strata and perturbed candidate rows. A linear program chooses row probabilities under marginal and covariance constraints. Its dual prices new rows and slot weights. [Further refinement](tools/refine_c.py) keeps a simplex basis across iterations, moves sample cells and weights using the linear program's dual prices, and tests newly violated prefix constraints. For n=9, bisecting the central 18 cells provided more locations. Each half has marginal probability one half. The binary half selections are pairwise independent or negatively correlated, so the subdivision starts with the parent variance guarantee. Continuous optimization then adjusts the active rows' probabilities and weights and lets their expected masses determine the grid. [The packing program](tools/pack_c_tables.py) rounds parameters, derives the exact grid from the rounded law, and finds the smallest multiple of 10⁻⁸ satisfying the prefix certificate for that law. These searches provide constructive bounds and do not establish minimax optimality. The following commands run the search for one budget using NumPy, SciPy and CPU PyTorch.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python tools/refine_c.py 12 --seed bench/baselines/c9-16-before-085.json.gz --target .8499 --polish --out /tmp/refined-12.npz
python tools/pack_c_tables.py /tmp/refined-12.npz --out /tmp/c-strategies.json
python reference/verify_bounds.py --tables /tmp/c-strategies.json --max-scaled 0.85 12
```

The refinement stage uses HiGHS (via highspy or the interface bundled with SciPy 1.18). For n=9 the option `--split-center` refines the central cells of the input law. Search results can depend on the initial rows and solver version. Verifying the distributed result only requires Python's standard library.

```sh
python3 reference/verify_bounds.py --max-scaled 0.85 9 10 11 12 13 14 15 16
```

## License

Sampling085 is licensed under the [MIT License](LICENSE). The bundled fixed-width integer header comes from Christopher Kormanyos's wide-integer v1.01 and carries the Boost Software License 1.0. [Upstream source at the vendored revision](https://github.com/ckormanyos/wide-integer/blob/c725651dd2d97932822daf92337cf634eb56d9fa/math/wide_integer/uintwide_t.h) · [Dependency license](third_party/wide-integer/LICENSE_1_0.txt)
