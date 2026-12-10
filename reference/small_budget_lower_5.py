"""Build the integer matrix for the universal five-slot obstruction."""
from fractions import Fraction
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import shlex
import subprocess


HERE = Path(__file__).resolve().parent
FILE = HERE / "small_budget_lower_5.json"
LIMIT = 1 << 39


def certificate_matrix(data):
    n, q = data["slots"], data["denominator"]
    x, b, h = data["cuts"], data["centers"], data["diagonal"]
    m = len(x)
    if (n != 5 or not 5 <= m <= 255 or len(b) != m or len(h) != m
            or q <= 0 or not 0 < x[0] or not x[-1] < q
            or not all(l < r for l, r in zip(x, x[1:]))):
        raise ValueError("invalid five-slot instance")
    gram = [[0]*m for _ in range(m)]
    for i, v in enumerate(h):
        gram[i][i] = v
    for i, j, v in data["off_diagonal"]:
        if not 0 <= i < j < m or v <= 0 or gram[i][j]:
            raise ValueError("invalid off-diagonal entry")
        gram[i][j] = gram[j][i] = v
    # A diagonally dominant nonnegative matrix is a nonnegative sum of
    # e_i e_i^T and (e_i+e_j)(e_i+e_j)^T. These are all monotone tests.
    if any(row[i] <= 0 or 2*row[i] < sum(row) for i, row in enumerate(gram)):
        raise ValueError("monotone test decomposition failed")
    target = Fraction(data["target_scaled"])
    if target <= Fraction(17,20):
        raise ValueError("target must strictly exceed 0.85")
    cap = target/(n*n)
    v = sum(a*(q*min(x[i], x[j])-x[i]*x[j]) for i, row in enumerate(gram)
            for j, a in enumerate(row))
    if v <= 0:
        raise ValueError("degenerate variance")
    delta = [s-t for s, t in zip(x, b)]
    shift = sum(u*sum(a*d for a, d in zip(row, delta)) for u, row in zip(delta, gram))
    threshold = shift + cap*v

    hb = [sum(a*t for a, t in zip(row, b)) for row in gram]
    b2 = sum(t*u for t, u in zip(b, hb))
    tail = [0]*(m+1)
    suffix = [[0]*(m+1) for _ in range(m+1)]
    for i in reversed(range(m)):
        tail[i] = tail[i+1]+hb[i]
        running = 0
        for j in reversed(range(m)):
            running += gram[i][j]
            suffix[i][j] = suffix[i+1][j]+running

    # At cell i, the deterministic prefix vector has ones from cut i onward.
    # Subtract the threshold from every entry since the weights sum to one.
    num, den = threshold.numerator, threshold.denominator
    exact = [[den*(q*q*suffix[i][j]-q*(tail[i]+tail[j])+b2)-num
              for j in range(m+1)] for i in range(m+1)]
    norm = max(abs(a) for row in exact for a in row)
    if not norm:
        raise ValueError("zero certificate matrix")
    # The difference between the scaled exact form and this integer one is
    # diagonally dominant on every support of size at most five.
    return [[(a*LIMIT)//norm-(n if i == j else 0) for j, a in enumerate(row)]
            for i, row in enumerate(exact)]


def check_with(binary, matrix):
    k = len(matrix)
    payload = str(k)+"\n"+"\n".join(" ".join(map(str, row)) for row in matrix)+"\n"
    result = subprocess.run([str(binary)], input=payload, capture_output=True, text=True)
    if result.returncode != 0:
        raise ValueError(result.stdout.strip() or result.stderr.strip() or "support check failed")
    if int(result.stdout.strip()) != comb(k, 5):
        raise ValueError("incomplete support enumeration")
    return comb(k, 5)


def compile_checker(dest):
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    subprocess.run([*compiler, "-std=c++17", "-O3", str(HERE/"small_budget_supports.cpp"),
                    "-o", str(dest)], check=True)


if __name__ == "__main__":
    instance = json.loads(FILE.read_text(encoding="utf-8"))
    matrix = certificate_matrix(instance)
    with TemporaryDirectory() as tmp:
        binary = Path(tmp)/"check_supports"
        compile_checker(binary)
        count = check_with(binary, matrix)
    print(f"{count:,} supports passed. 25 C_5 > {instance['target_scaled']} > 0.85.")
