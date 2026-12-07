# 0.85 sampling

Obtain a weighted group of actions from one discrete policy evaluation. The native sampler accepts float32 masses and returns action IDs and double-precision weights conditional on the entire ordered group. For a deterministic function `f`, use `sum(w * f(a) for a, w in zip(actions, weights))`.

- **C** uses the fixed-budget strategy for the requested number of slots.
- **D** draws the first action from the policy `p`. The first action can also be supplied by an environment or a policy runner.
- A fresh `p` and an optional value ranking are allowed at each state. Actions can repeat by default. Set `allow_repeats=False` to request distinct positive-mass actions. IDs are zero-based indices into the original probability vector. By default, the sampler ranks by descending mass and breaks ties by input order.

## Build and run

Dependencies are a C++17 compiler with unsigned 128-bit integer support (Apple Clang, Clang or GCC), Make and Python 3.9+ for compiling the integer tables. The sampler itself needs only the C++ runtime. The Python wrapper uses ctypes. The native benchmark uses Apple Accelerate on macOS, OpenBLAS when available through pkg-config on Linux, and a portable matrix-vector loop otherwise.

```sh
make
make test
make certify
```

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

For three or more slots, scan an original draw in order. Each time an action has already appeared in the output, replace it uniformly from the remaining positive-mass IDs. Every original action is present in the final tuple. The returned weight for each ID is its expected total original weight conditional on that final ordered tuple. A replacement can receive zero weight. For a deterministic function, the resulting estimate is the conditional expectation of the original estimate given the output. This preserves unbiasedness and can only decrease variance for each function, so the existing bounds also apply.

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

**Why the same bounds apply.** Assign consecutive intervals to the labels in the supplied order, giving action i an interval of length p[i]. For U uniform on [0,1), the resulting action has law p. The step function F(U) equal to f(i) on interval i is decreasing whenever the supplied ranking is correct. Its variance is precisely the policy variance of f. The table certificates and the Fisher-strata proof bound the estimator for every decreasing step function on the interval, for every set of cut points. Consequently every upper bound below applies to the ranked interface, even when probability order and value order disagree. The expected weighted mass of each interval equals its length for *any* fixed ranking, which gives unbiasedness for every test function. D's first-action law p also holds for every ranking.

For p=(0.6,0.3,0.1), f=(2,-1,5) and n=2, summing over all nine ordered action pairs gives variance ratios 0.21582 for ranked C and 0.19178 for ranked D. With the default probability ranking the same two ratios are 0.47141 and 0.45323. IID averaging gives 0.5.

## Implemented bounds

The theoretical conditions are unbiasedness for every real function and a variance bound for deterministic functions monotone in the prepared action order. With a known value ranking, `f[order[0]] >= … >= f[order[M-1]]` is sufficient. The estimator has variance at most the listed constant times the policy variance of `f`. The entries are constructive upper bounds. The coefficient of the 0.85 sampling family depends on the slot count.

| Slots | C upper bound | D upper bound |
|---:|---:|---:|
| 1 | 1 | 1 |
| 2 | 0.2386906 | 0.2386906 |
| 3 | 0.0990764 | 0.0990764 |
| 4 | 0.0542140 | 0.0542140 |
| 5 | 0.0343821 | 0.0343821 |
| 6 | 0.0237865 | 0.0237865 |
| 7 | 0.0174153 | 0.0174153 |
| 8 | 0.0135876 | 0.0135876 |
| 9 and above | `b(n)` | `b(n-1)/(1+b(n-1))` |

Here `b(k) = sin²(π/(2k))`. The equal upper bounds in the table follow from a construction with nonnegative weights. Equality of the two minimax constants in every dimension is a separate question.

### How C and D work for 2–8 slots

The integer parameters and the original arbitrary-precision Python reference for the C strategy are under [reference](reference/). Each mixture component picks a row and its reflection. A row has one cell and one positive weight per slot, with weights summing to one. Jitter is uniform and independent inside the selected cells. Action intervals in the chosen order turn jitters into labels. Cell lengths are the expected total weight assigned to those cells. As a result, each component reproduces the target probability measure in expectation. The returned slot weights are the conditional mean of the row weights given all the output labels.

For D, start with the same latent row and samples. Choose a slot K with probabilities equal to its row weights and rotate the tuple cyclically until K is first. The rotated raw estimate is the same scalar on every realization. For every label i, the probability of selecting i as the first equals its expected total raw weight, which is p[i]. Conditional expectation given the rotated labels preserves unbiasedness and can only reduce variance. This proves the stated D upper bound for each n.

In the implementation D can sample the first label before the other actions. The weighted anchor position is uniform in each mixture component. Draw a uniform anchor position on the unit interval (or within the supplied first action's CDF interval), locate its cell, and choose a row-slot entry in that cell with probability proportional to row probability times slot weight. Draw the other positions and rotate the slots. This factorization also works when multiple slots return the same action.

For an output tuple a, a row r and rotation k contribute probability proportional to the row probability, its anchor weight at k, and the product of the action-to-cell overlap fractions at the rotated slots. For C, use only rotation zero with anchor factor one. Sum the contributions for the joint probability. Multiply each contribution by its output slot weight and sum again to get that slot's weighted mass. Dividing by the joint probability yields the label-only weights.

### Indexing and numerical arithmetic

- **Two slots.** Each mixture component stores rectangular prefix sums of grid-cell masses. C uses mass and first weighted mass. D uses the size-biased, rotated mass and the corresponding first weighted mass, including the squared anchor weights. Prefix sums and their rectangular differences use unsigned 128-bit integers. Only covered rectangles are converted to double. Two action intervals have at most nine rectangular overlap pieces.
- **Three to eight slots.** Each slot has an index from a grid cell to the rows containing it. Find each label's consecutive range of overlapping cells and enumerate the shortest candidate list. Check other slots only in these rows. D sums over cyclic rotations. Storage grows with the parameter rows and slots. There is no dense n-dimensional tensor or table over action tuples.
- **A changed policy.** A supplied permutation is validated and traversed in O(M). The default constructs the order by sorting positive actions. Smaller policies use comparison sorting on packed keys. At 64 or more positive actions, a stable radix sort uses up to four byte passes on the float32 keys, giving O(M) preparation time for large policies. Jitter-to-action lookup is logarithmic. The higher-dimensional candidate lists cost more when an action covers many cells. A concentrated policy can therefore take longer for the same M.
- **Precision.** The mathematical certificate uses rational arithmetic. The default builds the CDF from the low-probability end in double precision. A supplied order can place a float32 subnormal mass between two large intervals. When double endpoints would give an inaccurate interval width, the ranked path constructs a common integer lattice for the policy and the grid, samples integer positions, and converts interval differences to double for posterior weights. Scaled accumulation retains the conditional weights even when a possible tuple’s joint probability rounds to zero. Slot weights and reported probabilities are floating-point outputs. A dense action domain or additional stochastic rollout noise requires separate analysis to relate these bounds to returns.

### General n

For C, split the unit interval at `t[j] = sin²(π j/(2n))`. Sample one uniform position independently per stratum and use its length as the weight. Each term integrates its stratum without bias. For two prefix indicators with cut points s <= t in the same stratum [l,r], their estimator covariance is (s-l)(r-t). Different strata have zero covariance. The largest ratio to s(1-t) on this stratum is sin²(arcsin(sqrt(r))-arcsin(sqrt(l))). The equal-angle construction gives b(n). A sorted monotone function is a constant plus a nonnegative linear combination of prefix indicators, so the covariance bound gives the variance bound for the full function.

For D with n >= 9, sample the first label from p. Draw the remaining n-1 slots independently of it using the C stratification with n-1 strata. Put alpha = b(n-1)/(1+b(n-1)) on the first slot and multiply the stratum weights by 1-alpha. Independence bounds the risk by alpha²+(1-alpha)² b(n-1) = alpha. Both general implementations have O(n) grid and output storage, O(n log M) draw time after policy preparation and O(1/n²) worst-case variance for the ordered class. A single-slot call samples p with unit weight.

## Benchmarks

Each step evaluates a fresh state, runs one float32 MLP and softmax, then returns the requested action(s). **One** samples one action, **IID** samples n independent actions with replacement from the same forward pass, and **C/D** prepare the new policy and return all n label-only weights. The MLP-only measurement is also recorded. Timing starts with a CPU observation and ends when the policy step has produced host action labels and, for C/D, their weights.

The default architecture is 64 inputs, two hidden layers of width 128 with ReLU, and 100 output actions. The timed path uses batch one, CPU, fixed model parameters, a deterministic stream of 1,024 different observations, and warmed strategy tables. Methods rotate measurement order between rounds. Every CSV reports the median, 25th and 75th percentiles of round-average time per **state**, in microseconds.

- [Native MLP, M=100](bench/m5-pro-native.csv), [M=16](bench/m5-pro-m16.csv), [M=1000](bench/m5-pro-m1000.csv). The native baseline builds a CDF in the input order. The native samplers also perform the probability ranking needed by the variance strategy.
- [PyTorch MLP, M=100](bench/m5-pro-torch.csv). The ordinary method uses torch.multinomial with replacement and converts its labels to a Python list. C and D expose the CPU policy buffer to the native sampler and return Python action and weight tuples. The native and Torch runners use the same architecture and independently seeded weights.
- Recorded host: MacBook Pro, Apple M5 Pro, macOS 26.6.2, Apple Clang 21, Accelerate. PyTorch 2.13.0. The host benchmark runs request one CPU thread.

```sh
make bench
./build/benchmark --actions 1000 --n 4 --n 8 --n 16
python bench/torch_policy.py --actions 100 --n 4
```

To reproduce the committed measurements, export `VECLIB_MAXIMUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. For M=100 use budgets 2 through 8 plus 16 and 32. Pass `--steps 4000 --rounds 13` to the native program and `--steps 900 --rounds 11` to the PyTorch runner. The M=16 and M=1000 native runs use the default budgets 2 through 8, with 1,800 steps / 7 rounds and 1,100 steps / 7 rounds respectively.

## Verification

`make certify` verifies all seven parameter tables with integer and rational arithmetic. `make test` checks the compiled C and D tuple probabilities and every conditional slot weight against independent rational enumeration of every tuple on a three-action policy at each n=2..8. It also checks the D first marginal, the conditional generator given an external first action, unbiased label masses, general budgets, ties, zero masses, float32 subnormal tails and sampler reuse. The ranked tests additionally enumerate tuples for scrambled value order, exercise equal probabilities with distinct values, and check tiny interior actions and representable posteriors for joint probabilities below the double range.

## License

This project is licensed under the [MIT License](LICENSE).
