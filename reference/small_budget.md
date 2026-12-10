# Where the 0.85 bound starts for budgets 4 through 8

The [certificates for 21–138](gap.md) complete the result for all larger budgets. Together with the lower bound at five below, they establish six as the smallest starting budget for the guarantee $n^2 C_n\le0.85$ at every subsequent integer.

The question concerns the original nonadaptive \(C_n\). The action distribution and its order are known. The estimator is unbiased for every function, its weights sum to one, and its variance is compared to the single-draw policy variance for every deterministic function monotone in that order. Repeated labels are allowed.

| Slots | Rigorous bound | Can the scaled coefficient be strictly below 0.85? |
|---:|---:|:---|
| 4 | \(16C_4>0.850873\) | No |
| 5 | \(25C_5>0.85045\) | No |
| 6 | \(36C_6\le 0.84949704\) | Yes |
| 7 | \(49C_7\le 0.84922194\) | Yes |
| 8 | \(64C_8\le 0.84954176\) | Yes |

All five statements can be reproduced from the repository root with `make certify-small`. This requires Python and a C++17 compiler with signed 128-bit integer support, such as GCC or Clang. No optimizer is needed. The table determines which budgets pass the target. It does not determine the exact minimax values.

## A lower bound that applies to every sampler

Place \(k\) cells in order. Let \(p_i\) be their masses, let \(x_j=\sum_{i<j}p_i\), and let \(g_j(i)=\mathbf 1_{i<j}\) be the prefix tests. Cell indices start at zero and cut indices start at one. A realization of any \(n\)-slot sampler gives a vector \(W\) of total weights per cell. It has at most \(n\) nonzero entries and \(\mathbf1^TW=1\). Unbiasedness implies \(EW=p\). Both lower bounds even permit signed weights.

These policies also apply when the action order must be decreasing in the individual action probabilities and ties require equal function values. Split each cell into equal-probability actions. Choose the number in each successive cell large enough that its individual probabilities are strictly smaller than those in the preceding cell. Every test is constant within each cell, and aggregation preserves the support bound and all estimates. Thus a single finite policy suffices in each lower-bound proof.

### Four slots

The [data](small_budget_lower.json) contain a baseline policy \(p\), nonnegative weights \(h_g\) for tests \(g\) consisting of one prefix or the sum of two prefixes, a linear witness \(z\), and a second policy \(p'\). The baseline data come from the original project note *分叉采样的无偏性与方差*, embedded attachment `lower-certificates.zip`, file `lower-4.txt`. The [independent verifier](small_budget_lower.py) rebuilds the quadratic form from those tests and checks every one of the \(\binom{108}{4}=5{,}359{,}095\) supports using integer Schur complements.

In detail, put \(V(p)=\sum_g h_g\operatorname{Var}_p(g)\), \(\mu_g=p^Tg\), and \(L_0=0.0530475\). The baseline check gives, for every feasible realized \(W\),

\[
 \sum_g h_g(W^Tg-\mu_g)^2
 \;\ge\;L_0 V(p)+(W-p)^Tz.
\]

The useful step is to apply the same pointwise inequality to a sampler for \(p'\). Writing \(\mu_g'=p'^Tg\) and using \(EW=p'\) gives

\[
 C_4\ \ge\ \frac{L_0 V(p)+(p'-p)^Tz-\sum_g h_g(\mu_g'-\mu_g)^2}{V(p')}.
\]

The second policy shifts the cuts while preserving their order. All its masses are positive. For the two stored policies, exact substitution puts sixteen times the right side strictly above 0.850873. This improves the baseline scaled lower bound of 0.84876 enough to decide the question.

### Five slots

The [five-slot data](small_budget_lower_5.json) specify a new policy with 148 cells, its prefix means \(x\), an auxiliary rational vector \(b\), and an integer matrix \(H\). The matrix is symmetric, entrywise nonnegative and diagonally dominant. It is therefore a nonnegative sum of \(e_i e_i^T\) and \((e_i+e_j)(e_i+e_j)^T\). These are single-prefix and double-prefix tests. Set \(K_{ij}=\min(x_i,x_j)-x_i x_j\) and \(V=\sum_{ij}H_{ij}K_{ij}>0\).

Write \(S_j=\sum_{i<j}W_i\). The certificate proves for every allowed realization that

\[
 (S-b)^T H(S-b)>
 (x-b)^TH(x-b)+\frac{0.85045}{25}V.
\]

To check it, write the difference as a quadratic form in \(W\), using \(\mathbf1^TW=1\) for the constant term. The [matrix builder](small_budget_lower_5.py) computes its coefficients with integers and fractions. The [support verifier](small_budget_supports.cpp) proves positive definiteness on all \(\binom{148}{5}=552{,}689{,}424\) principal submatrices of order five. Smaller supports are included by adding zero weights. A positive minimum eigenvalue exists over this finite list, and \(\lVert W\rVert^2\ge1/5\). This makes the gap uniform over all samplers.

The integer comparisons are conservative. Before rounding a matrix, the verifier scales it by a positive factor. Flooring each entry and subtracting the support size on the diagonal gives a smaller quadratic form on every such support, by diagonal dominance of the difference. The verifier uses the same argument when eliminating its first two pivots, then checks the remaining principal minors of order up to three exactly. It checks magnitude limits before fixed-width arithmetic.

Taking expectations cancels \((x-b)^TH(x-b)\) because \(ES=x\). The left-hand excess is the weighted sum of the test variances. If every monotone test had variance ratio at most \(0.85045/25\), that sum would be at most \((0.85045/25)V\). The certificate rules this out.

## Explicit upper bounds for six, seven and eight slots

The [three integer tables](small_budget_upper.json) contain a distribution over reflected rows. A row gives \(n\) cells and \(n\) positive weights summing to one. Each cell's length equals its expected mass under the row mixture. Uniform sampling within each selected cell therefore gives an estimator unbiased for every function. The returned weights are the conditional means of the row weights given the action tuple, which preserves unbiasedness and can only reduce variance.

For the raw cumulative weight \(S(s)\), the [rational verifier](verify_bounds.py) checks \(\operatorname{Cov}(S(s),S(t))\le U_n s(1-t)\) for every \(0\le s\le t\le1\). It verifies all pairs of cell boundaries and the possible interior minimum of a quadratic in each diagonal cell. Every monotone function is a constant plus a nonnegative combination of prefix tests, up to an overall sign. Expanding its variance gives the claimed uniform ratio \(U_n\).

The [Python reference sampler](phase_grid.py) selects the tables for these budgets. The same tables are compiled into the default native C and D sampler. For example,

```python
import random
from reference.phase_grid import draw

actions, weights = draw(6, [5, 4, 3, 2, 1], rng=random.Random(7))
```
