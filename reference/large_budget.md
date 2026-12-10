# When the 0.85 coefficient is guaranteed

The [newer construction](phase_grid.md) guarantees the same coefficient for every integer from 659 onward. This note gives the simpler quartic construction used for the infinite range from 100,000 and the counterexample for the original small tables.

For every integer \(n\ge100{,}000\) the rule below draws exactly \(n\) actions with nonnegative weights summing to one. It is unbiased for every function. For every finite policy \(p\) and every deterministic \(f\) monotone in the supplied action order, it satisfies

$$
\operatorname{Var}\!\left(\sum_i W_i f(A_i)\right)
\le \frac{17}{20n^2}\operatorname{Var}_p(f).
$$

The public C and Python APIs use this quartic rule from this budget onward whenever the positive support exceeds the slot count. The standalone [Python sampler and integer certificate](large_budget.py) implement the construction here. Run the following commands from the repository root.

    python3 reference/large_budget.py
    python3 reference/check_small_witnesses.py

For example, the following draws an ordered group and its weights.

    from random import Random
    from reference.large_budget import draw
    actions, weights = draw(100_000, [0.4, 0.3, 0.2, 0.1], rng=Random(57))

The action probabilities and grid endpoints are rational in the reference implementation. Returned weights, phase cutoffs and uniform pseudo-random draws use ordinary floating point. The mathematical guarantee uses continuous uniform draws. The budget and variance certificates use exact arithmetic.

## Constructing the grid

Write \(c=17/20\). For even \(B=256,258,\ldots,288\), try the following allocation, using the first \(B\) whose slot count fits \(n\). The grid on the left half of the quantile axis has edges

$$
x_j=\frac{j^4}{2B^4},\qquad j=0,\ldots,B,\qquad a=x_1 .
$$

Reflect the grid about \(1/2\) for the right half. Assign the same initial counts on both sides.

* Split the outermost interval \([0,a]\) at \(a(i/m)^2\) for \(i=0,\ldots,m\), where \(m=\lceil n\sqrt{a/[c(1-a)]}\rceil\). Draw one uniform point independently in each subinterval and give it weight equal to the length of the subinterval.
* For each remaining block \([\ell,r]=[x_j,x_{j+1}]\), set

$$
k_j=\left\lceil\frac{n(r-\ell)}{\sqrt{12c\,\ell(1-r)}}\right\rceil .
$$

The block uses \(k_j+1\) points. The initial total is \(L_B(n)=2(m+\sum_{j=1}^{B-1}k_j+B-1)\). If \(L_B(n)<n\), add all spare slots to \(k_{B-1}\) on the left. Its variance bound only improves.

## Sampling a block

In a block \([\ell,r]\) with \(k+1\) slots let \(h=(r-\ell)/k\). Draw one \(v\) uniformly on \((0,1)\), independently between blocks. The points and their raw weights are

| Slot | Quantile | Weight |
| --- | --- | --- |
| left | \(\ell+hv^2/2\) | \(hv\) |
| \(i=1,\ldots,k-1\) | \(\ell+h(i-\tfrac12+v)\) | \(h\) |
| right | \(r-h(1-v)^2/2\) | \(h(1-v)\) |

Place the actions in the given order on adjacent intervals of lengths \(p_i\). Return the action containing each point. To obtain weights depending only on the action tuple, intersect the inverse images of the observed intervals under the corresponding slot maps. Each map is increasing, so the feasible phases in a block form an interval. Given the tuple, the phase is uniform on this interval. Every weight is affine in the phase, so evaluating it at the midpoint gives the exact conditional weight. Each outer subinterval has a fixed weight.

## Why the variance bound holds

Each slot weight equals the derivative of its position with respect to \(v\). The slots sweep out adjacent intervals covering the block once, so their expected weighted sum integrates any test function over that block. Their weights add to \(r-\ell\) on every draw.

Let \(S(s)\) denote the raw weight assigned to \([0,s)\). For \(s\le t\) the covariance of the corresponding two indicators for a single policy draw is \(s(1-t)\). For cuts in different independent blocks or subintervals the raw prefix errors have covariance zero. Within a shared-phase block the variance at every cut is at most \(h^2/12\). In an interior slot, with \(u\) the relative position of the cut, the error divided by \(h\) is \(\{v-u\}-1/2\), uniform on \([-1/2,1/2]\). For a cut \(\ell+hu^2/2\) in the left endpoint slot the random contribution is \(hv\,\mathbf1_{v<u}\). Its variance is \(h^2(u^3/3-u^4/4)\le h^2/12\). The right endpoint is the reflection. Hence by Cauchy–Schwarz and the chosen \(k\),

$$
\frac{\operatorname{Cov}(S(s),S(t))}{s(1-t)}
\le \frac{(r-\ell)^2}{12k^2\ell(1-r)}\le \frac{c}{n^2}.
$$

Within a left outer subinterval \([\ell,r]\) the covariance is \((s-\ell)(r-t)\). For \(0<s\le t<1\),

$$
\frac{(s-\ell)(r-t)}{s(1-t)}
\le\frac{(s-\ell)(r-s)}{s(1-r)}
\le\frac{(\sqrt r-\sqrt\ell)^2}{1-r}
\le\frac{a}{m^2(1-a)}\le\frac{c}{n^2}.
$$

The second inequality follows from \(s+r\ell/s\ge2\sqrt{r\ell}\). The other tail follows by reflection. A decreasing step function is a constant plus a sum of prefix indicators with nonnegative coefficients. Expanding its variance now gives the stated bound for the raw estimate, including all cross terms. The estimate returned by the sampler is its conditional expectation given the tuple, which can only reduce that function's variance.

## Why every budget from 100,000 fits

The ceiling arguments for \(m\) and \(k_j\) have the form \(n\sqrt{u_j/v_j}\). With \(D=2B^4\) their squares after dividing by \(n^2\) are

$$
\frac{u_0}{v_0}=\frac{20}{17(D-1)},\qquad
\frac{u_j}{v_j}=\frac{5((j+1)^4-j^4)^2}{51j^4(D-(j+1)^4)}\quad(1\le j<B).
$$

Only integer square roots are needed to compute each ceiling exactly. For \(B=256\), rounding each \(\sqrt{u_j/v_j}\) up to the next multiple of \(10^{-12}\) gives

$$
2\sum_{j=0}^{255}\sqrt{u_j/v_j}\ \le\ 0.992419256038 .
$$

Since \(\lceil x\rceil\le x+1\), we have \(L_{256}(n)\le0.992419256038n+1022\le n\) for every \(n\ge135{,}000\).

For the remaining finite interval, start at \(t=134{,}999\) and compute \(l=\min_B L_B(t)\) over the 17 candidate grids. When \(l\le t\), the winning grid fits every \(n\in[l,t]\) because its required counts are nondecreasing with budget. Continue at \(t=l-1\). The verifier covers every integer down to 100,000 in 434 such steps.

The block sampler is the shared-phase rule on pp. 6–7 of the project's original note *分叉采样的无偏性与方差*. That note uses a sequence of logit partitions to attain the sharp limit \(\lim n^2C_n=\pi^2/12\). The quartic partitions here are chosen for a finite guarantee at 0.85.

## A counterexample for budgets 4 to 8

The same policy and the same binary function give counterexamples for all five tables. There are 384 actions. The first 64 have mass \(2/448\) each and value 1. The other 320 have mass \(1/448\) each and value 0. This is a decreasing prefix of mass \(s=2/7\), with single-draw variance \(s(1-s)=10/49\). Ties in the action ranking do not affect the result.

The [exact example checker](check_small_witnesses.py) tests the table estimator with weights conditioned on the action tuple. The following lower bounds are rounded down.

| \(n\) | Lower bound on \(n^2\operatorname{Var}(\widehat\mu_f)/\operatorname{Var}_p(f)\) for this policy, function and table |
| ---: | ---: |
| 4 | 0.86598092 |
| 5 | 0.85450531 |
| 6 | 0.85023446 |
| 7 | 0.85039342 |
| 8 | 0.86551866 |

To verify the variance, merge rows with identical ordered cells within each component using their probability-weighted mean slot weights. Each resulting row \(b\) has a box \(R_b\), a constant joint density \(d_b=P_b/\lvert R_b\rvert\), and a prefix estimate \(Y_b(x)\) from its slot weights. Within the box the slot positions are independent uniform. Thus \(E[(Y_b-s)^2\mid b]\) can be computed from the individual Bernoulli means given by interval overlaps.

The label-only variance is the merged-row variance minus the expected conditional variance. To bound the latter, let \(J(x)\) be the product of action intervals containing \(x\), and replace each point by an independent uniform point in its observed action interval. The observed actions and \(Y_b\) are unchanged. The new row density \(\tilde d_b(x)=d_b\lvert J(x)\cap R_b\rvert/\lvert J(x)\rvert\) is constant on each group of action intervals. It is at most \(d_b\) and vanishes outside \(R_b^+\), the box obtained by rounding its endpoints outwards to the action grid. The expected conditional variance is bounded above by

$$
\sum_{b<c}\frac{d_b d_c}{d_b+d_c}
  \int_{R_b^+\cap R_c^+}\big(Y_b(x)-Y_c(x)\big)^2\,dx .
$$

Indeed, the exact pairwise coefficient at \(x\) is \(\tilde d_b\tilde d_c/\sum_j\tilde d_j\). This is at most \(d_b d_c/(d_b+d_c)\), since \(xy/(x+y)\) is increasing in both arguments. The sum includes pairs within the same component. Each overlap integral reduces to independent Bernoulli probabilities on a product of intervals. The checker rounds each positive variance contribution down and each subtracted loss up using exact fractions.

All five coefficients exceed 0.85, proving that the current tables miss the target. A strategy tailored to this policy could sample uniformly from each of the two groups with total weights \(2/7\) and \(5/7\). It would integrate this \(f\) exactly while remaining unbiased for every function. The examples therefore do not establish a lower bound on the minimax \(C_n\).

The [separate small-budget certificates](small_budget.md) settle the minimax threshold question for these five budgets. The 0.85 target is impossible at 4 and 5, and different tables attain a strictly smaller coefficient at 6, 7 and 8.
