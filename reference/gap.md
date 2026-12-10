# Completing the 0.85 bound for budgets 21 through 138

For every integer $21\le n\le138$, the explicit nonadaptive sampling laws here satisfy

\[
 n^2 C_n\le\frac{8499}{10000}=0.8499<0.85.
\]

The construction draws exactly $n$ action labels, allows repetitions and returns nonnegative weights summing to one. It is unbiased for every function on a finite action set. The variance guarantee applies to deterministic functions monotone in the supplied order. All decimals in the table are exact rational upper bounds on the scaled coefficient.

| Slots | Number of budgets | Largest certified upper bound on $n^2 C_n$ | Certificate |
|---|---:|---:|---|
| 21–58 | 38 | 0.849857 | [Row tables](gap_tables) with two adjacent bins per slot |
| 59–82 | 24 | 0.849900 | [Row tables](gap_tables) with an additional positive semidefinite correction |
| 83–138 | 56 | 0.849800 | [Finite phase chains](joint_tables) with a shared eight-slot endpoint table |

Together with the [small-budget results](small_budget.md), the [tables for 9–20 and phase chains for 139–658](phase_chain.md), and the [larger-budget proof](phase_grid.md), this proves $n^2 C_n\le0.85$ for every $n\ge6$. Since $25C_5>0.85045$, six is the smallest integer from which that guarantee holds for every subsequent budget. This threshold concerns the nonadaptive $C$ problem. These certificates do not identify its exact minimax values.

## Reproducing the result

From the repository root, run `make certify-gap` to verify all 118 rational laws using the Python standard library. For selected budgets, run `python3 reference/verify_gap.py 21 65 83 138`. The verifier computes every required inequality from the stored sampling law, checks coverage, and rejects duplicate or missing laws. Floating-point optimization was used to find the tables. Verification needs only the published integers and rational numbers.

The same [reference sampler](phase_grid.py) covers all three ranges.

```python
from random import Random
from reference.phase_grid import draw

actions, weights = draw(65, [4, 3, 2, 1], rng=Random(7))
```

Both public APIs use these laws for C and their size-biased versions for D. The reference interface samples action labels on rational grids and conditions the weights on the ordered labels. Only the returned weights are converted to floats.

## A sufficient inequality for monotone functions

Place ordered actions on consecutive intervals of lengths $p_i$ in $[0,1]$. Write $S(x)$ for the raw total sample weight below $x$, and $K(s,t)=\operatorname{Cov}(S(s),S(t))$. A single uniform draw has threshold covariance $B(s,t)=\min(s,t)-st$. The basic pairwise certificate requires $n^2K(s,t)\le\gamma B(s,t)$ for every pair.

The middle range uses a more flexible sufficient condition. Store a deterministic vector $h(x)$, zero at both endpoints, with rational values at bin edges and affine interpolation within each bin. Check

\[
 n^2K(s,t)+\langle h(s),h(t)\rangle\le\gamma B(s,t)
 \qquad(0\le s\le t\le1).
\]

After a possible change of sign, a monotone function is a constant plus a sum of prefix indicators with nonnegative coefficients $d_i$. Multiply the displayed inequalities by $d_id_j$ and sum over all ordered pairs. The correction contributes the single nonnegative term $\|\sum_i d_i h(s_i)\|^2$. Dropping that term gives $n^2\operatorname{Var}(\widehat f)\le\gamma\operatorname{Var}_p(f)$. Some individual inner products can be negative, so this argument can certify strategies for which the basic pairwise inequality fails. For the stored 61-slot table, the uncorrected ratio $61^2 K(s,t)/B(s,t)$ at knots 1 and 941 lies between 3.4188 and 3.4190. The corrected certificate still gives the 0.8499 variance bound for every monotone function. The vectors participate only in the proof.

## Sampling a row and verifying its covariance

Each [row table](adjacent_bins.py) stores positive integer row masses, positions and weights. Draw a row according to its mass and optionally reflect all positions together with probability one half. If a position has the form $j+u$ with $0\le u<1$, its slot uses bin $j$ or $j+1$ with probabilities $1-u,u$. Conditional on the row and reflection, all slots make these choices independently. Each slot then draws a uniform quantile in its chosen bin. The length of each bin equals its expected total sample weight. Consequently every subinterval has expected sample weight equal to its length.

At a bin boundary, the prefix mean of a row is obtained by summing the expected slot masses. Across two different boundaries the conditional bin choices add no covariance. A slot choosing between two consecutive bins is random at exactly one boundary. At that boundary it adds $w^2u(1-u)$ to the conditional variance. The integer verifier adds these terms to the diagonal and includes the covariance between conditional row means.

For continuous cuts, one can replace independent uniform draws inside the same bin by a common uniform draw for all slots assigned to it. This preserves the grid-corner moments and gives an upper bound on every second moment, since the weights are nonnegative and the two indicators in one bin are then maximally positively correlated. Conditional on the bin assignments, let $L$ be the mass before the bin and $D$ its total mass. The comparison prefix at bin fraction $v$ is $L+D\mathbf1_{U<v}$. Its raw second moment is affine along the diagonal. In a rectangle belonging to two different bins, the covariance gap with the correction is affine in each cut separately. In the triangle belonging to a single bin, fixing the first cut leaves an affine function of the second cut, so only the diagonal and the far edge need checking. On the diagonal the gap is quadratic. The verifier checks both endpoints and any interior minimum by integer multiplication. Empty bins have zero physical length and integral mass.

Given the sampled labels one can replace each raw weight by its conditional expectation over the hidden choices. This preserves normalization and unbiasedness and cannot increase variance. The reference code computes this posterior exactly. When all sampled labels coincide, equal weights produce the same estimator for every function.

## Joining the two random tails to a phase chain

For $83\le n\le138$ the [joint verifier](joint_chain.py) uses eight slots per tail, $n-16$ in the middle, and 24 equally likely phase states. A [single endpoint table](joint_tables/tail8-phase24.json.gz) serves all 56 budgets. The left terminal mass in phase $b$ is $Y_b$. Draw a row conditional on this phase, with raw weights adding to $Y_b$. Its adjacent-bin choices and jitters follow the same rule as above. The physical tail-bin widths are the expected masses averaged over all phases. The right tail is reflected.

Between adjacent central nodes the phase follows the [certified reversible transition](phase_chain.md). Each transition takes one sample with weight equal to the increase in the two realized cumulative levels. All weights telescope from zero to one. Given the boundary phases, the tails are drawn independently of the central transitions and of each other. The sampler combines the observed tail likelihoods with the central forward and backward probabilities to obtain tuple-only weights.

To verify one tail, average the exact two-prefix moments over phases, including the variance of the phase means. If the physical tail length is $a=E Y_b$ and $K_0$ is its covariance in normalized coordinates and weights, check $a n^2 K_0(u,v)\le\gamma u(1-av)$ at all cuts by the same bin argument. For a cut at physical $s$ also check $nH_0\|E[S(s)-s\mid b]\|_2\le\sqrt\gamma\,s$. Here $H_0$ is the stored positive boundary factor and the norm uses the uniform phase distribution. Convexity of the norm extends the knot checks over each bin. Reflection gives the condition on the right. The contractions of successive central transitions and Cauchy–Schwarz then bound the covariance between cuts in different regions, exactly as in the [phase-chain proof](phase_chain.md#why-a-finite-certificate-covers-every-threshold). Both halves of every stored central chain are checked with the declared bound.

## How the candidates were found

The row search continued the 20-slot law in the coordinate $2\arcsin(\sqrt{x})/\pi$. Interpolation of the sample positions and cumulative weights supplied candidates for neighboring budgets. For 59–82, the optimization also fitted ten correction coordinates and tested the augmented covariance gap after scaling by the geometric mean of the two single-draw standard deviations. This prevents pairs of extremely rare events from dominating the numerical search. For the higher budgets a separate search fitted the shared conditional endpoint table and the phase levels of each central chain. Rounding was followed by a fresh exact check of the resulting laws.
