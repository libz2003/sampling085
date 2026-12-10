# A finite phase chain for the 0.85 variance bound

**Every integer from 139 through 658 is covered here.** At 139 the rule uses eight slots in each tail and 123 in the middle, with 36 possible phases per middle node. Combined with the earlier large-budget proof, this gives \(n^2 C_n\le17/20\) for all \(n\ge139\).

The [integer verifier and reference sampler](phase_chain.py) and the [interval list](phase_chain_cover.json) give an explicit law for every integer in the list. Run `python3 reference/phase_chain.py` from the repository root. The verifier constructs and checks each budget separately. The next interval begins at 659 and has an [independent proof](phase_grid.md). Small finite tables are checked separately using `python3 reference/verify_bounds.py --tables reference/phase_small_tables.json --max-scaled 17/20`.

The [four small tables](phase_small_tables.json) give the following exact upper bounds. Each decimal in the table is the certified rational number as written.

| Slots \(n\) | Upper bound on \(n^2 C_n\) |
|---:|---:|
| 17 | 0.84696363 |
| 18 | 0.84881196 |
| 19 | 0.84962433 |
| 20 | 0.84958000 |

Together with the earlier tables for 9 through 16, these bounds cover 9 through 20. The [subsequent finite certificates](gap.md) cover all 118 integers from 21 through 138, with an upper bound of 0.8499 on the scaled coefficient. Run `make certify-intermediate` to check both the four tables and all 520 phase-chain budgets.

## Sampling law

Put the ranked actions on consecutive intervals of lengths equal to their probabilities. The fixed-boundary construction uses independent [one-sided rules](phase_tail.py) on the two outer intervals of length \(a\). For a table with one-sided bound \(\lambda u\), its rescaled covariance in the left tail is at most \(a\lambda s\) for \(s\le t\le a\). The verifier requires \(20n^2a\lambda\le17(1-a)\). Reflection gives the right tail bound.

The middle has \(n-2m\) slots when each tail uses \(m\). At its consecutive nodes choose increasing means \(\mu_i\) and levels \(Y_i(b)\) with mean \(\mu_i\), indexed by \(k\) equally likely phases. The two outer nodes have constant levels \(a\) and \(1-a\). Use a symmetric stochastic transition matrix \(P_i\) between successive phases. Start in the uniform distribution. A transition from phase \(a_0\) to phase \(b\) in slot \(i\) has probability \(P_i(a_0,b)/k\) and weight

\[
 w=Y_{i+1}(b)-Y_i(a_0).
\]

The verifier checks nonnegativity on every possible transition. The weights telescope to the length of the middle. Group the possible transitions by \(a_0+b\), or by the nonconstant phase at the ends. Assign each group a consecutive bin inside \([\mu_i,\mu_{i+1}]\) of length \(\sum P_i(a_0,b)w/k\). Conditional on its transition, sample uniformly in that bin. A zero-length bin carries zero expected weight. This construction returns one sample for each slot, including at a change of phase. In any subinterval of a positive-length bin, the expected weight is its length. This proves unbiasedness for every integrand.

The phases and the raw weights need not be observable. Given the returned action tuple, take the conditional expectation of each raw weight. This preserves normalization and unbiasedness. The conditional estimator has no larger variance for any fixed function. The implementation uses exact integer transition and observation probabilities and forward/backward conditioning in the middle. For fixed boundaries the two independent tail laws are conditioned separately. Only the final weights are converted to floats. When every label coincides, equal weights give exactly the same estimator.

## Why a finite certificate covers every threshold

Let \(S(s)\) be the raw cumulative weight below \(s\), and set \(c=17/(20n^2)\). A sufficient inequality for every \(s\le t\) is

\[
 \operatorname{Cov}(S(s),S(t))\le c\,s(1-t).
\]

The right side is \(c\) times the covariance of the same two thresholds on a single uniform draw. After choosing a common sign, every monotone function on the action set is a constant plus a nonnegative sum of these thresholds. Expanding its variance proves the required bound, including for repeated action labels and zero action probabilities.

Within one slot write \(L,R\) for the realized cumulative levels, \(W=R-L\), and \(I_s=\mathbf1_{X<s}\). Direct multiplication gives

\[
 E[S(s)S(t)]=E[L^2]+E[RW I_s]+E[LW I_t].
\]

This expression is affine in each threshold on a bin rectangle. On the triangle where the cuts lie in the same bin, fix the first cut and vary the second. The minimum of the target minus the actual moment occurs at the diagonal or at the far edge. On the diagonal \(E[S(s)^2]\) is linear within a bin, so the gap is a convex quadratic. The verifier checks the bin vertices and any interior quadratic minimum exactly.

For cuts in different slots define the centered vectors
\[
 F_i(s)=E[S(s)-s\mid U_{i+1}],\qquad G_i(s)=E[S(s)-s\mid U_i].
\]
Take the \(L^2\) norm under the uniform phase law and associate increasing positive separation factors \(H_i\) with the nonconstant nodes. The local tests are
\[
 H_{i+1}\lVert F_i(s)\rVert_2\le\sqrt c\,s,\qquad
 \lVert G_i(s)\rVert_2\le\sqrt c\,H_i(1-s).
\]
Only the inequality for a nonconstant conditioning node is needed. The vectors are affine inside each bin. Convexity of the norm extends endpoint checks to the whole bin.

For \(s\) in slot \(i\) and \(t\) in a later slot \(j\), conditioning on the intervening phases gives the covariance as the inner product of \(F_i(s)\) with \(P_{i+1}\cdots P_{j-1}G_j(t)\). The centred norm of the product is at most \(H_{i+1}/H_j\), including the empty product for adjacent slots. The two local inequalities and Cauchy–Schwarz give the required \(c\,s(1-t)\). For fixed boundaries the tail draws are independent of the middle and each region has deterministic total mass.

## Exact phase contraction

For \(h=0,\ldots,k-1\), let \(D_h(a,j)\) be the hypergeometric probability of selecting \(j\) successes in a sample of size \(h\) from \(k-1\) objects with \(a\) successes. The base kernel is
\[
 B_h=\frac{h+1}{k}D_hD_h^{\mathsf T},\qquad
 \rho_h=\frac{h(k+1)}{(h+2)(k-1)}.
\]
In particular the first kernel resamples uniformly, and the last is the identity. The verifier constructs the matrices from binomial coefficients. It checks that each row is stochastic and that the differences of all upper-tail probabilities between successive rows are nonnegative and sum to \(\rho_h\).

For every vector \(f\), summation by parts now bounds each successive difference of \(B_h f\) by \(\rho_h\max_j|f(j+1)-f(j)|\) in absolute value. Every nonconstant eigenvector therefore has eigenvalue of absolute value at most \(\rho_h\). These kernels are real symmetric by construction, so this is also an operator-norm bound on centered vectors. Interpolate linearly between adjacent kernels so that the interpolated contraction is \(H_i/H_{i+1}\). This establishes the product bound used above.

## Reproducibility

The grid generator rounds trial locations, phase levels and separation factors to integers before checking them. Sines and logarithms propose this finite geometry. All acceptance decisions, weight signs, transition probabilities, norm inequalities and quadratic minima are verified with integer or rational arithmetic. Symmetry permits checking one half of the slots. This certificate gives upper bounds for the ideal law and does not determine the minimax values or the smallest possible starting budget. Both public APIs use these certified geometries.

## Joining a random tail mass to the chain

The smaller budgets in the interval list use a [second boundary construction](phase_dilated.py). It joins an end table directly to a nonconstant phase level in the middle. The sample count remains exactly \(n\).

Here is the construction for the left tail in quantile units. Let \(Y\) be the positive terminal level supplied by a uniformly distributed phase. Its mean is the length of the left tail. Draw the finite tail rule independently of that phase. Multiply its raw weights and its quantile positions by \(Y\). Then map each resulting position \(x\) to
\[
 g(x)=E[\min(x,Y)].
\]
If \(S_0\) is the prefix estimator of the original tail rule, the new prefix at \(g(x)\) is \(Y S_0(\min(x/Y,1))\). Its conditional mean is \(\min(x,Y)\), so its unconditional mean is exactly \(g(x)\). The weights add to the random terminal level on every realization. The middle starts at that same realized level. At the right end apply the reflected construction conditional on the last phase. All weights together still telescope to one.

For the [chosen finite tail tables](phase_dilated_tables.json) a separate integer check proves both \(K_0(u,v)\le\lambda u\) and \(K_0(u,v)\le\beta u(1-v)\). Define
\[
 D(z)=E\big[\min\{\lambda Y,\ \beta(Y-z)_+\}\big],\qquad Z_x=\min(x,Y).
\]
For \(x\le z\), total covariance gives
\[
 K(g(x),g(z))\le xD(z)+E[Z_xZ_z]-g(x)g(z).
\]
At fixed \(z\) the right side is convex as a function of \(g(x)\). Indeed \(x\) is convex in \(g(x)\), and the successive slopes of \(E[Z_x Z_z]\) with respect to \(g(x)\) are \(E[Z_z\mid Y>x]\), which increase with \(x\). The bound vanishes at zero. Consequently it suffices to check
\[
 zD(z)+\operatorname{Var}(Z_z)\le c\,g(z)(1-g(z)).
\]
This is piecewise quadratic with breakpoints at the levels \(Y\) and \((1-\lambda/\beta)Y\). Checking both endpoints and any interior minimum of each quadratic is exact.

For covariance with later slots, the outgoing conditional vector in this tail is \(Z_x-g(x)\). Its standard deviation divided by \(g(x)\) is largest at the terminal node. To see this, differentiate \(E[Z_x^2]/g(x)^2\) between successive levels. Its derivative has the sign of \(xg(x)-E[Z_x^2]\), which is nonnegative since \(0\le Z_x\le x\). The verifier therefore checks the outgoing norm at the terminal node only. Reflection gives the incoming norm at the right tail. The same product of transition contractions also handles a cut in each of the two tails.

The sampler draws tail labels through the inverse of \(g\), computes their likelihood for each possible endpoint phase and includes both likelihood vectors in the forward/backward calculation. Thus the returned weights depend only on the complete tuple of observed labels, even though the two boundary masses are hidden.

For a few budgets at the lower endpoint the [finer verifier](phase_profile.py) also bounds \(K_0(u,v)/u\) separately in narrow strips of the second cut \(v\). At fixed \(v\), this ratio attains its supremum at a native bin boundary, at the limiting first cut, or at \(u=v\). On a native bin the diagonal ratio has the form \(a+b/v-v\). Its only possible interior maximum is at \(\sqrt{-b}\). The verifier rounds these strip bounds upwards and takes their minimum with \(\beta(1-v)\). The same convexity argument applies. An exact sweep checks the resulting quadratic on each interval, including both one-sided limits whenever the bound jumps.
