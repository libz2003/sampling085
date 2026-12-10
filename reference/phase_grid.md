# A lower starting budget for the 0.85 coefficient

A [later finite phase-chain construction](phase_chain.md) extends the guarantee down to **139**. This page describes the original certificates from **659** onward. The one-sided tables and refined variance bound cover 659–1,328. The first covariance certificate covers 1,329–99,999 without any fitted tail table. For all larger budgets the quartic construction applies. One certified layout at 659 uses 16 slots per tail and 619 central cells. At most seven links are cut, so the middle needs at most 627 slots. These counts total 659. No minimality claim is made.

[The sampler](phase_grid.py) returns exactly \(n\) ordered labels and nonnegative, label-only weights summing to one. It is unbiased for every deterministic function. For every finite action distribution and every function monotone in the supplied ranking, its variance is at most \(17/(20n^2)\) times the variance of one policy draw. Run the certificate from the repository root to see the first guaranteed budget and the ranges covered by each construction.

    python3 reference/phase_grid.py

The certificate uses integer and rational arithmetic. The sampler uses a floating-point uniform generator, square roots and output weights. The statement above refers to the ideal sampling law. Both public APIs dispatch to these certified layouts.

    import random
    from reference.phase_grid import draw
    actions, weights = draw(659, range(1000, 0, -1), rng=random.Random(57))

## Why varying the spacing helps

Put the actions on consecutive intervals of lengths \(p_i\) in their known order. Select a central quantile grid and let \(I_i\) denote its successive cells. Independent outer intervals cover the two tails. The central cells have widths \(d_i\) that grow toward \(1/2\) and shrink toward the ends. The earlier [quartic construction](large_budget.md) used a single spacing throughout each of its blocks.

Group consecutive central cells and take one independent uniform phase \(v\) per group. At each boundary \(y\) of a group or of one of its cells, write \(L,R\) for the widths immediately to its left and right **within the group**. A missing width is zero. Emit one quantile and weight

$$
X=y-\frac{L(1-v)^2}{2}+\frac{Rv^2}{2},
\qquad W=L(1-v)+Rv.
$$

At a boundary between different groups there are two slots, one from each group. Slots sweep disjoint neighbouring intervals and \(X'(v)=W\), giving unbiasedness for any integrand. Their weights sum to the length of the group on every draw.

Let \(S(s)\) be the raw cumulative weight below \(s\). In a slot, write \(s=X(u)\). When \(v<u\), \(S(s)=y+Rv\). Otherwise \(S(s)=y-L(1-v)\). In particular \(E S(s)=s\). Its variance \(V\) is given by

$$
12V=L^2+2L(R-L)(3u^2-2u^3)+(R-L)^2(4u^3-3u^4).
$$

In the interior of a sweep, \(dV/ds=(R-L)u(1-u)\). At the boundary \(s=y\),

$$
12V(y)=\frac{4(LR)^{3/2}}{(\sqrt L+\sqrt R)^2}\le LR.
$$

Cutting a link can only decrease \(V(s)\) at fixed \(s\) on either affected half-cell. For example, differentiate \(E[(S(s)-y)^2]\) in \(L\) holding \(s,R,y\) fixed. The derivative is \((1-u)^2[Ru/2+L(1-u)/6]\ge0\). Reflection gives the other half.

## How to choose which cells share a phase

Give each cell a positive number \(H_i\). With integer \(T=2^{36}\), start at \(z_0=0\) and take

$$
z_{i+1}-z_i=T-\left\lfloor T\min(1,H_i/H_{i+1})\right\rfloor .
$$

Draw one integer \(U\) uniformly from \(0,\dots,T-1\). Consecutive cells with the same \(\lfloor(U+z_i)/T\rfloor\) form a group. Write \(i\sim j\) when they share a group. For \(i\le j\),

$$
\Pr(i\sim j)=\left(1-\frac{z_j-z_i}{T}\right)_+\le H_i/H_j .
$$

The inequality follows from \(1-\sum(1-r_k)\le\prod r_k\) with \(r_k=\min(1,H_k/H_{k+1})\). The number of internal group boundaries is at most \(\lceil(z_{\rm last}-z_0)/T\rceil\). For cuts in different groups the conditional covariance is zero. Every layout has conditional mean \(s\), so there is no extra covariance from randomising the layout.

## First covariance certificate

Work in quantiles on \([0,1]\), and set \(D=\sqrt{12(17/20)}/t\) for a target budget \(t\). The integer program constructs a symmetric grid from the centre out, rounding each cell width down so that \(d_i^2\le D^2 l_i(1-r_i)\). Truncating the grid leaves an independent tail on each side. Extend the central grid by one unused width on each side when constructing a variance envelope. The actual groups always stop at the physical tail boundaries.

For the uncut envelope check that \(\sqrt{12V(s)}/s\) decreases and \(\sqrt{12V(s)}/(1-s)\) increases. For \(R\ge L\), the second property follows from \(V'\ge0\). The first requires \(2V-sV'\ge0\). Up to a positive factor its cubic Bernstein coefficients are \(L^2,b,b,R^2\) with \(b=L^2-(2y-L)(R-L)\). Nonnegative coefficients, possibly after bisection, certify the entire sweep. The simpler sufficient test \(3(2y+R)(R-L)\le4L^2\) follows from \(V\ge L^2/12\). For decreasing widths use reflection.

For \(I_i=[l_i,r_i]\) put \(H_i=\sqrt{d_i d_{i+1}}/(1-r_i)\). The integer verifier checks

$$
d_i\sqrt{d_{i-1}d_{i+1}}\le D^2 l_i(1-r_i).
$$

Thus throughout \(I_i\), \(\sqrt{12V(s)}/s\le D^2/H_i\) and \(\sqrt{12V(s)}/(1-s)\le H_i\), by the two endpoint bounds. For cuts \(s\in I_i,\ t'\in I_j,\ s\le t'\), Cauchy–Schwarz conditional on the layout, followed by the group probability bound, gives

$$
\operatorname{Cov}(S(s),S(t'))\le\frac{D^2}{12}\,s(1-t').
$$

The outer tail \([0,a]\) may be divided at \(a(j/m)^2\), using one independent uniform draw per subinterval with its length as weight. Its covariance ratio is at most \(a/[m^2(1-a)]\), as proved in the [quartic construction](large_budget.md). The other tail is its reflection.

## Refined covariance certificate for smaller budgets

The [refined verifier](phase_fine.py) allows larger widths by taking credit for the decrease in variance when an adjacent link is cut. For a width \(d=r-l\) and recorded percentages \(\alpha,\beta\), the grid is built outwards by taking the largest width on the \(2^{-80}\) lattice satisfying \(d^2\le D^2(l+\alpha d/100)(1-r+\alpha d/100)\). Let \(m=(l+r)/2\) and \(x=m-(\beta/100)(1-2m)d\). On the left half take \(H_i=2^{-36}\lfloor 2^{36}\sqrt{x/(1-x)}\rfloor\). Reflect reciprocally on the right and use 1 for a cell centred at \(1/2\). Monotonicity is verified. Exact grid parameters and truncation indices are in the [short-budget interval certificate](phase_fine_cover.json).

At \(s\in I_i\) let \(f_s=\sqrt{12V_{\rm joined}(s)}\) and \(g_s=\sqrt{12V_{\rm cut}(s)}\), referring to the link adjacent to that half-cell. Both use the exact variance formula above, and \(0\le g_s\le f_s\). At a physical end of the central grid use \(f_s=g_s\). Define \(A_s,B_s\) by

| Half of cell \(i\) | \(A_s\) | \(B_s\) |
| --- | --- | --- |
| left | \(g_s H_i+(f_s-g_s)H_{i-1}\) | \(f_s/H_i\) |
| right | \(f_s H_i\) | \(g_s/H_i+(f_s-g_s)/H_{i+1}\) |

An unavailable neighbour in the table uses \(H_i\). For \(s\le t'\), the raw covariance is at most \(A_s B_{t'}/12\). To see this, condition on \(i\sim j\). In a left half the standard deviation, multiplied by \(\sqrt{12}\), is \(g_s+(f_s-g_s)\mathbf1_{i-1\sim i}\). For the second cut in a right half the additional indicator is \(\mathbf1_{j\sim j+1}\). In the two other cases the uncut envelope suffices. Expand their product. Each term requires a consecutive run of cells to be joined and its probability is bounded by the ratio of the two end \(H\)'s. The four bounds factor into \(A_s B_{t'}\). This works also when both cuts lie in one cell.

The verifier checks \(A_s\le Ds\) and \(B_s\le D(1-s)\) on every half-cell. It bisects an interval in the distance from the adjoining link. The uncut variance is monotone along a sweep, and \(g_s/d_i=\sqrt{4v^3-3v^4}\) with \(v\) the square root of the relative distance to the link. Upper bounds for both functions on each interval follow from their endpoints. They are rounded upward using integer square roots. The coefficients of \(f_s,g_s\) in the table are nonnegative since \(H_i\) is increasing. Lower bounds on \(s\) and \(1-s\) are their respective endpoint minima. An interval is accepted only when both inequalities hold throughout. Subdivisions that remain inconclusive at the maximum depth are rejected. Reflection checks the opposite half of the grid.

### Small tables at the two ends

Each [tail table](phase_tail_tables.json) is a discrete mixture of rows. A row assigns fixed positive weights to distinct ordered cells, with an independent uniform point in each. Define the cell length as its expected total weight, so the rule is unbiased. The [table verifier](phase_tail.py) proves the one-sided covariance inequality \(K(u,v)\le\lambda u\) for \(0\le u\le v\le1\). It checks all grid corners. Within a single cell \(E[S(u)S(v)]\) is affine on \(u\le v\), since a row has at most one point in that cell. On the diagonal the remaining difference is a quadratic whose interior minimum is checked exactly. Distinct-cell rectangles require only their corners by separate affinity.

Scaling this table to \([0,a]\) bounds the raw covariance by \(a\lambda s\). The verifier permits the table only if \(a\lambda/(1-a)\le17/(20t^2)\). Use the reflected point set on \([1-a,1]\). The optional [tail-table search](../tools/search_phase_tail.py) uses a linear program to select row probabilities. Only the final integer rows and the rational inequalities enter the proof.

## From prefix bounds to an actual C sampler

A decreasing step function is a constant plus a nonnegative linear combination of prefix indicators. Their single-draw covariances are \(s(1-t')\) for \(s\le t'\). Expanding the variance proves the claimed inequality for all monotone functions.

For each stored inclusive range \([n_0,n_1]\), the verifier reconstructs a layout with target \(t\ge n_1\) and checks its maximum slot count is at most \(n_0\). The guarantee at \(t\) implies the guarantee at each \(n\) in that range. Extra slots refine a uniform tail or split an existing contribution across repeated copies of its action. There are 235 refined intervals and 510 intervals in the [first certificate](phase_grid_cover.json). The verifier checks that their boundaries meet without gaps and invokes the previous certificate for every \(n\ge100{,}000\).

Within a group, conditioning on the observed labels restricts the phase to an interval, since every slot's location is increasing. Evaluate its affine weights at the midpoint. Within a tail table use the row-weighted posterior given the labels. To make the random layout recoverable, cyclically rotate the sorted tuple by the index of the shift interval. Its breakpoints are \((-z_i)\bmod T\), so there are at most as many codes as central cells, fewer than \(n\). Every nonconstant cyclically sorted tuple has one strict descent counted cyclically. This identifies the rotation, hence the layout, including the placement of any extra slots. For a constant tuple use weights \(1/n\), which give the same scalar estimate for every function. The resulting estimate is the conditional expectation of the raw estimate given the returned labels. It preserves unbiasedness and cannot increase the variance.
