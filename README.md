# A finite semidefinite formulation for a quadratic product with linear term

Zenodo: [doi:10.5281/zenodo.24714866](https://doi.org/10.5281/zenodo.24714866) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary
For real symmetric positive definite matrices $A, B \in \mathbb{R}^{n \times n}$ and a nonzero vector $b \in \mathbb{R}^n$, we prove that the nonconvex quartic minimization problem
$$V = \min_{x \in \mathbb{R}^n} (x^T A x)(x^T B x) + b^T x$$
is equivalent to an explicit finite semidefinite program with $2n+4$ scalar variables, two affine equations, and positive semidefinite blocks of orders $n+1, n, 2, 2$, formulated directly from the problem data on the rational trace interval $[\ell, h] = [1/(1+\operatorname{tr}(B^{-1}A)), 1+\operatorname{tr}(A^{-1}B)]$. Every original minimizer is recovered from the real roots of $u D(t) - N(t) = 0$ on $[\ell, h]$. An explicit two-dimensional nonconvex counterexample shows that neither uniqueness of the minimizer nor rank-one optimality of every SDP solution can be assumed.

## Repository Contents
- `main.tex` / [`main.pdf`](main.pdf) — Complete manuscript with full proofs, vector figures, symbol table, and provenance-backed AI disclosure.
- `figures/` — Vector PDF figures (`fig1_nonconvex_quartic_two_minimizers.pdf`, `fig2_sdp_structure_and_trace_interval.pdf`, `fig3_original_vs_sdp_audit.pdf`).
- `explore.py` — Symbolic rational checks and primary random/boundary verification suite.
- `audit.py` — Separate exact real-root isolation and dual SOS verification script.
- `independent_audit.py` — Independent 60-instance rational stress audit comparing wide-trace monomial and partitioned Chebyshev SDP solves.

## Reproducibility
```bash
OPENBLAS_NUM_THREADS=1 python explore.py
OPENBLAS_NUM_THREADS=1 python audit.py
OPENBLAS_NUM_THREADS=1 python independent_audit.py
pdflatex main.tex && pdflatex main.tex
```
