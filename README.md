# Fourier concentration of DNFs with overlapping terms

**Peiwei Wu** and **Qian Peng** · 12 December 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Manuscript source](main.tex) · [Exact finite checks](verify.py) · [Citation](CITATION.cff) · [Repository](https://github.com/zxcipo753/mansour-dnf-exponential-read-codegree-and-random)

## Results

For the sign of a DNF on the uniform cube, $N_\varepsilon$ is the fewest Fourier coefficients carrying squared mass at least $1-\varepsilon$. Write $H_f$ for the entropy of the squared coefficients, $L=\log_2(2/\varepsilon)$ and $x=w$ for width at most $w$, or $x=\log_2(2t)$ for at most $t$ terms of arbitrary widths. All bounds use $0<\varepsilon\le 1/2$.

- **Theorem 1** gives $\log_2 N_\varepsilon=O(xL)$ and $H_f=O(x)$ at every accuracy when the maximum read $k$ satisfies $\log_2(2k)=O(x/\log_2(2x))$. The width result bounds a Fourier moment of the complement indicator by one.
- **Theorem 2** allows arbitrarily many variables of unbounded read. If they meet each term in at most $b$ positions and the remaining read is at most $k$, the linear bounds hold when both $b$ and $\log_2(2k)$ are $O(x/\log_2(2x))$.
- **Theorems 3 and 4** bound concentration and entropy through higher codegrees with no read cap. Bounded pair codegree gives $H_f=O(x)$ and the size conjecture at every inverse polynomial accuracy. The affine example has read $\sqrt t$ at every variable.
- **Theorem 5 and Corollary 6** give the width-linear bounds on one event of probability $1-O(2^{-cw})$ for independent terms of widths in $[w/2,w]$ with symmetric hit probabilities. They also treat uniform sampling without replacement at common width from a permutation-invariant family. Equation (23) bounds the expected approximation error for independent symmetric terms of arbitrary widths up to $w$.
- **Proposition 11** gives a quantitative obstruction to reducing the read by a shallow adaptive decision tree. Section 9 examines fixed moments, spreadness, term compression and entropy under a single query. Appendix A proves a second concentration bound by local selection and inclusion–exclusion.

The unrestricted quantitative Mansour conjecture and the general Fourier entropy–influence inequality remain open here. The entropy estimates use width, size and overlap parameters. All universal claims have analytic proofs.

## Reproduction

Build the manuscript with Tectonic. The bibliography is included in the source.

```sh
tectonic main.tex
```

The standalone verifier uses Python 3.9 or later and the standard library. It reads its own source for the syntax audit and requires no input files.

```sh
OMP_NUM_THREADS=1 python3 -W error -I -B verify.py
OMP_NUM_THREADS=1 python3 -O -W error -I -B verify.py
```

Both commands exited successfully on Python 3.9.7 and produced byte-identical standard output ending in `PASS`. The SHA-256 of standard output, including the last newline, is

```text
3a6deefa3132ab860993ff5bc3a17ee760c942ae19094d8ee5cdef475fbc7121
```

The audit prints `AST 0/0/0/0` for assertion statements, direct calls to `eval`, `exec` or `compile`, floating-point literals, and try statements, in that order. Explicit checks remain active under optimization. Arithmetic uses integers, fractions and certified dyadic intervals. Empty rows contribute an exact rational zero, and the verifier checks that both slice budgets are fractions before taking their maximum.

## Scope of the checks

| Part of the argument | Finite coverage |
| --- | --- |
| Walsh coefficients and entropy | 64 DNFs, 65,536 restricted coefficients and 96 query axes |
| Complementary restrictions | 128 discounted matrices, 1,904 hypercontractive fibers and 128 matrices with omissions |
| Surviving components and local selection | 3,637 component cases, 84 survival integrals, 17,268 useful-term decodings, 56 expansions and 23,496 nonzero factorization identities |
| Core replacement and higher codegrees | 8,792 signed neighborhoods, 224 literal laws, 81,024 extension comparisons, 75 third moments and 200 parameter choices |
| Examples and obstructions | 960 planting masks, five affine families, 64,548 pairs of affine terms, Tribes layers and transversal tests |
| Random formulas | 2,673 centered lists, three resampling variance checks, 480 sampling comparisons without replacement, 5,040 mixed list-input pairs, 300 swaps and 13,941 finite differences |

The suite rejects 22 distinct negative controls. Two illustrate why the hypotheses matter.

- For $g=16\,\mathbf{1}_{\{0^8\}}$ on a $4+4$ split with $b=\zeta=1/4$ and $\lambda=1$, raising (11) to the 21st power gives $256$ on the left. Omitting the degree factor gives only $1048576/6561$ on the right. Restoring $D_0^{12}$ with $D_0=(3/2)^8$ makes the bound hold.
- For $\Delta=x_1-x_2$, $b_J=1$ and outside cutoff zero, a mask using only the first term retains $-\chi_{\{1\}}/2$. Swapping the terms retains $-\chi_{\{2\}}/2$, so the projected difference fails to change sign.

The stronger candidate $M_{2-1/(2w)}(h)\le1$ is tested only on the example list. Finite checks do not establish asymptotic bounds, complex derivative estimates or probability guarantees for arbitrary parameters.

## Citation and license

Peiwei Wu and Qian Peng. *Fourier concentration of DNFs with overlapping terms*. 2026. The repository includes [citation metadata](CITATION.cff) and [deposit metadata](.zenodo.json). Licensed under MIT.
