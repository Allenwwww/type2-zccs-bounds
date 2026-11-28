# Tight Set-Size Bounds, Optimal Constructions, and LCZ Limits for Type-II Z-Complementary Code Sets

Reproducibility scripts accompanying the manuscript:

> **Zichun Gao**, *"Tight Set-Size Bounds, Optimal Constructions, and Low-Correlation Zone Limits for Type-II Z-Complementary Code Sets,"* submitted to *IEEE Signal Processing Letters*, 2026.

## Requirements

- **Python 3.9+** and **NumPy** only (no SciPy or Matplotlib required for `verify_all_results.py`, `zccs_probe.py`, or `generate_fig_data.py`).

```bash
pip install numpy
```

## Quick Start (One-Command Full Verification)

Run the end-to-end verification suite covering Theorems 1–7, Lemma 1, Propositions 1–3, Table I, and the Barker / Kumar Table 2 column-PMEPR values:

```bash
python verify_all_results.py
```

## File Overview

| Script | Purpose & Correspondence to Paper |
|---|---|
| `verify_all_results.py` | End-to-end checks: exact $\mathbb{Z}[\omega_5]$ ring arithmetic (Supplementary Table II) and exhaustive $2^{10}=1024$ binary enumeration (Proposition 3) for $(M,Z,N)=(2,3,5)$; Theorem 4 block-DFT codes with high-resolution Barker and Kumar Table 2 column-PMEPR evaluations ($M \in \{2,3,4,5,7,11,13\}$); analytic $c=3$ constructions (4-phase $(2,2,3)$-CCC seed, Theorem 5(1)–(2) including exact $(6,4,4,5)$, and Proposition 1 exact $(2,2,4,5)$); $10{,}000$-trial random Hermitian spectrum stress test of Lemma 1; and LCZ threshold tables (Theorems 6 & 7, Proposition 2). |
| `zccs_probe.py` | Pure-NumPy analytic-Jacobian Levenberg–Marquardt (LM) unimodular phase optimizer with slice-rank diagnostics across non-divisible parameters $c \nmid M$ and $M < c$ (Supplementary Table III; hit threshold $<10^{-9}$, rank singular-value threshold $>10^{-6}$). |
| `generate_fig_data.py` | Computes exact right-continuous LCZ upper-bound step breakpoints for Fig. 1 (`(4,4,5)` and `(3,3,5)`), cross-checks all interval midpoints, and exports a standalone SVG preview (`fig_lcz_preview.svg`). |

## Additional Commands

```bash
# Reproduce Fig. 1 exact breakpoints and standalone SVG preview
python generate_fig_data.py

# Run LM phase search across non-divisible (M, Z, N) cases
python zccs_probe.py --suite basic --starts 20
python zccs_probe.py --suite deep --starts 25 --max-nfev 900
```

## Preview of Fig. 1 (LCZ Bounds Comparison)

![LCZ Bounds Comparison](fig_lcz_preview.svg)

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
