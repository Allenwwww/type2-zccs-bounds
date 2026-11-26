# Tight Set-Size Bounds, Optimal Constructions, and LCZ Limits for Type-II Z-Complementary Code Sets

Reproducibility scripts accompanying the manuscript:

> **Zichun Gao**, *"Tight Set-Size Bounds, Optimal Constructions, and Low-Correlation Zone Limits for Type-II Z-Complementary Code Sets,"* submitted to *IEEE Signal Processing Letters*, 2026.

## Requirements

- **Python 3.9+** and **NumPy** only (no SciPy or Matplotlib required for `verify_all_results.py`, `zccs_probe.py`, or `generate_fig_data.py`).

```bash
pip install numpy
```

## Quick Start (One-Command Full Verification)

Run the end-to-end verification suite covering Theorems 1–7, Lemma 1, Table I, and the Barker column-PMEPR values:

```bash
python verify_all_results.py
```

## File Overview

| Script | Purpose & Correspondence to Paper |
|---|---|
| `verify_all_results.py` | End-to-end verification: exact $\mathbb{Z}[\omega_5]$ algebraic check and exhaustive $2^{10}=1024$ binary enumeration for $(M,Z,N)=(2,3,5)$; Theorem 4 block-DFT codes with Barker row-weighted column PMEPR ($< 2$); Theorem 5 $c=3$ sandwich constructions (Family A & Family B); $10{,}000$-trial exact water-filling stress test of Lemma 1 (Spectral Overlap Lemma); and LCZ threshold comparison tables (Theorems 6 & 7, Proposition 1). |
| `zccs_probe.py` | Pure-NumPy analytic-Jacobian Levenberg–Marquardt (LM) unimodular phase optimizer with column-rank and column-orthogonality diagnostics across non-divisible parameters $c \nmid M$ and $M < c$ (Table I and Supplementary Material Table II). |
| `generate_fig_data.py` | Computes exact LCZ upper-bound step breakpoints for Fig. 1 (`(4,4,5)` and `(3,3,5)`), cross-checks all interval midpoints, and exports a standalone SVG preview (`fig_lcz_preview.svg`). |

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
