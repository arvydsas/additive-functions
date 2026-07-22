# Variance Ratio Explorer

A desktop calculator for exploring extremal variance ratios in two additive-function models:

- multisets of necklaces over finite fields;
- strongly additive functions on random permutations.

The application computes generalized eigenvalue problems, stores results between sessions, and provides 2D/3D plots plus research-oriented matrix and convergence tools.

## Features

- Batch calculations over `n` and prime-power `q` ranges
- Pause, resume, and cancel controls for longer calculations
- Interactive Matplotlib plots and result tables
- Exact strongly additive covariance calculations
- Maximizing vectors, matrix inspection, validation reports, and convergence analysis
- Automatic CSV result storage and JSON calculation artifacts

## Install

Python 3.10 or newer is recommended. Tkinter is included with standard Windows and macOS Python installers; on some Linux distributions it must be installed separately.

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python variance_ratio_explorer.py
```

Enter a maximum `n`, choose the relevant model parameters, and select **Calculate**. The application skips necklace results that are already saved. Use **Definitions** in either model tab for the mathematical notation and formulas.

Results are written beside the script as:

- `max_variance_ratios.csv`
- `variance_ratio_artifacts.json`

These generated files are excluded from version control.

## Keyboard shortcuts

- `Ctrl+S`: save results and calculation artifacts

## Notes

Large values of `n` can require substantial computation and memory. Start with a modest range to estimate runtime on your machine. Calculations run in a background worker so the interface remains responsive.
