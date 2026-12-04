# GPR implementation for SOH and degradation-mode prognosis

Code accompanying the paper *Fusing physics-informed degradation-mode estimates with accelerated ageing simulations for early-life remaining useful life prognosis of lithium-ion batteries* (J. Yeregui, and U. Iraola, Mondragon Unibertsitatea)

Gaussian process regression (GPR) experiments for predicting battery state of health (SOH), the degradation modes (LLI, LAM<sub>p</sub>, LAM<sub>n</sub>) and remaining useful life (RUL). The experiments compare single-fidelity GPs trained on sparse experimental data or dense PINN reconstructions with a multi-fidelity approach that calibrates a low-fidelity Monte Carlo simulation ensemble against the high-fidelity data.

## Structure

```
.
├── exp0_soh_baseline.py          # SOH-only GP trained on the experimental baseline
├── exp1_soh_pinn.py              # SOH-only GP trained on the PINN data, scored on the baseline
├── exp2_soh_modes_baseline.py    # coregionalised GP (SOH + modes), baseline data
├── exp3_soh_modes_pinn.py        # coregionalised GP (SOH + modes), PINN data
├── exp4_knee_detection.py        # knee detection: SOH GP vs modes -> SOH map
├── exp5_multifidelity_rul.py     # multi-fidelity RUL prediction (LF ensemble + HF data)
├── exp6_cutoff_sweep.py          # multi-fidelity prediction vs training cut-off
├── utils/
│   ├── data.py                   # loading/splitting of DegradationModes.pkl
│   ├── gp.py                     # scikit-learn GP fits, predictions and metrics
│   ├── mc.py                     # loading/filtering of the Monte Carlo LF ensembles (.npz)
│   ├── mf.py                     # multi-fidelity calibration, prediction and EOL distribution
│   ├── DegradationModes.pkl      # baseline and PINN degradation-mode data
│   └── monte_carlo_*.npz         # low-fidelity simulation ensembles
├── result_figures/               # PDF figures written by the experiments
└── Old/                          # superseded scripts (not maintained)
```

## Data

- **Baseline**: sparse experimental SOH and degradation modes. It is the
  reference against which every experiment is scored.
- **PINN**: dense degradation-mode reconstruction used as training data.
- **Low-fidelity ensembles**: Monte Carlo runs of the fast ageing model over the
  parameters `D_ec`, `Beta_n`, `Beta_p` and `k_plating`, stored in
  `utils/monte_carlo_*.npz`. `monte_carlo_modes_results.npz` is the ensemble
  refitted to also match LAM<sub>p</sub>.

The ensembles are generated with `FastAging_Tool`, which is kept locally but is
not tracked in this repository (see `.gitignore`). It is only needed to
regenerate the `.npz` files; the experiments read them directly.

## Requirements

Python with `numpy`, `scipy`, `scikit-learn`, `matplotlib` and `scienceplots`.

## Usage

Run the experiments from the repository root, so that `utils` is importable and
figures land in `result_figures/`:

```bash
python exp0_soh_baseline.py
```

Each script prints its metrics (RMSE, mean 95 % interval width and 95 %
coverage, or EOL estimates for the multi-fidelity experiments) and saves its
figures as PDF.

## Notes

- `exp2_soh_modes_baseline.py` and `exp3_soh_modes_pinn.py` call
  `gp.fit_coreg`, which is currently commented out in `utils/gp.py`; these two
  scripts will not run until it is restored.
- The training cut-off ("current cycle") defaults to 300 cycles
  (`utils.data.CUTOFF`); some experiments override it locally.
