# MEAtec case study: advanced cell-level degradation analysis and scaling

Cycle-test data of two cells of unknown type (CC-only charge to 4.2 V, CC discharge to 3.0 V,
5-min rests; **4.8 A = 2C** and **7.2 A = 3C** for an assumed nominal 2.4 Ah, 101 cycles each) are cleaned,
modelled and scaled to pack level. Every task of the brief has a script; all results are reproducible with
one command.

**Report (max. 5 pages):** [`report/Het_Modi_MEAtec_Technical_Assignment.pdf`](report/Het_Modi_MEAtec_Technical_Assignment.pdf)
**Visualisation notebook:** [`notebooks/visualization.ipynb`](notebooks/visualization.ipynb) (executed, with outputs)

## Key results

| Task | Result |
|---|---|
| 1 Data | 99 complete cycles per cell. The temperature channel is empty (100 % "-"). Mixed Test_Time formats are parsed, Test_Time replaces the backwards-running Date_Time as clock, and 818 (2C) and 861 (3C) duplicate rows are removed. An Excel summary per cell computes C-rate, coulombic efficiency, cycle duration and energy throughput as formulas. |
| 2 Degradation | Capacity falls 1.69 → 0.45 Ah (2C) and 1.51 → 0.27 Ah (3C). Of four fade models, the semi-empirical **throughput power law Q = Q0 − B·Ah^z fits best** (RMSE 27 mAh at 2C, 23 mAh at 3C), ahead of the exponential (30 and 39). Differential voltage analysis of charge and discharge (10 cycles): each step ends earlier and the end of discharge gets steeper, and a shoulder near the end of discharge vanishes by about cycle 35; at 2C/3C, rising resistance, lithium loss and active-material loss cannot be separated. Trained on cycles 2–50, the physics-informed model forecasts both cells reasonably (RMSE 100.3 and 71.6 mAh); polynomial regression fails (407.2 and 273.2; at 2C it reaches −0.31 Ah) and the LSTM is best at 3C (37.2) but poor at 2C (211.5). |
| 3 Anomalies | Two outliers out of 198 cycles: cycle 2 of both cells, flagged by all three methods (trend rule, DBSCAN, autoencoder). It is the first complete cycle in the data (coulombic efficiency 1.009 at 2C, 1.005 at 3C); a start from a state not set by an earlier full cycle (e.g. after storage) is a possible reason. Three more cycles are flagged by one method only and are not flagged by the voting rule. |
| 4 RUL | End of life = 80 % of the cycle-2 capacity at the test rate, because both cells start below 80 % of nominal. Predicting from the first cycles, feature-based ML (gradient boosting) has a mean absolute error of **2.0 cycles** over 39 cases, vs 5.5 for the LSTM and 6.2 for curve extrapolation; at the 80 % threshold alone (6 cases) the best models are within 0.9–2.3 cycles. |
| 5 Pack | Simulated scenarios (ageing scaled so an ideal pack lasts 1000 cycles at one cycle per day): in 80s4p Monte Carlo, a 10 K coolant gradient costs 42 % of pack life and cell variation 12 %. Without balancing, a 1 %/month self-discharge spread kills the pack in ~115 cycles. The simulator runs at 0.045 µs per cell-cycle. |

## Repository layout

```
├── data/raw/                      raw cycler exports (.xlsx) provided by MEAtec for the case study
├── scripts/
│   ├── 01_data_preprocessing.py   Task 1  data checks, cycle table, the four features (Excel), CE plot
│   ├── 02_degradation_modeling.py Task 2  fade model fits, dV/dQ, model comparison (Excel)
│   ├── 03_anomaly_detection.py    Task 3  trend deviations, DBSCAN, autoencoders
│   ├── 04_rul_estimation.py       Task 4  extrapolation, feature ML, LSTM/Transformer
│   ├── 05_pack_scaling.py         Task 5  Monte Carlo module/pack simulator, scalability
│   ├── common.py                  paths, data loading (+ health indicators), plot style
│   ├── models.py                  fade models and forecasters (Tasks 4 and 5)
│   └── seqmodels.py               PyTorch LSTM / Transformer forecasters (Task 4)
├── notebooks/visualization.ipynb  interactive figures and tables (reads outputs/)
├── outputs/                       everything the scripts write (Excel, CSV, JSON, PNG)
│   ├── 01_preprocessing/          Excel summaries, cycle tables, cleaned time series*, data_check.txt, CE plot
│   └── 02_degradation/ … 05_scaling/
├── report/                        technical report (PDF)
├── run_all.py                     runs Tasks 1-5 and executes the notebook
└── requirements.txt
```

\* The cleaned time series (`outputs/01_preprocessing/*_timeseries.csv.gz`, ~4 MB) are not in the repository. Task 1
recreates them from `data/raw/` in about 20 s, so run Task 1 (or `run_all.py`) before running Tasks 2-5 on their own.
The case-study description from MEAtec is not included.

## Setup

Python ≥ 3.10.

```bash
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
```

PyTorch is needed only for the LSTM/Transformer parts. Without it, Task 2 skips its LSTM automatically and Task 4 runs with `--no-seq`.

## How to run

Run everything (about 6–10 min on a laptop CPU):

```bash
python run_all.py                 # Tasks 1-5 + executes the notebook
python run_all.py --no-seq        # without PyTorch models
python run_all.py --from 3        # restart from Task 3 (earlier outputs must exist)
python run_all.py --to 1          # only Task 1
```

Or run each task separately (each reads the outputs of the previous ones):

| Script | What it does | Main options | Runtime | Main outputs |
|---|---|---|---|---|
| `python scripts/01_data_preprocessing.py` | Reads the Excel exports (original column names), checks the data (missing temperature, duplicates, time gaps, clock), splits every cycle into charge / rest / discharge by the sign of the current, extracts one row per cycle and calculates C-rate, coulombic efficiency, cycle duration and energy throughput | – | ~20 s | `outputs/01_preprocessing/`: `<file>_cycle_summary.xlsx` (sheet **Cycle data** + sheet **Features** with the four features as Excel formulas; nominal capacity is an editable input cell), `<file>_cycles.csv` (the same cycle table + features as values, read by Tasks 2-5), `<file>_timeseries.csv.gz`, `data_check.txt`, `fig_1_coulombic_efficiency_trends.png` (+ `separate_plots/`) |
| `python scripts/02_degradation_modeling.py` | Capacity fade per cycle and four model fits (2 empirical, 2 semi-empirical); dV/dQ of the charge and the discharge for 10 cycles (electrode degradation analysis); statistical regression vs physics-informed model vs LSTM, trained on cycles 2–50 and predicting 51–100 | – | ~15 s | `outputs/02_degradation/`: `degradation_results.xlsx` (sheets **Capacity fade**, **Model fits**, **DVA curves**, **Model comparison**, **Model curves**), `fig_2a_capacity_fade_fits.png`, `fig_2b_dvdq.png`, `fig_2c_model_comparison.png`; every plot on its own in `separate_plots/` (e.g. `fig_2b_dva_2C_discharge.png`, `fig_2c_model_comparison_3C.png`) |
| `python scripts/03_anomaly_detection.py` | Four indicators per cycle from Task 1; deviations from the expected degradation trend (modified z-score); DBSCAN and an autoencoder classify every cycle as healthy or outlier (outlier = at least 2 of 3 methods agree) | – | ~10 s | `outputs/03_anomaly/`: `anomaly_results.xlsx` (sheets **Cycle scores**, **Flagged cycles**), `fig_3a_trend_deviations_2C.png`, `fig_3a_trend_deviations_3C.png`, `fig_3b_clusters.png`; every plot on its own in `separate_plots/` |
| `python scripts/04_rul_estimation.py` | Early RUL prediction at cycles 7–40 for 80/70/60/50 % EOL: fade extrapolation, threshold-conditioned feature ML (leave-one-cell-out), LSTM & Transformer ensembles; RUL distributions | `--no-seq`, `--recompute`, `--time-budget` | ~3–5 min (sequence forecasts cached in `outputs/04_rul/cache`) | `rul_predictions.csv`, `rul_method_summary.csv`, `rul_distribution_samples.csv.gz`, `fig_4*.png`, `separate_plots/` |
| `python scripts/05_pack_scaling.py` | Cell → module → pack Monte Carlo with cell variation, temperature gradients, current sharing, self-discharge imbalance and balancing; sensitivity; accuracy vs computational cost | `--n-mc 200` | ~1 min | `scenario_summary.csv`, `sensitivity.csv`, `fidelity_accuracy.csv`, `fig_5*.png`, `separate_plots/` |

**Plots:** all figures are saved at 300 dpi. A figure with several plots is also saved plot by plot in a `separate_plots/` folder next to it (`<figure>_1.png`, `_2.png`, … numbered left to right, top to bottom). When a script is run in Spyder (or Jupyter), every figure is also shown in the Plots pane; run from a terminal or `run_all.py`, the figures are only saved.

Notebook: `jupyter notebook notebooks/visualization.ipynb` (or `python -m nbconvert --execute --to notebook --inplace notebooks/visualization.ipynb`).

## Task 1 at a glance

`scripts/01_data_preprocessing.py` works in four steps:

1. **Read and check.** It reads the Excel files with their original column names (`Test_Time(s)`, `Current(A)`, `Capacity(Ah)`, `Energy(Wh)`, `Cycle_Index` …), converts Test_Time to seconds, removes duplicate rows and reports missing data and time gaps.
2. **Extract cycles.** It labels every row charge / discharge / rest by the sign of the current and sums each step into one row per cycle: charge/discharge capacity, current, energy, time and voltage (sheet *Cycle data*).
3. **Calculate the four features** (sheet *Features*, as Excel formulas):
   - C-rate = |current| / nominal capacity
   - coulombic efficiency = discharge capacity / charge capacity
   - cycle duration = charge + discharge + rest time
   - energy throughput = charge energy + discharge energy
4. **Plot the coulombic efficiency trends** (`fig_1_coulombic_efficiency_trends.png`): coulombic efficiency and energy efficiency per cycle with a 9-cycle median, and the cumulative charge imbalance (Q_ch − Q_dis summed over the cycles) next to the discharge capacity lost. The imbalance does not measure lithium lost to side reactions: it also contains the charge left in the cell when the 3.0 V cutoff is reached earlier as the resistance grows.

Task 1 stops there. The extra health indicators Tasks 3-5 need (energy efficiency, voltage hysteresis, 1-s DC resistance, rest voltages after charge and discharge, Ah throughput) are derived from Task 1's outputs by `load_cycles()` in `scripts/common.py`.

## Task 2 at a glance

`scripts/02_degradation_modeling.py` reads Task 1's cycle tables (`*_cycles.csv`, 99 complete cycles per cell) and the time series, and does exactly the three parts of the brief:

1. **Capacity fade analysis and model fits.** Per cycle: capacity retention (cycle 2 = 100 %) and capacity lost per cycle. Four models fitted to the discharge capacity Q by least squares (`scipy.optimize.curve_fit`):

   | Model | Type | Equation | x |
   |---|---|---|---|
   | Linear | empirical | Q = Q0 − a·N | cycle number N |
   | Exponential | empirical | Q = a·exp(−b·N) | cycle number N |
   | Square-root time | semi-empirical (form expected for SEI growth; a good fit does not prove it) | Q = Q0 − a·√t | test time t (h) |
   | Throughput power law | semi-empirical | Q = Q0 − B·Ah^z | charge + discharge Ah since the start of the test (incl. cycle 1), before the cycle |

2. **Differential voltage analysis (DVA) of charge and discharge.** For 10 cycles spread evenly over the test (2, 13, 24, 35, 46, 56, 67, 78, 89, 100), each charge and each discharge is put on 200 equally spaced capacity points and differentiated with a Savitzky-Golay filter. For the discharge the sign is flipped (−dV/dQ), so all curves are positive. The curves are in the *DVA curves* sheet; the plots are `fig_2b_dvdq.png` (all four) and `separate_plots/fig_2b_dva_<cell>_<step>.png` (each one on its own). Electrode degradation analysis from these curves:
   - At 2C/3C the electrode peaks are smeared into a U-shaped curve. Sharp peaks need slow (about C/25) data.
   - Inside the part of each step that is still reached, no peak clearly appears, splits or moves. At these rates the features of both electrodes overlap, so this does not rule out loss of active material (LAM).
   - The capacity is lost at the end of each step: the charge is cut earlier by 4.2 V and the discharge by 3.0 V, with a steeper end of discharge.
   - The only distinct feature at cycle 2, a shoulder at about 80–85 % of the discharge (~3.35 V), fades by about cycle 35, like a phase-transition peak that is known to disappear in cycled cells.
   - Rising resistance, loss of lithium inventory (LLI) and LAM can all produce this; fast cycles alone cannot separate them. That needs slow reference cycles and tracking of both curve ends. The cumulative charge imbalance (0.60 Ah at 2C, 0.56 Ah at 3C) does not measure LLI either, because it also contains the charge left in the cell when discharge stops earlier.
   - Quantifying LLI and LAM per electrode needs periodic slow reference cycles and half-cell curves.
3. **Comparison of modelling approaches.** Each model is trained on cycles 2–50 only and then drawn over the whole capacity curve (cycles 2–100): its fit on 2–50 and its forecast for 51–100.
   - statistical regression: 2nd-order polynomial in the cycle number, Q = c0 + c1·N + c2·N² (at 2C it bends down to −0.31 Ah at cycle 100; the plot's axis goes below zero to show this)
   - physics-informed: the throughput power law Q = Q0 − B·Ah^z, stepped forward one cycle at a time (each cycle adds charge in + charge out ≈ 2 × its capacity to the throughput)
   - machine learning: an LSTM (16 units) that predicts the next capacity change from the last 5 capacities; on cycles 7–50 its curve is the one-step-ahead prediction, after cycle 50 it feeds its own predictions back (fixed seed; with other seeds its forecast error changes by up to ~40 mAh)

   Each model gets three scores (RMSE in mAh): **fit** (cycles 2–50), **forecast** (cycles 51–100, never seen in training) and **whole curve** (cycles 2–100). The forecast is the score that matters: all three fit the training cycles within 4–11 mAh, but only the forecast shows whether a model has learned the fade. The model curves are in the *Model curves* sheet, the scores in *Model comparison*; plots: `fig_2c_model_comparison.png` and, per cell, `separate_plots/fig_2c_model_comparison_2C.png` / `_3C.png`.

All numbers go into one Excel file, `outputs/02_degradation/degradation_results.xlsx`.

## Task 3 at a glance

`scripts/03_anomaly_detection.py` uses four indicators per cycle, all from Task 1's cycle table: **discharge capacity**, **coulombic efficiency**, **energy efficiency** (discharge energy / charge energy) and **mean discharge voltage** (discharge energy / discharge capacity).

1. **Cycles that deviate from the expected degradation trend.** The expected value of a cycle is a quadratic through its 10 neighbouring cycles, with the cycle itself left out. The difference (residual) becomes a modified z-score, 0.6745 × (residual − median) / MAD; |z| > 3.5 is a deviation. A second pass refits the trend without the cycles flagged in the first pass, so one odd cycle cannot make its neighbours look odd. Because each cycle is compared with its own neighbourhood, the ageing itself is never mistaken for an anomaly.
2. **Healthy vs outlier with unsupervised machine learning.**
   - **DBSCAN** clusters the cycles by their four z-scores (eps = 3, at least 5 neighbours). Healthy cycles form one dense cluster; cycles that belong to no cluster ("noise") are outliers.
   - **Autoencoder**: a small neural network (4 → 6 → 2 → 6 → 4) learns to rebuild the four indicators (standardised per cell) through a 2-number bottleneck, so it can only rebuild the normal ageing pattern. A cycle it rebuilds badly (modified z of the log error > 3.5) is an outlier. It is the average of 5 networks, each retrained without the 10 % worst-rebuilt cycles so it does not learn the anomalies.
   - **Final label:** "outlier" when at least 2 of the 3 methods (trend rule, DBSCAN, autoencoder) agree, otherwise "healthy".

Result: 2 of 198 cycles are outliers, cycle 2 of both cells (all three methods agree). Three cycles are flagged by one method only, all by the trend rule for small capacity steps: 2C cycle 50 and 3C cycles 3 and 8. They are not flagged by the voting rule.

## Task 4 at a glance

`scripts/04_rul_estimation.py` predicts, from the first cycles only, the cycle at which a cell reaches end of life (EOL).

1. **Define EOL.** Both cells are already below 80 % of nominal (1.92 Ah) at cycle 2, the first complete cycle (1.69 Ah at 2C, 1.51 Ah at 3C), because 2C/3C cycling never delivers the full capacity, so there is nothing to predict. EOL is therefore 80 % of each cell's cycle-2 capacity at its test rate. By interpolation it is crossed at cycle 23.3 (2C) and 12.0 (3C); the first measured cycles below it are 24 and 12. 70 %, 60 % and 50 % are used as well, to get more test cases.
2. **A fair test.** At cycles 7, 10, 15, 20, 25, 30 and 40, each method sees only the cycles so far and predicts when the threshold will be crossed; the prediction is compared with what actually happened (39 cases, 6 of them at the 80 % threshold). A method may learn from the other cell's full history, like an older cell of the same fleet, but never from the future of the cell it predicts. The cases reuse the same two cells, so they are not independent.
3. **Three kinds of methods**, each giving a 5–95 % range, not just one number:
   - **Curve extrapolation:** fit a curve to the capacities so far (exponential, throughput law, or several combined) and extend it to the threshold. Range: 200 refits with resampled fit errors.
   - **Feature-based ML:** describe how the cell is doing now with 19 numbers (how fast capacity is falling, efficiency, resistance growth, …) and learn from the other cell how they relate to the cycles left (ridge regression, random forest, gradient boosting, and gradient boosting as a correction of the exponential curve). Range: spread of the random-forest trees, or 1.5 × the training-error spread for the other models.
   - **Sequence models:** an LSTM and a Transformer learn the shape of the capacity curve and continue it cycle by cycle. Range: 8 (LSTM) and 5 (Transformer) training runs with different random seeds.
4. **Results** (best model of each kind; all nine models are in `outputs/04_rul/rul_method_summary.csv`):

   | Kind of method | Best model | MAE, all 39 cases | MAE, early* | MAE, 80 % EOL (6 cases) | True EOL inside the 5–95 % range |
   |---|---|---|---|---|---|
   | Feature-based ML | gradient boosting | **2.0** | **3.3** | **1.6** | 72 % |
   | Sequence model | LSTM | 5.5 | 9.1 | 2.3 | 15 % |
   | Curve extrapolation | several curves combined | 6.2 | 10.9 | 1.8 | 69 % |

   MAE = mean absolute error of the predicted EOL cycle (cycles). \*early = predicted at or before half of the true EOL. Last column = share of cases with the true EOL inside the predicted 5–95 % range.

**What it means.** Feature-based ML has the lowest error overall: how fast a cell is losing capacity right now is a good clue, and it carries over from one cell to the other. Curve extrapolation is unreliable early on: with only 6–10 points, a small change in the fit moves the prediction a lot. The neural networks need far more data than two cells, and their ranges contain the true EOL in only 15 % (LSTM) and 28 % (Transformer) of cases. At the 80 % threshold alone the best models are within 1.6–2.3 cycles and the corrected exponential is best (0.9 cycles), so the ranking depends on the cases. With two cells, this ranks the methods but does not prove they generalise.

## Required plots

| Plot | File |
|---|---|
| Capacity vs cycle count with predictive curves | `outputs/02_degradation/fig_2c_model_comparison.png` |
| Coulombic efficiency trends | `outputs/01_preprocessing/fig_1_coulombic_efficiency_trends.png` |
| Deviation clusters (anomalous cycles) | `outputs/03_anomaly/fig_3b_clusters.png` |
| Forecasted RUL distribution | `outputs/04_rul/fig_4b_rul_distributions.png` |

Each plot of a multi-plot figure is also in the `separate_plots/` folder next to it.

## Assumptions and definitions

- **Nominal capacity 2.4 Ah (assumed).** The cell type is not given. With 2.4 Ah, 4.8 A and 7.2 A are exactly 2C and 3C, and the first discharge from the as-received state (cycle 1) gave 2.26–2.27 Ah, which fits this value. Change it in cell B1 of the *Features* sheet or with `NOMINAL_CAPACITY` in `scripts/01_data_preprocessing.py`.
- **End of life = 80 % of the cycle-2 capacity at the test rate.** Under this CC-only 2C/3C protocol, both cells start below 80 % of nominal (1.92 Ah). Crossings are interpolated; the first measured cycles below 80 % are 24 (2C) and 12 (3C). 70 %, 60 % and 50 % thresholds are also evaluated.
- **Coulombic efficiency** = Q_discharge / Q_charge of the same charge → discharge pair. **Cycle duration** = charge time + discharge time + rest time. **Energy throughput** = E_charge + E_discharge per cycle.
- **No temperature was recorded.** Arrhenius activation energies in the pack study (30 kJ/mol for capacity, 20 kJ/mol for resistance) are assumptions, with the test temperature (25 °C plus self-heating) as reference.
- **Pack study (simulated scenario results).** The measured ageing rate is scaled so an ideal pack lasts 1000 cycles; the law's shape and stress factors are unchanged, but all pack lives are relative to this. One cycle per day is assumed: the self-discharge spread is 0.03 % per cycle (about 1 % per month). Passive balancing removes up to 30 mAh per cycle; active balancing is 85 % efficient, and its loss lowers the usable capacity instead of being counted in Wh (so the Wh column shows 0).
- All random components use fixed seeds; small run-to-run differences can come from library versions.
