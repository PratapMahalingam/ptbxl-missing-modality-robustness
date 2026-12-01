# Robust Multimodal Cardiac Prediction Under Systematic Missingness (PTB-XL)

How does the benefit of multimodal prediction change when biomedical inputs become unavailable? This repository compares ECG-only, demographics-only and fused models on PTB-XL when inputs are removed under random, age/sex-dependent and simulated outcome-dependent missingness.

**Status: preliminary.** One patient-disjoint test fold, one model seed, 200 patient-level paired bootstrap resamples. Confidence intervals are conditional on the fixed trained models and mask draws. Start with `REPORT.md`.

## Headline results
- **Primary contrast** (standard training, 50% random missingness): early fusion minus ECG-only macro AUROC = **-0.0098**, preliminary 95% CI [-0.0200, +0.0004]. No detectable benefit; the upper bound is seed-sensitive.
- **Exploratory:** with 30% random masking during training (MCAR30), the same contrast is +0.0659 [+0.0589, +0.0730].
- A missingness-only baseline reaches macro AUROC 0.612 without induced masking. This is an association; it does not identify the source of the missingness pattern.

## Figures
**Early fusion minus ECG-only macro AUROC across missingness rates (both training regimes)**

![Early fusion minus ECG-only](figures/fig1_early_fusion_minus_ecg_only.png)

**Macro AUROC versus random missingness rate**

![AUROC versus missingness](figures/fig2_auroc_vs_missingness.png)

**Calibration and Brier score versus missingness rate**

![Calibration and Brier score versus missingness](figures/fig3_calibration_brier_vs_missingness.png)

**Performance under the different missingness mechanisms at 50% missingness**

![Missingness mechanisms at 50%](figures/fig4_mechanisms_at_50pct.png)

Confidence intervals are preliminary (one test fold, 200 patient-level bootstrap resamples). See `REPORT.md` for details and limitations.

## Design in brief
- Data: PTB-XL v1.0.3, 100 Hz records; 21,375 of 21,799 recordings eligible; five diagnostic superclasses (NORM, CD, MI, HYP, STTC).
- Features: 132 hand-crafted ECG summary features per record; HistGradientBoosting per label; eight model configurations compared.
- Split: patient-disjoint, folds 1-8 train, 9 validation, 10 test (2,157 recordings, 1,876 patients).
- Missingness: MCAR, age/sex-dependent (MAR), simulated outcome-dependent (MNAR-sim); rates 0.1-0.9; three mask seeds per stochastic scenario.
- Training regimes: standard and MCAR30 (30% random input masking during training).
- Metrics: AUROC, AUPRC, Brier score and calibration (ECE); paired patient-level bootstrap.

## Contents
| Path | Role |
|---|---|
| `REPORT.md` | results, audits, unexpected behaviour, limitations |
| `DESIGN.md` | reconstructed design (recovered vs proposed) plus execution addendum |
| `rq2_missingness.py`, `test_pipeline.py`, `check_dataset.py`, `audit_recompute.py` | main pipeline, unit tests, dataset check, metric recomputation |
| `staged_main.py`, `equivalence_test.py` | resumable stage-by-stage driver used for the full runs, and its subset equivalence test |
| `verify_checkpoints.py`, `audit_independent.py` | validation and independent audit scripts |
| `make_report_assets.py`, `build_report.py` | figure, table and report generators |
| `results_standard/`, `results_mcar30/` | per-regime CSV summaries, plots, `config.json` |
| `figures/`, `tables/` | report figures and tables |
| `requirements.txt`, `requirements.lock.txt` | dependencies (the lock file holds the versions used) |

Not included: the PTB-XL data, the feature cache, stage checkpoints and per-recording prediction arrays. Several scripts expect these locally; regenerate them as described below.

## Data
PTB-XL v1.0.3 is available from PhysioNet (Wagner et al., 2020, *Scientific Data* 7, 154). Download it separately and point `--data-dir` at the folder.

## Reproduce
```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock.txt
D=/path/to/ptb-xl-1.0.3
.venv/bin/python check_dataset.py $D
.venv/bin/python -m pytest -q test_pipeline.py
.venv/bin/python rq2_missingness.py --data-dir $D --out results_standard --cache feats.npz --n-boot 200
.venv/bin/python rq2_missingness.py --data-dir $D --out results_mcar30 --train-regime mcar30 --cache feats.npz --n-boot 200
.venv/bin/python audit_recompute.py results_standard && .venv/bin/python audit_recompute.py results_mcar30
```
The reported results were produced with `staged_main.py` (stages: features, fit, scenarios, aux, boot, finish; repeat a stage until it prints DONE) because the execution environment limited command length. Full-scale numerical equivalence between the staged driver and `rq2_missingness.py` was checked only on a 3,000-record subset and has not been independently established.

## Limitations
- Hand-crafted ECG summary features with gradient boosting; not a deep ECG model, and no comparison with deep-learning ECG models is made.
- One test fold and one model seed; all confidence intervals are preliminary.
- Simulated outcome-dependent missingness is a stress test, not evidence about real clinical missingness.
- Site/device-structured missingness and distribution shift are only partly investigated.
- When ECG is absent the ECG-only model returns the training prevalence, whereas fusion keeps demographics.
