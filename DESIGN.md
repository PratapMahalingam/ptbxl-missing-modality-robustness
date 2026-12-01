# DESIGN.md — Robust Multimodal Cardiac Prediction Under Systematic Missingness

> **Provenance.** The original DESIGN.md/README.md were not available. This file was reconstructed by reading `rq2_missingness.py`,
> `test_pipeline.py`, `check_dataset.py`, `audit_recompute.py`, `requirements.txt` and the author's stated research objectives.
> Every section is tagged **[Recovered]** (read directly from code), **[Objective]** (the author's stated
> design) or **[Proposed]** (a decision not in the code or the original design).
> UPDATE: this reconstruction was later executed (see section 11 and REPORT.md). The 7 unit tests were re-run and pass;
> the earlier synthetic-data validation claim was not re-checked.

## 1. Research question [Objective]
How do multimodal predictors (ECG + patient metadata) behave when metadata or ECG input becomes unavailable?
Primary contrast (pre-specified): **early-fusion AUROC minus ECG-only AUROC at 50% random (MCAR) missingness.**

## 2. Data and labels [Recovered]
- PTB-XL v1.0.3, 100 Hz records (`filename_lr`), expected 21,799 records.
- Labels: 5 diagnostic superclasses (NORM, CD, MI, HYP, STTC), multi-label, taken from `scp_codes` with likelihood > 0.
  Records with no diagnostic superclass are dropped (count per fold is printed).
- Splits: PTB-XL `strat_fold`; train = folds 1-8, validation = fold 9, test = fold 10. A patient-overlap assert
  runs at startup.
- Demographic inputs: age, sex, height, weight only. Age 300 (PTB-XL code for >89) is set to 90. Implausible
  height/weight/BMI values are set to missing. Height and weight are naturally missing in PTB-XL; that natural
  missingness is kept and tracked separately from induced missingness.
- Excluded as inputs (`FORBIDDEN_INPUTS`): site, device, nurse, recording date, pacemaker/noise/report fields, etc.

## 3. Features and models [Recovered]
- ECG: 132 hand-crafted features (12 leads x 11: mean, SD, skew, kurtosis, peak-to-peak, mean |diff|, 5 Welch
  band-power fractions). **No waveform morphology or deep model.**
- Classifier: one HistGradientBoosting model per label (150 iters, lr 0.05, depth 3, L2 = 1), seed 42.
- Models compared (8): `ecg_only`, `demo_only`, `early_fusion` (concat, median-imputed), `late_fusion` (mean of
  logits of available modality models), `early_indicators` (+5 missingness indicators), `early_indicators_dropout`
  (trained on 2 extra copies with random dropout: ECG 30%, all demographics 15%, height/weight 30% each),
  `missingness_only` (indicators only), `early_native_nan` (extra: HGB native NaN handling).
- When a modality is wholly missing, `ecg_only`/`demo_only` fall back to the training prevalence (prior).
- Reference models, NOT in the compared set: site/device/year-only, age+sex-only, and within-site AUROC of
  `missingness_only`.

## 4. Missingness scenarios (applied to the test fold) [Recovered]
Rates 0.1/0.3/0.5/0.7/0.9, applied to the ECG block as a whole and to height and weight separately, only to
values observed before masking. 3 mask seeds per scenario (default).
| Mechanism | Rule |
|---|---|
| `mcar` | constant probability |
| `mar` | logit p = b + 1.0*z_age + 0.5*(sex==1); older and sex==1 lose more. The direction is a code choice |
| `mnar_sim` | logit p = b + log(3)*abnormal; abnormal records lose more (stress test only) |
| `mnar_sim_neg` | opposite sign; NORM records lose more |
Plus `complete`, `remove_ecg`, `remove_demographics`. Offset b is calibrated so the mean drop rate equals the target.

## 5. Training regimes [Recovered]
- `natural` (the "standard" regime): train on data as is.
- `mcar30`: 30% MCAR masking applied to the training fold; the validation fold is masked at 30% too (different
  seed) before Platt calibration.

## 6. Metrics and uncertainty [Recovered]
Macro AUROC, AUPRC (and lift over prevalence), Brier, ECE (10 bins), ECE after Platt recalibration (fit on the
validation fold), reliability plot, per-label AUROC. Patient-level bootstrap (resample whole patients), 95%
percentile CIs, paired AUROC/Brier differences for six contrasts, including early_fusion − ecg_only.
AUPRC CIs are computed only for headline scenarios. Masks are held fixed across bootstrap resamples, so the CIs
do not include mask-draw variability.

## 7. Audit tooling [Recovered]
`audit_recompute.py` recomputes AUROC (pairwise counting), Brier and ECE from the saved test predictions without
sklearn/scipy and compares with `results_by_seed.csv` (tolerance 1e-4). It checks metric arithmetic only, not
masking, splits or labels. `check_dataset.py` checks the metadata row count, .hea/.dat presence and SHA256 for
the files the study reads.

## 8. Match to original objectives
| Objective | Status in code |
|---|---|
| ECG-only, demographic-only | Implemented |
| Early / late fusion | Implemented |
| Fusion with missingness indicators | Implemented |
| Modality dropout | Implemented |
| Missingness-only baseline | Implemented |
| Site/device/year reference models | Implemented as reference models (site/device/year-only) |
| Random missingness | Implemented (`mcar`) |
| "Structured" missingness | **Partial**: only MAR on age/sex. Missingness structured by site/device/year is NOT implemented |
| Outcome-dependent missingness, both directions | Implemented (`mnar_sim`, `mnar_sim_neg`) |
| Missingness distribution shifts | **Partial**: train/test mismatch and the `mcar30` regime only. No explicit shift between train and test mechanisms |
| Patient-level train/val/test | Implemented, with an overlap assert |
| Standard and MCAR30 regimes | Implemented (`natural`, `mcar30`) |
| AUROC, AUPRC, Brier, calibration | Implemented |
| Bootstrap with 200 resamples | **Mismatch**: code default is 1000. Must pass `--n-boot 200` |
| Primary contrast | Computed in `paired_differences.csv` (scenario `mcar_0.5`, early_fusion vs ecg_only, AUROC) |

## 9. Issues noticed while reading (to check against the results, not yet verified)
1. In the `natural` regime the ECG is never missing in training, so the ECG-missing indicator is constant and
   fusion models meet ECG-missing inputs, median-imputed, for the first time at test. Large degradation is
   plausible. This is a property of the design, not necessarily a bug.
2. ECG features are coarse summaries; any early-fusion gain over ECG-only may come largely from age/sex rather
   than from the ECG.
3. The same mask seed is reused across rates, so masks are nested and scenarios are paired.
4. `missingness_only` and indicator models can exploit outcome-dependent masking by construction in the `mnar_sim`
   scenarios. This is a sensitivity analysis, not evidence about real data.
5. `requirements.txt` has no version pins.

## 10. Proposed decisions [Proposed]
- P1. Run with `--n-boot 200`, `--n-seeds 3`, test fold 10, val fold 9, shared feature cache `feats.npz`.
- P2. Output folders `results_standard` and `results_mcar30` (inside this folder).
- P3. Treat the early_fusion − ecg_only AUROC contrast at `mcar_0.5` as the single primary result; everything
  else is exploratory with no multiplicity correction.
- P4. No tuning, code changes or re-runs after seeing test results. Any change is logged and the original
  results kept.
- P5. Install into a local `.venv` inside this folder (no global installs) and save `requirements.lock.txt`.
- P6. Report the two partial objectives in section 8 as limitations rather than silently extending the design.

## 11. Execution addendum (after running on real PTB-XL)
- Decisions P1-P6 were followed: `--n-boot 200`, 3 mask seeds, test fold 10, shared cache `feats.npz`, outputs in `results_standard` and `results_mcar30`, local `.venv`, `requirements.lock.txt` recorded. The primary contrast was additionally fixed as early fusion minus ECG-only AUROC at 50% MCAR under standard training; the MCAR30 comparison and all other findings are exploratory; all CIs are labelled preliminary.
- **Deviation [implementation, not scientific]:** because each command was capped at 180 s and processes ended when a command finished, the single-process `rq2_missingness.py` could not be run end to end. `staged_main.py` reproduces `main()` in resumable stages by calling the unmodified module's functions (bootstrap loop and main tail copied). Equivalence with the original was shown on a 3,000-record subset (identical outputs, max prediction difference 0.0, `equivalence_test.py`); full-scale equivalence is NOT independently established.
- Corrections to section 9 expectations: the code fits 7 classifiers per label (35 checkpoints); `late_fusion` is derived from `ecg_only` and `demo_only`.
- Verification and audits: dataset checksums (43,600 files), 7/7 unit tests, checkpoint and feature-cache verification, three independent metric recomputations, independent label and patient-split rebuild, independent bootstrap reruns. Details in REPORT.md section 5.
- Section 9 issue 1 (ECG never missing in standard training) is consistent with, but was not proven to cause, the standard-regime deficit at low and medium missingness (REPORT s1, s6).
- Partial objectives (structured missingness, distribution shift) remain limitations, as decided.
