from pathlib import Path
T = lambda n: Path(f"tables/{n}.md").read_text().strip()
R = r'''# Robust Multimodal Cardiac Prediction Under Systematic Missingness: results report (PTB-XL v1.0.3)

**Status: preliminary.** One test fold (fold 10, 2,157 records, 1,876 patients), hand-crafted ECG features with gradient boosting, bootstrap CIs from 200 resamples (labelled *preliminary* throughout). All numbers below were produced by this folder's code and re-checked by independent audits (section 5). Nothing here was tuned after seeing test results.

## 1. Bottom line

1. **Primary contrast (pre-specified): early fusion minus ECG-only macro AUROC at 50% MCAR, standard training = -0.0098, 95% CI [-0.0200, +0.0004].** There is no evidence that early fusion beats ECG-only under this contrast. The point estimate is slightly negative and the interval just touches zero. The upper bound is not stable: four independent re-bootstraps with different seeds gave upper bounds between +0.00006 and +0.0025. At 200 resamples the result is best described as "no detectable benefit, possible small deficit", and I would not call it significantly different from zero in either direction.
2. **Exploratory (standard training):** the sign of early fusion minus ECG-only depends on the missingness rate. It is negative at low and medium rates and positive at 70% and 90% (table T1). Early fusion is slightly better than ECG-only on complete data (+0.0033 to +0.0101 CI).
3. **Exploratory (MCAR30 training):** early fusion minus ECG-only at 50% MCAR is **+0.0659 [+0.0589, +0.0730]**. Training with 30% random masking removes the standard-regime deficit. Adding missingness indicators or modality dropout on top gives no measurable extra gain under MCAR30 (CIs include zero for most contrasts).
4. **Calibration:** under missingness the standard-regime early-fusion models are poorly calibrated (macro ECE 0.103 at 50% MCAR versus 0.027 on complete data), and Platt recalibration fitted on complete validation data does not fix it (0.117). MCAR30 early fusion stays near 0.03.
5. **Not claimed:** nothing here shows superiority or inferiority to modern deep-learning ECG models. The ECG features are 132 coarse summary statistics. Results describe this pipeline on this dataset only.

**How to read the primary contrast.** At 50% MCAR the ECG-only model returns the training prevalence for the ~50% of records whose ECG was dropped (measured prior-only fraction 0.503), because it has no other input. The contrast therefore mixes two things: how well each model copes with an imputed/missing ECG block, and the fact that fusion models can fall back on age and sex. Why the standard-regime fusion models do worse at low missingness is not tested here; one candidate explanation is that they never saw a missing ECG block in training (hypothesis, unverified).

## 2. What was run, and how it differs from the plan

- Data: PTB-XL v1.0.3, 100 Hz. 21,799 records, 43,600 required files matched SHA-256 checksums. 424 records with no diagnostic superclass were dropped, leaving 21,375. Train/validation/test = folds 1-8 / 9 / 10 = 17,073 / 2,145 / 2,157 records (14,818 / 1,916 / 1,876 patients, zero patient overlap, re-verified independently).
- Test prevalence: NORM 0.446, CD 0.230, MI 0.255, HYP 0.121, STTC 0.235.
- Two regimes: standard (natural) and MCAR30. 8 compared models, 4 missingness mechanisms x 5 rates, 3 mask seeds per stochastic scenario, 200 patient-level bootstrap resamples. See DESIGN.md for the design and its recovery caveats.
- **Execution deviation (disclosed):** the execution environment capped each command at 180 s and ended processes when a command finished, so `rq2_missingness.py` could not run end to end. The results were produced by `staged_main.py`, a resumable driver that calls the unmodified functions of `rq2_missingness.py` and copies its bootstrap loop and tail. On a 3,000-record subset (3 resamples, 1 seed) the driver and the original script produced identical outputs (max difference 0.0 over all saved predictions). **Full-scale numerical equivalence has not been independently established.** `rq2_missingness.py` was not edited after the first listing.
- Software: Python 3.10.12, numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, scikit-learn 1.7.2 (full list in `requirements.lock.txt`).
- Process incidents: a detached first run died mid-feature-extraction; the bootstrap stage was interrupted twice (163 of 200 checkpoints existed afterwards and were verified readable before resuming); an initial verification check wrongly expected 40 model checkpoints instead of 35 (`late_fusion` has no classifier of its own) and was corrected and rerun.

## 3. Primary and exploratory results

Primary contrast = the row marked PRIMARY in T1. Everything else is exploratory, with no multiplicity correction. CIs are 95% percentile intervals from 200 patient-level resamples, conditional on the fixed trained models and mask draws, so they do not include training or mask-draw variability.

### T1. Early fusion minus ECG-only, macro AUROC, MCAR rates
''' + T("t1_early_fusion_minus_ecg_only") + r'''

![Fig 1](figures/fig1_early_fusion_minus_ecg_only.png)

### T2. Macro AUROC [95% CI] by model and MCAR rate, standard training
''' + T("t2_auroc_vs_mcar_standard") + r'''

### T2b. Same, MCAR30 training
''' + T("t2_auroc_vs_mcar_mcar30") + r'''

![Fig 2](figures/fig2_auroc_vs_missingness.png)

Observations (exploratory): with standard training, plain early fusion, early_indicators and early_native_nan fall faster than ECG-only up to about 50% missingness; `early_indicators_dropout` and `late_fusion` hold up best (AUROC about 0.79 and 0.78 at 50%). With MCAR30 training all fusion variants are close to each other (about 0.79 at 50%), all above ECG-only (0.724). Below roughly 90% missingness every fusion model stays above demographics-only; at 90% in the standard regime early fusion (0.683) is about level with demographics-only (0.674).

### T3. Calibration and Brier, standard training (ECE = mean of per-label 10-bin ECE)
''' + T("t3_calibration_standard") + r'''

### T3b. Calibration and Brier, MCAR30 training
''' + T("t3_calibration_mcar30") + r'''

![Fig 3](figures/fig3_calibration_brier_vs_missingness.png)

Reliability curves from the code itself are in `results_standard/reliability.png` and `results_mcar30/reliability.png`.

### T4. Mechanisms at 50% induced missingness (AUROC [95% CI]), standard training
''' + T("t4_mechanisms_at_50pct_standard") + r'''

### T4b. Same, MCAR30 training
''' + T("t4_mechanisms_at_50pct_mcar30") + r'''

![Fig 4](figures/fig4_mechanisms_at_50pct.png)

The two simulated outcome-dependent mechanisms are stress tests with an arbitrary strength (odds x3 for non-NORM records). Under standard training, early fusion minus ECG-only is [-0.0789, -0.0577] when abnormal records lose more and [+0.0340, +0.0556] when NORM records lose more, so the conclusion about fusion flips with the direction of the simulated dependence. Under MCAR30 training both directions give a positive difference (about +0.055 to +0.074).

### T5. Selected paired AUROC differences with CIs
Standard training:

''' + T("t5_paired_auroc_differences_standard") + r'''

MCAR30 training:

''' + T("t5_paired_auroc_differences_mcar30") + r'''

## 4. Reference models and natural missingness

- On the complete test fold: macro AUROC site/device/year-only 0.623, age+sex-only 0.680, `missingness_only` 0.612 (this model sees only natural height/weight missingness), ECG-only 0.860, demographics-only 0.698. Raw tables: `results_standard/reference_models_site_device_year.csv`.
- Natural missingness is large and site-driven: height is missing for 67.8% of all records and weight for 56.3%. Two sites (n = 8,671 and 5,019) have 99.8% and 98.0% height missing; the third main site (n = 6,231) has 5.6%. The "demographic" modality is therefore mostly age and sex. Within the largest site, `missingness_only` still reaches 0.669 AUROC and age+sex-only 0.673; within the other two main sites `missingness_only` is about 0.50. I did not investigate why missingness carries signal within one site.
- Induced rates were checked: ECG missing fractions 0.103/0.300/0.503/0.704/0.905 for nominal 0.1/0.3/0.5/0.7/0.9. Height/weight totals are higher than nominal because induced masking is added on top of 68% / 56% natural missingness (e.g. total height missing 0.844 at 50%), as the design intends.
- Natural complete-case (n = 670) versus incomplete (n = 1,487) test records: early-fusion AUROC 0.866 in both.

## 5. Independent audits (all passed)

| Audit | What it checks | Result |
|---|---|---|
| `audit_recompute.py` (repo, pairwise AUROC) | 504 rows per regime, AUROC/Brier/ECE from saved predictions | max abs diff 1.2e-07 (float32 storage), both regimes |
| `audit_independent.py` (mine, no repo imports; rank AUROC + sklearn `roc_auc_score`) | labels rebuilt from raw metadata equal saved test labels; patient separation; metrics; primary contrast with own bootstrap seeds; mask rates and mechanism directions; constant prior predictions | PASS; metrics agree to 1.2e-07; sklearn agrees |
| Separate independent audit script (own code, no repo imports, folder-restricted) | same families of checks, own bootstrap seeds | PASS; metrics agree to 1.2e-07; point estimates match to ~1e-16 |
| `verify_checkpoints.py` | model/scenario/prediction/bootstrap checkpoints, feature cache vs fresh recomputation of 30 random records from raw files | PASS (after correcting my own expected count, see section 2) |

Primary contrast under re-bootstrapping (200 resamples, patient-level): standard [-0.0206, +0.0005] (my seed 101), [-0.0190, +0.0003] (seed 202), [-0.0208, +0.0025] and [-0.0208, +0.00006] (auditor's two seeds); reported [-0.0200, +0.0004]. MCAR30 is stable: [+0.057, +0.074] across all reruns.

Limits of the audits: they confirm arithmetic, labels, splits and bootstrap logic. They do not establish that the staged driver equals the original script at full scale, and they do not test the scientific validity of the simulated mechanisms. The ECE definition used (mean of per-label ECEs) differs from a pooled ECE by up to 0.03; the auditor measured this and it is a definition difference, not an error.

## 6. Unexpected or notable behaviour

1. Under standard training, early fusion is worse than ECG-only at low and medium MCAR rates (T1) even though it is slightly better on complete data.
2. Reliability under 50% MCAR (standard training): early_fusion and early_indicators show a dip near predicted probability 0.77, where the observed frequency is about 0.4 (`results_standard/reliability.png`). I did not investigate the cause; a cluster of predictions produced from median-imputed inputs is a candidate (hypothesis, unverified).
3. `late_fusion` has high raw ECE on complete data (0.072) that Platt recalibration reduces to 0.024; averaging logits of two models appears to give under-confident probabilities.
4. `missingness_only` is well above chance on complete data purely from natural missingness patterns; part of this is site structure.

## 7. Limitations

- Hand-crafted features (12 leads x 11 summary statistics, no waveform morphology). The ECG-only AUROC of 0.860 says nothing about deep-learning ECG models; no comparison was made and none is claimed.
- One split (test fold 10), one training seed per model, fixed gradient-boosting settings (not tuned), 3 mask seeds. No repeated cross-validation, so split-to-split variability is unknown.
- 200 bootstrap resamples: percentile tails are imprecise (the primary CI bound moves with the seed). CIs ignore training variability and mask-draw variability.
- **Structured missingness is only partly implemented** (MAR on age/sex; no site-, device- or year-structured missingness). **Distribution shift is only partly implemented** (train/test mismatch and MCAR30; no explicit shift between mechanisms). Both are reported as limitations, not extended.
- The MAR direction (older records lose more) and the strength of the MNAR-sim mechanisms are choices, not estimates from data. Natural height missingness actually falls with age in PTB-XL according to the code comments.
- Natural missingness is dominated by site, so "missingness" conflates clinical and logistical effects. Site, device and nurse were excluded as inputs but site-linked missingness patterns remain visible to models.
- Labels are multi-label diagnostic superclasses (likelihood > 0) from PTB-XL annotations; label noise is not assessed.
- 100 Hz records only. External validation on other datasets was not done, so generalisation beyond PTB-XL is untested.
- Staged driver substitution (section 2) and the exploratory status of everything except the single primary contrast.

## 8. What the evidence does and does not support

- Supports: under random missingness the benefit of a multimodal model depends strongly on how it was trained; with natural-data training the primary contrast shows no detectable benefit over ECG-only; training with random masking changes the picture markedly and the ordering of calibration.
- Does not support: a general claim that multimodal prediction is robust or fragile to missingness, a claim about real clinical missingness mechanisms, or any comparison with state-of-the-art ECG models.

## 9. Files

`results_standard/`, `results_mcar30/` (CSV tables, reliability and robustness plots, `config.json`; the per-recording prediction arrays are not included in the repository), `figures/`, `tables/`, `requirements.lock.txt`, `README.md`, `DESIGN.md`. Scripts: `staged_main.py`, `equivalence_test.py`, `verify_checkpoints.py`, `audit_independent.py`, `make_report_assets.py`, `build_report.py`.
'''
Path("REPORT.md").write_text(R)
print(len(R.splitlines()), "lines")
