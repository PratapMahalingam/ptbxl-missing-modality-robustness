# Robust Multimodal Cardiac Prediction Under Systematic Missingness: results report (PTB-XL v1.0.3)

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
| regime | MCAR rate | difference | 95% CI (prelim.) | role |
|---|---|---|---|---|
| Standard (natural) training | 0.1 | -0.0166 | [-0.0224, -0.0093] | exploratory |
| Standard (natural) training | 0.3 | -0.0289 | [-0.0374, -0.0184] | exploratory |
| Standard (natural) training | 0.5 | -0.0098 | [-0.0200, +0.0004] | PRIMARY |
| Standard (natural) training | 0.7 | +0.0438 | [+0.0319, +0.0561] | exploratory |
| Standard (natural) training | 0.9 | +0.1308 | [+0.1176, +0.1460] | exploratory |
| MCAR30 training | 0.1 | +0.0134 | [+0.0091, +0.0176] | exploratory |
| MCAR30 training | 0.3 | +0.0346 | [+0.0288, +0.0407] | exploratory |
| MCAR30 training | 0.5 | +0.0659 | [+0.0589, +0.0730] | exploratory |
| MCAR30 training | 0.7 | +0.1071 | [+0.0984, +0.1173] | exploratory |
| MCAR30 training | 0.9 | +0.1550 | [+0.1428, +0.1684] | exploratory |

![Fig 1](figures/fig1_early_fusion_minus_ecg_only.png)

### T2. Macro AUROC [95% CI] by model and MCAR rate, standard training
| model | complete | MCAR 0.1 | MCAR 0.3 | MCAR 0.5 | MCAR 0.7 | MCAR 0.9 |
|---|---|---|---|---|---|---|
| ecg_only | 0.860 [0.848, 0.871] | 0.842 [0.830, 0.853] | 0.793 [0.783, 0.804] | 0.727 [0.718, 0.737] | 0.645 [0.635, 0.653] | 0.552 [0.546, 0.558] |
| demo_only | 0.698 [0.684, 0.712] | 0.694 [0.680, 0.708] | 0.688 [0.674, 0.702] | 0.683 [0.668, 0.697] | 0.678 [0.663, 0.693] | 0.674 [0.660, 0.689] |
| early_fusion | 0.867 [0.857, 0.878] | 0.826 [0.815, 0.838] | 0.764 [0.754, 0.776] | 0.717 [0.706, 0.729] | 0.689 [0.677, 0.700] | 0.683 [0.671, 0.697] |
| late_fusion | 0.862 [0.852, 0.873] | 0.848 [0.838, 0.858] | 0.818 [0.807, 0.829] | 0.782 [0.772, 0.794] | 0.741 [0.730, 0.753] | 0.696 [0.682, 0.709] |
| early_indicators | 0.868 [0.858, 0.879] | 0.828 [0.818, 0.841] | 0.768 [0.758, 0.780] | 0.721 [0.709, 0.732] | 0.690 [0.679, 0.701] | 0.683 [0.669, 0.697] |
| early_indicators_dropout | 0.865 [0.855, 0.876] | 0.854 [0.843, 0.864] | 0.826 [0.815, 0.837] | 0.792 [0.782, 0.802] | 0.752 [0.741, 0.764] | 0.708 [0.694, 0.722] |
| early_native_nan | 0.868 [0.858, 0.879] | 0.829 [0.819, 0.842] | 0.769 [0.759, 0.782] | 0.722 [0.711, 0.732] | 0.691 [0.679, 0.702] | 0.683 [0.669, 0.697] |
| missingness_only | 0.612 [0.601, 0.626] | 0.598 [0.587, 0.612] | 0.576 [0.565, 0.589] | 0.549 [0.540, 0.560] | 0.529 [0.523, 0.537] | 0.511 [0.508, 0.516] |

### T2b. Same, MCAR30 training
| model | complete | MCAR 0.1 | MCAR 0.3 | MCAR 0.5 | MCAR 0.7 | MCAR 0.9 |
|---|---|---|---|---|---|---|
| ecg_only | 0.856 [0.843, 0.866] | 0.838 [0.826, 0.848] | 0.789 [0.777, 0.799] | 0.724 [0.714, 0.734] | 0.643 [0.634, 0.651] | 0.552 [0.546, 0.556] |
| demo_only | 0.693 [0.679, 0.707] | 0.692 [0.678, 0.706] | 0.689 [0.675, 0.703] | 0.686 [0.672, 0.701] | 0.684 [0.669, 0.698] | 0.681 [0.667, 0.697] |
| early_fusion | 0.863 [0.852, 0.873] | 0.851 [0.841, 0.861] | 0.824 [0.812, 0.833] | 0.790 [0.778, 0.800] | 0.750 [0.739, 0.762] | 0.707 [0.694, 0.720] |
| late_fusion | 0.858 [0.847, 0.867] | 0.844 [0.834, 0.853] | 0.815 [0.805, 0.826] | 0.781 [0.771, 0.792] | 0.743 [0.732, 0.755] | 0.701 [0.686, 0.715] |
| early_indicators | 0.863 [0.853, 0.874] | 0.852 [0.841, 0.861] | 0.824 [0.813, 0.834] | 0.790 [0.779, 0.799] | 0.748 [0.738, 0.760] | 0.705 [0.692, 0.719] |
| early_indicators_dropout | 0.862 [0.851, 0.871] | 0.850 [0.840, 0.860] | 0.823 [0.812, 0.833] | 0.790 [0.779, 0.800] | 0.751 [0.739, 0.764] | 0.708 [0.695, 0.722] |
| early_native_nan | 0.864 [0.855, 0.875] | 0.853 [0.842, 0.862] | 0.825 [0.814, 0.835] | 0.791 [0.781, 0.801] | 0.750 [0.740, 0.762] | 0.707 [0.693, 0.721] |
| missingness_only | 0.610 [0.597, 0.626] | 0.597 [0.585, 0.611] | 0.576 [0.565, 0.590] | 0.547 [0.537, 0.559] | 0.528 [0.518, 0.537] | 0.510 [0.504, 0.516] |

![Fig 2](figures/fig2_auroc_vs_missingness.png)

Observations (exploratory): with standard training, plain early fusion, early_indicators and early_native_nan fall faster than ECG-only up to about 50% missingness; `early_indicators_dropout` and `late_fusion` hold up best (AUROC about 0.79 and 0.78 at 50%). With MCAR30 training all fusion variants are close to each other (about 0.79 at 50%), all above ECG-only (0.724). Below roughly 90% missingness every fusion model stays above demographics-only; at 90% in the standard regime early fusion (0.683) is about level with demographics-only (0.674).

### T3. Calibration and Brier, standard training (ECE = mean of per-label 10-bin ECE)
| model | Brier complete | ECE complete | ECE after Platt complete | Brier mcar_0.5 | ECE mcar_0.5 | ECE after Platt mcar_0.5 |
|---|---|---|---|---|---|---|
| ecg_only | 0.115 | 0.028 | 0.017 | 0.149 | 0.018 | 0.021 |
| demo_only | 0.161 | 0.026 | 0.027 | 0.164 | 0.032 | 0.035 |
| early_fusion | 0.113 | 0.027 | 0.016 | 0.167 | 0.103 | 0.117 |
| late_fusion | 0.123 | 0.072 | 0.024 | 0.145 | 0.046 | 0.047 |
| early_indicators | 0.112 | 0.026 | 0.016 | 0.166 | 0.102 | 0.115 |
| early_indicators_dropout | 0.113 | 0.028 | 0.016 | 0.139 | 0.032 | 0.023 |
| early_native_nan | 0.112 | 0.026 | 0.017 | 0.165 | 0.100 | 0.112 |
| missingness_only | 0.172 | 0.016 | 0.010 | 0.181 | 0.034 | 0.039 |

### T3b. Calibration and Brier, MCAR30 training
| model | Brier complete | ECE complete | ECE after Platt complete | Brier mcar_0.5 | ECE mcar_0.5 | ECE after Platt mcar_0.5 |
|---|---|---|---|---|---|---|
| ecg_only | 0.116 | 0.029 | 0.020 | 0.150 | 0.019 | 0.019 |
| demo_only | 0.161 | 0.023 | 0.023 | 0.163 | 0.028 | 0.027 |
| early_fusion | 0.114 | 0.028 | 0.018 | 0.140 | 0.030 | 0.022 |
| late_fusion | 0.125 | 0.074 | 0.027 | 0.144 | 0.046 | 0.031 |
| early_indicators | 0.114 | 0.027 | 0.019 | 0.139 | 0.031 | 0.022 |
| early_indicators_dropout | 0.115 | 0.028 | 0.018 | 0.139 | 0.031 | 0.023 |
| early_native_nan | 0.114 | 0.026 | 0.018 | 0.139 | 0.031 | 0.022 |
| missingness_only | 0.173 | 0.030 | 0.022 | 0.178 | 0.009 | 0.016 |

![Fig 3](figures/fig3_calibration_brier_vs_missingness.png)

Reliability curves from the code itself are in `results_standard/reliability.png` and `results_mcar30/reliability.png`.

### T4. Mechanisms at 50% induced missingness (AUROC [95% CI]), standard training
| model | MCAR | MAR (age/sex) | MNAR-sim: abnormal lose more | MNAR-sim: NORM lose more |
|---|---|---|---|---|
| ecg_only | 0.727 [0.718, 0.737] | 0.734 [0.722, 0.744] | 0.729 [0.719, 0.739] | 0.727 [0.715, 0.738] |
| demo_only | 0.683 [0.668, 0.697] | 0.685 [0.671, 0.700] | 0.691 [0.677, 0.705] | 0.675 [0.660, 0.690] |
| early_fusion | 0.717 [0.706, 0.729] | 0.687 [0.676, 0.697] | 0.661 [0.649, 0.673] | 0.771 [0.761, 0.781] |
| late_fusion | 0.782 [0.772, 0.794] | 0.779 [0.768, 0.789] | 0.787 [0.776, 0.798] | 0.777 [0.765, 0.788] |
| early_indicators | 0.721 [0.709, 0.732] | 0.694 [0.682, 0.704] | 0.668 [0.656, 0.680] | 0.772 [0.760, 0.781] |
| early_indicators_dropout | 0.792 [0.782, 0.802] | 0.787 [0.776, 0.798] | 0.791 [0.781, 0.801] | 0.792 [0.780, 0.803] |
| early_native_nan | 0.722 [0.711, 0.732] | 0.695 [0.684, 0.705] | 0.671 [0.659, 0.682] | 0.771 [0.760, 0.781] |
| missingness_only | 0.549 [0.540, 0.560] | 0.580 [0.569, 0.592] | 0.580 [0.571, 0.589] | 0.522 [0.512, 0.533] |

### T4b. Same, MCAR30 training
| model | MCAR | MAR (age/sex) | MNAR-sim: abnormal lose more | MNAR-sim: NORM lose more |
|---|---|---|---|---|
| ecg_only | 0.724 [0.714, 0.734] | 0.729 [0.718, 0.738] | 0.726 [0.715, 0.735] | 0.724 [0.711, 0.734] |
| demo_only | 0.686 [0.672, 0.701] | 0.689 [0.675, 0.703] | 0.694 [0.680, 0.708] | 0.679 [0.665, 0.694] |
| early_fusion | 0.790 [0.778, 0.800] | 0.784 [0.773, 0.794] | 0.788 [0.777, 0.798] | 0.790 [0.778, 0.800] |
| late_fusion | 0.781 [0.771, 0.792] | 0.776 [0.765, 0.786] | 0.784 [0.773, 0.794] | 0.778 [0.766, 0.789] |
| early_indicators | 0.790 [0.779, 0.799] | 0.784 [0.773, 0.794] | 0.789 [0.778, 0.799] | 0.788 [0.776, 0.799] |
| early_indicators_dropout | 0.790 [0.779, 0.800] | 0.786 [0.774, 0.795] | 0.789 [0.778, 0.799] | 0.789 [0.776, 0.800] |
| early_native_nan | 0.791 [0.781, 0.801] | 0.786 [0.775, 0.796] | 0.792 [0.781, 0.802] | 0.788 [0.777, 0.798] |
| missingness_only | 0.547 [0.537, 0.559] | 0.572 [0.560, 0.585] | 0.564 [0.554, 0.574] | 0.539 [0.529, 0.551] |

![Fig 4](figures/fig4_mechanisms_at_50pct.png)

The two simulated outcome-dependent mechanisms are stress tests with an arbitrary strength (odds x3 for non-NORM records). Under standard training, early fusion minus ECG-only is [-0.0789, -0.0577] when abnormal records lose more and [+0.0340, +0.0556] when NORM records lose more, so the conclusion about fusion flips with the direction of the simulated dependence. Under MCAR30 training both directions give a positive difference (about +0.055 to +0.074).

### T5. Selected paired AUROC differences with CIs
Standard training:

| scenario | model A | model B | 95% CI (prelim.) |
|---|---|---|---|
| complete | early_fusion | ecg_only | [+0.0033, +0.0101] |
| complete | late_fusion | ecg_only | [-0.0031, +0.0079] |
| complete | early_indicators | early_fusion | [+0.0004, +0.0021] |
| complete | early_indicators_dropout | early_indicators | [-0.0050, -0.0006] |
| complete | early_indicators_dropout | early_fusion | [-0.0034, +0.0006] |
| complete | early_indicators_dropout | ecg_only | [+0.0007, +0.0100] |
| mar_0.5 | early_fusion | ecg_only | [-0.0568, -0.0368] |
| mar_0.5 | late_fusion | ecg_only | [+0.0373, +0.0536] |
| mar_0.5 | early_indicators | early_fusion | [+0.0046, +0.0082] |
| mar_0.5 | early_indicators_dropout | early_indicators | [+0.0839, +0.1022] |
| mar_0.5 | early_indicators_dropout | early_fusion | [+0.0903, +0.1093] |
| mar_0.5 | early_indicators_dropout | ecg_only | [+0.0455, +0.0618] |
| mcar_0.5 | early_fusion | ecg_only | [-0.0200, +0.0004] |
| mcar_0.5 | late_fusion | ecg_only | [+0.0458, +0.0632] |
| mcar_0.5 | early_indicators | early_fusion | [+0.0019, +0.0045] |
| mcar_0.5 | early_indicators_dropout | early_indicators | [+0.0642, +0.0787] |
| mcar_0.5 | early_indicators_dropout | early_fusion | [+0.0673, +0.0820] |
| mcar_0.5 | early_indicators_dropout | ecg_only | [+0.0576, +0.0726] |
| mnar_sim_0.5 | early_fusion | ecg_only | [-0.0789, -0.0577] |
| mnar_sim_0.5 | late_fusion | ecg_only | [+0.0485, +0.0666] |
| mnar_sim_0.5 | early_indicators | early_fusion | [+0.0055, +0.0084] |
| mnar_sim_0.5 | early_indicators_dropout | early_indicators | [+0.1160, +0.1304] |
| mnar_sim_0.5 | early_indicators_dropout | early_fusion | [+0.1231, +0.1374] |
| mnar_sim_0.5 | early_indicators_dropout | ecg_only | [+0.0553, +0.0694] |
| mnar_sim_neg_0.5 | early_fusion | ecg_only | [+0.0340, +0.0556] |
| mnar_sim_neg_0.5 | late_fusion | ecg_only | [+0.0401, +0.0601] |
| mnar_sim_neg_0.5 | early_indicators | early_fusion | [-0.0008, +0.0013] |
| mnar_sim_neg_0.5 | early_indicators_dropout | early_indicators | [+0.0126, +0.0269] |
| mnar_sim_neg_0.5 | early_indicators_dropout | early_fusion | [+0.0129, +0.0275] |
| mnar_sim_neg_0.5 | early_indicators_dropout | ecg_only | [+0.0579, +0.0734] |

MCAR30 training:

| scenario | model A | model B | 95% CI (prelim.) |
|---|---|---|---|
| complete | early_fusion | ecg_only | [+0.0031, +0.0113] |
| complete | late_fusion | ecg_only | [-0.0031, +0.0085] |
| complete | early_indicators | early_fusion | [-0.0005, +0.0016] |
| complete | early_indicators_dropout | early_indicators | [-0.0028, +0.0001] |
| complete | early_indicators_dropout | early_fusion | [-0.0022, +0.0010] |
| complete | early_indicators_dropout | ecg_only | [+0.0020, +0.0111] |
| mar_0.5 | early_fusion | ecg_only | [+0.0478, +0.0632] |
| mar_0.5 | late_fusion | ecg_only | [+0.0388, +0.0566] |
| mar_0.5 | early_indicators | early_fusion | [-0.0015, +0.0009] |
| mar_0.5 | early_indicators_dropout | early_indicators | [-0.0008, +0.0035] |
| mar_0.5 | early_indicators_dropout | early_fusion | [-0.0011, +0.0029] |
| mar_0.5 | early_indicators_dropout | ecg_only | [+0.0492, +0.0641] |
| mcar_0.5 | early_fusion | ecg_only | [+0.0589, +0.0730] |
| mcar_0.5 | late_fusion | ecg_only | [+0.0483, +0.0654] |
| mcar_0.5 | early_indicators | early_fusion | [-0.0014, +0.0009] |
| mcar_0.5 | early_indicators_dropout | early_indicators | [-0.0017, +0.0020] |
| mcar_0.5 | early_indicators_dropout | early_fusion | [-0.0019, +0.0018] |
| mcar_0.5 | early_indicators_dropout | ecg_only | [+0.0587, +0.0729] |
| mnar_sim_0.5 | early_fusion | ecg_only | [+0.0554, +0.0699] |
| mnar_sim_0.5 | late_fusion | ecg_only | [+0.0497, +0.0673] |
| mnar_sim_0.5 | early_indicators | early_fusion | [+0.0002, +0.0024] |
| mnar_sim_0.5 | early_indicators_dropout | early_indicators | [-0.0018, +0.0017] |
| mnar_sim_0.5 | early_indicators_dropout | early_fusion | [-0.0008, +0.0032] |
| mnar_sim_0.5 | early_indicators_dropout | ecg_only | [+0.0568, +0.0716] |
| mnar_sim_neg_0.5 | early_fusion | ecg_only | [+0.0586, +0.0743] |
| mnar_sim_neg_0.5 | late_fusion | ecg_only | [+0.0451, +0.0637] |
| mnar_sim_neg_0.5 | early_indicators | early_fusion | [-0.0032, -0.0006] |
| mnar_sim_neg_0.5 | early_indicators_dropout | early_indicators | [-0.0011, +0.0026] |
| mnar_sim_neg_0.5 | early_indicators_dropout | early_fusion | [-0.0030, +0.0008] |
| mnar_sim_neg_0.5 | early_indicators_dropout | ecg_only | [+0.0571, +0.0732] |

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
