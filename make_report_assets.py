"""Builds figures/ and tables/ from results_standard and results_mcar30 only (no recomputation of models)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REG = {"standard": "results_standard", "mcar30": "results_mcar30"}
LAB = {"standard": "Standard (natural) training", "mcar30": "MCAR30 training"}
COL = {"ecg_only": "#257de0", "demo_only": "#f47230", "early_fusion": "#00b894", "late_fusion": "#f2a600", "early_indicators": "#ee7fac",
       "early_indicators_dropout": "#008a17", "early_native_nan": "#6a4ce2", "missingness_only": "#ec4647"}
MK = dict(zip(COL, "osD^vP*X")); INK, SEC, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RATES = [0.1, 0.3, 0.5, 0.7, 0.9]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": SEC, "xtick.color": SEC, "ytick.color": SEC,
                     "axes.edgecolor": BASE, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white"})
S = {k: pd.read_csv(f"{v}/summary.csv") for k, v in REG.items()}
C = {k: pd.read_csv(f"{v}/summary_with_ci.csv") for k, v in REG.items()}
P = {k: pd.read_csv(f"{v}/paired_differences.csv") for k, v in REG.items()}
def val(k, scn, model, met): return S[k][(S[k].scenario == scn) & (S[k].model == model)][met].item()
def ci(k, scn, model, met):
    r = C[k][(C[k].scenario == scn) & (C[k].model == model) & (C[k].metric == met)].iloc[0]; return r.ci_low, r.ci_high
def md(df, path):
    cols = list(df.columns); lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows(): lines.append("| " + " | ".join(str(x) for x in r.values) + " |")
    open(path, "w").write("\n".join(lines) + "\n")
f3 = lambda x: f"{x:.3f}"; f4 = lambda x: f"{x:+.4f}"

# ---- Fig 1: early fusion minus ECG-only AUROC across MCAR rates
fig, ax = plt.subplots(figsize=(7.2, 4.2)); rows = []
for k, off, c in (("standard", -0.012, "#257de0"), ("mcar30", 0.012, "#f47230")):
    d, lo, hi = [], [], []
    for r in RATES:
        pr = P[k][(P[k].scenario == f"mcar_{r}") & (P[k].a == "early_fusion") & (P[k].b == "ecg_only") & (P[k].metric == "auroc")].iloc[0]
        dd = val(k, f"mcar_{r}", "early_fusion", "auroc") - val(k, f"mcar_{r}", "ecg_only", "auroc"); d.append(dd); lo.append(pr.ci_low); hi.append(pr.ci_high)
        rows.append({"regime": LAB[k], "MCAR rate": r, "difference": f4(dd), "95% CI (prelim.)": f"[{pr.ci_low:+.4f}, {pr.ci_high:+.4f}]", "role": "PRIMARY" if (k == "standard" and r == 0.5) else "exploratory"})
    x = np.array(RATES) + off; d, lo, hi = map(np.array, (d, lo, hi))
    ax.errorbar(x, d, yerr=[d - lo, hi - d], fmt="o-" if k == "standard" else "s--", color=c, ms=6, lw=1.6, capsize=3, mec="white", mew=1, label=LAB[k])
ax.axhline(0, color=INK, lw=0.8); ax.set_xticks(RATES); ax.set_xlabel("Induced MCAR missingness rate (ECG block, height, weight) at test time")
ax.set_ylabel("Macro AUROC: early fusion minus ECG-only"); ax.set_title("Early fusion vs ECG-only under random missingness", loc="left", fontsize=11, color=INK)
ax.annotate("Primary contrast\n(standard training, 50%)", xy=(0.488, val("standard", "mcar_0.5", "early_fusion", "auroc") - val("standard", "mcar_0.5", "ecg_only", "auroc")),
            xytext=(0.2, 0.075), fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=SEC, lw=0.8))
ax.legend(frameon=False, loc="upper left"); fig.text(0.01, 0.005, "Bars: 95% percentile CI, 200 patient-level bootstrap resamples (preliminary), mask seeds averaged; test fold 10, n=2157.", fontsize=7, color=SEC)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("figures/fig1_early_fusion_minus_ecg_only.png", dpi=170); plt.close(fig)
md(pd.DataFrame(rows), "tables/t1_early_fusion_minus_ecg_only.md")

# ---- Fig 2: AUROC vs missingness
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, k in zip(axs, REG):
    for m in COL:
        y = [val(k, "complete", m, "auroc")] + [val(k, f"mcar_{r}", m, "auroc") for r in RATES]; x = [0] + RATES
        ax.plot(x, y, marker=MK[m], color=COL[m], lw=1.6, ms=5, mec="white", mew=0.6, label=m)
        if m in ("ecg_only", "early_fusion", "early_indicators_dropout"):
            lo = [ci(k, "complete", m, "auroc")[0]] + [ci(k, f"mcar_{r}", m, "auroc")[0] for r in RATES]; hi = [ci(k, "complete", m, "auroc")[1]] + [ci(k, f"mcar_{r}", m, "auroc")[1] for r in RATES]
            ax.fill_between(x, lo, hi, color=COL[m], alpha=0.12, lw=0)
    ax.set_title(LAB[k], loc="left", fontsize=10.5, color=INK); ax.set_xlabel("Induced MCAR missingness rate at test time"); ax.set_xticks([0] + RATES)
axs[0].set_ylabel("Macro AUROC (5 superclasses)"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=8, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.03))
fig.text(0.01, 0.005, "Shaded band: 95% bootstrap CI (preliminary, 200 resamples) for three headline models. 0 = complete test data (natural missingness only).", fontsize=7, color=SEC)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig("figures/fig2_auroc_vs_missingness.png", dpi=170); plt.close(fig)

# ---- Fig 3: calibration / Brier vs missingness
fig, axs = plt.subplots(2, 2, figsize=(10, 6.4), sharex=True, sharey="row")
for j, k in enumerate(REG):
    for i, (met, lab) in enumerate((("brier", "Macro Brier (lower is better)"), ("ece", "Macro ECE, raw (lower is better)"))):
        ax = axs[i, j]
        for m in ("ecg_only", "early_fusion", "early_indicators_dropout", "late_fusion"):
            ax.plot([0] + RATES, [val(k, "complete", m, met)] + [val(k, f"mcar_{r}", m, met) for r in RATES], marker=MK[m], color=COL[m], lw=1.6, ms=5, mec="white", mew=0.6, label=m)
        ax.set_ylabel(lab if j == 0 else ""); ax.set_xticks([0] + RATES)
        if i == 0: ax.set_title(LAB[k], loc="left", fontsize=10.5, color=INK)
        if i == 1: ax.set_xlabel("Induced MCAR missingness rate at test time")
axs[0, 0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig("figures/fig3_calibration_brier_vs_missingness.png", dpi=170); plt.close(fig)

# ---- Fig 4: mechanisms at 50%
MECH = [("mcar", "MCAR", "#257de0", "o"), ("mar", "MAR (age/sex)", "#f47230", "s"), ("mnar_sim", "MNAR-sim: abnormal lose more", "#00b894", "D"), ("mnar_sim_neg", "MNAR-sim: NORM lose more", "#f2a600", "^")]
models = ["ecg_only", "early_fusion", "early_indicators", "early_indicators_dropout", "late_fusion", "demo_only", "missingness_only"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
for ax, k in zip(axs, REG):
    for mech, lab, c, mk in MECH:
        ax.scatter([val(k, f"{mech}_0.5", m, "auroc") for m in models], range(len(models)), color=c, marker=mk, s=42, edgecolor="white", linewidth=0.7, label=lab, zorder=3)
    ax.set_yticks(range(len(models))); ax.set_yticklabels(models); ax.invert_yaxis(); ax.set_title(LAB[k], loc="left", fontsize=10.5, color=INK); ax.set_xlabel("Macro AUROC at 50% induced missingness")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.03))
fig.text(0.01, 0.005, "MNAR-sim scenarios are simulated stress tests, not claims about real clinical missingness. Point estimates; CIs in tables/t4.", fontsize=7, color=SEC)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig("figures/fig4_mechanisms_at_50pct.png", dpi=170); plt.close(fig)

# ---- tables
for k in REG:
    rows = []
    for m in COL:
        r = {"model": m}
        for scn, lab in [("complete", "complete")] + [(f"mcar_{x}", f"MCAR {x}") for x in RATES]:
            lo, hi = ci(k, scn, m, "auroc"); r[lab] = f"{val(k, scn, m, 'auroc'):.3f} [{lo:.3f}, {hi:.3f}]"
        rows.append(r)
    md(pd.DataFrame(rows), f"tables/t2_auroc_vs_mcar_{k}.md")
    rows = []
    for m in COL:
        r = {"model": m}
        for scn in ("complete", "mcar_0.5"):
            r[f"Brier {scn}"] = f3(val(k, scn, m, "brier")); r[f"ECE {scn}"] = f3(val(k, scn, m, "ece")); r[f"ECE after Platt {scn}"] = f3(val(k, scn, m, "ece_platt"))
        rows.append(r)
    md(pd.DataFrame(rows), f"tables/t3_calibration_{k}.md")
    rows = []
    for m in COL:
        r = {"model": m}
        for mech, lab, _, _ in MECH:
            lo, hi = ci(k, f"{mech}_0.5", m, "auroc"); r[lab] = f"{val(k, f'{mech}_0.5', m, 'auroc'):.3f} [{lo:.3f}, {hi:.3f}]"
        rows.append(r)
    md(pd.DataFrame(rows), f"tables/t4_mechanisms_at_50pct_{k}.md")
    pa = P[k]; sel = pa[(pa.metric == "auroc") & (pa.scenario.isin(["complete", "mcar_0.5", "mar_0.5", "mnar_sim_0.5", "mnar_sim_neg_0.5"]))].copy()
    sel["95% CI (prelim.)"] = sel.apply(lambda r: f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}]", axis=1)
    md(sel[["scenario", "a", "b", "95% CI (prelim.)"]].rename(columns={"a": "model A", "b": "model B"}), f"tables/t5_paired_auroc_differences_{k}.md")
print("done")
