"""Independent validation (no repo imports). numpy/pandas/scipy + sklearn.metrics.roc_auc_score only.
Usage: python -I audit_independent.py   (reads results_standard, results_mcar30, PTB-XL metadata)"""
import ast, sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
ROOT = "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/"
SUP = ["NORM", "CD", "MI", "HYP", "STTC"]; fails = []
def chk(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg); (None if ok else fails.append(msg))

db = pd.read_csv(ROOT + "ptbxl_database.csv", index_col="ecg_id"); st = pd.read_csv(ROOT + "scp_statements.csv", index_col=0)
cls = st[st.diagnostic == 1].diagnostic_class
Y = np.array([[int(c in {cls[k] for k, v in ast.literal_eval(s).items() if k in cls.index and v > 0}) for c in SUP] for s in db.scp_codes])
keep = Y.sum(1) > 0; d, Y = db[keep], Y[keep]
chk(len(d) == 21375, f"records after dropping no-superclass: {len(d)} (expected 21375)")
f = d.strat_fold.values; pid = d.patient_id.values
sets = {"train": set(pid[f <= 8]), "val": set(pid[f == 9]), "test": set(pid[f == 10])}
chk(not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]), f"patient separation: train {len(sets['train'])}, val {len(sets['val'])}, test {len(sets['test'])} patients, zero overlap")
chk(((f <= 8).sum(), (f == 9).sum(), (f == 10).sum()) == (17073, 2145, 2157), f"split sizes train/val/test = {(f <= 8).sum()}/{(f == 9).sum()}/{(f == 10).sum()}")
Yte, pte = Y[f == 10], pid[f == 10]
print("test label prevalence:", dict(zip(SUP, Yte.mean(0).round(3))))

def auc(y, p):
    n1 = int(y.sum()); n0 = len(y) - n1
    return np.nan if n1 == 0 or n0 == 0 else (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def macro_auc(Yb, P): return np.nanmean([auc(Yb[:, c], P[:, c]) for c in range(5)])
def ece(y, p):
    i = np.clip((p * 10).astype(int), 0, 9); return sum((i == b).mean() * abs(y[i == b].mean() - p[i == b].mean()) for b in range(10) if (i == b).any())

uniq, inv = np.unique(pte, return_inverse=True); groups = [np.where(inv == i)[0] for i in range(len(uniq))]
def boot(seed, n=200):
    rng = np.random.default_rng(seed)
    for _ in range(n): yield np.concatenate([groups[i] for i in rng.integers(0, len(uniq), len(uniq))])

for reg in ("results_standard", "results_mcar30"):
    print("\n=====", reg)
    z = np.load(f"{reg}/test_predictions.npz", allow_pickle=True)
    chk(np.array_equal(z["Y"], Yte) and np.array_equal(z["patient_id"], pte), "saved test labels and patient ids equal labels rebuilt from raw metadata (fold 10, row order)")
    res = pd.read_csv(f"{reg}/results_by_seed.csv"); worst = {"auroc": 0, "brier": 0, "ece": 0}; wsk = 0
    for r in res.itertuples():
        P = z[f"{r.scenario}|{r.seed}|{r.model}"].astype(float)
        worst["auroc"] = max(worst["auroc"], abs(macro_auc(Yte, P) - r.auroc)); worst["brier"] = max(worst["brier"], abs(np.mean((P - Yte) ** 2) - r.brier))
        worst["ece"] = max(worst["ece"], abs(np.mean([ece(Yte[:, c], P[:, c]) for c in range(5)]) - r.ece))
    chk(max(worst.values()) < 1e-4, f"recomputed AUROC/Brier/ECE for {len(res)} rows, max abs diffs {({k: f'{v:.1e}' for k, v in worst.items()})}")
    # sklearn cross-check of AUROC on a sample of rows
    sk = max(abs(np.mean([roc_auc_score(Yte[:, c], z[f"{r.scenario}|{r.seed}|{r.model}"][:, c].astype(float)) for c in range(5)]) - r.auroc) for r in res.sample(40, random_state=0).itertuples())
    chk(sk < 1e-4, f"sklearn roc_auc_score agrees on 40 random rows (max diff {sk:.1e})")
    ef = np.array([z[f"mcar_0.5|{k}|early_fusion"].astype(float) for k in range(3)]); eo = np.array([z[f"mcar_0.5|{k}|ecg_only"].astype(float) for k in range(3)])
    pt = np.mean([macro_auc(Yte, ef[k]) - macro_auc(Yte, eo[k]) for k in range(3)])
    rep = pd.read_csv(f"{reg}/paired_differences.csv").query("scenario=='mcar_0.5' and a=='early_fusion' and b=='ecg_only' and metric=='auroc'").iloc[0]
    print(f"PRIMARY early_fusion - ecg_only AUROC @ mcar_0.5: point {pt:+.4f} | reported CI [{rep.ci_low:+.4f}, {rep.ci_high:+.4f}]")
    for seed in (101, 202):
        dd = np.array([np.mean([macro_auc(Yte[r], ef[k][r]) - macro_auc(Yte[r], eo[k][r]) for k in range(3)]) for r in boot(seed)])
        print(f"   my bootstrap seed {seed}: CI [{np.percentile(dd, 2.5):+.4f}, {np.percentile(dd, 97.5):+.4f}], share of resamples > 0: {(dd > 0).mean():.3f}")
    # mask bookkeeping
    b = pd.read_csv(f"{reg}/induced_vs_natural_missing_rates.csv").groupby("scenario").mean(numeric_only=True)
    print("   induced ECG missing fraction (nominal -> observed):", {r: round(b.loc[f"mcar_{r}", "ecg_missing"], 3) for r in (0.1, 0.3, 0.5, 0.7, 0.9)})
    print("   mar_0.5 mean age dropped/kept:", round(b.loc["mar_0.5", "mean_age_ecg_dropped"], 1), "/", round(b.loc["mar_0.5", "mean_age_ecg_kept"], 1),
          "| mnar_sim_0.5 abnormal prev dropped/kept:", round(b.loc["mnar_sim_0.5", "abnormal_prev_ecg_dropped"], 3), "/", round(b.loc["mnar_sim_0.5", "abnormal_prev_ecg_kept"], 3),
          "| mnar_sim_neg_0.5:", round(b.loc["mnar_sim_neg_0.5", "abnormal_prev_ecg_dropped"], 3), "/", round(b.loc["mnar_sim_neg_0.5", "abnormal_prev_ecg_kept"], 3))
    const = all(np.ptp(z[f"remove_ecg|0|ecg_only"], axis=0) == 0) and all(np.ptp(z["remove_demographics|0|demo_only"], axis=0) == 0)
    chk(const, "ecg_only under remove_ecg and demo_only under remove_demographics predict a constant (prior) per label")
print("\nINDEPENDENT AUDIT", "FAILED" if fails else "PASSED"); sys.exit(1 if fails else 0)
