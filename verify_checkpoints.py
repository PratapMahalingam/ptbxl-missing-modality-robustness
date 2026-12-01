"""Read-only verification of checkpoints created by this pipeline (standard regime). Usage: python -I verify_checkpoints.py work_dir feats_cache"""
import glob, pickle, sys
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np, pandas as pd
import rq2_missingness as R

w = Path(sys.argv[1]); fails = []
def check(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok: fails.append(msg)

# models: 8 models x 5 labels
mp = sorted(glob.glob(str(w / "model_*.pkl")))
check(len(mp) == 35, f"model checkpoints: {len(mp)} (expected 7 fitted model groups x 5 labels = 35; late_fusion has no classifier of its own)")
bad = []
for f in mp:
    m = pickle.load(open(f, "rb"))
    if type(m).__name__ != "HistGradientBoostingClassifier" or m.n_iter_ != 150: bad.append(f)
check(not bad, f"all model files load as HistGradientBoostingClassifier with 150 iterations (bad: {len(bad)})")
suite, cals = pickle.load(open(w / "suite_cals.pkl", "rb"))
check(sorted(suite.models) == sorted(R.MODEL_SPEC) and all(len(v) == 5 for v in suite.models.values()), "suite has 7 fitted model groups x 5 labels")
check(sorted(cals) == sorted(R.MODELS), "Platt calibrators exist for all 8 compared models")

# scenarios
exp = R.scenarios(3); names = [s[0] for s in exp]
sp = sorted(glob.glob(str(w / "scn_*.pkl")))
check(len(exp) == 23 and len(sp) == 24, f"scenario checkpoints: {len(sp) - 1} + scn_all (expected 23 + scn_all)")
recs, preds, books = pickle.load(open(w / "scn_all.pkl", "rb"))
check(len(recs) == 504 and recs.scenario.nunique() == 23 and recs.model.nunique() == 8, f"results rows {len(recs)} (expected 63 scenario-seeds x 8 models = 504)")
g = recs.groupby("scenario").seed.nunique()
check(int((g == 3).sum()) == 20 and int((g == 1).sum()) == 3, f"mask seeds: 20 scenarios with 3 seeds, 3 deterministic scenarios with 1 (found {g.value_counts().to_dict()})")
check(set(recs.scenario) == set(names), "scenario names match R.scenarios(3)")
keys = {(r.scenario, int(r.seed), r.model) for r in recs.itertuples()}
check(keys == set(preds), f"prediction arrays: {len(preds)} keys match results rows exactly")
shapes = {v.shape for v in preds.values()}; dtypes = {str(v.dtype) for v in preds.values()}
allv = np.concatenate([v.ravel() for v in preds.values()])
check(shapes == {(2157, 5)} and dtypes == {"float32"}, f"prediction arrays shape/dtype {shapes} {dtypes}")
check(bool(np.isfinite(allv).all()) and 0.0 <= allv.min() and allv.max() <= 1.0, f"all predictions finite and in [0,1] (min {allv.min():.4f}, max {allv.max():.4f})")
check(int(recs.auroc.isna().sum()) == 0 and int(recs.brier.isna().sum()) == 0 and recs.auroc.between(0, 1).all(), "no NaN AUROC/Brier; AUROC within [0,1]")
check(len(books) == 63, f"induced-rate bookkeeping rows {len(books)} (expected 63)")
for f in ("natural_complete_case_vs_incomplete.csv", "reference_models_site_device_year.csv", "natural_missingness.csv"):
    check((Path("results_standard") / f).exists() and len(pd.read_csv(Path("results_standard") / f)) > 0, f"results_standard/{f} present and non-empty")

# bootstrap checkpoints that already exist
bp = sorted(glob.glob(str(w / "boot_[0-9]*.pkl"))); ok = 0
for f in bp:
    try: pickle.load(open(f, "rb")); ok += 1
    except Exception as e: print("UNREADABLE", f, e)
check(ok == len(bp), f"existing bootstrap checkpoints readable: {ok}/{len(bp)} (valid so far; 200 needed in total)")

# feature cache: shape, finiteness, and recomputation of 30 random records from the raw files
z = np.load(sys.argv[2], allow_pickle=True); F, ids = z["F"], z["ids"]
check(F.shape == (21375, 132) and np.isfinite(F).all(), f"feature cache shape {F.shape}, all finite")
import wfdb
df, Yd, info = R.load_meta(Path("ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"))
check(np.array_equal(ids, df.index.to_numpy()), "feature cache ids equal the metadata record order")
rng = np.random.default_rng(0); pick = rng.choice(len(df), 30, replace=False)
dmax = max(float(np.abs(R.ecg_features(wfdb.rdsamp(str(Path("ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3") / df["filename_lr"].iloc[i]))[0]) - F[i]).max()) for i in pick)
check(dmax == 0.0, f"30 random cached feature rows equal fresh recomputation from raw files (max abs diff {dmax})")
print("VERIFICATION", "FAILED" if fails else "PASSED"); sys.exit(1 if fails else 0)
