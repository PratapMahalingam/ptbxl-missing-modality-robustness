"""Staged, resumable driver that reproduces rq2_missingness.main() step by step.

Why it exists: the execution environment ended every process when a command finished and capped a command at 180 s, so the
single-process main() cannot finish. This driver imports the UNMODIFIED rq2_missingness module and calls its functions
(load_meta, ecg_features, Suite components, run_scenarios, metrics, reference_models, plots ...). Only the control flow
is split into stages with checkpoints. bootstrap_summary's loop and tail, and main()'s tail, are copied line for line.
Equivalence with the original main() is tested separately on a subset (see equivalence_test.py).

Usage: python staged_main.py --stage {features,fit,scenarios,aux,boot,finish} <same args as rq2_missingness.py> --work DIR
Each stage is idempotent and stops after --budget seconds; rerun until it prints DONE.
"""
import argparse, hashlib, json, os, pickle, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy, sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

import rq2_missingness as R


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["features", "fit", "scenarios", "aux", "boot", "finish"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--max-records", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--train-regime", choices=["natural", "mcar30"], default="natural")
    ap.add_argument("--test-fold", type=int, default=10)
    ap.add_argument("--val-fold", type=int, default=9)
    ap.add_argument("--budget", type=float, default=130.0)
    return ap.parse_args()


def dump(obj, path):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, path)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def context(a):
    c = {"data_dir": Path(a.data_dir), "out": Path(a.out), "work": Path(a.work)}
    c["out"].mkdir(parents=True, exist_ok=True); c["work"].mkdir(parents=True, exist_ok=True)
    df, Yd, info = R.load_meta(c["data_dir"])
    if a.max_records:
        df, Yd = df.iloc[: a.max_records], Yd.iloc[: a.max_records]
    c.update(df=df, Yd=Yd, info=info)
    if a.stage != "features":
        z = np.load(a.cache, allow_pickle=True)
        if not np.array_equal(z["ids"], df.index.to_numpy()):
            sys.exit("feature cache ids do not match the metadata rows; run --stage features first")
        c["F"] = z["F"]
        D = df[R.DEMO].to_numpy(float); Y = Yd.to_numpy(); fold = df["strat_fold"].to_numpy()
        va, te = fold == a.val_fold, fold == a.test_fold
        tr = ~(va | te)
        pat = df["patient_id"].to_numpy()
        assert not (set(pat[tr]) & set(pat[te])) and not (set(pat[tr]) & set(pat[va])) and not (set(pat[va]) & set(pat[te])), \
            "patient overlap between train/validation/test folds"
        assert not (R.FORBIDDEN_INPUTS & set(R.DEMO)), "forbidden column among inputs"
        print(f"train {tr.sum()}  val {va.sum()}  test {te.sum()}  (regime {a.train_regime})")
        c.update(D=D, Y=Y, va=va, te=te, tr=tr, pat=pat)
    return c


def train_inputs(a, c):
    inp_tr = R.Inputs(c["F"][c["tr"]], c["D"][c["tr"]])
    if a.train_regime == "mcar30":
        inp_tr = R.induce(inp_tr, "mcar", 0.3, c["D"][c["tr"], 0], c["D"][c["tr"], 1], 1 - c["Y"][c["tr"], 0], R.SEED + 7)
    return inp_tr


def stage_features(a, c):
    import wfdb
    fns = c["df"]["filename_lr"].tolist(); n = len(fns); B = 1000; nb = (n + B - 1) // B
    t0 = time.time()
    for b in range(nb):
        p = c["work"] / f"feat_{b:04d}.npy"
        if p.exists():
            continue
        if time.time() - t0 > a.budget:
            print(f"budget reached at block {b}/{nb}; rerun"); return False
        rows = []
        for fn in fns[b * B:(b + 1) * B]:
            sig, _ = wfdb.rdsamp(str(c["data_dir"] / fn))
            rows.append(R.ecg_features(sig))
        tmp = c["work"] / f"feat_{b:04d}.tmp.npy"
        np.save(tmp, np.vstack(rows)); os.replace(tmp, p)
        print(f"  features block {b + 1}/{nb}")
    F = np.vstack([np.load(c["work"] / f"feat_{b:04d}.npy") for b in range(nb)])
    np.savez(a.cache, F=F, ids=c["df"].index.to_numpy())
    print("cache written", F.shape); return True


def stage_fit(a, c):
    w = c["work"]; Y, tr, va = c["Y"], c["tr"], c["va"]
    inp_tr = train_inputs(a, c)
    imp = R.Imputer(inp_tr)
    Fi, Di, ind = imp.parts(inp_tr)
    Fn = np.where(inp_tr.ecg_miss[:, None], np.nan, inp_tr.F)
    Ytr = Y[tr]
    t0 = time.time()
    for name in R.MODEL_SPEC:
        X = Yn = None
        for ci in range(Ytr.shape[1]):
            p = w / f"model_{name}_{ci}.pkl"
            if p.exists():
                continue
            if time.time() - t0 > a.budget:
                print("budget reached in fit; rerun"); return False
            if X is None:
                if name == "early_indicators_dropout":
                    aug, Yn = R.dropout_augment(inp_tr, Ytr, np.random.default_rng(R.SEED + 1))
                    Fa, Da, ia = imp.parts(aug)
                    X = R.design("ind", Fa, Da, ia)
                else:
                    X, Yn = R.design(R.MODEL_SPEC[name], Fi, Di, ind, Fn, inp_tr.D), Ytr
            dump(HistGradientBoostingClassifier(random_state=R.SEED, **R.HGB).fit(X, Yn[:, ci]), p)
            print(f"  fitted {name} label {ci}")
    suite = R.Suite.__new__(R.Suite)
    suite.imp, suite.prior = imp, Ytr.mean(axis=0)
    suite.models = {n: [load(w / f"model_{n}_{ci}.pkl") for ci in range(Ytr.shape[1])] for n in R.MODEL_SPEC}
    inp_va = R.Inputs(c["F"][va], c["D"][va])
    if a.train_regime == "mcar30":
        inp_va = R.induce(inp_va, "mcar", 0.3, c["D"][va, 0], c["D"][va, 1], 1 - Y[va, 0], R.SEED + 8)
    Pva = suite.predict(inp_va)
    cals = {m: R.fit_platt(Pva[m], Y[va]) for m in R.MODELS}
    dump((suite, cals), w / "suite_cals.pkl"); print("fit complete"); return True


def stage_scenarios(a, c):
    w = c["work"]; Y, te, D = c["Y"], c["te"], c["D"]
    suite, cals = load(w / "suite_cals.pkl")
    inp_te = R.Inputs(c["F"][te], D[te]); abnormal = 1 - Y[te, 0]
    orig = R.scenarios; allscn = orig(a.n_seeds); t0 = time.time()
    try:
        for s in allscn:
            p = w / f"scn_{s[0]}.pkl"
            if p.exists():
                continue
            if time.time() - t0 > a.budget:
                print("budget reached in scenarios; rerun"); return False
            R.scenarios = lambda n, s=s: [s]
            dump(R.run_scenarios(suite, cals, inp_te, Y[te], D[te, 0], D[te, 1], abnormal, a.n_seeds, R.SEED), p)
            print(f"  scenario {s[0]}")
    finally:
        R.scenarios = orig
    parts = [load(w / f"scn_{s[0]}.pkl") for s in allscn]
    recs = pd.concat([p[0] for p in parts], ignore_index=True)
    books = pd.concat([p[2] for p in parts], ignore_index=True)
    preds = {}
    for p in parts:
        preds.update(p[1])
    dump((recs, preds, books), w / "scn_all.pkl"); print("scenarios complete"); return True


def stage_aux(a, c):
    w, out = c["work"], c["out"]; Y, te, D, df = c["Y"], c["te"], c["D"], c["df"]
    recs, preds, books = load(w / "scn_all.pkl")
    R.natural_missingness_table(df).to_csv(out / "natural_missingness.csv")
    cc = ~np.isnan(D[te, 2:4]).any(axis=1)
    strata = []
    for m in R.MODELS:
        for name, rows in (("natural_complete_case", cc), ("natural_incomplete", ~cc)):
            if rows.sum() > 0:
                strata.append({"stratum": name, "n": int(rows.sum()), "model": m,
                               **R.metrics(Y[te], preds[("complete", 0, m)].astype(float), rows)})
    pd.DataFrame(strata).to_csv(out / "natural_complete_case_vs_incomplete.csv", index=False)
    R.reference_models(df, Y, c["tr"], te, {m: preds[("complete", 0, m)] for m in R.MODELS}).to_csv(
        out / "reference_models_site_device_year.csv", index=False)
    print("aux complete"); return True


def stage_boot(a, c):
    w = c["work"]; Y, te, pat = c["Y"], c["te"], c["pat"]
    recs, preds, books = load(w / "scn_all.pkl")
    Y_te = Y[te]
    keys = sorted({(s, m) for (s, _, m) in preds})
    seeds = {}
    for (s, k, m) in preds:
        seeds.setdefault((s, m), []).append(k)
    t0 = time.time()
    for i, rows in enumerate(R.patient_bootstrap(pat[te], a.n_boot, R.SEED)):
        p = w / f"boot_{i:04d}.pkl"
        if p.exists():
            continue
        if time.time() - t0 > a.budget:
            print(f"budget reached at resample {i}/{a.n_boot}; rerun"); return False
        res = {}
        for key in keys:
            ap_on = key[0] in R.AP_CI_SCENARIOS
            ms = [R.metrics(Y_te, preds[(key[0], k, key[1])].astype(float), rows, with_ap=ap_on) for k in seeds[key]]
            res[key] = {met: np.mean([x[met] for x in ms]) for met in ("auroc", "auprc", "auprc_lift", "brier", "ece")}
        dump(res, p)
    store = {key: {"auroc": [], "auprc": [], "auprc_lift": [], "brier": [], "ece": []} for key in keys}
    for i in range(a.n_boot):
        res = load(w / f"boot_{i:04d}.pkl")
        for key in keys:
            for met in store[key]:
                store[key][met].append(res[key][met])
    # ---- tail copied from rq2_missingness.bootstrap_summary ----
    out = []
    for key in keys:
        for met, v in store[key].items():
            v = np.array(v)
            if np.isnan(v).all():
                continue
            out.append({"scenario": key[0], "model": key[1], "metric": met,
                        "ci_low": np.percentile(v, 2.5), "ci_high": np.percentile(v, 97.5)})
    contrasts = [("early_fusion", "ecg_only"), ("late_fusion", "ecg_only"), ("early_indicators", "early_fusion"),
                 ("early_indicators_dropout", "early_indicators"), ("early_indicators_dropout", "early_fusion"),
                 ("early_indicators_dropout", "ecg_only")]
    dl = []
    for scn in sorted({k[0] for k in keys}):
        for x, y in contrasts:
            for met in ("auroc", "brier"):
                d = np.array(store[(scn, x)][met]) - np.array(store[(scn, y)][met])
                dl.append({"scenario": scn, "a": x, "b": y, "metric": met, "ci_low": np.percentile(d, 2.5),
                           "ci_high": np.percentile(d, 97.5)})
    dump((pd.DataFrame(out), pd.DataFrame(dl)), w / "boot_all.pkl")
    # raw paired-difference draws kept for the report (primary contrast)
    np.save(w / "primary_contrast_draws.npy",
            np.array(store[("mcar_0.5", "early_fusion")]["auroc"]) - np.array(store[("mcar_0.5", "ecg_only")]["auroc"]))
    print("boot complete"); return True


def stage_finish(a, c):
    w, out = c["work"], c["out"]; Y, te, pat, tr, va, df = c["Y"], c["te"], c["pat"], c["tr"], c["va"], c["df"]
    recs, preds, books = load(w / "scn_all.pkl")
    ci, dci = load(w / "boot_all.pkl")
    recs.to_csv(out / "results_by_seed.csv", index=False)
    books.to_csv(out / "induced_vs_natural_missing_rates.csv", index=False)
    summary = recs.groupby(["scenario", "mechanism", "rate", "model"], as_index=False).mean(numeric_only=True).drop(columns="seed")
    long = summary.melt(id_vars=["scenario", "mechanism", "rate", "model"], var_name="metric", value_name="value")
    long = long.merge(ci, on=["scenario", "model", "metric"], how="left")
    long.to_csv(out / "summary_with_ci.csv", index=False)
    dci.to_csv(out / "paired_differences.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    R.plot_curves(summary, out / "robustness_auroc.png", "auroc", "Macro AUROC")
    R.plot_curves(summary, out / "robustness_brier.png", "brier", "Macro Brier (lower is better)")
    R.plot_curves(summary, out / "robustness_ece.png", "ece", "Macro ECE (raw)")
    R.plot_reliability(preds, Y[te], ["complete", "mcar_0.5", "mnar_sim_0.5"],
                       ["ecg_only", "early_fusion", "early_indicators", "early_indicators_dropout"], out / "reliability.png")
    np.savez_compressed(out / "test_predictions.npz", Y=Y[te], patient_id=pat[te],
                        **{f"{s}|{k}|{m}": v for (s, k, m), v in preds.items()})
    sha = hashlib.sha256((c["data_dir"] / "ptbxl_database.csv").read_bytes()).hexdigest()
    cfg = {"args": vars(a), "driver": "staged_main.py (reproduces rq2_missingness.main in resumable stages)",
           "seed": R.SEED, "rates": R.RATES, "hgb": R.HGB, "models": R.MODELS, "data_info": c["info"],
           "ptbxl_database_sha256": sha, "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
           "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                        "scipy": scipy.__version__, "sklearn": sklearn.__version__}}
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print(summary[summary.scenario.isin(["complete", "remove_ecg", "remove_demographics"])]
          [["scenario", "model", "auroc", "auprc", "brier", "ece"]].round(3).to_string(index=False))
    print(f"Wrote results to {out}"); return True


if __name__ == "__main__":
    a = parse()
    c = context(a)
    ok = {"features": stage_features, "fit": stage_fit, "scenarios": stage_scenarios, "aux": stage_aux,
          "boot": stage_boot, "finish": stage_finish}[a.stage](a, c)
    print("DONE" if ok else "INCOMPLETE")
