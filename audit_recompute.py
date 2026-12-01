"""Independent recomputation of the reported metrics from the saved test predictions.
Uses its own AUROC (pairwise comparison counting, no sklearn/scipy), Brier and ECE implementations and compares them
with results_by_seed.csv. Exit code 1 if anything differs by more than 1e-4 (predictions are stored as float32).
Usage: python audit_recompute.py results_dir"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SUPER = ["NORM", "CD", "MI", "HYP", "STTC"]


def auroc_pairs(y, p):
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    tot = 0.0
    for v in pos:  # O(n_pos * n_neg) but obviously correct; ties count 0.5
        tot += (neg < v).sum() + 0.5 * (neg == v).sum()
    return tot / (len(pos) * len(neg))


def ece10(y, p):
    t = 0.0
    for b in range(10):
        lo, hi = b / 10, (b + 1) / 10
        m = (p >= lo) & ((p < hi) if b < 9 else (p <= hi))
        if m.any():
            t += m.mean() * abs(y[m].mean() - p[m].mean())
    return t


def main(d):
    d = Path(d)
    z = np.load(d / "test_predictions.npz", allow_pickle=True)
    Y = z["Y"]
    res = pd.read_csv(d / "results_by_seed.csv")
    worst = 0.0
    for _, r in res.iterrows():
        P = z[f"{r.scenario}|{int(r.seed)}|{r.model}"].astype(float)
        au = np.nanmean([auroc_pairs(Y[:, c], P[:, c]) for c in range(5)])
        br = np.mean([np.mean((P[:, c] - Y[:, c]) ** 2) for c in range(5)])
        ec = np.mean([ece10(Y[:, c], P[:, c]) for c in range(5)])
        worst = max(worst, abs(au - r.auroc), abs(br - r.brier), abs(ec - r.ece))
    print(f"checked {len(res)} rows; largest absolute difference vs reported: {worst:.2e}")
    # float32 storage of predictions allows tiny differences
    sys.exit(0 if worst < 1e-4 else 1)


if __name__ == "__main__":
    main(sys.argv[1])
