"""Compares outputs of the ORIGINAL rq2_missingness.py and staged_main.py on the same small subset.
Usage: python equivalence_test.py dir_original dir_staged   (exit 1 on any difference)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
a, b = Path(sys.argv[1]), Path(sys.argv[2]); bad = 0
for f in ["results_by_seed.csv", "summary.csv", "summary_with_ci.csv", "paired_differences.csv", "induced_vs_natural_missing_rates.csv",
          "natural_missingness.csv", "natural_complete_case_vs_incomplete.csv", "reference_models_site_device_year.csv"]:
    x, y = pd.read_csv(a / f), pd.read_csv(b / f)
    try:
        pd.testing.assert_frame_equal(x, y, check_exact=False, rtol=1e-12, atol=1e-12); print("same     ", f)
    except AssertionError as e:
        bad += 1; print("DIFFERENT", f, str(e)[:200])
za, zb = np.load(a / "test_predictions.npz", allow_pickle=True), np.load(b / "test_predictions.npz", allow_pickle=True)
if sorted(za.files) != sorted(zb.files): bad += 1; print("DIFFERENT prediction keys")
else:
    d = max(float(np.max(np.abs(za[k].astype(float) - zb[k].astype(float)))) for k in za.files)
    print("max abs diff over all saved predictions:", d); bad += d > 0
print("EQUIVALENT" if bad == 0 else "NOT EQUIVALENT"); sys.exit(1 if bad else 0)
