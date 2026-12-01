"""Unit checks. Run: python -m pytest -q test_pipeline.py   (or python test_pipeline.py)"""
import numpy as np

import rq2_missingness as R
from sklearn.metrics import roc_auc_score


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500); p = np.round(rng.random(500), 1)
    assert abs(R.auroc(y, p) - roc_auc_score(y, p)) < 1e-12


def test_constant_prediction_is_half():
    y = np.array([0, 1, 0, 1, 1]); assert R.auroc(y, np.full(5, 0.3)) == 0.5


def test_mask_rate_applies_to_observed_only():
    rng = np.random.default_rng(0); n = 20000
    age = rng.normal(60, 17, n); sex = rng.integers(0, 2, n); ab = (rng.random(n) < 0.5).astype(int)
    obs = rng.random(n) < 0.3
    for mech in R.MECHS:
        e, h, w = R.make_mask(mech, 0.5, age, sex, ab, np.random.default_rng(3), obs, obs)
        assert not (h & ~obs).any() and not (w & ~obs).any(), "masked a naturally missing value"
        assert abs(h[obs].mean() - 0.5) < 0.03 and abs(e.mean() - 0.5) < 0.03, mech


def test_mechanism_dependence():
    rng = np.random.default_rng(0); n = 40000
    age = rng.normal(60, 17, n); sex = rng.integers(0, 2, n); ab = (rng.random(n) < 0.5).astype(int)
    e, *_ = R.make_mask("mcar", 0.5, age, sex, ab, np.random.default_rng(1))
    assert abs(ab[e].mean() - ab[~e].mean()) < 0.02 and abs(age[e].mean() - age[~e].mean()) < 0.5
    e, *_ = R.make_mask("mar", 0.5, age, sex, ab, np.random.default_rng(1))
    assert age[e].mean() > age[~e].mean() + 3 and abs(ab[e].mean() - ab[~e].mean()) < 0.02  # label-independent
    e, *_ = R.make_mask("mnar_sim", 0.5, age, sex, ab, np.random.default_rng(1))
    assert ab[e].mean() > ab[~e].mean() + 0.2
    e, *_ = R.make_mask("mnar_sim_neg", 0.5, age, sex, ab, np.random.default_rng(1))
    assert ab[e].mean() < ab[~e].mean() - 0.2


def test_no_forbidden_inputs():
    assert not (set(R.DEMO) & R.FORBIDDEN_INPUTS)


def test_bootstrap_keeps_patients_whole():
    pat = np.array([1, 1, 1, 2, 3, 3]);
    for rows in R.patient_bootstrap(pat, 20, 0):
        counts = {p: (pat[rows] == p).sum() for p in set(pat[rows])}
        assert all(c % (pat == p).sum() == 0 for p, c in counts.items())


def test_imputer_uses_only_training_data():
    F = np.random.default_rng(0).normal(size=(50, 132)); D = np.column_stack([np.arange(50), np.zeros(50), np.full(50, 170.), np.full(50, 70.)])
    imp = R.Imputer(R.Inputs(F, D)); assert np.allclose(imp.med_demo[0], np.median(np.arange(50)))


if __name__ == "__main__":
    import sys, pytest
    sys.exit(pytest.main(["-q", __file__]))
