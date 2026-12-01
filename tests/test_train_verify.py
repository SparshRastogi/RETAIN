import joblib
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from retain.config import ChooserTrainConfig, VerifierTrainConfig
from retain.read.choose import Chooser
from retain.read.verify import Verifier
from retain.train.data import TableSet, group_folds
from retain.train.verify import auc, crossfit_logits, success_labels, train_chooser, train_verifier

D = 2 * 4 + 11
CFG = VerifierTrainConfig(hidden=(16, 8), max_epochs=4, batch=16, inner_folds=4, crossfit_folds=3)


def _crops(seed=0, n=120):
    """Candidates with 1-4 crops; positives have feature 0 shifted up. One in ten has no crops."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.4
    xs = []
    for i in range(n):
        k = 0 if i % 10 == 9 else int(rng.integers(1, 5))
        x = rng.standard_normal((k, D)).astype(np.float32)
        x[:, 0] += 2.0 * y[i]
        x[:, 5] = 1.0  # constant input: std floored to 1
        xs.append(x)
    groups = [f"v{i % 12}" for i in range(n)]
    return xs, y, groups


def test_success_labels_threshold_or_bool():
    assert success_labels(np.array([0.0, 0.05, 0.2]), 0.05).tolist() == [False, True, True]
    assert success_labels(np.array([True, False]), 0.5).tolist() == [True, False]


def test_auc_matches_sklearn_without_ties():
    rng = np.random.default_rng(0)
    s, y = rng.standard_normal(50), rng.random(50) < 0.5
    assert auc(s, y) == pytest.approx(roc_auc_score(y, s))
    assert np.isnan(auc(s, np.ones(50, bool)))


def test_train_verifier_bundle_loads_and_separates():
    xs, y, groups = _crops()
    bundle = train_verifier(xs, y, groups, CFG, cap=8)
    assert 1 <= bundle["epochs"] <= CFG.max_epochs and len(bundle["inner_auc"]) == CFG.max_epochs
    assert bundle["epochs"] == int(np.nanargmax(bundle["inner_auc"])) + 1
    assert bundle["std"][5] == 1.0 and bundle["mean"].dtype == np.float32 and bundle["d_in"] == D
    assert bundle["cfg"]["h1"] == 16 and bundle["cfg"]["h2"] == 8 and bundle["cap"] == 8
    verifier = Verifier.from_bundle(bundle)
    logits = verifier.logits(xs)
    have = np.array([len(x) > 0 for x in xs])
    assert (logits[~have] == 0).all()
    assert auc(logits[have], y[have]) > 0.8
    again = train_verifier(xs, y, groups, CFG, cap=8)
    assert all(np.array_equal(bundle["state"][k], again["state"][k]) for k in bundle["state"])


def test_train_verifier_ignores_rows_without_crops():
    xs, y, groups = _crops()
    keep = [i for i, x in enumerate(xs) if len(x)]
    a = train_verifier(xs, y, groups, CFG)
    b = train_verifier([xs[i] for i in keep], y[keep], [groups[i] for i in keep], CFG)
    assert all(np.array_equal(a["state"][k], b["state"][k]) for k in a["state"])
    with pytest.raises(ValueError, match="both classes"):
        train_verifier(xs, np.zeros(len(xs), bool), groups, CFG)


def test_crossfit_logits_are_out_of_fold():
    xs, y, groups = _crops(seed=3, n=90)
    oof = crossfit_logits(xs, y, groups, CFG)
    have = np.array([len(x) > 0 for x in xs])
    assert (oof[~have] == 0).all()
    fold = group_folds(groups, CFG.crossfit_folds, CFG.seed)
    rows = [i for i in range(len(xs)) if fold[i] != 0 and have[i]]
    test = np.flatnonzero((fold == 0) & have)
    bundle = train_verifier([xs[i] for i in rows], y[rows], [groups[i] for i in rows], CFG)
    assert np.array_equal(oof[test], Verifier.from_bundle(bundle).logits([xs[i] for i in test]))


def test_train_chooser_bundle_loads_with_the_verifier(tmp_path):
    rng = np.random.default_rng(0)
    n = 300
    base = rng.standard_normal((n, 3))
    base[:, 2] = 7.0  # constant column
    x = np.hstack([base, base - base.max(0)])
    stiou = np.clip(0.3 * base[:, 0] + 0.1 * rng.standard_normal(n), 0, 1)
    names = ("a", "b", "c", "rel_a", "rel_b", "rel_c")
    data = TableSet(features=x, feature_names=names, target=stiou, groups=tuple(f"v{i}" for i in range(n)),
                    qids=tuple(f"q{i}" for i in range(n)))
    cfg = ChooserTrainConfig(max_iter=20, max_depth=3)
    bundle = train_chooser(data, cfg)
    assert np.isinf(bundle["std"][2]) and bundle["margin_abs"] == 0.0 and bundle["feature_names"] == list(names)
    xs, y, groups = _crops()
    path = tmp_path / "chooser.joblib"
    joblib.dump({**bundle, "verifier": train_verifier(xs, y, groups, CFG)}, path)
    chooser = Chooser.load(path)
    assert chooser.feature_names == ("a", "b", "c")
    z = (x[:5] - bundle["mean"].astype(np.float64)) / bundle["std"].astype(np.float64)
    assert np.array_equal(chooser.scores(x[:5]), bundle["model"].decision_function(z))
    scores = chooser.scores(x)
    assert np.corrcoef(scores, base[:, 0])[0, 1] > 0.5
    with pytest.raises(ValueError, match="single class"):
        train_chooser(TableSet(x, names, np.zeros(n), data.groups, data.qids), cfg)
