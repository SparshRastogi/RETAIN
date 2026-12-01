import sys
import types
import warnings

import joblib
import numpy as np
import pytest
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeRegressor

from retain.config import ConfidenceConfig
from retain.read import confidence as cf
from retain.types import NO_BOX, Window


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, 3))
    y = x[:, 0] + 0.3 * x[:, 1] > 0
    gbt = HistGradientBoostingClassifier(max_iter=5, random_state=0).fit(x, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        mlp = MLPClassifier(hidden_layer_sizes=(4,), max_iter=50, random_state=0).fit(x, y)
    tree = DecisionTreeRegressor(max_depth=2, random_state=0).fit(x, x[:, 0])
    values = np.linspace(-1.0, 1.0, tree.tree_.node_count)
    return x, gbt, mlp, tree, values


def test_member_scores(fitted):
    x, gbt, mlp, tree, values = fitted
    assert np.array_equal(cf.member_scores(gbt, "gbt", x), gbt.decision_function(x))
    assert np.allclose(cf.member_scores(mlp, "mlp", x), logit(mlp.predict_proba(x)[:, 1]), atol=1e-6)
    lam = cf.LambdaTrees(0.1, [tree, tree], [values, values])
    assert np.allclose(cf.member_scores(lam, "lambda_gbt", x), 0.2 * values[tree.apply(x.astype(np.float32))])
    with pytest.raises(ValueError):
        cf.member_scores(gbt, "ridge", x)


def test_apply_quantiles():
    knots, probs = np.array([0.0, 1.0, 3.0]), np.array([0.0, 0.5, 1.0])
    assert cf.apply_quantiles(knots, probs, np.array([-1.0, 0.5, 2.0, 9.0])).tolist() == [0.0, 0.25, 0.75, 1.0]
    assert cf.apply_quantiles(np.array([2.0]), np.array([0.3]), np.zeros(3)).tolist() == [0.5, 0.5, 0.5]


def _stored_bundle(fitted, path):
    """Write a bundle whose classes live under the released module path, as the released file does."""
    x, gbt, mlp, tree, values = fitted
    parts = cf.BUNDLE_MODULE.split(".")
    names = [".".join(parts[:i + 1]) for i in range(len(parts))]
    module = types.ModuleType(names[-1])
    RankAverage = type("RankAverage", (), {"__module__": names[-1]})
    LambdaGBT = type("LambdaGBT", (), {"__module__": names[-1]})
    module.RankAverage, module.LambdaGBT = RankAverage, LambdaGBT
    saved = {n: sys.modules.get(n) for n in names}
    sys.modules.update({n: types.ModuleType(n) for n in names[:-1]})
    sys.modules[names[-1]] = module
    try:
        lam = LambdaGBT()
        lam.__dict__.update(lr=0.1, depth=2, weight="graded", rounds=1, seed=0, trees=[tree], values=[values])
        ra = RankAverage()
        maps = [((np.array([-2.0, 0.0, 2.0]), np.array([0.0, 0.5, 1.0])), (0.0, 2.0))] * 3
        ra.__dict__.update(members=[("gbt", {}, gbt), ("mlp", {}, mlp), ("lambda_gbt", {}, lam)], maps=maps)
        joblib.dump({"model": ra, "mean": np.zeros(3, np.float32), "std": np.float32([1.0, 1.0, np.inf]),
                     "feature_names": ["a", "b", "c"], "family": "rank_avg3"}, path)
    finally:
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m
    return maps


def test_rank_average_load_and_score(fitted, tmp_path):
    x, gbt, mlp, tree, values = fitted
    maps = _stored_bundle(fitted, tmp_path / "conf.joblib")
    ra = cf.RankAverage.load(tmp_path / "conf.joblib", ConfidenceConfig())
    assert cf.BUNDLE_MODULE not in sys.modules
    assert ra.feature_names == ("a", "b", "c")
    feats = x[:5].copy()
    feats[:, 2] = 123.0  # constant on train (std inf): standardised to 0
    xs = np.column_stack([feats[:, :2], np.zeros(5)])
    s = [gbt.decision_function(xs), cf.mlp_logit(mlp, xs), 0.1 * values[tree.apply(xs.astype(np.float32))]]
    q = np.mean([np.interp(v, *maps[0][0]) for v in s], axis=0)
    z = np.mean([v / 2.0 for v in s], axis=0)
    assert np.allclose(ra.score(feats), q + 1e-6 * z, rtol=0, atol=1e-15)
    with pytest.raises(ValueError):
        ra.score(np.zeros((1, 2)))
    with pytest.raises(ValueError):
        cf.RankAverage.load(tmp_path / "conf.joblib", ConfidenceConfig(members=("gbt", "mlp")))


def test_assemble_response_fills_window_and_scales():
    resp = cf.assemble_response("q", {3: (1.0, 2.0, 3.0, 4.0), 5: None, 6: (0.0, 0.0, 1.0, 1.0)}, (2.0, 0.5), 0.7)
    assert resp.qid == "q" and resp.score == 0.7
    assert resp.track == ((3, 2.0, 1.0, 6.0, 2.0), (4, *NO_BOX), (5, *NO_BOX), (6, 0.0, 0.0, 2.0, 0.5))
    kept = cf.assemble_response("q", {}, (1.0, 1.0), 0.1, window=Window(2, 3))
    assert kept.track == ((2, *NO_BOX), (3, *NO_BOX))
    assert cf.assemble_response("q", {}, (1.0, 1.0), 0.1).track == ()
    with pytest.raises(ValueError):
        cf.assemble_response("q", {}, (1.0, 1.0), 0.1, window=Window(3, 2))
