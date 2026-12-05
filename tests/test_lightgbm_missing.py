"""Check LightGBM loss against native predictions and explicit feature coalitions."""

import pickle

import numpy as np
import pytest

from qshap import gazer
from qshap._backend import cpp_available
from qshap.qshap import T2
from qshap.utils import lgb_formatter, summarize_tree

lgb = pytest.importorskip("lightgbm")
BACKENDS = ["numba", pytest.param("cpp", marks=pytest.mark.skipif(
    not cpp_available(), reason="requires an installed C++ extension"))]
ZERO_LIMIT = float(np.float32(1e-35))


def fit_stump(zero_as_missing):
    train = np.tile([-.5, 1., 2., 3., 4., 0., np.nan], 12).reshape(-1, 1)
    target = np.tile([-3., -3., -3., 8., 8., 8., 8.], 12)
    return lgb.LGBMRegressor(
        zero_as_missing=zero_as_missing, n_estimators=1, max_depth=1,
        num_leaves=2, min_child_samples=2, learning_rate=1, verbosity=-1, n_jobs=1,
    ).fit(train, target)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("zero_as_missing", [False, True])
def test_lightgbm_one_feature_loss_and_square(backend, zero_as_missing):
    model = fit_stump(zero_as_missing)
    booster = model.booster_
    root = booster.dump_model()["tree_info"][0]["tree_structure"]
    assert root["missing_type"] == ("Zero" if zero_as_missing else "NaN")
    leaves = [root["left_child"], root["right_child"]]
    baseline = np.average([leaf["leaf_value"] for leaf in leaves],
                          weights=[leaf["leaf_count"] for leaf in leaves])
    above = np.nextafter(ZERO_LIMIT, np.inf)
    rows = np.array([0., np.nan, 1., 4., -ZERO_LIMIT, ZERO_LIMIT, -above, above])[:, None]
    target = np.array([3., 3., -3., 8., 2., 2., 2., 2.])
    pred = booster.predict(rows, raw_score=True, num_threads=1)
    assert (pred[0] == pred[1]) == zero_as_missing

    explainer = gazer(model)
    square = T2(rows, summarize_tree(explainer.lgb_res[0]),
                explainer.store_v_invc, explainer.store_z, backend=backend)
    np.testing.assert_allclose(square[:, 0], pred**2 - baseline**2, atol=1e-10)
    expected_loss = (target - pred)**2 - (target - baseline)**2
    result = explainer.rsq(rows, target, local=True, progress_bar=False, backend=backend)
    np.testing.assert_allclose(result.loss[:, 0], expected_loss, atol=1e-10)
    np.testing.assert_allclose(result.rsq, -expected_loss.sum() / np.sum((target - target.mean())**2))


@pytest.mark.parametrize("backend", BACKENDS)
def test_lightgbm_mixed_node_policies_match_native_coalitions(backend):
    # A full factorial design makes native predictions averaged over the other
    # feature equal the path-conditional predictions at every split.
    grid = np.array([[a, b] for a in (-3., -1., 0., 1., 3.) for b in (-2., 2., np.nan)])
    train = np.tile(grid, (12, 1))
    target = 8. * (train[:, 0] >= 0) + 4. * np.isnan(train[:, 1]) - 1.
    model = lgb.LGBMRegressor(
        n_estimators=2, max_depth=2, num_leaves=4, min_child_samples=2,
        learning_rate=.5, verbosity=-1, n_jobs=1,
    ).fit(train, target)
    booster = model.booster_
    nodes = booster.trees_to_dataframe().dropna(subset=["split_feature"])
    assert set(nodes["missing_type"]) == {"None", "NaN"}
    assert np.all(nodes.loc[nodes["node_depth"] == 1, "threshold"] == -ZERO_LIMIT)
    below = np.nextafter(-ZERO_LIMIT, -np.inf)
    rows = np.array([[np.nan, np.nan], [0., 2.], [-ZERO_LIMIT, 2.], [below, 2.], [-2., np.nan]])
    target = np.array([1., -2., 3., 0., 4.])
    expected = np.zeros_like(rows)
    residual = target.copy()
    for tree_index in range(2):
        def predict(data):
            return booster.predict(data, start_iteration=tree_index, num_iteration=1,
                                   raw_score=True, num_threads=1)

        empty = (residual - predict(grid).mean())**2
        tree_pred = predict(rows)
        full = (residual - tree_pred)**2
        single = []
        for column in range(2):
            masked = np.tile(grid, (len(rows), 1, 1))
            masked[:, :, column] = rows[:, column, None]
            partial = predict(masked.reshape(-1, 2)).reshape(len(rows), -1).mean(axis=1)
            single.append((residual - partial)**2)
        expected[:, 0] += ((single[0] - empty) + (full - single[1])) / 2
        expected[:, 1] += ((single[1] - empty) + (full - single[0])) / 2
        residual -= tree_pred

    actual = gazer(model).loss(rows, target, backend=backend, progress_bar=False)
    np.testing.assert_allclose(actual, expected, atol=1e-9)


def test_older_lightgbm_pickle_recovers_missing_policies():
    explainer = gazer(fit_stump(True))
    expected = explainer.get_tree()["lgb_missing_type"].copy()
    for tree in explainer.lgb_res:
        object.__delattr__(tree, "lgb_missing_type")
    restored = pickle.loads(pickle.dumps(explainer))
    np.testing.assert_array_equal(restored.get_tree()["lgb_missing_type"], expected)


def test_lightgbm_legacy_table_without_missing_type():
    booster = fit_stump(False).booster_
    table = booster.trees_to_dataframe().drop(columns="missing_type")
    tree, = lgb_formatter(table, 1)
    assert tree.lgb_missing_type is None
    np.testing.assert_array_equal(tree.default_left, table["missing_direction"] == "left")
