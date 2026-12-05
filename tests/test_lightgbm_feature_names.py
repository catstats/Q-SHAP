import numpy as np
import pytest

from qshap import gazer
from qshap.utils import lgb_formatter


def fit_stump(names):
    lgb = pytest.importorskip("lightgbm")
    pd = pytest.importorskip("pandas")
    signal = np.repeat([-1.0, 1.0], 12)
    unused = np.tile([-1.0, 1.0], 12)
    y = 2 * signal

    x = pd.DataFrame({names[0]: signal, names[1]: unused})
    model = lgb.LGBMRegressor(
        n_estimators=1, max_depth=1, num_leaves=2, learning_rate=0.5,
        min_child_samples=1, min_data_in_bin=1, n_jobs=1, verbosity=-1,
    ).fit(x, y)
    return model, x, y


@pytest.mark.parametrize("names", [
    ("Column_0", "Column_1"), ("age", "income"), ("Column_1", "Column_0"),
    ("feature_1", "feature_0"), ("1", "0"),
])
def test_named_features_match_native_positions_and_local_loss(names):
    model, x, y = fit_stump(names)
    booster = model.booster_
    native_root = booster.dump_model()["tree_info"][0]["tree_structure"]
    assert native_root["split_feature"] == 0
    prediction = booster.predict(x)
    np.testing.assert_allclose(prediction, x.iloc[:, 0], atol=1e-12)

    # The stump has a zero expectation and splits only on the first column.
    expected_loss = np.column_stack(((y - prediction)**2 - y**2, np.zeros(len(y))))
    expected_local = -expected_loss / np.sum((y - y.mean())**2)
    explainer = gazer(model)
    assert explainer.get_tree()["feature"][0] == native_root["split_feature"]
    for backend in ("cpp", "numba"):
        result = explainer.rsq(x, y, local=True, backend=backend, progress_bar=False)
        np.testing.assert_allclose(result.loss, expected_loss, atol=1e-12)
        np.testing.assert_allclose(result.local_rsq, expected_local, atol=1e-12)
        np.testing.assert_allclose(result.rsq, [0.75, 0.0], atol=1e-12)


def test_unknown_split_name_is_rejected_even_when_it_looks_positional():
    model, _, _ = fit_stump(("age", "income"))
    booster = model.booster_
    nodes = booster.trees_to_dataframe()
    nodes.loc[nodes["split_feature"].notna(), "split_feature"] = "Column_0"
    with pytest.raises(ValueError, match="Column_0"):
        lgb_formatter(nodes, 1, feature_names=booster.feature_name())


def test_positional_tree_table_without_feature_metadata():
    model, _, _ = fit_stump(("Column_0", "Column_1"))
    nodes = model.booster_.trees_to_dataframe()
    assert lgb_formatter(nodes, 1)[0].feature[0] == 0


def test_distinct_split_features_use_each_boosting_iterations_residual():
    lgb = pytest.importorskip("lightgbm")
    pd = pytest.importorskip("pandas")
    a = np.tile([-1., -1., 1., 1.], 6)
    b = np.tile([-1., 1., -1., 1.], 6)
    x = pd.DataFrame({"age": a, "income": b})
    y = 3 * a + 2 * b
    model = lgb.LGBMRegressor(
        n_estimators=2, max_depth=1, num_leaves=2, learning_rate=1.0,
        min_child_samples=1, min_data_in_bin=1, n_jobs=1, verbosity=-1,
    ).fit(x, y)

    booster = model.booster_
    roots = [tree["tree_structure"] for tree in booster.dump_model()["tree_info"]]
    assert [root["split_feature"] for root in roots] == [0, 1]
    first = booster.predict(x, start_iteration=0, num_iteration=1, raw_score=True)
    second = booster.predict(x, start_iteration=1, num_iteration=1, raw_score=True)
    np.testing.assert_allclose(first, 3 * a, rtol=0, atol=1e-12)
    np.testing.assert_allclose(second, 2 * b, rtol=0, atol=1e-12)

    # Each centered stump uses exactly one feature. Its loss contribution is
    # the change in squared residuals at that boosting step.
    after_first = (y - first)**2
    expected_loss = np.column_stack((after_first - y**2, (y - first - second)**2 - after_first))
    expected_local = -expected_loss / np.sum((y - y.mean())**2)
    explainer = gazer(model)
    for backend in ("cpp", "numba"):
        result = explainer.rsq(x, y, local=True, backend=backend, progress_bar=False)
        np.testing.assert_allclose(result.loss, expected_loss, rtol=0, atol=1e-12)
        np.testing.assert_allclose(result.local_rsq, expected_local, rtol=0, atol=1e-12)
        np.testing.assert_allclose(result.rsq, expected_local.sum(axis=0), rtol=0, atol=1e-12)
