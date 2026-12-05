"""Check the fitted split rule before accepting a numeric Q-SHAP traversal."""
import json
import pickle

import numpy as np
import pytest

from qshap import gazer
from qshap.utils import lgb_formatter


def fit_model(library, split):
    grid = np.column_stack((np.tile(np.arange(4), 2), np.repeat([-1., 1.], 4)))
    train = np.tile(grid, (12, 1))
    high = train[:, 1] > 0 if split == "numeric" else np.isin(
        train[:, 0], [1] if split == "one" else [0, 2]
    )
    target = np.where(high, 3., -1.)
    onehot = 1 if split == "set" else 10
    if library == "XGBoost":
        xgb = pytest.importorskip("xgboost")
        model = xgb.XGBRegressor(
            n_estimators=1, learning_rate=1., max_depth=1, base_score=0,
            reg_lambda=0, min_child_weight=0, tree_method="hist",
            feature_types=["c", "q"], enable_categorical=True,
            max_cat_to_onehot=onehot, n_jobs=1,
        ).fit(train, target)
        node = json.loads(model.get_booster().get_dump(dump_format="json")[0])
        categories = node["split_condition"]
        count = len(categories) if isinstance(categories, list) else 0
    else:
        lgb = pytest.importorskip("lightgbm")
        model = lgb.LGBMRegressor(
            n_estimators=1, learning_rate=1., max_depth=1, num_leaves=2,
            min_child_samples=1, min_data_per_group=1, cat_smooth=0, cat_l2=0,
            max_cat_to_onehot=onehot, boost_from_average=False, n_jobs=1, verbosity=-1,
        ).fit(train, target, categorical_feature=[0])
        node = model.booster_.dump_model()["tree_info"][0]["tree_structure"]
        count = len(node["threshold"].split("||")) if node["decision_type"] == "==" else 0
    assert count == {"one": 1, "set": 2, "numeric": 0}[split]
    np.testing.assert_allclose(model.predict(train), target, atol=1e-6)
    return model


@pytest.mark.parametrize("library", ["XGBoost", "LightGBM"])
@pytest.mark.parametrize("split", ["one", "set"])
def test_fitted_categorical_split_is_rejected(library, split):
    model = fit_model(library, split)
    message = f"{library} categorical splits"
    with pytest.raises(NotImplementedError, match=message):
        gazer(model)

    # Simulate the old serialized layout, whose arrays discarded the comparison type.
    cached = gazer(fit_model(library, "numeric"))
    cached.model = model
    del cached._numeric_splits_checked
    with pytest.raises(NotImplementedError, match=message):
        pickle.loads(pickle.dumps(cached))


@pytest.mark.parametrize("library", ["XGBoost", "LightGBM"])
def test_unused_categorical_column_preserves_numeric_loss(library):
    model = fit_model(library, "numeric")
    rows = np.array([[0., -1.], [1., 1.], [3., 0.], [np.nan, 1.], [2., np.nan]])
    target = np.array([-1., 3., 0., 1., 2.])
    # The two equally populated native leaves predict -1 and 3.
    expected = (target - model.predict(rows))**2 - (target - 1.)**2
    current = gazer(model)
    del current._numeric_splits_checked
    restored = pickle.loads(pickle.dumps(current))
    for backend in ("cpp", "numba"):
        result = restored.rsq(rows, target, local=True, progress_bar=False, backend=backend)
        np.testing.assert_allclose(result.loss[:, 1], expected, atol=1e-6)
        np.testing.assert_array_equal(result.loss[:, 0], 0)
        np.testing.assert_allclose(result.rsq[1], -expected.sum() / sum((target-target.mean())**2))


def test_lightgbm_requires_a_known_split_comparison():
    table = fit_model("LightGBM", "numeric").booster_.trees_to_dataframe()
    with pytest.raises(ValueError, match="Missing LightGBM split decision_type"):
        lgb_formatter(table.drop(columns="decision_type"), 1)
    table.loc[table["split_feature"].notna(), "decision_type"] = "unknown"
    with pytest.raises(ValueError, match="Unsupported LightGBM split decision_type"):
        lgb_formatter(table, 1)
