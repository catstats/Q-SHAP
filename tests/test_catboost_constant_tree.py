import numpy as np
import pytest

from qshap import gazer
from qshap import catboost_cached_importance


def test_constant_tree_updates_residual_before_split(tmp_path, monkeypatch):
    catboost = pytest.importorskip("catboost")
    # Native CatBoost exports a depth-zero tree with null splits.
    model_file = tmp_path / "two_trees.json"
    model_file.write_text("""{
      "features_info": {"float_features": [
        {"flat_feature_index":0,"feature_index":0,"borders":[0],"has_nans":true,"nan_value_treatment":"AsFalse"},
        {"flat_feature_index":1,"feature_index":1,"borders":[],"has_nans":false,"nan_value_treatment":"AsIs"}
      ]},
      "oblivious_trees": [
        {"splits":null,"leaf_values":[2],"leaf_weights":[2]},
        {"splits":[{"split_type":"FloatFeature","float_feature_index":0,"border":0,"split_index":0}],
         "leaf_values":[-1,1],"leaf_weights":[1,1]}
      ],
      "scale_and_bias":[1,[0]]
    }""", encoding="utf-8")
    model = catboost.CatBoostRegressor().load_model(str(model_file), format="json")
    x = np.array([[-1, np.nan], [0, 9], [1, 5], [np.nan, 7]])
    y = np.array([0., 1., 3., 4.])
    prediction = np.array([1., 1., 3., 1.])
    np.testing.assert_array_equal(model.predict(x), prediction)

    # The constant tree contributes zero to each feature but shifts the
    # residual by 2. Only feature 0 explains the second tree's loss change.
    loss = np.column_stack(((y - prediction)**2 - (y - 2)**2, np.zeros(len(y))))
    contributions = -loss / np.sum((y - y.mean())**2)
    explainer = gazer(model)
    local = explainer.rsq(x, y, local=True, progress_bar=False)
    np.testing.assert_allclose(local.loss, loss)
    np.testing.assert_allclose(local.local_rsq, contributions)
    np.testing.assert_allclose(local.rsq, contributions.sum(axis=0))
    np.testing.assert_allclose(explainer.rsq(x, y), local.rsq)

    monkeypatch.setattr(catboost_cached_importance, "cpp_available", lambda: False)
    np.testing.assert_allclose(explainer.rsq(x, y), contributions.sum(axis=0))
