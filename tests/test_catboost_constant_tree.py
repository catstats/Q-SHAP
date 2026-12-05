import json

import numpy as np
import pytest

from qshap import gazer
from qshap import catboost_cached_importance
from qshap.boosting_importance import fast_catboost_qshap_r2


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


def test_all_constant_trees_have_zero_loss_and_uncertainty(tmp_path):
    cb = pytest.importorskip("catboost")
    path = tmp_path / "constant.json"
    model = cb.CatBoostRegressor(iterations=1, depth=1, thread_count=1, verbose=False,
                                 allow_writing_files=False).fit([[-1., 0.], [1., 0.]], [-1., 1.])
    model.save_model(str(path), format="json")
    data = json.loads(path.read_text())
    data["oblivious_trees"] = [
        {"splits": None, "leaf_values": [value], "leaf_weights": [2]} for value in (2., -.5)
    ]
    data["scale_and_bias"] = [1.5, [.25]]
    path.write_text(json.dumps(data))
    model = cb.CatBoostRegressor().load_model(str(path), format="json")
    x = np.array([[-1., np.nan], [0., 9.], [1., 5.], [np.nan, 7.]])
    y = np.array([0., 1., 3., 4.])
    np.testing.assert_array_equal(model.predict(x), np.full(len(y), 2.5))
    explainer = gazer(model)
    for backend in ("cpp", "numba"):
        result = explainer.rsq(x, y, local=True, backend=backend, progress_bar=False)
        np.testing.assert_array_equal(result.loss, np.zeros_like(x))
        np.testing.assert_array_equal(result.local_rsq, np.zeros_like(x))
        np.testing.assert_array_equal(result.rsq, np.zeros(x.shape[1]))
    stats = fast_catboost_qshap_r2(explainer, x, y, compute_sd=True)
    np.testing.assert_array_equal(stats.rsq, np.zeros(x.shape[1]))
    np.testing.assert_array_equal(stats.sd_rsq, np.zeros(x.shape[1]))
