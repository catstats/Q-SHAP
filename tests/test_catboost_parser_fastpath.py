import numpy as np
import pytest

from qshap import utils
from qshap.catboost_backend import route_tree_leaf_nodes


def test_symmetric_parser_processes_each_split_once(monkeypatch):
    depth = 8
    p = 4
    calls = {"feature": 0, "threshold": 0, "default_left": 0}

    original_feature = utils._catboost_split_feature
    original_threshold = utils._catboost_split_threshold
    original_default_left = utils._catboost_split_default_left

    def counted_feature(*args, **kwargs):
        calls["feature"] += 1
        return original_feature(*args, **kwargs)

    def counted_threshold(*args, **kwargs):
        calls["threshold"] += 1
        return original_threshold(*args, **kwargs)

    def counted_default_left(*args, **kwargs):
        calls["default_left"] += 1
        return original_default_left(*args, **kwargs)

    monkeypatch.setattr(utils, "_catboost_split_feature", counted_feature)
    monkeypatch.setattr(utils, "_catboost_split_threshold", counted_threshold)
    monkeypatch.setattr(utils, "_catboost_split_default_left", counted_default_left)

    splits = [
        {
            "split_type": "FloatFeature",
            "float_feature_index": level % p,
            "border": (level + 1) / 10,
        }
        for level in range(depth)
    ]
    num_leaves = 1 << depth
    tree_data = {
        "splits": splits,
        "leaf_values": np.arange(num_leaves, dtype=np.float64) / num_leaves,
        "leaf_weights": np.ones(num_leaves, dtype=np.float64),
    }
    flat_feature_index = {feature: feature for feature in range(p)}
    default_left = {feature: True for feature in range(p)}

    tree = utils.catboost_oblivious_to_simple(
        tree_data,
        flat_feature_index=flat_feature_index,
        default_left_by_feature=default_left,
    )

    assert calls == {
        "feature": depth,
        "threshold": depth,
        "default_left": depth,
    }
    assert tree.node_count == (1 << (depth + 1)) - 1
    for level in range(depth):
        nodes = slice((1 << level) - 1, (1 << (level + 1)) - 1)
        assert np.unique(tree.feature[nodes]).size == 1
        assert np.unique(tree.threshold[nodes]).size == 1


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("explicit_column", [True, False])
def test_catboost_split_encodings_preserve_column_and_nan_direction(symmetric, explicit_column):
    # Float feature 0 occupies the third input column. Equality goes left;
    # an AsTrue missing value goes right in both supported split encodings.
    split = {"flat_feature_index": 2, "threshold": .5} if explicit_column else {
        "float_feature_index": 0, "border": .5, "split_type": "FloatFeature"
    }
    data = {"features_info": {"float_features": [
        {"flat_feature_index": 2, "nan_value_treatment": "AsTrue"}
    ]}, "scale_and_bias": [2., .25]}
    if symmetric:
        data["oblivious_trees"] = [
            {"splits": [split], "leaf_values": [-1., 3.], "leaf_weights": [3., 1.]}
        ]
    else:
        data["trees"] = [{"split": split, "left": {"value": -1., "weight": 3.},
                          "right": {"value": 3., "weight": 1.}}]
    (tree,), bias, depth = utils.catboost_formatter(data)
    rows = np.array([[9., 1., .5], [-9., 1., .75], [9., -1., np.nan]])
    assert depth == 1
    np.testing.assert_array_equal(tree.n_node_samples, [4., 3., 1.])
    np.testing.assert_array_equal(tree.value[route_tree_leaf_nodes(rows, tree)] + bias,
                                  [-1.75, 6.25, 6.25])
    with pytest.raises(ValueError, match="two-dimensional"):
        route_tree_leaf_nodes(rows[0], tree)


@pytest.mark.parametrize(("model", "error", "message"), [
    ({}, ValueError, "Could not find CatBoost trees"),
    ({"trees": [None]}, ValueError, "JSON objects"),
    ({"trees": [{"split": {}, "left": {}}]}, ValueError, "expected split, left, and right"),
    ({"trees": [{"value": [1., 2.], "weight": 1.}]}, NotImplementedError, "single-output"),
    ({"scale_and_bias": [1., [1., 2.]]}, NotImplementedError, "single-output"),
    ({"oblivious_trees": [{"splits": [{"border": .5}], "leaf_values": [-1., 1.]}]},
     ValueError, "feature index"),
    ({"oblivious_trees": [{"splits": [{"flat_feature_index": 0}], "leaf_values": [-1., 1.]}]},
     ValueError, "threshold/border"),
    ({"oblivious_trees": [{"splits": [{"float_feature_index": 0, "border": .5}],
                           "leaf_values": [1.]}]}, ValueError, "tree depth"),
])
def test_catboost_formatter_reports_incomplete_or_multioutput_models(model, error, message):
    with pytest.raises(error, match=message):
        utils.catboost_formatter(model)
