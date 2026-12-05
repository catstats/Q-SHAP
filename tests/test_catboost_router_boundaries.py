from dataclasses import replace

import numpy as np
import pytest

from qshap._backend import catboost_qshap_r2_fast_cpp
from qshap.utils import catboost_oblivious_to_simple


def test_catboost_router_at_8_bit_bin_limit():
    # One centered stump per border, with a different NaN direction per feature.
    trees = []
    for feature, count in enumerate((255, 256)):
        for border in range(1, count + 1):
            split = {"float_feature_index": feature, "border": border}
            trees.append(catboost_oblivious_to_simple(
                {"splits": [split], "leaf_values": [-1, 1], "leaf_weights": [1, 1]},
                default_left_by_feature={0: True, 1: False},
            ))

    x = np.column_stack((
        [np.nan, 0, 1, 254.5, 255, 255 + 1e-10, 255.5, 300, np.nan],
        [np.nan, 257, 256.5, 256 + 1e-10, 256, 255.5, 255, 1, 0],
    ))
    y = np.arange(1, len(x) + 1, dtype=np.float64)
    stats = catboost_qshap_r2_fast_cpp(x, y, trees, 0, return_prediction=True)

    # Counts of right branches by hand. A value equal to the border after
    # float32 conversion stays left, even if the original double was larger.
    right1 = np.array([0, 0, 0, 254, 254, 254, 255, 255, 0])
    right2 = np.array([256, 256, 256, 255, 255, 255, 254, 0, 0])
    pred1 = 2 * right1 - 255
    pred2 = 2 * right2 - 256
    np.testing.assert_array_equal(stats["prediction"], pred1 + pred2)

    # Each group uses one feature, so its contribution is the change in
    # squared residuals when that group's prediction is added to the ensemble.
    loss = np.column_stack((
        (y - pred1)**2 - y**2,
        (y - pred1 - pred2)**2 - (y - pred1)**2,
    ))
    np.testing.assert_array_equal(stats["loss_sum"], loss.sum(axis=0))
    np.testing.assert_array_equal(stats["loss_sumsq"], (loss**2).sum(axis=0))
    np.testing.assert_allclose(stats["rsq"], -loss.sum(axis=0) / ((y - y.mean())**2).sum())


def test_catboost_fast_router_checks_tree_metadata_before_scoring():
    tree = catboost_oblivious_to_simple(
        {"splits": [{"float_feature_index": 0, "border": 0.}],
         "leaf_values": [-1., 1.], "leaf_weights": [1., 1.]}
    )
    x = np.array([[-1.], [np.nan], [1.]])
    y = np.array([1., 2., 3.])
    other_direction = tree.default_left.copy()
    other_direction[0] = not other_direction[0]
    for trees, message in [
        ([tree, replace(tree, default_left=other_direction)], "inconsistent NaN directions"),
        ([replace(tree, threshold=np.full(tree.node_count, np.nan))], "split border"),
        ([replace(tree, node_count=1)], "complete symmetric"),
        ([replace(tree, value=tree.value[:-1])], "node_count entries"),
    ]:
        with pytest.raises(RuntimeError, match=message):
            catboost_qshap_r2_fast_cpp(x, y, trees, 0.)
    with pytest.raises(RuntimeError, match="zero variance"):
        catboost_qshap_r2_fast_cpp(x, np.ones(len(x)), [tree], 0.)
