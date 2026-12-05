from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from qshap.qshap import T2, loss_from_tree_contributions
from qshap.utils import store_complex_root, store_complex_v_invc, summarize_tree


def test_cpp_t2_matches_all_squared_coalitions():
    # The left subtree splits x0 again. The right subtree splits x1.
    tree = SimpleNamespace(
        children_left=np.array([1, 3, 5, -1, -1, -1, -1]),
        children_right=np.array([2, 4, 6, -1, -1, -1, -1]),
        feature=np.array([0, 0, 1, -1, -1, -1, -1]),
        threshold=np.array([0., -1., 1., 0., 0., 0., 0.]),
        n_node_samples=np.array([10, 6, 4, 2, 4, 3, 1]),
        value=np.array([0., 0., 0., -2., 0.5, 2., 4.]),
        default_left=np.array([False, True, True, False, False, False, False]),
        node_count=7,
        max_depth=2,
    )
    x = np.array([[-1., 2., 9.], [0., 1., 8.], [2., 2., 7.], [np.nan, np.nan, 6.]])
    actual = T2(x, summarize_tree(tree), store_complex_v_invc(4),
                store_complex_root(4), backend="cpp")

    # Enumerate the restricted predictions before squaring. When a feature is
    # unknown its split is averaged by child cover. Thus E[f] = .8, the right
    # subtree averages 2.5, and the left subtree contributes -.2 at the root.
    empty = 0.8 ** 2
    only_x0 = np.square([-2., 0.5, 2.5, 2.5])
    only_x1 = np.square([1.4, 0.6, 1.4, 0.6])
    both = np.square([-2., 0.5, 4., 2.])
    expected = np.column_stack((
        (only_x0 - empty + both - only_x1) / 2,
        (only_x1 - empty + both - only_x0) / 2,
        np.zeros(len(x)),
    ))
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_t2_reports_inconsistent_saved_tree_metadata():
    from sklearn.tree import DecisionTreeRegressor

    x = np.array([[-1.], [1.]])
    tree = summarize_tree(DecisionTreeRegressor(max_depth=1, random_state=1).fit(x, [-1., 1.]).tree_)
    weights, roots_of_unity = store_complex_v_invc(2), store_complex_root(2)
    for changes, message in [
        ({"threshold": tree.threshold[:-1]}, "same node_count"),
        ({"lgb_missing_type": np.array([0], dtype=np.int8)}, "one mode per node"),
        ({"roots": (1,)}, "first tree root"),
        ({"roots": (0, tree.node_count)}, "increasing node indices"),
    ]:
        with pytest.raises(RuntimeError, match=message):
            T2(x, replace(tree, **changes), weights, roots_of_unity, backend="cpp")
    with pytest.raises(RuntimeError, match="dimensions are inconsistent"):
        loss_from_tree_contributions(x, [-1., 1.], tree, weights, roots_of_unity,
                                     np.zeros((2, 2)), backend="cpp")
