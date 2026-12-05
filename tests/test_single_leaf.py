import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

from qshap import gazer


@pytest.mark.parametrize("backend", ["cpp", "numba"])
def test_single_leaf_has_zero_feature_contributions(backend):
    x = np.arange(16.0).reshape(8, 2)
    y = np.arange(8.0)
    model = DecisionTreeRegressor(min_samples_split=9).fit(x, y)
    assert model.get_depth() == 0
    np.testing.assert_array_equal(model.predict(x), np.full(len(x), y.mean()))

    explainer = gazer(model)
    global_rsq = explainer.rsq(x, y, backend=backend, progress_bar=False)
    local = explainer.rsq(x, y, local=True, backend=backend, progress_bar=False)
    np.testing.assert_array_equal(global_rsq, np.zeros(x.shape[1]))
    np.testing.assert_array_equal(local.rsq, global_rsq)
    np.testing.assert_array_equal(local.loss, np.zeros_like(x))
    np.testing.assert_array_equal(local.local_rsq, np.zeros_like(x))


def test_single_leaf_multioutput_tree_is_rejected():
    x = np.arange(16.0).reshape(8, 2)
    y = np.arange(8.0)
    model = DecisionTreeRegressor(min_samples_split=9).fit(x, np.column_stack((y, -y)))
    with pytest.raises(ValueError, match="single-output regression trees"):
        gazer(model).rsq(x, y, progress_bar=False)
