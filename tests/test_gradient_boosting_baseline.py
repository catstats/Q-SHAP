"""Use native stage predictions to check every observation's loss contribution."""
import numpy as np
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor

from qshap import gazer


@pytest.mark.parametrize("trees,rate,weights,init", [
    (1, 1., None, None),
    (2, .5, [1., 1., 3., 3.], None),
    (2, .5, None, "zero"),
    (2, .5, None, DummyRegressor(strategy="constant", constant=.25)),
])
def test_first_residual_uses_fitted_initializer(trees, rate, weights, init):
    train = np.array([[-1., 0.], [-1., 0.], [1., 0.], [1., 0.]])
    model = GradientBoostingRegressor(n_estimators=trees, max_depth=1, learning_rate=rate,
                                      init=init, random_state=13).fit(
        train, [0., 0., 2., 2.], sample_weight=weights
    )
    x = train[[0, 2, 2, 2]]
    y = np.array([0., 2., 3., 3.])
    initial = 0. if init == "zero" else model.init_.predict(x)[0]

    def reference(first):
        expected = np.zeros(len(y))
        prev_train = prev_x = initial
        baseline = first
        for train_pred, pred in zip(model.staged_predict(train), model.staged_predict(x)):
            # With the only split feature hidden, use the training-weighted
            # mean increment. With it observed, use its native increment.
            empty = np.average(train_pred - prev_train, weights=weights)
            full = pred - prev_x
            expected += (y - baseline - full)**2 - (y - baseline - empty)**2
            prev_train, prev_x, baseline = train_pred, pred, pred
        return expected

    explainer = gazer(model)
    expected = reference(initial)
    for backend in ("cpp", "numba"):
        result = explainer.rsq(x, y, local=True, backend=backend, progress_bar=False)
        np.testing.assert_allclose(result.loss[:, 0], expected, atol=1e-12)
        np.testing.assert_array_equal(result.loss[:, 1], 0.)
        np.testing.assert_allclose(result.rsq[0], -expected.sum() / np.sum((y - y.mean())**2))
        other = explainer.loss(x, np.array([0., 1., 1., 2.]), backend=backend, progress_bar=False)
        np.testing.assert_allclose(other[0], result.loss[0], atol=1e-12)
        override = explainer.loss(x, y, y_mean_ori=5., backend=backend, progress_bar=False)
        np.testing.assert_allclose(override[:, 0], reference(5.), atol=1e-12)

    if weights is not None:
        parallel = explainer.rsq(x, y, local=True, ncore=2, backend="cpp", progress_bar=False)
        np.testing.assert_allclose(parallel.loss[:, 0], expected, atol=1e-12)
        indices = np.random.RandomState(7).choice(len(x), 3, replace=False)
        sampled = explainer.rsq(x, y, local=True, nsample=3, random_state=7, progress_bar=False)
        np.testing.assert_allclose(sampled.loss[:, 0], expected[indices], atol=1e-12)
