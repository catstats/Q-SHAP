import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_regression
from sklearn.tree import DecisionTreeRegressor

from qshap import qshap_result, gazer, vis
from qshap.utils import summarize_tree


def test_summarize_tree_accepts_current_sklearn_value_shape():
    X, y = make_regression(
        n_samples=60,
        n_features=5,
        n_informative=3,
        random_state=20260702,
    )
    model = DecisionTreeRegressor(max_depth=2, random_state=20260702).fit(X, y)

    summary = summarize_tree(model.tree_)

    assert summary.value.ndim == 1
    assert summary.value.shape == (model.tree_.node_count,)
    np.testing.assert_allclose(summary.value, np.squeeze(model.tree_.value))


@pytest.mark.parametrize("weights", [[1, 1, 1, 1], [1, 1, 3, 3], [.25, .25, .75, .75]])
@pytest.mark.parametrize("backend", ["cpp", "numba"])
def test_tree_loss_uses_fitted_node_weights(weights, backend):
    x = np.array([[-1.], [-1.], [1.], [1.]])
    train_y = np.array([0., 0., 2., 2.])
    y = np.array([0., 0., 3., 3.])
    model = DecisionTreeRegressor(max_depth=1, random_state=7).fit(
        x, train_y, sample_weight=weights
    )

    # With a single split feature, its contribution is the entire change in loss.
    baseline = np.average(train_y, weights=weights)
    expected_loss = (y - model.predict(x))**2 - (y - baseline)**2
    expected_local = -expected_loss / np.sum((y - y.mean())**2)
    result = gazer(model).rsq(x, y, local=True, backend=backend, progress_bar=False)
    np.testing.assert_allclose(result.loss[:, 0], expected_loss, atol=1e-12)
    np.testing.assert_allclose(result.local_rsq[:, 0], expected_local, atol=1e-12)
    np.testing.assert_allclose(result.rsq, [expected_local.sum()], atol=1e-12)


def test_sklearn_decision_tree_rsq_smoke():
    X, y = make_regression(
        n_samples=80,
        n_features=6,
        n_informative=3,
        random_state=20260702,
    )
    model = DecisionTreeRegressor(max_depth=2, random_state=20260702).fit(X, y)

    rsq = gazer(model).rsq(X, y, progress_bar=False)

    assert isinstance(rsq, qshap_result)
    assert rsq.shape == (X.shape[1],)
    assert np.all(np.isfinite(rsq))


def test_local_alias_returns_rsq_loss_and_local_rsq():
    X, y = make_regression(
        n_samples=40,
        n_features=4,
        n_informative=2,
        random_state=20260718,
    )
    model = DecisionTreeRegressor(max_depth=2, random_state=20260718).fit(X, y)

    result = gazer(model).rsq(X, y, local=True, progress_bar=False)

    assert result.rsq.shape == (X.shape[1],)
    assert result.loss.shape == X.shape
    assert result.local_rsq.shape == X.shape
    assert np.all(np.isfinite(result.loss))
    assert np.all(np.isfinite(result.local_rsq))
    sst = np.sum((y - np.mean(y)) ** 2)
    np.testing.assert_allclose(result.local_rsq, -result.loss / sst)
    np.testing.assert_allclose(
        np.sum(result.local_rsq, axis=0),
        result.rsq,
        atol=1e-12,
        rtol=1e-12,
    )


def test_named_result_has_the_same_public_interface_for_both_modes(monkeypatch):
    matrix, y = make_regression(n_samples=30, n_features=3, random_state=12)
    columns = ["temperature", "income", "distance"]
    x = pd.DataFrame(matrix, columns=columns)
    explainer = gazer(DecisionTreeRegressor(max_depth=2).fit(x, y))
    global_result = explainer.rsq(x, y, progress_bar=False)
    local_result = explainer.rsq(x.to_numpy(), y, local=True, progress_bar=False)
    assert type(global_result) is type(local_result) is qshap_result
    assert global_result.feature_names == local_result.feature_names == tuple(columns)
    assert global_result.loss is None and global_result.local_rsq is None
    assert "qshap_result(total_rsq=" in str(global_result)
    np.testing.assert_allclose(np.asarray(global_result), local_result.rsq)
    np.testing.assert_allclose(global_result + 1, global_result.rsq + 1)
    assert set(global_result.summary()["feature"]) == set(columns)
    assert global_result.summary()["r_squared"].is_monotonic_decreasing
    calls = []
    monkeypatch.setattr(vis, "rsq", lambda values, **kwargs: calls.append(kwargs))
    global_result.plot()
    assert calls == [{"label": tuple(columns)}]
    with pytest.raises(ValueError, match="local=True"):
        global_result.plot(kind="heatmap")


def test_invalid_features_and_target_fail_before_the_backend():
    x, y = make_regression(n_samples=30, n_features=3, random_state=12)
    explainer = gazer(DecisionTreeRegressor(max_depth=2).fit(x, y))
    with pytest.raises(ValueError, match="one value per row"):
        explainer.rsq(x, y[:-1], progress_bar=False)
    with pytest.raises(ValueError, match="requires 3"):
        explainer.loss(x[:, :2], y)
