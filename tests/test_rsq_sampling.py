import numpy as np
import pytest
from sklearn.tree import DecisionTreeRegressor

from qshap import gazer
from qshap.boosting_importance import fast_catboost_qshap_r2


@pytest.fixture
def evaluated_tree():
    x = np.random.default_rng(5).normal(size=(30, 3))
    y = x[:, 0] - 2 * x[:, 1]
    model = DecisionTreeRegressor(max_depth=2, random_state=11).fit(x, y)
    return gazer(model), x, y


@pytest.mark.parametrize("options", [{"nsample": 6}, {"nfrac": 0.2}, {"nsample": 6, "nfrac": 0.9}])
def test_sampling_matches_explicit_seeded_rows(evaluated_tree, options):
    explainer, x, y = evaluated_tree
    rows = np.random.RandomState(17).choice(len(x), 6, replace=False)
    expected = explainer.rsq(x[rows], y[rows], local=True)
    actual = explainer.rsq(x, y, local=True, random_state=17, **options)

    for field in ("rsq", "loss", "local_rsq"):
        np.testing.assert_allclose(getattr(actual, field), getattr(expected, field))
    np.testing.assert_allclose(actual.local_rsq.sum(axis=0), actual.rsq)


def test_subsampling_preserves_caller_random_state(evaluated_tree):
    explainer, x, y = evaluated_tree
    before = np.random.get_state()
    try:
        explainer.rsq(x, y, nsample=6, random_state=1)
        after = np.random.get_state()
        np.testing.assert_equal(after, before)
    finally:
        np.random.set_state(before)


@pytest.mark.parametrize(("options", "error", "message"), [
    ({"nsample": 1}, ValueError, "at least two"),
    ({"nsample": 30}, ValueError, "fewer than all"),
    ({"nsample": True}, TypeError, "integer"),
    ({"nsample": 3.5}, TypeError, "integer"),
    ({"nfrac": 0.01}, ValueError, "at least two"),
    ({"nfrac": 0.05}, ValueError, "at least two"),
    ({"nfrac": 1.0}, ValueError, "between 0 and 1"),
])
def test_invalid_sample_size(evaluated_tree, options, error, message):
    explainer, x, y = evaluated_tree
    with pytest.raises(error, match=message):
        explainer.rsq(x, y, **options)


def test_validate_response_before_sampling(evaluated_tree):
    explainer, x, y = evaluated_tree
    with pytest.raises(ValueError, match="one value per row"):
        explainer.rsq(x, np.append(y, 99), nsample=6)


def test_zero_variance_after_sampling(evaluated_tree):
    explainer, x, y = evaluated_tree
    rows = np.random.RandomState(17).choice(len(x), 6, replace=False)
    y[rows] = 0.1
    with pytest.raises(ValueError, match="zero variance"):
        explainer.rsq(x, y, nsample=6, random_state=17)


@pytest.mark.parametrize("local", [True, False])
def test_constant_decimal_response(evaluated_tree, local):
    explainer, x, _ = evaluated_tree
    with pytest.raises(ValueError, match="zero variance"):
        explainer.rsq(x, np.full(len(x), 0.1), local=local)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nonfinite_response(evaluated_tree, value):
    explainer, x, y = evaluated_tree
    y[0] = value
    with pytest.raises(ValueError, match="finite response"):
        explainer.rsq(x, y)


def test_symmetric_catboost_rejects_constant_decimal_response(evaluated_tree):
    cb = pytest.importorskip("catboost")
    _, x, y = evaluated_tree
    model = cb.CatBoostRegressor(iterations=2, depth=2, verbose=False,
                                 thread_count=1, allow_writing_files=False).fit(x, y)
    explainer = gazer(model)
    constant = np.full(len(x), 0.1)
    with pytest.raises(ValueError, match="zero variance"):
        explainer.rsq(x, constant)
    with pytest.raises(ValueError, match="zero variance"):
        fast_catboost_qshap_r2(explainer, x, constant)


def test_sampled_dataframe_preserves_rows_and_feature_names():
    pd = pytest.importorskip("pandas")
    xgb = pytest.importorskip("xgboost")
    rng = np.random.default_rng(2)
    index = np.arange(130, 100, -1)
    x = pd.DataFrame(rng.normal(size=(30, 3)), index=index, columns=["a", "b", "c"])
    y = 2 * x["a"] - x["c"]
    model = xgb.XGBRegressor(n_estimators=2, max_depth=2, n_jobs=1).fit(x, y)
    explainer = gazer(model)
    rows = np.random.RandomState(17).choice(len(x), 6, replace=False)
    expected = explainer.rsq(x.iloc[rows], y.iloc[rows], local=True, progress_bar=False)
    actual = explainer.rsq(x, y, local=True, nsample=6, random_state=17, progress_bar=False)
    for field in ("rsq", "loss", "local_rsq"):
        np.testing.assert_allclose(getattr(actual, field), getattr(expected, field))
    with pytest.raises(ValueError, match="feature_names mismatch"):
        explainer.rsq(x[["b", "a", "c"]], y, nsample=6, progress_bar=False)


def test_rsq_rejects_an_unrepresentable_response_sum_of_squares(evaluated_tree):
    explainer, x, _ = evaluated_tree
    y = np.resize(np.array([-1e308, 1e308]), len(x))
    with pytest.raises(ValueError, match="finite, positive response sum of squares"):
        explainer.rsq(x, y, progress_bar=False)
    with pytest.raises(ValueError, match="at least two response"):
        explainer.rsq(x[:1], y[:1], progress_bar=False)
