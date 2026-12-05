"""Run the same fitted tree and four-coalition reference table as the R package."""
from pathlib import Path

import numpy as np
import pytest

from qshap import gazer
from qshap._backend import cpp_available
from qshap.qshap import T2
from qshap.utils import summarize_tree


def shapley(values):
    """Average the marginal contributions over the two possible feature orders."""
    empty, only_a, only_b, full = values.T
    return np.column_stack(((only_a - empty + full - only_b) / 2,
                            (only_b - empty + full - only_a) / 2))


@pytest.mark.parametrize("backend", ["cpp", "numba"])
def test_two_feature_loss_matches_all_coalitions(backend):
    xgb = pytest.importorskip("xgboost")
    if backend == "cpp" and not cpp_available():
        pytest.skip("requires the compiled Q-SHAP backend")

    fixtures = Path(__file__).parent / "fixtures"
    model = xgb.XGBRegressor(n_jobs=1)
    model.load_model(fixtures / "xgb-two-features.json")
    cases = np.genfromtxt(fixtures / "xgb-two-features.tsv", names=True, delimiter="\t",
                          missing_values="NA", filling_values=np.nan)
    rows = np.column_stack((cases["a"], cases["b"]))
    target = cases["y"]
    # The training background is this product distribution. The duplicated
    # level of b has twice the mass. A hidden coordinate is averaged over it.
    grid = np.array([(a, b) for a in (-2., 0., 2., np.nan) for b in (-1., 1., 1., np.nan)])
    coalitions = [("empty", ()), ("only_a", (0,)), ("only_b", (1,)), ("full", (0, 1))]
    for name, visible in coalitions:
        masked = np.tile(grid, (len(rows), 1, 1))
        for col in visible:
            masked[:, :, col] = rows[:, col, None]
        preds = model.predict(masked.reshape(-1, 2), output_margin=True)
        np.testing.assert_array_equal(preds.reshape(len(rows), len(grid)).mean(axis=1), cases[name])

    scores = np.column_stack([cases[name] for name, _ in coalitions])
    base = 0.5  # Initial prediction stored in this fitted model.
    exact_loss = shapley((target[:, None] - scores)**2)
    explainer = gazer(model)
    quadratic = T2(rows, summarize_tree(explainer.xgb_res[0]), explainer.store_v_invc,
                   explainer.store_z, backend=backend)
    np.testing.assert_allclose(quadratic, shapley((scores - base)**2), rtol=0, atol=1e-11)

    # XGBoost returns first-order contributions in single precision. Bound that
    # error by one float32 spacing at the fixture's score scale and propagate
    # the measured error through the linear term of the squared loss.
    native = model.get_booster().predict(xgb.DMatrix(rows, nthread=1), pred_contribs=True)
    first_error = native[:, :-1].astype(np.float64) - shapley(scores)
    spacing = np.spacing(np.float32(np.max(np.abs(scores))))
    np.testing.assert_allclose(first_error, 0, rtol=0, atol=spacing)
    loss_delta = -2 * (target[:, None] - base) * first_error
    expected_local = -(exact_loss + loss_delta) / np.sum((target - target.mean())**2)

    result = explainer.rsq(rows, target, local=True, progress_bar=False, backend=backend)
    np.testing.assert_allclose(result.loss - exact_loss, loss_delta, rtol=0, atol=1e-9)
    np.testing.assert_allclose(result.local_rsq, expected_local, rtol=0, atol=1e-11)
    np.testing.assert_allclose(result.rsq, expected_local.sum(axis=0), rtol=0, atol=1e-11)
    global_only = explainer.rsq(rows, target, progress_bar=False, backend=backend)
    np.testing.assert_allclose(global_only, expected_local.sum(axis=0), rtol=0, atol=1e-11)
