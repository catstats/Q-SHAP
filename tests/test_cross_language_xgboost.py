"""Run the same fitted tree and four-coalition reference table as the R package."""
from pathlib import Path

import numpy as np
import pytest

from qshap import gazer
from qshap._backend import cpp_available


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

    # Average each feature's change in squared loss over the two feature orders.
    empty, only_a, only_b, full = [(target - cases[name])**2 for name, _ in coalitions]
    expected = np.column_stack(((only_a - empty + full - only_b) / 2,
                                (only_b - empty + full - only_a) / 2))
    expected_local = -expected / np.sum((target - target.mean())**2)

    explainer = gazer(model)
    result = explainer.rsq(rows, target, local=True, progress_bar=False, backend=backend)
    np.testing.assert_allclose(result.loss, expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(result.local_rsq, expected_local, rtol=0, atol=1e-11)
    np.testing.assert_allclose(result.rsq, expected_local.sum(axis=0), rtol=0, atol=1e-11)
    global_only = explainer.rsq(rows, target, progress_bar=False, backend=backend)
    np.testing.assert_allclose(global_only, expected_local.sum(axis=0), rtol=0, atol=1e-11)
