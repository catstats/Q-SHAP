"""Compare Q-SHAP to both feature orders of each native boosting round."""
import json
import pickle

import numpy as np
import pytest

from qshap import gazer


@pytest.mark.parametrize("width", [1, 2])
def test_xgboost_rounds_match_native_two_feature_coalitions(width, tmp_path):
    xgb = pytest.importorskip("xgboost")
    grid = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    train = np.tile(grid, (20, 1))
    base = 1.25
    model = xgb.XGBRegressor(
        n_estimators=2, num_parallel_tree=width, max_depth=1, learning_rate=.4,
        base_score=base, reg_lambda=0, n_jobs=1, random_state=0,
    ).fit(train, 5 + 3 * train[:, 0] + 2 * train[:, 1])
    if width == 2:
        # XGBoost can fit identical parallel stumps. Put the second stump of
        # each round on the other balanced feature to exercise mixed products.
        path = tmp_path / "parallel-stumps.json"
        model.save_model(path)
        saved = json.loads(path.read_text())
        trees = saved["learner"]["gradient_booster"]["model"]["trees"]
        for first, second in zip(trees[::2], trees[1::2]):
            second["split_indices"][0] = 1 - first["split_indices"][0]
        path.write_text(json.dumps(saved))
        model.load_model(path)
    explainer = gazer(model)

    rows = np.vstack((grid, [np.nan, 1.], [1., np.nan]))
    target = np.array([0., 9., -1., 3., 7., 4.])
    residual = target - base
    expected = np.zeros_like(rows)
    booster = model.get_booster()
    for i in range(booster.num_boosted_rounds()):
        def round_prediction(data):
            data = xgb.DMatrix(data, nthread=1)
            current = booster.predict(data, iteration_range=(0, i + 1), output_margin=True)
            previous = booster.predict(data, iteration_range=(0, i), output_margin=True) if i else base
            return current.astype(np.float64) - previous

        # The background is a balanced Cartesian product. Integrating out one
        # coordinate gives its exact per-round partial prediction.
        empty = (residual - round_prediction(grid).mean())**2
        only = []
        for col in range(2):
            masked = np.tile(grid, (len(rows), 1, 1))
            masked[:, :, col] = rows[:, col, None]
            partial = round_prediction(masked.reshape(-1, 2)).reshape(len(rows), -1).mean(axis=1)
            only.append((residual - partial)**2)
        residual -= round_prediction(rows)
        full = residual**2
        expected[:, 0] += (only[0] - empty + full - only[1]) / 2
        expected[:, 1] += (only[1] - empty + full - only[0]) / 2

    sst = np.sum((target - target.mean())**2)
    for backend in ("cpp", "numba"):
        result = explainer.rsq(rows, target, local=True, backend=backend, progress_bar=False)
        np.testing.assert_allclose(result.loss, expected, atol=2e-5, rtol=1e-6)
        np.testing.assert_allclose(result.rsq, -expected.sum(axis=0) / sst, atol=1e-6)

    if width == 2:
        # Restore a pre-round-offset explainer with the two physical trees
        # reversed within each round. Both representations have the same loss.
        layout = saved["learner"]["gradient_booster"]["model"]
        layout.pop("iteration_indptr", None)
        assert explainer._xgb_round_boundaries(saved) == (0, 2, 4)
        layout["iteration_indptr"] = [0, 4, 4]
        with pytest.raises(ValueError, match="tree boundaries"):
            explainer._xgb_round_boundaries(saved)
        saved["learner"]["learner_model_param"]["num_target"] = "2"
        with pytest.raises(ValueError, match="single-output"):
            explainer._xgb_round_boundaries(saved)

        del explainer.xgb_round_ptr
        explainer.xgb_res = [explainer.xgb_res[j] for j in (1, 0, 3, 2)]
        restored = pickle.loads(pickle.dumps(explainer))
        result = restored.rsq(rows, target, local=True, backend="cpp", progress_bar=False)
        np.testing.assert_allclose(result.loss, expected, atol=2e-5, rtol=1e-6)
