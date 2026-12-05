from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qshap import vis


def _local_result():
    local_rsq = np.asarray(
        [
            [-0.30, -0.10, 0.00],
            [0.05, 0.15, 0.10],
            [-0.05, -0.04, -0.01],
            [0.20, 0.35, 0.25],
            [-0.40, -0.20, -0.10],
            [0.02, 0.03, 0.05],
        ]
    )
    return SimpleNamespace(
        rsq=np.sum(local_rsq, axis=0),
        loss=-10.0 * local_rsq,
        local_rsq=local_rsq,
    )


def test_heatmap_orders_features_and_selects_both_observation_extremes():
    result = _local_result()
    figure = vis.heatmap(
        result,
        feature_names=["first", "second", "third"],
        observation_ids=[f"id_{index}" for index in range(6)],
        n_show=4,
        show=False,
    )
    figure.canvas.draw()

    heatmap_axis, total_axis, colorbar_axis = figure.axes
    assert [tick.get_text() for tick in heatmap_axis.get_xticklabels()] == [
        "third",
        "second",
        "first",
    ]
    assert [tick.get_text() for tick in heatmap_axis.get_yticklabels()] == [
        "id_3",
        "id_1",
        "id_0",
        "id_4",
    ]
    assert [tick.get_text() for tick in total_axis.get_xticklabels()] == ["Total"]
    assert figure._suptitle.get_text() == (
        "Observation-level contributions to the global R² decomposition"
    )
    assert any("%" in tick.get_text() for tick in colorbar_axis.get_yticklabels())

    norm = heatmap_axis.images[0].norm
    assert norm.vmin == -norm.vmax
    np.testing.assert_allclose(
        np.asarray(total_axis.images[0].get_array()).ravel(),
        np.asarray([0.80, 0.30, -0.40, -0.70]),
    )
    plt.close(figure)


def test_heatmap_preserves_explicit_sample_order_and_accepts_ids():
    result = _local_result()
    figure = vis.heatmap(
        result,
        feature_names=["first", "second", "third"],
        observation_ids=[f"id_{index}" for index in range(6)],
        samples=["id_5", "id_2"],
        show=False,
    )

    heatmap_axis = figure.axes[0]
    assert [tick.get_text() for tick in heatmap_axis.get_yticklabels()] == [
        "id_5",
        "id_2",
    ]
    plt.close(figure)


@pytest.mark.parametrize(("as_loss", "columns", "expected"), [
    (False, ["Feature 0", "Feature 2", "Feature 1"], [[-0.5, 0, 2], [1, 0.5, -4]]),
    (True, ["Feature 1", "Feature 0", "Feature 2"], [[2, -0.5, 0], [-4, 1, 0.5]]),
])
def test_heatmap_derives_feature_order_from_signed_column_totals(as_loss, columns, expected):
    # Columns 0 and 2 tie. Best loss reductions rank first for raw loss.
    matrix = np.array([[1, -4, 0.5], [-0.5, 2, 0]])
    result = {"loss": matrix} if as_loss else matrix
    quantity = None if as_loss else "local_rsq"
    figure = vis.heatmap(result, quantity=quantity, samples=[1, 0, 1], show=False)
    try:
        heatmap, totals, _ = figure.axes
        assert [t.get_text() for t in heatmap.get_xticklabels()] == columns
        assert [t.get_text() for t in heatmap.get_yticklabels()] == ["1", "0"]
        np.testing.assert_allclose(heatmap.images[0].get_array(), expected)
        np.testing.assert_allclose(totals.images[0].get_array().ravel(), [1.5, -2.5])
    finally:
        plt.close(figure)


def test_zero_heatmap_exports_with_neutral_color(monkeypatch, tmp_path):
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    output = tmp_path / "zero"
    figure = vis.heatmap({"local_rsq": np.zeros((2, 2))}, save_name=str(output))
    try:
        heatmap, totals, _ = figure.axes
        for axis in (heatmap, totals):
            image = axis.images[0]
            assert image.norm(0) == 0.5
            assert image.norm.vmin < 0 < image.norm.vmax
            assert np.all(image.get_array() == 0)
        assert shown == [figure]
        assert output.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
    finally:
        plt.close(figure)


@pytest.mark.parametrize(("options", "error"), [
    ({"feature_names": ["one"]}, "feature_names"),
    ({"observation_ids": ["one"]}, "observation_ids"),
    ({"global_importance": [1]}, "global_importance"),
    ({"quantity": "other"}, "quantity"),
    ({"n_show": 0}, "n_show"),
    ({"samples": []}, "at least one"),
    ({"samples": [2]}, "invalid observation index"),
    ({"samples": ["missing"]}, "Unknown observation ID"),
    ({"samples": ["same"], "observation_ids": ["same", "same"]}, "unique"),
])
def test_heatmap_rejects_inconsistent_labels_and_selections(options, error):
    with pytest.raises(ValueError, match=error):
        vis.heatmap(np.ones((2, 2)), show=False, **options)


@pytest.mark.parametrize(("result", "options", "error"), [
    (np.array([1, 2]), {}, "two-dimensional"),
    (np.empty((0, 2)), {}, "at least one observation"),
    ({"loss": np.ones((2, 2))}, {"quantity": "local_rsq"}, "does not contain"),
])
def test_heatmap_requires_a_nonempty_matrix_for_requested_quantity(result, options, error):
    with pytest.raises(ValueError, match=error):
        vis.heatmap(result, show=False, **options)
