import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qshap import vis


def test_elbow_returns_indices_and_plots_signed_contributions(monkeypatch):
    figures = []
    monkeypatch.setattr(plt, "show", lambda: figures.append(plt.gcf()))
    indices = vis.elbow(np.array([-0.3, 0.4, -0.1, 0.2]), max_comp=3)

    np.testing.assert_array_equal(indices, [1, 3, 2])
    curve, = figures[0].axes[0].lines
    np.testing.assert_array_equal(curve.get_xdata(), [1, 2, 3])
    np.testing.assert_allclose(curve.get_ydata(), [0.4, 0.2, -0.1])


def test_cumu_sums_signed_values_and_marks_full_model_total(monkeypatch, tmp_path):
    figures = []
    monkeypatch.setattr(plt, "show", lambda: figures.append(plt.gcf()))
    values = np.array([-0.3, 0.4, -0.1, 0.2])
    vis.cumu(values, max_comp=3, save_name=str(tmp_path / "cumulative"))

    total, curve = figures[0].axes[0].lines
    np.testing.assert_allclose(total.get_ydata(), [0.2, 0.2])
    np.testing.assert_array_equal(curve.get_xdata(), [1, 2, 3])
    np.testing.assert_allclose(curve.get_ydata(), [0.4, 0.6, 0.5])
    assert (tmp_path / "cumulative.pdf").read_bytes().startswith(b"%PDF-")


@pytest.mark.parametrize("plot", [vis.rsq, vis.elbow, vis.cumu])
def test_displaying_chart_preserves_callers_figure(monkeypatch, plot):
    original, axis = plt.subplots()
    try:
        monkeypatch.setattr(plt, "show", lambda: None)
        plot(np.array([0.2, -0.1]))
        assert plt.fignum_exists(original.number)
        assert not axis.has_data()
    finally:
        plt.close(original)
