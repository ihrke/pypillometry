"""Uncertainty bands (V with V_lower and V_upper) in plot_timeseries() and
plot_pupil()."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import pypillometry as pp
from matplotlib.collections import PolyCollection


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def data(store_as="pupilsmooth"):
    n = 1000
    rng = np.random.default_rng(0)
    d = pp.EyeData(left_pupil=1000 + rng.normal(0, 5, n),
                   right_pupil=900 + rng.normal(0, 5, n), sampling_rate=100)
    est = np.full(n, 1000.0)
    lower, upper = est - 10, est + 10
    lower[400:500], upper[400:500] = -1e4, 1e4          # a wide band in a gap
    d["left_" + store_as] = est
    d["left_" + store_as + "_lower"] = lower
    d["left_" + store_as + "_upper"] = upper
    return d


def bands(ax):
    return [c for c in ax.collections if isinstance(c, PolyCollection)]


def test_helpers():
    from pypillometry.plot._bands import band_keys, without_band_variables
    d = data()
    assert band_keys(d.data, "left_pupilsmooth") == ("left_pupilsmooth_lower",
                                                     "left_pupilsmooth_upper")
    assert band_keys(d.data, "left_pupil") is None
    assert without_band_variables(["pupil", "pupilsmooth", "pupilsmooth_lower",
                                   "pupilsmooth_upper"]) == ["pupil", "pupilsmooth"]
    # the limits alone are plotted as variables
    assert without_band_variables(["pupilsmooth_lower"]) == ["pupilsmooth_lower"]


def test_plot_timeseries():
    d = data()
    fig = d.plot.plot_timeseries(show_mask_highlight=False, show_onsets="none")
    assert [ax.get_title() for ax in fig.axes] == ["pupil", "pupilsmooth"]
    pupil_ax, smooth_ax = fig.axes
    assert not bands(pupil_ax) and len(bands(smooth_ax)) == 1
    # light, in the color of its line, not in the legend
    band, line = bands(smooth_ax)[0], smooth_ax.get_lines()[0]
    assert band.get_alpha() < 0.5
    assert np.allclose(band.get_facecolor()[0][:3], matplotlib.colors.to_rgb(line.get_color()))
    assert [t.get_text() for t in smooth_ax.get_legend().get_texts()] == ["left_pupilsmooth"]
    # the limits of the axes come from the lines, not from the band
    assert smooth_ax.get_ylim()[1] < 1e3 + 100
    # without bands: the limits on their own
    fig = d.plot.plot_timeseries(show_bands=False)
    assert [ax.get_title() for ax in fig.axes] == ["pupil", "pupilsmooth", "pupilsmooth_lower",
                                                   "pupilsmooth_upper"]
    assert not any(bands(ax) for ax in fig.axes)
    # asked for explicitly together with the variable: still the band
    fig = d.plot.plot_timeseries(variables=["pupilsmooth", "pupilsmooth_lower"])
    assert [ax.get_title() for ax in fig.axes] == ["pupilsmooth"]


def test_plot_pupil():
    d = data(store_as="pupil")
    ax = d.plot.plot_pupil(show_blinks=False, show_events=False)
    assert len(bands(ax)) == 1                  # only the left eye has one
    assert ax.get_ylim()[1] < 1e3 + 100
    plt.figure()
    ax = d.plot.plot_pupil(show_bands=False, show_events=False)
    assert not bands(ax)
