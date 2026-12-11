"""
Standard errors of the values of segments (`se`): from the standard
deviations of reconstructed samples (``<channel>_sd``), carried through the
methods, and used in averages, plots and the baseline correction.
"""
import os
import tempfile

import numpy as np
import numpy.ma as ma
import pytest

import pypillometry as pp
from pypillometry import state
from pypillometry.segmented import SegmentedEyeData, concat_segments


def eyedata(sd=True, fs=100, n=1000):
    """EyeData with a left pupil, its standard deviation (0 except in a
    "reconstructed" stretch in the second segment) and four events."""
    rng = np.random.default_rng(0)
    pupil = 500 + rng.normal(0, 5, n)
    d = pp.EyeData(sampling_rate=fs, event_onsets=[1000, 3000, 5000, 7000],
                   event_labels=["a", "a", "b", "b"], left_pupil=pupil,
                   left_x=np.full(n, 100.), left_y=np.full(n, 100.))
    if sd:
        s = np.zeros(n)
        s[310:330] = 20.
        d["left_pupil_sd"] = s
    return d


def segments(d=None, **kw):
    d = eyedata() if d is None else d
    return d.get_segments(d.get_epochs("", window=(-100, 500), units="ms"), **kw)


class TestData:

    def test_from_eyedata(self):
        seg = segments()
        # the standard deviation is not a channel, but the se of the pupil
        assert seg.channels == ["left_x", "left_y", "left_pupil"]
        assert list(seg.se) == ["left_pupil"]
        err = seg.se["left_pupil"]
        assert err.shape == seg["left_pupil"].shape
        # segment 2 starts at 3000 - 100 ms = sample 290: 310..329 -> 20..39
        assert (err[20:40, 1] == 20).all() and err.sum() == 20 * 20
        # asked for explicitly: a channel
        seg = segments(channels=["left_pupil", "left_pupil_sd"])
        assert seg.channels == ["left_pupil", "left_pupil_sd"]
        # without the variable: no se, as before
        assert segments(eyedata(sd=False)).se == {}

    def test_outside_the_data_and_nan(self):
        d = eyedata()
        d.data["left_pupil_sd"][300] = np.nan
        seg = d.get_segments(d.get_epochs("", window=(-1500, 500), units="ms"))
        assert np.isfinite(seg.se["left_pupil"]).all()        # NaN counts as 0

    def test_validation(self):
        tx = np.arange(3.)
        x = np.ones((3, 2))
        with pytest.raises(ValueError, match="shape"):
            SegmentedEyeData("s", tx, {"left_pupil": x}, se={"left_pupil": np.ones((3, 3))})
        with pytest.raises(ValueError, match="negative"):
            SegmentedEyeData("s", tx, {"left_pupil": x}, se={"left_pupil": -x})
        with pytest.raises(KeyError):
            SegmentedEyeData("s", tx, {"left_pupil": x}, se={"right_pupil": x})
        seg = SegmentedEyeData("s", tx, {"left_pupil": x})
        seg.set_se("left_pupil", x)
        assert "left_pupil" in seg.se
        seg.set_se("left_pupil", None)
        assert seg.se == {}

    def test_carried_through(self):
        seg = segments()
        kept = seg.keep(np.array([False, True, True, False]))
        assert kept.se["left_pupil"].shape == (60, 2)
        np.testing.assert_array_equal(kept.se["left_pupil"], seg.se["left_pupil"][:, 1:3])
        assert seg.keep(np.asarray(seg.epochs.labels) == "a").se["left_pupil"].shape == (60, 2)
        assert seg.select_channels(["left_x", "left_y"]).se == {}
        assert list(seg.drop_channels("left_x", "left_y").se) == ["left_pupil"]
        # replacing the values keeps the se
        seg["left_pupil"] = seg["left_pupil"] * 2
        assert "left_pupil" in seg.se

    def test_concat(self):
        seg, plain = segments(), segments(eyedata(sd=False))
        both = concat_segments({"s1": seg, "s2": plain})
        err = both.se["left_pupil"]
        assert err.shape == (60, 8)
        np.testing.assert_array_equal(err[:, :4], seg.se["left_pupil"])
        assert (err[:, 4:] == 0).all()                        # none: 0
        assert concat_segments({"s1": plain, "s2": plain}).se == {}

    def test_io(self):
        seg = segments()
        with tempfile.TemporaryDirectory() as tmp:
            for ext in (".pypil", ".h5"):
                fname = os.path.join(tmp, "seg" + ext)
                seg.write_file(fname)
                loaded = SegmentedEyeData.from_file(fname)
                np.testing.assert_array_equal(loaded.se["left_pupil"], seg.se["left_pupil"])

    def test_older_states_have_no_se(self):
        st = state.to_state(segments())
        st["format_version"] = 4
        del st["se"]
        assert state.from_state(st).se == {}


class TestMeanSE:
    """_mean_se(): mean and its standard error with uncertain values"""

    def test_without_errors_mean_and_sem(self):
        import scipy.stats
        from pypillometry.segmented import _mean_se
        rng = np.random.default_rng(1)
        x = ma.masked_array(rng.normal(size=(50, 8)), mask=rng.random((50, 8)) < 0.2)
        for weighting in ("precision", "equal"):
            m, e = _mean_se(x, np.zeros(x.shape), weighting)
            np.testing.assert_allclose(m, x.mean(axis=1))
            np.testing.assert_allclose(e, scipy.stats.mstats.sem(x, axis=1))

    def test_formulas(self):
        from pypillometry.segmented import _mean_se
        x = ma.masked_array([[1., 2., 3., 10.]])
        se = np.array([[0., 0., 0., 3.]])
        tau2 = np.var([1, 2, 3], ddof=1)            # of the values known exactly
        m, e = _mean_se(x, se)                      # equal weights (default)
        assert m[0] == pytest.approx(x.mean())
        assert e[0] == pytest.approx(np.sqrt(np.sum(tau2 + se[0] ** 2)) / 4)
        w = 1 / (tau2 + se[0] ** 2)
        m, e = _mean_se(x, se, "precision")
        assert m[0] == pytest.approx(np.sum(w * x[0]) / w.sum())
        assert e[0] == pytest.approx(np.sqrt(1 / w.sum()))
        assert m[0] < x.mean()                      # the uncertain value counts less

    def test_no_exact_values(self):
        """all values uncertain (e.g., averages): tau² is the variance minus
        the mean se², so that the equal-weight se is the SEM"""
        import scipy.stats
        from pypillometry.segmented import _mean_se
        rng = np.random.default_rng(4)
        x = ma.masked_array(rng.normal(0, 3, (20, 6)))
        se = np.full(x.shape, 0.5)
        m, e = _mean_se(x, se)
        np.testing.assert_allclose(e, scipy.stats.mstats.sem(x, axis=1))

    def test_edge_cases(self):
        from pypillometry.segmented import _mean_se
        x = ma.masked_array([[1., 2.], [5., 0.], [3., 3.], [0., 0.]],
                            mask=[[0, 0], [0, 1], [0, 0], [1, 1]])
        se = np.array([[0., 1.], [2., 0.], [0., 0.], [0., 0.]])
        for weighting in ("equal", "precision"):
            m, e = _mean_se(x, se, weighting)
            assert m[1] == 5 and e[1] == 2          # one value: its own error
            assert np.isnan(_mean_se(x[:1, :1], np.zeros((1, 1)), weighting)[1][0])
            assert m[2] == 3 and e[2] == 0          # no spread, no error
            assert m.mask[3] and not m.mask[:3].any()   # no value: masked
        with pytest.raises(ValueError, match="weighting"):
            _mean_se(x, se, "median")

    def test_coverage(self):
        """95 % intervals of the mean of the trials cover the true mean
        (each time point is one simulation): the trials vary around the
        mean, some values have an error of known size"""
        from pypillometry.segmented import _mean_se
        rng = np.random.default_rng(2)
        T, n = 4000, 20
        se = np.where(rng.random((T, n)) < 0.3, rng.uniform(0.5, 3, (T, n)), 0.)
        x = ma.masked_array(rng.normal(0, 1, (T, n)) + rng.normal(0, 1, (T, n)) * se)
        for weighting in ("equal", "precision"):
            m, e = _mean_se(x, se, weighting)
            assert 0.92 <= np.mean(np.abs(m) < 1.96 * e) <= 0.98, weighting
        # precision weights: a smaller error of the mean
        m_eq, _ = _mean_se(x, se, "equal")
        m_pr, _ = _mean_se(x, se, "precision")
        assert np.sqrt(np.mean(m_pr ** 2)) < np.sqrt(np.mean(m_eq ** 2))


class TestAverage:

    def data(self):
        """Six trials, the last two with large uncertain deviations."""
        tx = np.arange(5.)
        rng = np.random.default_rng(3)
        x = rng.normal(0, 1, (5, 6))
        x[:, 4:] += 8
        se = np.zeros((5, 6))
        se[:, 4:] = 10.
        ep = pp.Epochs(np.arange(6) * 1000., (0, 5), labels=["a"] * 6,
                       meta={"cond": np.array(["x", "y"] * 3)})
        return SegmentedEyeData("s", tx, {"left_pupil": x, "left_x": x.copy()},
                                epochs=ep, sampling_rate=1000., se={"left_pupil": se})

    def test_without_se_as_before(self):
        seg = self.data()
        avg = seg.average()
        np.testing.assert_allclose(avg["left_x"][:, 0], seg["left_x"].mean(axis=1))
        assert "left_x" not in avg.se

    def test_equal_and_precision(self):
        from pypillometry.segmented import _mean_se
        seg = self.data()
        avg = seg.average()                          # equal weights: the mean
        np.testing.assert_allclose(avg["left_pupil"][:, 0], seg["left_pupil"].mean(axis=1))
        _, e = _mean_se(seg["left_pupil"], seg.se["left_pupil"])
        np.testing.assert_allclose(avg.se["left_pupil"][:, 0], e)
        pr = seg.average(weighting="precision")
        m, e = _mean_se(seg["left_pupil"], seg.se["left_pupil"], "precision")
        np.testing.assert_allclose(pr["left_pupil"][:, 0], m)
        np.testing.assert_allclose(pr.se["left_pupil"][:, 0], e)
        # the uncertain trials count less
        assert (np.abs(pr["left_pupil"][:, 0]) < np.abs(avg["left_pupil"][:, 0])).all()
        with pytest.raises(ValueError, match="weighting"):
            seg.average(weighting="none")

    def test_groups_and_averages_of_averages(self):
        import scipy.stats
        seg = self.data()
        avg = seg.average(by="cond")
        assert avg.se["left_pupil"].shape == (5, 2)
        top = avg.average()
        np.testing.assert_allclose(top["left_pupil"][:, 0], avg["left_pupil"].mean(axis=1))
        # the spread of the averages contains their uncertainty: the SEM,
        # unless they vary less than their se (then sqrt(mean se² / k))
        x, se = avg["left_pupil"], avg.se["left_pupil"]
        sem = np.asarray(scipy.stats.mstats.sem(x, axis=1))
        floor = np.sqrt(np.mean(se ** 2, axis=1) / 2)
        np.testing.assert_allclose(top.se["left_pupil"][:, 0], np.maximum(sem, floor))

    def test_single_trial_group(self):
        seg = self.data().keep(np.array([1, 0, 0, 0, 0, 0], bool))
        avg = seg.average()
        np.testing.assert_allclose(avg["left_pupil"][:, 0], seg["left_pupil"][:, 0])
        assert np.isfinite(avg.se["left_pupil"]).all()

    def test_other_meanfct(self):
        seg = self.data()
        avg = seg.average(meanfct=np.ma.median, weighting="precision")
        np.testing.assert_allclose(avg["left_pupil"][:, 0],
                                   np.ma.median(seg["left_pupil"], axis=1))
        assert "left_pupil" not in avg.se   # the se is that of the mean

    def test_group_segments(self):
        seg = self.data()
        group = pp.group_segments({"s1": seg, "s2": seg})
        assert group.se["left_pupil"].shape == (5, 2)
        assert "left_x" not in group.se


class TestPlot:

    def test_ribbon_and_weighting(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from pypillometry.segmented import _mean_se
        seg = TestAverage().data()
        x, se = seg["left_pupil"], seg.se["left_pupil"]
        ax = seg.pupil.plot(show_missing=False)
        np.testing.assert_allclose(ax.get_lines()[0].get_ydata(), x.mean(axis=1))
        _, e = _mean_se(x, se)
        top = ax.collections[0].get_paths()[0].vertices[:, 1].max()
        assert top == pytest.approx((x.mean(axis=1) + e).max())
        plt.figure()
        ax = seg.pupil.plot(weighting="precision")
        m, _ = _mean_se(x, se, "precision")
        np.testing.assert_allclose(ax.get_lines()[0].get_ydata(), m)
        # other functions: as before
        plt.figure()
        ax = seg.pupil.plot(meanfct=np.ma.median, varfct=None)
        np.testing.assert_allclose(ax.get_lines()[0].get_ydata(), np.ma.median(x, axis=1))
        plt.close("all")


class TestBaselineCorrection:

    def data(self):
        tx = np.arange(6.)
        x = np.array([[10., 20.], [10., 20.], [12., 30.], [14., 40.], [16., 50.], [18., 60.]])
        se = np.zeros((6, 2))
        se[0:2, 1] = 2.               # an uncertain baseline in segment 2
        se[4, 0] = 1.
        return SegmentedEyeData("s", tx, {"left_pupil": x, "left_x": x.copy()},
                                sampling_rate=1000., se={"left_pupil": se})

    def test_subtract(self):
        seg = self.data().pupil.baseline_correct((0, 2), inplace=False)
        err = seg.se["left_pupil"]
        # segment 1: exact baseline, the se of the values stays
        np.testing.assert_allclose(err[:, 0], [0, 0, 0, 0, 1, 0])
        # segment 2: the mean se of the baseline window (2), with the se of
        # the values (taken as independent: conservative in the window)
        np.testing.assert_allclose(err[:, 1], [np.sqrt(8), np.sqrt(8), 2, 2, 2, 2])
        np.testing.assert_allclose(seg["left_pupil"][:, 1], [0, 0, 10, 20, 30, 40])
        assert "left_x" not in seg.se

    def test_divide_and_percent(self):
        seg = self.data()
        div = seg.pupil.baseline_correct((0, 2), method="divide", inplace=False)
        # x / b with b = 20 (se 2): sqrt(se_x² + (x/b)² se_b²) / b
        x, se_x = seg["left_pupil"][:, 1], seg.se["left_pupil"][:, 1]
        np.testing.assert_allclose(div.se["left_pupil"][:, 1],
                                   np.sqrt(se_x ** 2 + (x / 20) ** 2 * 4) / 20)
        np.testing.assert_allclose(div.se["left_pupil"][:, 0], [0, 0, 0, 0, 0.1, 0])
        pct = seg.pupil.baseline_correct((0, 2), method="percent", inplace=False)
        np.testing.assert_allclose(pct.se["left_pupil"], 100 * div.se["left_pupil"])

    def test_single_point_and_without_se(self):
        seg = self.data().pupil.baseline_correct(1, inplace=False)
        expected = np.sqrt(self.data().se["left_pupil"][:, 1] ** 2 + 4)
        expected[1] = 0.   # the baseline itself: x - x is exact
        np.testing.assert_allclose(seg.se["left_pupil"][:, 1], expected)
        div = self.data().pupil.baseline_correct(1, method="divide", inplace=False)
        assert div.se["left_pupil"][1, 1] == 0 and div["left_pupil"][1, 1] == 1
        plain = segments(eyedata(sd=False)).pupil.baseline_correct((-100, 0), inplace=False)
        assert plain.se == {}


def test_average_of_one_trial_keeps_its_se():
    seg = SegmentedEyeData("s", np.arange(3.), {"left_pupil": np.zeros((3, 1))},
                           sampling_rate=1000., se={"left_pupil": np.full((3, 1), 2.)})
    np.testing.assert_allclose(seg.average().se["left_pupil"], 2.)



def test_warning_for_sd_left_behind():
    msgs = []
    sink = pp.logger.add(lambda m: msgs.append(str(m)), level="WARNING")
    try:
        d = eyedata()
        d.scale("pupil", inplace=False)
        assert any("left_pupil_sd are not scaled" in m for m in msgs)
        d.rename_variable("pupil", "size", inplace=False)
        assert any("left_pupil_sd are not renamed" in m for m in msgs)
        n = len(msgs)
        d.rename_eye("left", "both", inplace=False)    # the sd is renamed too
        assert len(msgs) == n
    finally:
        pp.logger.remove(sink)
