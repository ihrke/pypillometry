"""Reference lines and the comparison of a recording with them (for the
datasets: see test_datasets.py)"""
import numpy as np
import pytest

import pypillometry as pp
from pypillometry.viewer._reference import ReferenceLine, _check_lines


def make(pupil, **kwargs):
    return pp.EyeData(sampling_rate=100, left_pupil=pupil, name="x", inplace=False, **kwargs)


def line(x, y, **kwargs):
    return ReferenceLine(x, y, eye="left", **kwargs)


class TestReferenceLine:
    def test_values(self):
        ln = line([100, 200, 400], [1, 2, 0])
        assert (ln.start, ln.end, ln.channel) == (100, 400, "left_pupil")
        np.testing.assert_allclose(ln.values([150, 300, 400]), [1.5, 1, 0])
        assert np.isnan(ln.values([99, 401])).all()

    @pytest.mark.parametrize("x, y", [([1], [1]), ([1, 2], [1]), ([2, 1], [1, 1]),
                                      ([1, 1], [1, 2]), ([1, np.nan], [1, 1])])
    def test_errors(self, x, y):
        with pytest.raises(ValueError):
            line(x, y)


class TestCheckLines:
    def test_deviation(self):
        pupil = np.full(500, 1000.)
        pupil[200:300] = 900.
        d = make(pupil)
        df = _check_lines(d, [line([0, 1000], [1000, 1000], note="n", label="l"),
                            line([2100, 2800], [1000, 1000])])
        assert list(df.status) == ["ok", "off"]
        np.testing.assert_allclose(df.deviation, [0, 10])
        np.testing.assert_allclose(df.max_deviation, [0, 10])
        assert (df.missing == 0).all()
        assert df.loc[0, ["note", "label", "eye", "variable"]].tolist() \
            == ["n", "l", "left", "pupil"]
        assert _check_lines(d, [line([2100, 2800], [1000, 1000])], threshold=11).status[0] == "ok"

    def test_noise_does_not_count(self):
        # alternating +-10 %
        d = make(1000. + 100 * (-1.) ** np.arange(500))
        ln = [line([1000, 3000], [1000, 1000])]
        assert _check_lines(d, ln, smooth=100).status[0] == "ok"
        assert _check_lines(d, ln, smooth=0).status[0] == "off"

    def test_missing(self):
        pupil = np.full(500, 1000.)
        pupil[200:250] = np.nan
        d = make(pupil)
        ln = line([1500, 3495], [1000, 1000])
        df = _check_lines(d, [ln])
        assert df.status[0] == "not interpolated" and df.missing[0] == 25
        # masked samples are missing too, interpolated ones are not
        d = make(np.full(500, 1000.)).mask_intervals([(2000, 2100)])
        assert _check_lines(d, [ln]).status[0] == "not interpolated"
        d = d.interpolate_intervals(pp.Intervals([(1900, 2200)], "ms"), variables="pupil")
        assert _check_lines(d, [ln]).deviation[0] == pytest.approx(0)
        # a large deviation elsewhere comes first; nothing there at all
        assert _check_lines(make(pupil), [line([1500, 3495], [500, 500])]).status[0] == "off"
        df = _check_lines(make(pupil), [line([2100, 2300], [1000, 1000])])
        assert df.status[0] == "not interpolated" and np.isnan(df.deviation[0])

    def test_sd_is_tolerated(self):
        d = make(np.full(500, 900.))
        ln = [line([1000, 2000], [1000, 1000])]
        assert _check_lines(d, ln).deviation[0] == pytest.approx(10)
        for sd, n_sd, expected in ((0, 2, 10), (20, 2, 6), (80, 2, 0), (80, 0, 10),
                                   (np.nan, 2, 10)):
            d["left", "pupil_sd"] = np.full(500, float(sd))
            df = _check_lines(d, ln, n_sd=n_sd)
            assert df.deviation[0] == pytest.approx(expected)
            assert df.status[0] == ("ok" if expected < 5 else "off")

    def test_left_out(self):
        d = make(np.full(500, 1000.))
        lines = [line([9000, 9900], [1, 1]), ReferenceLine([0, 100], [1, 1], eye="right"),
                 line([0, 100], [1000, 1000])]
        df = _check_lines(d, lines)
        assert list(df.index) == [2]
        assert list(_check_lines(d, []).columns) == list(df.columns)
