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
