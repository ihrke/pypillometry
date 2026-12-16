"""Coupling the blinks of two eyes (blinks_couple_eyes)."""
import numpy as np
import pytest

import pypillometry as pp
from pypillometry.eyedata.pupil import _blink_pairs

FS = 1000.


def make(left, right, n=10000, gaps=()):
    """Two eyes at 1000 Hz with the given blinks (samples, end-exclusive);
    `gaps` are (eye, start, end) of missing samples that are not blinks."""
    rng = np.random.default_rng(0)
    chans = {f"{e}_pupil": 500 + rng.normal(0, 1, n) for e in ("left", "right")}
    for e, bl in (("left", left), ("right", right)):
        for s, t in bl:
            chans[f"{e}_pupil"][s + 10:t - 10] = np.nan     # dropout inside the blink
    for e, s, t in gaps:
        chans[f"{e}_pupil"][s:t] = np.nan
    d = pp.EyeData(sampling_rate=FS, inplace=False, **chans)
    for e, bl in (("left", left), ("right", right)):
        d.set_blinks(pp.Intervals(list(bl), "samples", label=f"{e}_pupil_blinks"),
                     eyes=[e], variables=["pupil"])
    return d


def blinks(d, eye):
    return [tuple(map(int, b)) for b in d.get_blinks(eye, "pupil", units="samples")[f"{eye}_pupil"]]


class TestBlinkPairs:
    def test_groups(self):
        a = [(100, 200), (1000, 1250), (3000, 3100)]
        b = [(120, 230), (1150, 1200), (1210, 1300), (5000, 5100)]
        groups = _blink_pairs(a, b, 50)
        assert [(ia.tolist(), ib.tolist()) for ia, ib in groups] == [
            ([0], [0]), ([1], [1, 2]), ([2], []), ([], [3])]

    def test_tolerance(self):
        assert len(_blink_pairs([(100, 200)], [(250, 300)], 50)) == 1
        assert len(_blink_pairs([(100, 200)], [(251, 300)], 50)) == 2

    def test_empty(self):
        assert _blink_pairs(np.zeros((0, 2)), [(1, 2)], 5)[0][0].size == 0


class TestCoupleEyes:
    def test_union_of_pairs(self):
        d = make([(1000, 1200)], [(1020, 1150)])
        c = d.pupil.blinks_couple_eyes(inplace=False)
        assert blinks(c, "left") == blinks(c, "right") == [(1000, 1200)]
        assert blinks(d, "right") == [(1020, 1150)]          # inplace=False

    def test_unpaired_copy_and_keep(self):
        d = make([(1000, 1200), (4000, 4200)], [(1000, 1200)])
        c = d.pupil.blinks_couple_eyes(inplace=False)
        assert blinks(c, "right") == [(1000, 1200), (4000, 4200)]
        k = d.pupil.blinks_couple_eyes(unpaired="keep", inplace=False)
        assert blinks(k, "right") == [(1000, 1200)]
        assert blinks(k, "left") == [(1000, 1200), (4000, 4200)]

    def test_no_copy_into_gap_of_other_eye(self):
        # the right eye has lost the pupil around the left blink at 4000
        d = make([(1000, 1200), (4000, 4200)], [(1000, 1150)],
                 gaps=[("right", 3900, 4500)])
        c = d.pupil.blinks_couple_eyes(inplace=False)
        assert blinks(c, "right") == [(1000, 1200)]
        assert np.isnan(c.data["right_pupil"][3900:4500]).all()

    def test_no_extension_into_gap(self):
        # the extended span would reach missing samples of the right eye
        d = make([(1000, 1300)], [(1000, 1150)], gaps=[("right", 1250, 1260)])
        c = d.pupil.blinks_couple_eyes(inplace=False)
        assert blinks(c, "right") == [(1000, 1150)]
        assert blinks(c, "left") == [(1000, 1300)]

    def test_max_shift(self):
        d = make([(1000, 1300)], [(1000, 1150)])
        c = d.pupil.blinks_couple_eyes(max_shift="100 ms", inplace=False)
        assert blinks(c, "right") == [(1000, 1150)]
        c = d.pupil.blinks_couple_eyes(max_shift="200 ms", inplace=False)
        assert blinks(c, "right") == [(1000, 1300)]

    def test_chain_and_merge(self):
        d = make([(1000, 1400)], [(1000, 1150), (1250, 1400)])
        c = d.pupil.blinks_couple_eyes(inplace=False)
        assert blinks(c, "right") == [(1000, 1400)]

    def test_history_and_errors(self):
        d = make([(1000, 1200)], [(1000, 1200)])
        c = d.pupil.blinks_couple_eyes(inplace=False)
        assert c.history[-1]["funcname"] == "pupil.blinks_couple_eyes"
        with pytest.raises(ValueError, match="unpaired"):
            d.pupil.blinks_couple_eyes(unpaired="all")
        with pytest.raises(ValueError, match="two different"):
            d.pupil.blinks_couple_eyes(eyes=("left",))

    def test_skips_interpolated(self):
        d = make([(1000, 1200)], [(1000, 1100)])
        d = d.pupil.blinks_interpolate(eyes=["right"], inplace=False)
        c = d.pupil.blinks_couple_eyes(inplace=False)
        assert blinks(c, "left") == [(1000, 1200)]


def partials(d, eye):
    return [tuple(map(int, b)) for b in d.get_layer_intervals(
        "partial_blink", eye, "pupil", units="samples")[f"{eye}_pupil"]]


class TestCouplePartial:
    BOTH = ["blink", "partial_blink"]

    @staticmethod
    def make(left, right, partial_left=(), partial_right=(), **kw):
        d = make(left, right, **kw)
        return d.set_layer_intervals("partial_blink", {
            "left_pupil": pp.Intervals(list(partial_left), "samples"),
            "right_pupil": pp.Intervals(list(partial_right), "samples")})

    def test_default_leaves_partial(self):
        d = self.make([(1000, 1200)], [], [(4000, 4100)])
        c = d.pupil.blinks_couple_eyes()
        assert blinks(c, "right") == [(1000, 1200)]
        assert partials(c, "left") == [(4000, 4100)] and partials(c, "right") == []

    def test_partial_only(self):
        d = self.make([(1000, 1200)], [], [(4000, 4100), (6000, 6100)], [(4050, 4130)])
        c = d.pupil.blinks_couple_eyes(layers="partial_blink")
        assert partials(c, "left") == partials(c, "right") == [(4000, 4130), (6000, 6100)]
        assert blinks(c, "left") == [(1000, 1200)] and blinks(c, "right") == []
        k = d.pupil.blinks_couple_eyes(layers="partial_blink", unpaired="keep")
        assert partials(k, "right") == [(4000, 4130)]

    @pytest.mark.parametrize("layers", [BOTH, BOTH[::-1]])
    def test_both(self, layers):
        d = self.make([(1000, 1200)], [], [], [(4000, 4100)])
        c = d.pupil.blinks_couple_eyes(layers=layers)
        for e in ("left", "right"):
            assert blinks(c, e) == [(1000, 1200)]
            assert partials(c, e) == [(4000, 4100)]

    def test_blink_takes_precedence(self):
        # a blink in the left eye, a partial blink in the right eye
        d = self.make([(1000, 1200)], [], [], [(980, 1150)])
        c = d.pupil.blinks_couple_eyes(layers="partial_blink")
        assert blinks(c, "left") == [(1000, 1200)] and blinks(c, "right") == []
        assert partials(c, "left") == [(980, 1000)]
        assert partials(c, "right") == [(980, 1150)]
        c = d.pupil.blinks_couple_eyes(layers=self.BOTH)
        for e in ("left", "right"):
            assert blinks(c, e) == [(1000, 1200)]
            assert partials(c, e) == [(980, 1000)]

    def test_no_copy_into_gap(self):
        d = self.make([], [], [(4000, 4100)], gaps=[("right", 4050, 4500)])
        c = d.pupil.blinks_couple_eyes(layers="partial_blink")
        assert partials(c, "right") == []

    @pytest.mark.parametrize("layers", ["transient", [], ["blink", "user"]])
    def test_unknown_layers(self, layers):
        with pytest.raises(ValueError, match="layers must be"):
            self.make([], []).pupil.blinks_couple_eyes(layers=layers)
