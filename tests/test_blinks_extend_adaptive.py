"""Margins after blinks against slow openings of the lid (tune_post_margins,
blinks_extend_adaptive)."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

import pypillometry as pp
from pypillometry.signal import tune_post_margins

FS = 250


def ms(v) -> int:
    return int(round(v * FS / 1000))


def session(minutes=8, amp=(0, 0), tau=100, seed=0):
    """Smooth pupil (log units) with blinks; after each blink, the signal
    starts `amp` too low (changing linearly over the session) and climbs
    back with time constant `tau` (ms)."""
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * FS)
    x = gaussian_filter1d(rng.normal(size=n), 0.35 * FS)
    y = 4 * x / x.std() + rng.normal(0, 0.4, n)
    starts = np.cumsum(rng.uniform(2, 5, 1000) * FS).astype(int)
    starts = starts[starts < n - 2 * FS]
    tt = np.arange(FS) * 1000 / FS
    blinks = []
    for s in starts:
        e = s + ms(rng.uniform(80, 200))
        y[e:e + FS] -= np.interp(s, [0, n], amp) * np.exp(-tt / tau)
        y[s:e] = np.nan
        blinks.append((s, e))
    return y, np.array(blinks)


ARGS = dict(grid=np.arange(0, ms(500) + 1, ms(50)), window=(ms(200), ms(800)), sites=30,
            pad=ms(100), clearance=ms(500), mode="additive", seed=1)


class TestTunePostMargins:
    def test_no_margin_without_slow_openings(self):
        y, bl = session()
        res = tune_post_margins(y, bl, FS, **ARGS)
        assert res.centre_margins.tolist() == [0]
        assert (res.margins == 0).all() and len(res.margins) == len(bl)
        assert res.errors.shape == (1, len(ARGS["grid"]))

    def test_margin_with_slow_openings(self):
        y, bl = session(amp=(6, 6))
        res = tune_post_margins(y, bl, FS, **ARGS)
        assert ms(150) <= res.centre_margins[0] <= ms(400)
        assert res.profiles[0, 0] < -4 and res.profiles.max() <= 0
        assert res.n_donors > 0.5 * len(bl) and res.n_sites == 30

    def test_kernel_follows_changes(self):
        y, bl = session(minutes=16, amp=(8, 0))
        res = tune_post_margins(y, bl, FS, kernel=ms(120000), **ARGS)
        assert len(res.centres) > 5
        m = res.centre_margins
        assert m[:2].min() > m[-2:].max()
        # the blinks get the margins of the centres around them
        assert res.margins[0] >= res.margins[-1]

    def test_coarse_to_fine_as_full_grid(self):
        y, bl = session(amp=(6, 6))
        grid = np.arange(0, ms(500) + 1, ms(25))
        full = tune_post_margins(y, bl, FS, coarse=1, **dict(ARGS, grid=grid))
        fast = tune_post_margins(y, bl, FS, coarse=4, **dict(ARGS, grid=grid))
        assert fast.centre_margins.tolist() == full.centre_margins.tolist()
        assert np.isnan(fast.errors).any() and not np.isnan(full.errors).any()
        done = ~np.isnan(fast.errors)
        np.testing.assert_allclose(fast.errors[done], full.errors[done])

    def test_rise_after_blinks_is_not_masked(self):
        # a response of the pupil (a rise after the blinks) is no slow opening
        y, bl = session(amp=(-6, -6))
        res = tune_post_margins(y, bl, FS, **ARGS)
        assert res.centre_margins.tolist() == [0]

    def test_errors(self):
        y, bl = session(minutes=2)
        with pytest.raises(ValueError, match="longer than the largest margin"):
            tune_post_margins(y, bl, FS, grid=[0, ms(900)], window=(ms(200), ms(800)),
                              mode="additive")
        with pytest.raises(ValueError, match="coarse"):
            tune_post_margins(y, bl, FS, coarse=0, **ARGS)
        with pytest.raises(ValueError, match="no blinks"):
            tune_post_margins(y, np.zeros((0, 2)), FS, **ARGS)
        with pytest.raises(ValueError, match="no blink can be used"):
            tune_post_margins(y, bl, FS, missing=np.ones(len(y), dtype=bool), **ARGS)


def simulated(w, minutes="6 min", seed=3):
    return (pp.sim.Simulation(minutes, fs=FS, seed=seed).pupil().units(800)
            .blinks(rate="15/min", w=w).noise(0.1).run()).pupil.blinks_detect()


FAST = dict(grid_step=50, sites=20, seed=1)


class TestBlinksExtendAdaptive:
    def test_extends_only_after_blinks(self):
        d = simulated(w=0.3)
        before = d.get_blinks("left", "pupil", units="samples")["left_pupil"]
        d2 = d.pupil.blinks_extend_adaptive(kernel=None, inplace=False, **FAST)
        after = d2.get_blinks("left", "pupil", units="samples")["left_pupil"]
        # the original is not changed
        assert d.get_blinks("left", "pupil", units="samples")["left_pupil"].intervals == \
            before.intervals
        # every blink starts where it did and is in an extended blink
        starts = {a for a, _ in after}
        assert all(any(a <= s and e <= b for a, b in after) for s, e in before)
        assert {s for s, _ in before} >= starts
        ext = [b - e for (s, e) in before for (a, b) in after if a == s]
        assert np.median(ext) >= ms(100)
        assert d2.history[-1]["funcname"] == "pupil.blinks_extend_adaptive"

    def test_little_margin_without_slow_openings(self):
        d0 = simulated(w=0.0)
        d = d0.pupil.blinks_extend_adaptive(kernel=None, inplace=False, **FAST)
        b0 = np.array(d0.get_blinks("left", "pupil", units="ms")["left_pupil"].intervals)
        b1 = np.array(d.get_blinks("left", "pupil", units="ms")["left_pupil"].intervals)
        assert len(b0) == len(b1)
        assert np.median(b1[:, 1] - b0[:, 1]) <= 100

    def test_kernel_and_window(self):
        d = simulated(w=0.15)
        d.pupil.blinks_extend_adaptive(kernel="2min", max_margin=300, window=(200, 600),
                                       inplace=True, **FAST)
        with pytest.raises(ValueError, match="longer than the largest margin"):
            simulated(w=0.15).pupil.blinks_extend_adaptive(max_margin=300, window=(200, 250))

    def test_additive_mode(self):
        d = simulated(w=0.3)
        d.pupil.blinks_extend_adaptive(kernel=None, mode="additive", inplace=True, **FAST)

    def test_skips_interpolated_eye(self):
        d = simulated(w=0.15).pupil.blinks_interpolate(method="kalman")
        before = d.get_blinks("left", "pupil", units="samples")["left_pupil"].intervals
        d = d.pupil.blinks_extend_adaptive(kernel=None, **FAST)
        assert d.get_blinks("left", "pupil", units="samples")["left_pupil"].intervals == before
