"""Margins after blinks from the kink at the end of the interpolation
(signal.blinkkink, blinks_extend_kink)."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from loguru import logger

import pypillometry as pp
from pypillometry.signal import NoCleanSignal
from pypillometry.signal import blinkkink as bk

FS = 250


def ms(v) -> int:
    return int(round(v * FS / 1000))


def recording(slow=(), minutes=5, seed=0, extra=None):
    """Pupil (about 800) with blinks every 2-4 s (cores of 80-200 ms
    missing); after each blink the lid reopens quickly (45% too low,
    time constant 15 ms), after the blinks with an index in `slow` slowly
    (40%, 120 ms). `extra(y, i, end)` may change the data after blink `i`."""
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * FS)
    x = gaussian_filter1d(rng.normal(size=n), 0.3 * FS)
    y = 800 * (1 + 0.02 * x / x.std()) + rng.normal(0, 0.5, n)
    starts = np.cumsum(rng.uniform(2, 4, 1000) * FS).astype(int)
    starts = starts[starts < n - 2 * FS]
    tt = np.arange(FS) * 1000 / FS
    blinks = []
    for i, s in enumerate(starts):
        e = s + ms(rng.uniform(80, 200))
        amp, tau = (0.4, 120) if i in slow else (0.45, 15)
        y[e:e + FS] *= 1 - amp * np.exp(-tt / tau)
        y[s:e] = np.nan
        if extra is not None:
            extra(y, i, e)
        blinks.append((s, e))
    return y, np.array(blinks)


ARGS = dict(max_margin=ms(400), width=ms(20), level_window=ms(100))


def margins(y, bl, k=4, seed=0, **kw):
    curves = bk.kink_curves(y, bl, FS, **ARGS, **kw)
    clean = bk.clean_kink_curves(y, bl, FS, **ARGS, n_clean=100, clearance=ms(200),
                                 seed=seed, **kw)
    return bk.kink_margins(curves, bk.kink_thresholds(clean, k, smooth=ms(20)),
                           min_below=2 * ms(20))


class TestRule:
    def test_first_stretch_below(self):
        thr = np.full(6, 3.0)
        curves = np.array([[9, 5, 1, 4, 1, 1],          # first below at 2
                           [1, 1, 1, 1, 1, 1],          # none above
                           [9, 9, 9, 9, 9, 9],          # all above: capped
                           [9, np.nan, 5, np.nan, np.nan, np.nan],  # NaN does not count
                           [np.nan, 9, np.nan, 1, 9, 9],   # leading NaN
                           [np.nan] * 6], dtype=float)  # no data
        assert bk.kink_margins(curves, thr).tolist() == [2, 0, 5, 1, 2, -1]
        # short dips below and short gaps are ignored, long gaps end it
        assert bk.kink_margins(curves, thr, min_below=2).tolist() == [4, 0, 5, 3, 5, -1]
        gap = np.array([[9, 9, np.nan, np.nan, np.nan, 9]])
        assert bk.kink_margins(gap, thr, min_below=2).tolist() == [2]
        assert bk.kink_margins(gap, thr, min_below=4).tolist() == [5]

    def test_thresholds(self):
        rng = np.random.default_rng(0)
        clean = rng.normal(1.0, 2.0, (4000, 5))
        thr3, thr5 = bk.kink_thresholds(clean, 3), bk.kink_thresholds(clean, 5)
        np.testing.assert_allclose(thr3, 1 + 3 * 2, atol=0.4)
        assert (thr5 > thr3).all()
        # robust: a few huge kinks do not change it much
        clean[:40] = 1e3
        np.testing.assert_allclose(bk.kink_thresholds(clean, 3), thr3, atol=0.5)

    def test_kink_of_a_reopening(self):
        y, bl = recording(slow={0})
        curves = bk.kink_curves(y, bl[:2], FS, **ARGS)
        # large right after the core, decaying; the slow one stays larger
        assert curves[0, 0] > 50 and curves[1, 0] > 50
        assert curves[0, ms(150)] > 3 * abs(curves[1, ms(150)])
        assert curves.shape == (2, ms(400) + 1)


class TestMargins:
    def test_fast_short_slow_long(self):
        slow = set(range(0, 200, 4))
        y, bl = recording(slow=slow)
        m = margins(y, bl) * 1000 / FS
        is_slow = np.isin(np.arange(len(bl)), list(slow))
        assert np.median(m[~is_slow]) <= 100
        assert np.median(m[is_slow]) >= 200
        # few fast blinks are extended much
        assert np.mean(m[~is_slow] > 200) < 0.1

    def test_next_blink_does_not_push_to_the_cap(self):
        def next_blink(y, i, e):
            y[e + ms(150):e + ms(250)] = np.nan          # another dropout 150 ms later
        y, bl = recording(extra=next_blink)
        # the dropouts after the blinks are not blinks here (unusable data)
        m = margins(y, bl) * 1000 / FS
        assert np.median(m) <= 100 and np.mean(m >= 380) < 0.05

    def test_later_dip_does_not_extend(self):
        def dip(y, i, e):                                # a second dip 150 ms later
            t = np.arange(ms(120)) / ms(120)
            y[e + ms(150):e + ms(270)] *= 1 - 0.2 * np.sin(np.pi * t)
        y, bl = recording(extra=dip)
        m = margins(y, bl) * 1000 / FS
        assert np.median(m) <= 100 and np.mean(m >= 150) < 0.05

    def test_short_dropout_after_blink(self):
        def dropout(y, i, e):
            y[e + ms(60):e + ms(100)] = np.nan
        y, bl = recording(extra=dropout)
        m = margins(y, bl) * 1000 / FS
        assert np.median(m) <= 120

    def test_larger_k_shorter_margins(self):
        y, bl = recording(slow=set(range(0, 200, 3)))
        assert margins(y, bl, k=6).sum() < margins(y, bl, k=3).sum()

    def test_additive(self):
        y, bl = recording(slow=set(range(0, 200, 4)))
        m_mult = margins(y, bl)
        m_add = margins(np.log(y), bl, mode="additive")
        assert abs(np.median(m_mult) - np.median(m_add)) <= ms(20)

    def test_no_clean_signal(self):
        y, bl = recording(minutes=2)
        gaps = np.zeros(len(y), dtype=bool)
        for s in range(0, len(y), ms(600)):     # shorter than a gap with its margins
            gaps[s:s + ms(20)] = True
        with pytest.raises(NoCleanSignal, match="clean stretches"):
            bk.clean_kink_curves(y, bl, FS, **ARGS, unusable=gaps)


def simulated(w, minutes="6 min", seed=3, eyes=("left",)):
    return (pp.sim.Simulation(minutes, fs=FS, eyes=list(eyes), seed=seed).pupil().units(800)
            .blinks(rate="15/min", w=w).noise(0.1).run()).pupil.blinks_detect()


def blinks_of(d, eye="left"):
    return d.get_blinks(eye, "pupil", units="samples")[f"{eye}_pupil"].intervals


@pytest.fixture
def warnings():
    messages = []
    handler = logger.add(lambda m: messages.append(m), level="WARNING")
    yield messages
    logger.remove(handler)


class TestBlinksExtendKink:
    def test_extends_only_after_blinks(self):
        d = simulated(w=0.3)
        before = blinks_of(d)
        d2 = d.pupil.blinks_extend_kink(seed=1, inplace=False)
        after = blinks_of(d2)
        assert blinks_of(d) == before
        assert all(any(a <= s and e <= b for a, b in after) for s, e in before)
        assert {s for s, _ in before} >= {a for a, _ in after}
        assert d2.history[-1]["funcname"] == "pupil.blinks_extend_kink"

    def test_slow_reopenings_longer(self):
        ext = {}
        for w in (0.0, 0.3):
            d = simulated(w=w)
            b0 = np.array(blinks_of(d))
            b1 = np.array(blinks_of(d.pupil.blinks_extend_kink(seed=1, inplace=False)))
            assert len(b0) == len(b1)
            ext[w] = np.median(b1[:, 1] - b0[:, 1])
        assert ext[0.3] > ext[0.0]

    def test_layer(self):
        d = simulated(w=0.3)
        d2 = d.pupil.blinks_extend_kink(layer="blink_kink", seed=1, inplace=False)
        assert blinks_of(d2) == blinks_of(d)
        lay = d2.data.get_layer("left_pupil", "blink_kink")
        blink = d.data.get_layer("left_pupil", "blink")
        assert lay.sum() > blink.sum() and (lay | ~blink).all()

    def test_second_run_warns(self, warnings):
        d = simulated(w=0.3)
        d = d.pupil.blinks_extend_kink(layer="look", seed=1, inplace=False)
        d = d.pupil.blinks_extend_kink(seed=1, inplace=False)
        assert not any("extended with blinks_extend_kink() before" in m for m in warnings)
        d.pupil.blinks_extend_kink(seed=1, inplace=False)
        assert sum("extended with blinks_extend_kink() before" in m for m in warnings) == 1

    def test_skips_interpolated_eye(self):
        d = simulated(w=0.3).pupil.blinks_interpolate(method="kalman")
        before = blinks_of(d)
        assert blinks_of(d.pupil.blinks_extend_kink(seed=1)) == before

    def test_fallback(self, warnings):
        d = simulated(w=0.3, minutes="4 min", eyes=("left", "right"))
        y = d.data["right_pupil"]
        for s in range(0, len(y), d._samples("1 s")):
            y[s:s + d._samples("20 ms")] = np.nan
        before = blinks_of(d, "right")
        d2 = d.pupil.blinks_extend_kink(fallback=False, seed=1, inplace=False)
        assert blinks_of(d2, "right") == before
        assert any("right_pupil: blinks not extended" in m for m in warnings)
        d3 = d.pupil.blinks_extend_kink(seed=1, inplace=False)
        assert blinks_of(d3, "right") != before
        assert any("threshold of left_pupil is used" in m for m in warnings)
        assert blinks_of(d3, "left") == blinks_of(d2, "left")

    def test_bad_mode(self):
        with pytest.raises(ValueError, match="mode"):
            simulated(w=0.0, minutes="1 min").pupil.blinks_extend_kink(mode="log")


def no_blinks(minutes="1 min"):
    return pp.sim.Simulation(minutes, fs=FS, seed=3).pupil().units(800).noise(0.1).run()


@pytest.mark.parametrize("method", ["blinks_extend_kink", "blinks_extend_adaptive",
                                    "blinks_check_kink"])
def test_no_blinks_raises(method):
    with pytest.raises(ValueError, match="blinks_detect"):
        getattr(no_blinks().pupil, method)()


class TestBlinksCheckKink:
    def test_as_extend(self):
        d = simulated(w=0.3)
        before, n_hist = blinks_of(d), len(d.history)
        chk = d.pupil.blinks_check_kink(seed=1)
        assert blinks_of(d) == before and len(d.history) == n_hist
        ext = np.nan_to_num(chk["left"].extension_ms)
        assert len(ext) == len(before) and (ext >= 0).all() and (ext > 0).any()
        b0 = np.array(before)
        b1 = np.array(blinks_of(d.pupil.blinks_extend_kink(seed=1, inplace=False)))
        assert len(b1) == len(b0)
        np.testing.assert_allclose((b1[:, 1] - b0[:, 1]) * 1000 / FS, ext)

    def test_slow_reopenings_above_chance(self):
        s = {w: simulated(w=w).pupil.blinks_check_kink(seed=1).to_dict()["left"]
             for w in (0.0, 0.3)}
        assert s[0.3]["excess_pct"] > s[0.0]["excess_pct"]
        assert s[0.3]["extended_pct"] > s[0.3]["expected_pct"]
        assert set(s[0.0]) == {"n_blinks", "extended_pct", "expected_pct", "excess_pct",
                               "median_extension_ms", "p90_extension_ms"}

    def test_result(self):
        d = simulated(w=0.3)
        chk = d.pupil.blinks_check_kink(seed=1)
        res = chk["left"]
        assert "expected by chance" in repr(chk) and res.threshold_from == "left"
        n_ext = int(np.sum(res.extension_ms > 0))
        assert len(res.blinks.filter(extension_ms=lambda x: x > 0)) == n_ext
        assert len(res.margins_ms) == len(res.threshold) == len(res.mean_kink)
        assert res.curves.shape == (len(res.blinks), len(res.margins_ms))
        assert (res.blinks.event_meta["core_ms"] > 0).all()
        assert res.blinks.units == "ms"

    def test_plots(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        d = simulated(w=0.3)
        chk = d.pupil.blinks_check_kink(seed=1)
        assert len(chk.plot().axes) == 2
        chk.plot_blinks(d, n=4)
        chk.plot_blinks(d, n=4, which="random", seed=0)
        fig = chk.plot_blinks(d, n=3, kinks=True)
        assert len(fig.axes) == 6
        assert fig.axes[0].texts[0].get_text().startswith("#")
        with pytest.raises(ValueError, match="pdf_file"):
            chk.plot_blinks(d, kinks=True, pdf_file="x.pdf")
        with pytest.raises(ValueError, match="which"):
            chk.plot_blinks(d, which="longest")
        plt.close("all")
