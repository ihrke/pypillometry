"""
Segments of downsampled recordings: the samples are aligned with the time
axis of the segments (nearest sample), the standard deviations (``_sd``)
and the ``"interpolated"`` layer are decimated with the values.
"""
import numpy as np
import pytest

import pypillometry as pp
from pypillometry.segmented import concat_segments

FS, FSD = 1000, 50
FACTOR = FS // FSD


def recording(start=0, n=20000, onsets=None, sd=True, gaps=(), seed=0):
    """1000-Hz recording from `start` ms: ``left_pupil`` is the time in ms
    (so a sample shows when it was taken), with a standard deviation and the
    ``"interpolated"`` layer (on both) in the stretches `gaps` (samples)."""
    rng = np.random.default_rng(seed)
    tx = start + np.arange(n, dtype=float)
    if onsets is None:
        onsets = np.sort(rng.uniform(tx[0] + 1000, tx[-1] - 4000, 40))
    d = pp.EyeData(time=tx, sampling_rate=FS, left_pupil=tx.copy(),
                   event_onsets=onsets, event_labels=["ev"] * len(onsets))
    if sd:
        s = rng.uniform(0.1, 0.5, n)
        interp = np.zeros(n, dtype=bool)
        for a, b in gaps:
            interp[a:b] = True
        s[interp] = rng.uniform(5, 10, interp.sum())
        d["left_pupil_sd"] = s
        for ch in ("left_pupil", "left_pupil_sd"):
            d.data.set_layer(ch, "interpolated", interp, replace=True)
    return d


def segments(d, window=(-500, 3000), **kw):
    return d.get_segments(d.get_epochs("ev", window=window, units="ms"), **kw)


class TestAlignment:

    @pytest.mark.parametrize("start", [0, 3, 7, 10, 13, 19])
    def test_no_shift_after_downsample(self, start):
        d = recording(start=start, sd=False).downsample(FSD, inplace=False)
        seg = segments(d)
        # the value of a sample is the time it stands for (its window centre)
        err = seg["left_pupil"] - (seg.epochs.onsets[None, :] + seg.tx[:, None])
        assert np.abs(err).max() <= FACTOR / 2 + 1e-9
        assert abs(err.mean()) < 2          # was about +10 ms (first sample after)

    def test_full_rate_unchanged_on_samples(self):
        # onsets on samples: exactly the same segments as before
        d = recording(onsets=np.arange(2000., 15000., 500.), sd=False)
        seg = segments(d)
        err = seg["left_pupil"] - (seg.epochs.onsets[None, :] + seg.tx[:, None])
        assert (err == 0).all()

    def test_half_way_takes_the_later_sample(self):
        d = recording(onsets=[2000.5, 3000.5], sd=False)
        seg = segments(d, window=(0, 10))
        assert (seg["left_pupil"][0] == [2001, 3001]).all()

    def test_recordings_with_other_starts_stack(self):
        segs = [segments(recording(start=s, seed=s).downsample(FSD, inplace=False),
                         variables="pupil") for s in (0, 7, 13)]
        assert len({seg.n_timepoints for seg in segs}) == 1
        allseg = concat_segments(segs)
        assert allseg.n_segments == sum(s.n_segments for s in segs)
        np.testing.assert_allclose(allseg.tx, np.arange(-500, 3000, 1000 / FSD))
        assert "left_pupil" in allseg.se


class TestStandardDeviation:

    gaps = [(1003, 1050), (2010, 2015), (3000, 3300)]

    @pytest.mark.parametrize("policy", ["default", "strict"])
    def test_sd_is_mean_over_the_samples_of_the_value(self, policy):
        d = recording(gaps=self.gaps)
        d.data.set_layer("left_pupil", "blink", np.r_[np.zeros(1030), np.ones(10),
                                                     np.zeros(18960)].astype(bool))
        d.data.set_layer("left_pupil_sd", "blink", d.data.get_layer("left_pupil", "blink"))
        ds = d.downsample(FSD, policy=policy, inplace=False)
        used = ~d.data.get_policy_mask("left_pupil", policy)
        assert (used == ~d.data.get_policy_mask("left_pupil_sd", policy)).all()
        for ch in ("left_pupil", "left_pupil_sd"):
            v = np.where(used, d[ch], np.nan).reshape(-1, FACTOR)
            ok = used.reshape(-1, FACTOR).any(axis=1)
            np.testing.assert_allclose(ds[ch][ok], np.nanmean(v[ok], axis=1))

    def test_segments_keep_se_and_strict_masks_interpolated(self):
        d = recording(gaps=self.gaps).downsample(FSD, inplace=False)
        interp = d.data.get_layer("left_pupil", "interpolated")
        assert interp.any()
        seg = segments(d, policy="strict")
        assert list(seg.se) == ["left_pupil"]
        # each masked value of the segments is a decimated interpolated sample
        ix = np.round((seg.epochs.onsets[None, :] + seg.tx[:, None] - d.tx[0])
                      * FSD / 1000).astype(int)
        np.testing.assert_array_equal(seg["left_pupil"].mask, interp[ix])
        assert not np.ma.getmaskarray(segments(d)["left_pupil"]).any()  # default: used

    def test_without_sd_unchanged(self):
        d = recording(sd=False).downsample(FSD, inplace=False)
        np.testing.assert_allclose(d["left_pupil"],
                                   np.arange(20000.).reshape(-1, FACTOR).mean(axis=1))
        assert segments(d).se == {}


class TestInterpolatedLayer:

    def test_count_within_one_window_per_gap(self):
        rng = np.random.default_rng(1)
        starts = np.sort(rng.choice(np.arange(0, 19000, 200), 60, replace=False))
        gaps = [(a, a + int(rng.integers(1, 150))) for a in starts]
        d = recording(gaps=gaps)
        before = d.data.get_layer("left_pupil", "interpolated").sum()
        after = d.downsample(FSD, inplace=False).data.get_layer(
            "left_pupil", "interpolated").sum() * FACTOR
        assert abs(after - before) <= len(gaps) * FACTOR
        # gaps longer than a window: rounding at the edges, no bias
        long = [(a, a + int(rng.integers(40, 400))) for a in starts]
        d = recording(gaps=long)
        before = d.data.get_layer("left_pupil", "interpolated").sum()
        after = d.downsample(FSD, inplace=False).data.get_layer(
            "left_pupil", "interpolated").sum() * FACTOR
        assert abs(after - before) / before < 0.05
