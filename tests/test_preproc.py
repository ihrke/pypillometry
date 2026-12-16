import unittest
import numpy as np
import pytest
from pypillometry.signal.preproc import smooth_window, velocity_savgol, blink_onsets_mahot, interpolate_blinks_kalman, interpolate_blinks_mahot


class TestSmoothWindow(unittest.TestCase):
    """Tests for smooth_window() function"""
    
    def setUp(self):
        """Create test signals"""
        np.random.seed(42)
        # Simple ramp signal
        self.ramp = np.arange(100, dtype=float)
        # Noisy sine wave
        t = np.linspace(0, 4*np.pi, 200)
        self.sine = np.sin(t) + 0.1 * np.random.randn(200)
    
    def test_center_direction_default(self):
        """Center direction should be the default"""
        result1 = smooth_window(self.ramp, window_len=5)
        result2 = smooth_window(self.ramp, window_len=5, direction='center')
        np.testing.assert_array_equal(result1, result2)
    
    def test_output_same_length(self):
        """Output should have same length as input for all directions"""
        for direction in ['center', 'backward', 'forward']:
            result = smooth_window(self.ramp, window_len=11, direction=direction)
            self.assertEqual(len(result), len(self.ramp))
    
    def test_backward_uses_only_past(self):
        """Backward smoothing should only use past samples"""
        # Create signal with a step change
        signal = np.concatenate([np.zeros(50), np.ones(50)])
        result = smooth_window(signal, window_len=11, window='flat', direction='backward')
        
        # At index 50 (start of step), backward smooth should still be ~0
        # because it only looks at past samples (which are all 0)
        self.assertLess(result[50], 0.2)
        
        # At index 60 (10 samples into step), should be close to 1
        # because all 11 samples in window are now 1
        self.assertGreater(result[60], 0.9)
    
    def test_forward_uses_only_future(self):
        """Forward smoothing should only use future samples"""
        # Create signal with a step change
        signal = np.concatenate([np.zeros(50), np.ones(50)])
        result = smooth_window(signal, window_len=11, window='flat', direction='forward')
        
        # At index 49 (just before step), forward smooth should see the step
        self.assertGreater(result[49], 0.8)
        
        # At index 40 (10 samples before step), should still be ~0
        self.assertLess(result[40], 0.2)
    
    def test_center_symmetric(self):
        """Center smoothing should be symmetric"""
        signal = np.concatenate([np.zeros(50), np.ones(50)])
        result = smooth_window(signal, window_len=11, window='flat', direction='center')
        
        # At the step (index 50), center smooth should be ~0.5
        self.assertGreater(result[50], 0.3)
        self.assertLess(result[50], 0.7)
    
    def test_nan_raises_error(self):
        """NaN in signal should raise ValueError"""
        signal_with_nan = self.ramp.copy()
        signal_with_nan[50] = np.nan
        
        with self.assertRaises(ValueError) as ctx:
            smooth_window(signal_with_nan, window_len=5)
        
        self.assertIn("NaN", str(ctx.exception))
    
    def test_invalid_direction_raises_error(self):
        """Invalid direction should raise ValueError"""
        with self.assertRaises(ValueError):
            smooth_window(self.ramp, window_len=5, direction='invalid')
    
    def test_invalid_window_raises_error(self):
        """Invalid window type should raise ValueError"""
        with self.assertRaises(ValueError):
            smooth_window(self.ramp, window_len=5, window='invalid')
    
    def test_signal_too_short_raises_error(self):
        """Signal shorter than window should raise ValueError"""
        short_signal = np.array([1, 2, 3])
        with self.assertRaises(ValueError):
            smooth_window(short_signal, window_len=5)
    
    def test_all_window_types(self):
        """All window types should work"""
        for window in ['flat', 'hanning', 'hamming', 'bartlett', 'blackman']:
            result = smooth_window(self.sine, window_len=11, window=window)
            self.assertEqual(len(result), len(self.sine))
            # Smoothed signal should have lower variance than original
            self.assertLess(np.var(result), np.var(self.sine))
    
    def test_smoothing_reduces_noise(self):
        """Smoothing should reduce high-frequency noise"""
        for direction in ['center', 'backward', 'forward']:
            result = smooth_window(self.sine, window_len=11, direction=direction)
            # Smoothed signal should have lower variance
            self.assertLess(np.var(result), np.var(self.sine))


class TestVelocitySavgol(unittest.TestCase):
    """Tests for velocity_savgol() function"""
    
    def setUp(self):
        """Create test signals"""
        np.random.seed(42)
        # Linear ramp (constant velocity)
        self.ramp = np.arange(100, dtype=float)
        # Noisy sine wave
        t = np.linspace(0, 4*np.pi, 200)
        self.sine = np.sin(t) + 0.1 * np.random.randn(200)
    
    def test_output_same_length(self):
        """Output should have same length as input for all directions"""
        for direction in ['center', 'backward', 'forward']:
            result = velocity_savgol(self.ramp, window_len=11, direction=direction)
            self.assertEqual(len(result), len(self.ramp))
    
    def test_center_direction_default(self):
        """Center direction should be the default"""
        result1 = velocity_savgol(self.ramp, window_len=11)
        result2 = velocity_savgol(self.ramp, window_len=11, direction='center')
        np.testing.assert_array_almost_equal(result1, result2)
    
    def test_linear_ramp_constant_velocity(self):
        """Linear ramp should have constant velocity of 1"""
        result = velocity_savgol(self.ramp, window_len=11, direction='center')
        # Middle portion should have velocity ~1 (slope of ramp is 1)
        middle = result[20:80]
        np.testing.assert_array_almost_equal(middle, np.ones_like(middle), decimal=5)
    
    def test_one_sided_windows(self):
        """the backward window ends at the sample, the forward one starts there"""
        n, w = 200, 11
        up = np.r_[np.zeros(100), np.arange(100, dtype=float)]     # ramp from sample 100
        back = velocity_savgol(up, window_len=w, direction="backward")
        fwd = velocity_savgol(up, window_len=w, direction="forward")
        # backward: nothing before the ramp, the full slope once the window is in it
        np.testing.assert_allclose(back[:101], 0, atol=1e-12)
        np.testing.assert_allclose(back[100 + w:n - 1], 1)
        # forward: sees the ramp coming (within one window before it)
        assert np.all(np.abs(fwd[100 - w + 2:100]) > 0.01)
        np.testing.assert_allclose(fwd[:100 - w], 0, atol=1e-12)
        np.testing.assert_allclose(fwd[100:n - w], 1)
        # the same for the end of a ramp, mirrored
        down = np.r_[np.arange(100, dtype=float), np.full(100, 99.0)]
        np.testing.assert_allclose(velocity_savgol(down, w, direction="forward")[99:],
                                   0, atol=1e-12)
        np.testing.assert_allclose(velocity_savgol(down, w, direction="backward")[w:100], 1)
        # centred: symmetric around the kink
        c = velocity_savgol(up, w)
        np.testing.assert_allclose(c[100 - 3] + c[100 + 3], 1, atol=1e-9)

    def test_backward_differs_from_center(self):
        """Backward velocity should differ from center at transitions"""
        # Create signal with a step change from flat to ramp
        signal = np.concatenate([np.zeros(50), np.arange(50, dtype=float)])
        result_backward = velocity_savgol(signal, window_len=11, direction='backward')
        result_center = velocity_savgol(signal, window_len=11, direction='center')
        
        # Backward and center should give different results at the transition
        # (different asymmetry in the window)
        self.assertFalse(np.allclose(result_backward[45:55], result_center[45:55]))
        
        # Both should converge to ~1 well into the ramp region
        np.testing.assert_array_almost_equal(result_backward[70:90], np.ones(20), decimal=1)
        np.testing.assert_array_almost_equal(result_center[70:90], np.ones(20), decimal=1)
    
    def test_forward_differs_from_center(self):
        """Forward velocity should differ from center at transitions"""
        # Create signal that transitions from ramp to flat
        signal = np.concatenate([np.arange(50, dtype=float), np.ones(50) * 49])
        result_forward = velocity_savgol(signal, window_len=11, direction='forward')
        result_center = velocity_savgol(signal, window_len=11, direction='center')
        
        # Forward and center should give different results at the transition
        self.assertFalse(np.allclose(result_forward[45:55], result_center[45:55]))
        
        # Both should show ~1 well before the transition
        np.testing.assert_array_almost_equal(result_forward[10:30], np.ones(20), decimal=1)
        np.testing.assert_array_almost_equal(result_center[10:30], np.ones(20), decimal=1)
    
    def test_invalid_direction_raises_error(self):
        """Invalid direction should raise ValueError"""
        with self.assertRaises(ValueError):
            velocity_savgol(self.ramp, window_len=11, direction='invalid')
    
    def test_signal_too_short_raises_error(self):
        """Signal shorter than window should raise ValueError"""
        short_signal = np.array([1, 2, 3])
        with self.assertRaises(ValueError):
            velocity_savgol(short_signal, window_len=11)
    
    def test_small_window_auto_adjusted(self):
        """Window smaller than polyorder+1 should be auto-adjusted"""
        # Should not raise error, but auto-adjust window size
        result = velocity_savgol(self.ramp, window_len=2, polyorder=2)
        self.assertEqual(len(result), len(self.ramp))
    
    def test_different_polyorders(self):
        """Different polynomial orders should work"""
        for polyorder in [1, 2, 3]:
            result = velocity_savgol(self.ramp, window_len=11, polyorder=polyorder)
            self.assertEqual(len(result), len(self.ramp))
            # For linear ramp, all should give ~1
            middle = result[20:80]
            np.testing.assert_array_almost_equal(middle, np.ones_like(middle), decimal=3)


class TestBlinkOnsetsMahot(unittest.TestCase):
    @staticmethod
    def make(a, b, n=3000, r=30):
        p = np.full(n, 5000.0)
        p[a-r:a] = np.linspace(5000, 1000, r)
        p[b:b+r] = np.linspace(1000, 5000, r)
        p[a:b] = np.nan
        return p

    def test_blink_near_start(self):
        """blink closer to the start than `blinkwindow` gets the same refinement"""
        early = blink_onsets_mahot(self.make(100, 200), [(100, 200)], 11, -5, 5, (0, 0), 500)
        late = blink_onsets_mahot(self.make(1500, 1600), [(1500, 1600)], 11, -5, 5, (0, 0), 500)
        self.assertEqual(len(early), 1)
        np.testing.assert_array_equal(early[0] - 100, late[0] - 1500)

    def test_no_velocity_crossing_keeps_blink(self):
        """a blink without a velocity drop before it is kept (bug 1.1)"""
        p = self.make(1000, 1500)
        p[1000-30:1000] = 5000.0   # signal does not drop before the blink
        out = blink_onsets_mahot(p, [(1000, 1500)], 11, -5, 5, (5, 5), 500)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][0], 995)  # detected start minus margin
        self.assertGreaterEqual(out[0][1], 1500)

    def test_independent_of_stored_extent(self):
        """extending the stored blink (detection margin) does not change the result"""
        p = self.make(1000, 1500)
        ref = blink_onsets_mahot(p, [(1000, 1500)], 11, -5, 5, (0, 0), 500)
        for blink in [(950, 1550), (900, 1520), (1000, 1600)]:
            out = blink_onsets_mahot(p, [blink], 11, -5, 5, (0, 0), 500)
            np.testing.assert_array_equal(out, ref)
        # the transients are included
        self.assertLessEqual(ref[0][0], 1000 - 25)
        self.assertGreaterEqual(ref[0][1], 1500 + 25)

    def test_outermost_transients(self):
        """a blink with several transients gets the outermost ones"""
        p = self.make(1000, 1100)
        p[1200-30:1200] = np.linspace(5000, 1000, 30)
        p[1200:1300] = np.nan
        p[1300:1330] = np.linspace(1000, 5000, 30)
        out = blink_onsets_mahot(p, [(990, 1310)], 11, -5, 5, (0, 0), 500)
        self.assertLessEqual(out[0][0], 1000 - 25)
        self.assertGreaterEqual(out[0][1], 1300 + 25)

    def test_short_dip_in_transient_is_bridged(self):
        """a transient that briefly slows down is found as a whole"""
        p = np.full(3000, 5000.0)
        p[940:970] = np.linspace(5000, 3000, 30)
        p[970:986] = 3000.0          # pause in the drop (longer than the window)
        p[986:1000] = np.linspace(3000, 1000, 14)
        p[1000:1500] = np.nan
        p[1500:1530] = np.linspace(1000, 5000, 30)
        out = blink_onsets_mahot(p, [(1000, 1500)], 11, -5, 5, (0, 0), 500)
        self.assertLessEqual(out[0][0], 945)
        nobridge = blink_onsets_mahot(p, [(1000, 1500)], 11, -5, 5, (0, 0), 500, max_gap=0)
        self.assertGreater(nobridge[0][0], 970)

    def test_blink_without_missing_samples(self):
        """a blink without missing samples is searched from its smallest pupil"""
        p = np.full(3000, 5000.0)
        p[970:1000] = np.linspace(5000, 1000, 30)
        p[1000:1030] = np.linspace(1000, 5000, 30)
        ref = blink_onsets_mahot(p, [(990, 1010)], 11, -5, 5, (0, 0), 500)
        out = blink_onsets_mahot(p, [(950, 1050)], 11, -5, 5, (0, 0), 500)
        np.testing.assert_array_equal(out, ref)
        self.assertLessEqual(ref[0][0], 975)
        self.assertGreaterEqual(ref[0][1], 1025)

class TestInterpolateBlinksKalman(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pypillometry.signal import gaussmarkov as gm
        cls.fs = 500
        model = gm.GaussMarkovModel([gm.Matern(100., 300., nu=1.5)], noise=2.)
        cls.y = gm.simulate(model, 20000, fs=cls.fs, rng=1) + 3000
        cls.gaps = [(s, s + 75) for s in range(1000, 19000, 1000)]

    def with_gaps(self, gaps):
        p = self.y.copy()
        for a, b in gaps:
            p[a:b] = np.nan
        return p

    def rmse_and_linear(self, filled):
        err = np.concatenate([filled[a:b] - self.y[a:b] for a, b in self.gaps])
        lin = np.concatenate([np.linspace(self.y[a-1], self.y[b], b-a+2)[1:-1] - self.y[a:b]
                              for a, b in self.gaps])
        return np.sqrt(np.mean(err**2)), np.sqrt(np.mean(lin**2))

    def test_better_than_linear(self):
        """the gaps are reconstructed better than by a straight line; the
        noise level is estimated"""
        filled, interp, model = interpolate_blinks_kalman(self.with_gaps(self.gaps), self.gaps,
                                                          self.fs, 250)
        rmse, lin = self.rmse_and_linear(filled)
        self.assertLess(rmse, lin)
        self.assertAlmostEqual(model.noise, 2., delta=0.3)
        # the time scales are fixed
        self.assertEqual(model.params["matern0.ell"], 5.)
        self.assertEqual(model.params["matern1.ell"], 300.)

    def test_optimize(self):
        """with optimize=True, all parameters are fitted"""
        filled, interp, model = interpolate_blinks_kalman(self.with_gaps(self.gaps), self.gaps,
                                                          self.fs, 250, optimize=True)
        rmse, lin = self.rmse_and_linear(filled)
        self.assertLess(rmse, 0.8 * lin)
        self.assertAlmostEqual(model.noise, 2., delta=0.3)
        self.assertNotEqual(model.params["matern1.ell"], 300.)

    def test_noise_level_scales(self):
        """the estimated noise follows the noise of the data; the fill does
        not depend on the units of the data"""
        rng = np.random.default_rng(3)
        p = self.with_gaps(self.gaps)
        for sd in (5., 20.):
            _, _, model = interpolate_blinks_kalman(p + rng.normal(0, sd, len(p)), self.gaps,
                                                    self.fs, 250)
            self.assertAlmostEqual(model.noise, np.hypot(2., sd), delta=0.15 * sd)
        f1, _, _ = interpolate_blinks_kalman(p, self.gaps, self.fs, 250)
        f2, _, _ = interpolate_blinks_kalman(10 * p, self.gaps, self.fs, 250)
        np.testing.assert_allclose(f2, 10 * f1)

    def test_only_blinks_replaced(self):
        filled, interp, _ = interpolate_blinks_kalman(self.with_gaps(self.gaps), self.gaps,
                                                      self.fs, 250)
        expected = np.zeros(len(self.y), dtype=bool)
        for a, b in self.gaps:
            expected[a:b] = True
        np.testing.assert_array_equal(interp, expected)
        np.testing.assert_array_equal(filled[~expected], self.y[~expected])
        self.assertFalse(np.isnan(filled).any())

    def test_continuous_at_edges(self):
        """the fill joins the signal at both ends of a gap"""
        filled, _, _ = interpolate_blinks_kalman(self.with_gaps(self.gaps), self.gaps,
                                                 self.fs, 250)
        steps = np.abs(np.diff(self.y)).max()
        for a, b in self.gaps:
            self.assertLess(abs(filled[a] - filled[a-1]), 2 * steps)
            self.assertLess(abs(filled[b] - filled[b-1]), 2 * steps)

    def test_gap_at_start_and_end(self):
        gaps = [(0, 50), (5000, 5075), (len(self.y) - 50, len(self.y))]
        filled, interp, _ = interpolate_blinks_kalman(self.with_gaps(gaps), gaps, self.fs, 250)
        self.assertFalse(np.isnan(filled).any())
        self.assertEqual(interp.sum(), 175)

    def test_missing_samples_not_used(self):
        """samples in `missing` are not observations (and not filled)"""
        gaps = [(5000, 5075)]
        p = self.with_gaps(gaps)
        p[4900:4990] = 1e6          # e.g. an artefact masked elsewhere
        missing = np.zeros(len(p), dtype=bool)
        missing[4900:4990] = True
        filled, interp, _ = interpolate_blinks_kalman(p, gaps, self.fs, 250, missing=missing)
        self.assertLess(np.abs(filled[5000:5075] - self.y[5000:5075]).max(), 200)
        self.assertFalse(interp[4900:4990].any())

    def test_no_blinks(self):
        filled, interp, model = interpolate_blinks_kalman(self.y, [], self.fs, 250)
        np.testing.assert_array_equal(filled, self.y)
        self.assertIsNone(model)


class TestInterpolateBlinksMahot(unittest.TestCase):
    make = staticmethod(TestBlinkOnsetsMahot.make)

    def test_fills_blink_and_transients(self):
        p = self.make(1000, 1100)
        filled, interp, skipped = interpolate_blinks_mahot(p, [(1000, 1100)], 11, -5, 5, (5, 5), 500)
        self.assertEqual(skipped, [])
        self.assertFalse(np.isnan(filled).any())
        # transients (30 samples, the drop starts at 971) and margins included
        self.assertTrue(interp[966:1130].all())
        np.testing.assert_allclose(filled[interp], 5000)
        np.testing.assert_array_equal(filled[~interp], p[~interp])

    def test_unusable_anchor_is_skipped(self):
        p = self.make(1000, 1100)
        missing = np.zeros(len(p), dtype=bool)
        missing[1200:1400] = True
        filled, interp, skipped = interpolate_blinks_mahot(p, [(1000, 1100)], 11, -5, 5, (5, 5), 500,
                                                           missing=missing)
        self.assertEqual(len(skipped), 1)
        self.assertIn("anchor", skipped[0][2])
        self.assertFalse(interp.any())

    def test_no_blinks(self):
        p = self.make(1000, 1100)
        filled, interp, skipped = interpolate_blinks_mahot(p, [], 11, -5, 5, (5, 5), 500)
        np.testing.assert_array_equal(filled, p)
        self.assertFalse(interp.any())


if __name__ == '__main__':
    unittest.main()


import pypillometry as pp


class TestBlinkDetector:
    """blinks_detect(): dropouts with a closing before or a reopening after
    them are blinks (with their flanks), others are not"""

    @staticmethod
    def signal():
        rng = np.random.default_rng(1)
        x = 1000 + rng.normal(0, 1, 6000)

        def blink(at, close=30, gap=50, reopen=60, before=True, after=True):
            if before:
                x[at - close:at] -= np.linspace(0, 300, close)
            x[at:at + gap] = np.nan
            if after:
                x[at + gap:at + gap + reopen] -= np.linspace(300, 0, reopen)

        blink(1000)                                   # a blink
        blink(2000, before=False, after=False)        # loss of tracking
        blink(3000, before=False)                     # only the reopening
        blink(4000, close=80, reopen=200)             # slow (tired) blink
        x[5000:5030] -= np.linspace(0, 200, 30)       # partial blink
        x[5030:5080] -= np.linspace(200, 0, 50)
        x[:20] = np.nan                               # no data before/after
        return pp.EyeData(left_pupil=x, sampling_rate=500, inplace=False)

    def detect(self, **kw):
        d = self.signal().pupil.blinks_detect(**kw)
        return d.get_blinks("left", "pupil", units="samples")["left_pupil"].intervals

    def test_either(self):
        b = self.detect(method="velocity")
        assert len(b) == 3
        # the blinks include their flanks; the flanks have no fixed length
        assert 965 <= b[0][0] <= 975 and 1105 <= b[0][1] <= 1115
        assert b[1][0] == 3000 and b[1][1] > 3100
        assert 3915 <= b[2][0] <= 3925 and b[2][1] > 4240
        # loss of tracking and the dropout at the start are no blinks
        assert not any(on <= 2000 < off for on, off in b)
        assert b[0][0] > 20

    def test_excess(self):
        """the default test of the flanks: the change over many scales"""
        b = self.detect()
        assert len(b) == 3
        assert 965 <= b[0][0] <= 975 and 1105 <= b[0][1] <= 1115
        assert b[1][0] == 3000 and b[1][1] > 3100
        # the slow blink: its closing (1.9 units/ms) is too fast for the
        # pupil, its linear reopening (0.75 units/ms, 0.075 %/ms) is not
        assert 3915 <= b[2][0] <= 3925 and b[2][1] == 4050      # end-exclusive
        assert not any(on <= 2000 < off for on, off in b)
        # only a closing upwards or a reopening downwards: no blink
        from pypillometry.signal.preproc import detect_blinks
        sy = 1000 + np.random.default_rng(3).normal(0, 1, 2000)
        sy[970:1000] += np.linspace(0, 300, 30)
        sy[1000:1050] = np.nan
        sy[1050:1110] += np.linspace(300, 0, 60)
        blinks, other = detect_blinks(sy, 11, 0, 0.5, 5, method="excess", noise=1.0)
        assert blinks.tolist() == [] and other.tolist() == [[1000, 1049]]
        with pytest.raises(ValueError, match="noise"):
            detect_blinks(sy, 11, 0, 0.5, 5, method="excess")

    def test_excess_slow_concave_reopening(self):
        """a reopening that starts 26 % too low and recovers over about
        100 ms is part of the blink; it ends about where the rise has slowed
        to the rate"""
        x = 350 + np.random.default_rng(4).normal(0, 3, 3000)
        x[940:1000] -= np.linspace(0, 80, 60)
        x[1000:1100] = np.nan
        x[1100:] -= 90 * np.exp(-np.arange(1900) / 60)
        d = pp.EyeData(left_pupil=x, sampling_rate=1000, inplace=False)

        def last(**kw):
            return d.pupil.blinks_detect(inplace=False, **kw).get_blinks(
                "left", "pupil", units="samples")["left_pupil"].intervals[0][1]

        assert 1160 <= last() <= 1230

    def test_both_none_no_data(self):
        assert len(self.detect(require="both", method="velocity")) == 2   # not at 3000
        none = self.detect(require="none")                    # all dropouts, no flanks
        assert none == [(0, 20), (1000, 1050), (2000, 2050), (3000, 3050), (4000, 4050)]
        # a dropout without data on both sides (masked after it): no blink
        from pypillometry.signal.preproc import detect_blinks
        sy = 1000 + np.random.default_rng(2).normal(0, 1, 500)
        sy[:20] = np.nan
        unusable = np.zeros(500, dtype=bool)
        unusable[20:40] = True
        blinks, other = detect_blinks(sy, 11, 2.0, 5.0, 5, unusable=unusable)
        assert blinks.tolist() == [] and other.tolist() == [[0, 19]]

    def test_masked_next_to_dropout(self):
        """masked samples next to the missing ones belong to the dropout: the
        flanks are looked for beyond them; a masked stretch alone is no blink"""
        d = self.signal()
        lp = d.data["left_pupil"].copy()
        lp[4490:4500] -= np.linspace(0, 200, 10)
        d["left_pupil"] = lp                 # (replaces the masks: before the layer)
        m = np.zeros(len(d), dtype=bool)
        m[1050:1060] = True                  # a margin right after the first blink
        m[2990:3000] = True                  # ... and right before the third
        m[4500:4520] = True                  # masked only, with a jump before it
        d.data.set_layer("left_pupil", "user", m)
        assert d.mask("left", "pupil")[1050:1060].all()
        b = d.pupil.blinks_detect(inplace=False).get_blinks(
            "left", "pupil", units="samples")["left_pupil"].intervals
        assert len(b) == 3
        # found with its reopening beyond the margin
        assert 965 <= b[0][0] <= 975 and 1105 <= b[0][1] <= 1115
        # no flank before the third: it starts with its missing samples
        assert b[1][0] == 3000 and b[1][1] > 3100
        assert not any(a <= 4510 < e for a, e in b)

    def test_partial(self):
        d = self.signal().pupil.blinks_detect().pupil.blinks_detect_partial()
        part = d.get_layer_intervals("partial_blink", "left", "pupil",
                                     units="samples")["left_pupil"].intervals
        assert len(part) == 1 and 4990 <= part[0][0] <= 5005 and 5070 <= part[0][1] <= 5090
        assert len(d.get_blinks("left", "pupil")["left_pupil"]) == 3   # kept apart
        # a mask, interpolated only with partial=True
        assert d.mask("left", "pupil")[part[0][0]:part[0][1]].all()
        for partial in (False, True):
            r = d.pupil.blinks_interpolate(partial=partial, inplace=False)
            interp = r.data.get_layer("left_pupil", "interpolated")
            assert interp[part[0][0] + 5:part[0][1] - 5].all() == partial
        # re-running replaces them; a stricter threshold finds none
        d = d.pupil.blinks_detect_partial(rate=1e6)
        assert not d.data.get_layer("left_pupil", "partial_blink").any()

    def test_partial_policy(self):
        """transients and earlier partial blinks do not hide partial blinks"""
        def partial(d):
            return d.get_layer_intervals("partial_blink", "left", "pupil",
                                         units="samples")["left_pupil"].intervals
        d = self.signal().pupil.blinks_detect()
        expected = partial(d.pupil.blinks_detect_partial())
        assert len(expected) == 1
        t = d.pupil.mask_transients(free_rate="0.2%/ms")      # the dip, too
        a, b = expected[0]
        assert t.data.get_layer("left_pupil", "transient")[a:b].any()
        found = t.pupil.blinks_detect_partial()
        assert partial(found) == expected
        assert partial(found.pupil.blinks_detect_partial()) == expected
        # the transients are not changed
        np.testing.assert_array_equal(found.data.get_layer("left_pupil", "transient"),
                                      t.data.get_layer("left_pupil", "transient"))
        # any other policy: masked transients are not part of a partial blink
        for policy in ("strict", ["transient"], pp.MaskPolicy("*")):
            assert partial(t.pupil.blinks_detect_partial(policy=policy)) == []
        # other layers count by default
        m = d.set_layer_intervals("user", pp.Intervals([(a, b)], "samples"))
        assert partial(m.pupil.blinks_detect_partial()) == []

    def test_partial_direction(self):
        # short dips are found where they are; upward jumps (plateaus) and
        # the baseline between them are no partial blinks
        from pypillometry.signal.preproc import detect_partial_blinks
        y = 400 + np.random.default_rng(0).normal(0, 0.5, 3000)
        y[500:510] += 50                                # short plateau
        y[1000:1060] += 50                              # long plateau
        y[2000:2020] -= np.linspace(0, 80, 20)          # V-shaped dip
        y[2020:2040] -= np.linspace(80, 0, 20)
        for w in (11, 23, 45):
            found = detect_partial_blinks(y, w, 0.3, 1.5, 5, 1000)
            assert len(found) == 1, (w, found)
            assert 1990 <= found[0][0] <= 2010 and 2030 <= found[0][1] <= 2050

    def test_partial_bottom(self):
        # a step down and a later step up (e.g., two saccades) is not
        # V-shaped: no partial blink with max_bottom; the V is kept
        from pypillometry.signal.preproc import detect_partial_blinks
        y = 400 + np.random.default_rng(0).normal(0, 0.5, 3000)
        y[1000:1010] -= np.linspace(0, 50, 10)          # step down
        y[1010:1090] -= 50                              # flat bottom
        y[1090:1100] -= np.linspace(50, 0, 10)          # step up
        y[2000:2020] -= np.linspace(0, 80, 20)          # V-shaped dip
        y[2020:2040] -= np.linspace(80, 0, 20)
        found = detect_partial_blinks(y, 11, 0.3, 1.5, 5, 1000)
        assert len(found) == 2
        found = detect_partial_blinks(y, 11, 0.3, 1.5, 5, 1000, max_bottom=20)
        assert len(found) == 1 and 1990 <= found[0][0] <= 2010
        # the same with the excess test
        kw = dict(method="excess", noise=0.5, max_len=1000)
        assert len(detect_partial_blinks(y, 11, 0, 0.4, **kw)) == 2
        found = detect_partial_blinks(y, 11, 0, 0.4, max_bottom=20, **kw)
        assert len(found) == 1 and 1990 <= found[0][0] <= 2010

    def test_partial_excess(self):
        # V-shaped dips from their tips: upward plateaus, slow changes of the
        # pupil and dips that run into a dropout (a blink) are none
        from pypillometry.signal.preproc import detect_partial_blinks
        y = 400 + np.random.default_rng(0).normal(0, 0.5, 5000)
        y[500:510] += 50                                # short plateau
        y[1000:1060] += 50                              # long plateau
        y[2000:2020] -= np.linspace(0, 80, 20)          # V-shaped dip
        y[2020:2040] -= np.linspace(80, 0, 20)
        y[3000:3300] -= np.linspace(0, 20, 300)         # slow constriction
        y[3300:3600] -= np.linspace(20, 0, 300)
        y[4000:4020] -= np.linspace(0, 80, 20)          # closing of a blink
        y[4020:4060] = np.nan
        y[4060:4080] -= np.linspace(80, 0, 20)
        found = detect_partial_blinks(y, 11, 0, 0.4, method="excess", noise=0.5)
        assert len(found) == 1, found
        assert 1990 <= found[0][0] <= 2005 and 2035 <= found[0][1] <= 2050
        # the slow constriction with a rate the pupil cannot manage
        found = detect_partial_blinks(y, 11, 0, 0.01, method="excess", noise=0.5)
        assert any(f[0] < 3300 < f[1] for f in found.tolist())
        with pytest.raises(ValueError):
            detect_partial_blinks(y, 11, 0, 0.4, method="excess")
        with pytest.raises(ValueError):
            detect_partial_blinks(y, 11, 0, 0.4, method="spline")

    def test_policy(self):
        # masks of another criterion (e.g., offscreen) over the flanks
        d = self.signal()
        m = np.zeros(len(d), dtype=bool)
        m[960:1000] = m[1050:1120] = True
        d.data.set_layer("left_pupil", "offscreen", m)

        def first(policy):
            b = d.pupil.blinks_detect(policy=policy, inplace=False).get_blinks(
                "left", "pupil", units="samples")["left_pupil"].intervals
            return [iv for iv in b if iv[0] < 1500]

        assert first("strict") == []                      # the flanks are hidden
        found = first(pp.MaskPolicy("*", exclude=["offscreen"]))
        assert len(found) == 1 and found[0][0] < 1000 and found[0][1] > 1100
        assert first("raw") == found

    def test_flank_run(self):
        from pypillometry.signal.preproc import flank_run
        vel = np.zeros(20)
        vel[5:10] = -3                      # a fall before the gap at 10
        vel[3:5] = -1.5
        unusable = np.zeros(20, dtype=bool)
        unusable[10:] = True
        assert flank_run(vel, unusable, 9, -1, 1, 2, min_len=5) == (3, 9, True)
        assert flank_run(vel, unusable, 9, -1, 1, 2, min_len=6)[2] is False
        assert flank_run(vel, unusable, 10, -1, 1, 2) is None        # no data
        vel[9] = 0                          # an odd sample next to the gap
        assert flank_run(vel, unusable, 9, -1, 1, 2, 4)[2] is False
        assert flank_run(vel, unusable, 9, -1, 1, 2, 4, tolerance=1) == (3, 8, True)


class TestDetectTransients:
    """detect_transients(): flanks of dropouts (either way) and free
    transients; slow physiological changes are not transients"""

    @staticmethod
    def signal():
        rng = np.random.default_rng(1)
        x = 1000 + rng.normal(0, 2, 6000)
        # a blink with a slow tail after the reopening
        x[970:1000] -= np.linspace(0, 300, 30)
        x[1000:1050] = np.nan
        x[1050:1110] -= np.linspace(300, 100, 60)
        x[1110:1600] -= 100 * np.exp(-np.arange(490) / 100)
        # loss of tracking with a jump up right before it
        x[1990:2000] += np.linspace(0, 100, 10)
        x[2000:2100] = np.nan
        # a spike
        x[3000:3005] += np.linspace(0, 150, 5)
        x[3005:3010] += np.linspace(150, 0, 5)
        # a physiological constriction and recovery
        x[4000:4250] -= np.linspace(0, 50, 250)
        x[4250:4750] -= np.linspace(50, 0, 500)
        return x

    @staticmethod
    def detect(x, **kw):
        from pypillometry.signal.preproc import detect_transients, _velocity_profiles
        vb, _, inv = _velocity_profiles(x, 11)
        rsd = 1.4826 * np.median(np.abs(vb[~inv] - np.median(vb[~inv])))
        kw = {"free_high": 10 * rsd, "tolerance": 5, **kw}
        return detect_transients(x, 11, 2 * rsd, 5 * rsd, 5, **kw).tolist()

    def test_kinds(self):
        tr = self.detect(self.signal())
        assert len(tr) == 4
        closing, reopening, edge, spike = tr
        assert 960 <= closing[0] <= 972 and closing[1] == 999
        assert reopening[0] == 1050 and reopening[1] > 1150      # into the slow tail
        assert 1980 <= edge[0] <= 1991 and edge[1] == 1999        # a jump up
        assert spike[0] <= 3000 and spike[1] >= 3009              # in place
        assert not any(a < 4750 and b > 4000 for a, b in tr)      # physiology

    def test_without_free_transients(self):
        tr = self.detect(self.signal(), free_high=None)
        assert len(tr) == 3 and not any(a <= 3005 <= b for a, b in tr)

    def test_masked_samples_end_a_transient(self):
        x = self.signal()
        unusable = np.zeros(len(x), dtype=bool)
        unusable[980:985] = True
        tr = self.detect(x, unusable=unusable)
        # not in a transient, and not merged across
        assert not any(a <= i <= b for a, b in tr for i in range(980, 985))
        assert [985, 999] in tr

    def test_flank_next_to_masked_samples(self):
        """a masked stretch is a dropout too: the flank next to it is found,
        also if it is the margin of another mask right at a missing run"""
        x = self.signal()
        unusable = np.zeros(len(x), dtype=bool)
        unusable[1050:1060] = True          # a margin right after the blink
        tr = self.detect(x, unusable=unusable, free_high=None)
        assert any(a == 1060 and b > 1100 for a, b in tr)     # the reopening
        # a masked stretch without missing samples: a jump right before it
        x = 1000 + np.random.default_rng(2).normal(0, 2, 2000)
        x[990:1000] += np.linspace(0, 100, 10)
        x[1000:1020] += 100
        unusable = np.zeros(len(x), dtype=bool)
        unusable[1000:1020] = True
        tr = self.detect(x, unusable=unusable, free_high=None)
        assert any(985 <= a <= 991 and b == 999 for a, b in tr)

    def test_bridge(self):
        from pypillometry.signal.preproc import flank_run
        vel = np.array([0, 3, 3, 0.5, 3, 3, 0, 0], dtype=float)
        unusable = np.zeros(8, dtype=bool)
        assert flank_run(vel, unusable, 1, +1, 1, 2, sign=1)[:2] == (1, 2)
        assert flank_run(vel, unusable, 1, +1, 1, 2, sign=1, bridge=1)[:2] == (1, 5)


class TestExcessFlank:
    """excess_flank() / detect_transients_excess(): flanks of dropouts that
    change faster than the pupil can manage, over many scales"""

    P, NOISE = 350.0, 3.0
    RATE = 0.1 / 100 * 350          # 0.1 %/ms at 1000 Hz, per sample

    def signal(self, seed):
        x = self.P + np.random.default_rng(seed).normal(0, self.NOISE, 3000)
        x[1000:1100] = np.nan
        # a concave reopening: 90 units (26 %) too low, recovers with 60 ms
        x[1100:] -= 90 * np.exp(-np.arange(1900) / 60)
        return x

    def detect(self, x, **kw):
        from pypillometry.signal.preproc import detect_transients_excess
        return detect_transients_excess(x, self.RATE, self.NOISE, **kw).tolist()

    def test_concave_reopening(self):
        """found; it ends about where the rise has slowed to `rate`"""
        # slope 90/60 exp(-t/60) = rate at t = 60 ln(90 / (60 rate)) ~ 87
        for seed in range(5):
            tr = self.detect(self.signal(seed))
            assert len(tr) == 1 and tr[0][0] == 1100
            assert 1160 <= tr[0][1] <= 1230
            # too slow for a short window: the mean rate over the first
            # 100 ms is about 0.2 %/ms, the last 100 ms of it 0.1 %/ms

    def test_closing_side(self):
        x = self.P + np.random.default_rng(1).normal(0, self.NOISE, 3000)
        x[940:1000] -= np.linspace(0, 80, 60)
        x[1000:1100] = np.nan
        tr = self.detect(x)
        assert len(tr) == 1 and 930 <= tr[0][0] <= 950 and tr[0][1] == 999

    def test_real_dilation_not_masked(self):
        """a linear change at 0.07 %/ms right after a dropout"""
        for seed in range(5):
            x = self.P + np.random.default_rng(seed).normal(0, self.NOISE, 3000)
            x[1000:1050] = np.nan
            x[1050:1550] += 0.07 / 100 * self.P * np.arange(500)
            x[1550:] += 0.07 / 100 * self.P * 500
            assert self.detect(x) == []

    def test_short_stretch_between_dropouts(self):
        """a short stretch is tested over its length"""
        rng = np.random.default_rng(2)
        x = self.P + rng.normal(0, self.NOISE, 3000)
        x[1000:1100] = np.nan
        x[1100:1140] -= np.linspace(100, 40, 40)       # 60 units in 40 ms
        x[1140:1200] = np.nan
        x[2000:2100] = np.nan                          # a clean short stretch
        x[2140:2200] = np.nan
        tr = self.detect(x)
        assert tr == [[1100, 1139]]

    def test_masked_samples(self):
        """masked samples are dropouts too, and a flank stops at them"""
        x = self.signal(3)
        unusable = np.zeros(len(x), dtype=bool)
        unusable[1100:1110] = True
        tr = self.detect(x, unusable=unusable)
        assert len(tr) == 1 and tr[0][0] == 1110

    def test_sign(self):
        """a fixed direction of the change: a jump down after the dropout is
        not a rise"""
        from pypillometry.signal.preproc import excess_flank
        x = self.signal(4)
        unusable = np.isnan(x)
        assert excess_flank(x, unusable, 1100, +1, self.RATE, self.NOISE, sign=1)[2]
        assert not excess_flank(x, unusable, 1100, +1, self.RATE, self.NOISE, sign=-1)[2]

    def test_max_gap(self):
        """a short gap during the reopening: the flank goes on after it"""
        from pypillometry.signal.preproc import excess_flank
        x = self.signal(5)
        x[1130:1132] = np.nan
        unusable = np.isnan(x)
        f = excess_flank(x, unusable, 1100, +1, self.RATE, self.NOISE, sign=1)
        assert f == (1100, 1129, True)                       # stops at the gap
        f = excess_flank(x, unusable, 1100, +1, self.RATE, self.NOISE, sign=1, max_gap=2)
        assert f[2] and f[1] >= 1160                         # goes on
        f = excess_flank(x, unusable, 1100, +1, self.RATE, self.NOISE, sign=1, max_gap=1)
        assert f[1] == 1129                                  # gap too long

    def test_max_gap_in_detection(self):
        x = self.signal(5)
        x[1130:1132] = np.nan
        assert self.detect(x)[0][1] == 1129
        assert self.detect(x, max_gap=2)[0][1] >= 1160

    def test_edges(self):
        from pypillometry.signal.preproc import excess_flank
        x = np.full(100, 300.0)
        unusable = np.zeros(100, dtype=bool)
        assert excess_flank(x, unusable, 100, +1, 0.3, 1.0) is None
        unusable[50] = True
        assert excess_flank(x, unusable, 50, +1, 0.3, 1.0) is None
        assert excess_flank(x, unusable, 51, +1, 0.3, 1.0) == (51, 51, False)


class TestMaskTransients:
    """d.pupil.mask_transients(): layer "transient" of the pupil"""

    #: thresholds relative to the velocity (the slow synthetic reopening,
    #: about 0.17 %/ms, is below the default rate)
    SD = dict(rate="5sd", free_rate="10sd", winsize=22, method="velocity")

    def data(self):
        x = TestDetectTransients.signal()
        return pp.EyeData(left_pupil=x, sampling_rate=500, inplace=False)

    def test_layer(self):
        d = self.data().pupil.mask_transients(**self.SD)
        iv = d.get_layer_intervals("transient", "left", "pupil",
                                   units="samples")["left_pupil"].intervals
        assert len(iv) == 4
        assert d.mask("left", "pupil")[d.data.get_layer("left_pupil", "transient")].all()
        # in the quality report and the layer table
        r = d.quality_report()
        assert r["artifacts"]["left"]["transient_pct"].value > 0
        assert "transient" in d.summary()["layers"]["left pupil"]

    def test_options_and_rerun(self):
        d = self.data()
        n_all = len(d.pupil.mask_transients(**self.SD).get_layer_intervals(
            "transient", "left", "pupil")["left_pupil"])
        e = d.pupil.mask_transients(**{**self.SD, "free_rate": None})
        assert len(e.get_layer_intervals("transient", "left", "pupil")["left_pupil"]) == n_all - 1
        # re-running replaces the layer (the layer itself is not "masked" for it)
        e = e.pupil.mask_transients(**self.SD)
        assert len(e.get_layer_intervals("transient", "left", "pupil")["left_pupil"]) == n_all
        with pytest.raises(ValueError, match="%/ms"):
            d.pupil.mask_transients(rate="fast")

    def test_rates(self):
        """the forms of a rate; %/ms also on scaled data"""
        x = 1000 + np.random.default_rng(4).normal(0, 0.5, 3000)
        x[1000:1010] -= np.linspace(0, 150, 10)    # 15 % within 20 ms
        x[1010:1050] = np.nan
        x[1500:1750] -= np.linspace(0, 100, 250)   # 10 % within 500 ms: physiology
        x[1750:] -= 100
        d = pp.EyeData(left_pupil=x, sampling_rate=500, inplace=False)

        def found(e, **kw):
            m = e.pupil.mask_transients(inplace=False, **kw).data.get_layer(
                "left_pupil", "transient")
            return m[990:1010].any(), m[1490:].any()

        assert found(d) == (True, False)                         # 0.3 %/ms
        assert found(d.scale(inplace=False)) == (True, False)    # the same on scaled data
        assert found(d, rate=3.0, free_rate=6.0) == (True, False)    # units per ms
        assert found(d, rate="20%/ms", free_rate=None) == (False, False)
        # %/ms needs the pupil size
        z = pp.EyeData(left_pupil=x - np.nanmedian(x), sampling_rate=500, inplace=False)
        with pytest.raises(ValueError, match="pupil size"):
            z.pupil.mask_transients()
        assert found(z, rate="5sd", free_rate="10sd")[0]

    def test_rate_relative_to_the_local_level(self):
        """%/ms refers to the local pupil size: the same absolute change is
        a transient where the pupil is small, not where it is large"""
        rng = np.random.default_rng(5)
        x = 1000 + rng.normal(0, 0.2, 60000)
        x[30000:] -= 500                            # half the size from here
        for at in (15000, 45000):                   # 2 units/ms for 20 ms
            x[at:at + 10] += np.linspace(0, 40, 10)
            x[at + 10:] += 40
        d = pp.EyeData(left_pupil=x, sampling_rate=500, inplace=False)
        fine = dict(scales=["2 s", "4 s", "8 s", "16 s"])     # the default is coarser
        m = d.pupil.mask_transients(rate="0.3%/ms", free_rate="0.3%/ms",
                                    level=fine).data.get_layer("left_pupil", "transient")
        # 0.3 %/ms: 3 units/ms at 1000, 1.5 units/ms at 500
        assert not m[14990:15020].any() and m[44990:45020].any()

    def test_method_excess(self):
        """the slow reopening (0.17 %/ms) is below the default rate of the
        velocity, but found as an excess change over many scales (the
        default)"""
        x = 1000 + np.random.default_rng(6).normal(0, 2, 6000)
        x[1000:1050] = np.nan
        x[1050:] -= 250 * np.exp(-np.arange(4950) / 50)
        d = pp.EyeData(left_pupil=x, sampling_rate=500, inplace=False)
        kw = dict(inplace=False, free_rate=None)
        m = d.pupil.mask_transients(method="velocity", **kw).data.get_layer(
            "left_pupil", "transient")
        e = d.pupil.mask_transients(**kw).data.get_layer(
            "left_pupil", "transient")
        # slows to the rate (1 unit/ms) after 100 ln(2.5) ~ 92 ms (46 samples)
        assert e[1050:1085].all() and not e[1120:].any()
        assert e.sum() > m.sum()
        with pytest.raises(ValueError, match="method"):
            d.pupil.mask_transients(method="fast")

    def test_policy_name_before_use(self):
        # a standard layer: a policy may name it before it is set
        d = self.data()
        d.pupil.blinks_detect(policy=pp.MaskPolicy("*", exclude=["transient"]))


class TestMaxGap:
    """flanks and transients go on across short runs of missing or masked
    samples (max_gap)"""

    def test_flank_run(self):
        from pypillometry.signal.preproc import flank_run
        vel = np.array([0, 3, 3, 0, 0, 3, 3, 0, 0, 0], dtype=float)
        unusable = np.zeros(10, dtype=bool)
        unusable[3:5] = True
        assert flank_run(vel, unusable, 1, +1, 1, 2, sign=1)[:2] == (1, 2)
        assert flank_run(vel, unusable, 1, +1, 1, 2, sign=1, max_gap=1)[:2] == (1, 2)
        run = flank_run(vel, unusable, 1, +1, 1, 2, min_len=4, sign=1, max_gap=2)
        assert run == (1, 6, True)                    # the gap does not count
        # no continuation right after the gap: the run ends before it
        vel[5] = 0
        assert flank_run(vel, unusable, 1, +1, 1, 2, sign=1, max_gap=2)[:2] == (1, 2)

    @staticmethod
    def signal():
        rng = np.random.default_rng(3)
        x = 1000 + rng.normal(0, 0.2, 3000)
        x[970:1000] -= np.linspace(0, 300, 30)
        x[1000:1050] = np.nan
        x[1050:1080] -= np.linspace(300, 10, 30)      # fast reopening
        x[1080:1180] -= np.linspace(10, 0, 100)       # slow end (0.05/ms): below `vel`
        x[1100:1102] = np.nan                         # a short dropout in it
        return x

    def test_blink_goes_on(self):
        d = pp.EyeData(left_pupil=self.signal(), sampling_rate=500, inplace=False)
        def blinks(**kw):
            # absolute thresholds: the gap, not the noise, ends the flank
            return d.pupil.blinks_detect(inplace=False, flank_rate=1.0, flank_rate_min=0.02,
                                         method="velocity", **kw).get_blinks(
                "left", "pupil", units="samples")["left_pupil"].intervals
        assert blinks(max_gap=0)[0][1] <= 1100        # stops at the gap
        assert blinks()[0][1] >= 1150                 # default 5 ms: goes on

    def test_transient_goes_on_masked(self):
        x = self.signal()
        x[1100:1102] = x[1099]                        # data, but masked
        d = pp.EyeData(left_pupil=x, sampling_rate=500, inplace=False)
        d.data.set_layer("left_pupil", "user", np.isin(np.arange(3000), [1100, 1101]))
        def last(**kw):
            m = d.pupil.mask_transients(inplace=False, rate=1.0, rate_min=0.02, free_rate=None,
                                        winsize=45, method="velocity", **kw).data.get_layer(
                "left_pupil", "transient")
            return np.flatnonzero(m[:2000])[-1]
        assert last(max_gap=0) < 1100
        assert last() >= 1150


class TestIslands:
    """find_islands() and d.mask_islands(): short stretches of data between
    unusable ones; short gaps do not separate"""

    def test_find_islands(self):
        from pypillometry.signal.preproc import find_islands
        u = np.ones(100, dtype=bool)
        u[10:30] = False
        u[33:60] = False                      # 30-32: an island
        u[70:72] = False                      # a gap of 2: bridged
        u[80::3] = False                      # thinned out
        np.testing.assert_array_equal(np.flatnonzero(find_islands(u, 9, 2)), [30, 31, 32])
        # without bridging, the thinned-out data fall apart
        assert find_islands(u, 9, 0)[80:].sum() > 0
        # sparse segments with min_density (60-99: 78% usable)
        dense = find_islands(u, 9, 2, min_density=0.8)
        assert dense[60:].sum() == u[60:].sum() and dense[30:33].all()
        assert not find_islands(u, 9, 2, min_density=0.7)[60:].any()
        # at the start and the end
        v = np.zeros(50, dtype=bool)
        v[:3] = v[47:] = True
        assert find_islands(v, 9).sum() == 6
        assert not find_islands(np.zeros(5, dtype=bool), 2).any()

    def test_mask_islands(self):
        x = 1000 + np.random.default_rng(1).normal(0, 1, 2000)
        x[100:200] = np.nan
        x[205:300] = np.nan                   # 200-204 (10 ms): an island
        x[500:2000:3] = np.nan                # thinned out: not islands
        d = pp.EyeData(left_pupil=x, sampling_rate=500, inplace=False)
        d.data.set_layer("left_pupil", "offscreen", np.isin(np.arange(2000), range(400, 450)))
        d.data.set_layer("left_pupil", "offscreen", np.isin(np.arange(2000), range(452, 480)))
        e = d.mask_islands()
        isl = e.data.get_layer("left_pupil", "island")
        np.testing.assert_array_equal(np.flatnonzero(isl), list(range(200, 205)) + [450, 451])
        assert e.mask("left", "pupil")[isl].all()
        # in the quality report; running again gives the same; as a step
        assert e.quality_report()["artifacts"]["left"]["island_pct"].value > 0
        np.testing.assert_array_equal(e.mask_islands().data.get_layer("left_pupil", "island"), isl)
        np.testing.assert_array_equal((d | pp.mask_islands()).data.get_layer(
            "left_pupil", "island"), isl)
        with pytest.raises(ValueError, match="min_density"):
            d.mask_islands(min_density=2)

    def test_find_islands_min_dev(self):
        from pypillometry.signal.preproc import find_islands
        u = np.ones(100, dtype=bool)
        u[10:30] = u[35:60] = u[65:80] = False         # 30-34 and 60-64: short
        ratio = np.ones(100)
        ratio[30:35] = 0.3                             # far out
        ratio[60:65] = 0.9                             # plausible
        np.testing.assert_array_equal(np.flatnonzero(find_islands(u, 9, ratio=ratio,
                                                                  min_dev=0.4)),
                                      [30, 31, 32, 33, 34])
        assert find_islands(u, 9)[60:65].all()        # without min_dev: both
        with pytest.raises(ValueError, match="ratio"):
            find_islands(u, 9, min_dev=0.4)

    def test_mask_islands_min_dev_and_layer(self):
        x = 1000 + np.random.default_rng(1).normal(0, 1, 5000)
        x[1000:1100] = x[1160:1300] = np.nan           # 1100-1159 (60 ms) at 25 %
        x[1100:1160] = 250
        x[3000:3100] = x[3160:3300] = np.nan           # 3100-3159 at the usual size
        x[2000:2100] = x[2120:2200] = np.nan           # 2100-2119 (20 ms) at the usual size
        d = pp.EyeData(left_pupil=x, sampling_rate=1000, inplace=False)
        far = d.mask_islands(max_duration=100, min_dev=0.4).data.get_layer(
            "left_pupil", "island")
        np.testing.assert_array_equal(np.flatnonzero(far), np.arange(1100, 1160))
        # two settings in two layers: each call replaces only its own layer
        e = (d.mask_islands(max_duration=50)
             .mask_islands(max_duration=100, min_dev=0.4, layer="island_far"))
        short = e.data.get_layer("left_pupil", "island")
        np.testing.assert_array_equal(np.flatnonzero(short), np.arange(2100, 2120))
        np.testing.assert_array_equal(e.data.get_layer("left_pupil", "island_far"), far)
        assert e.mask("left", "pupil")[far | short].all()
        with pytest.raises(ValueError, match="not allowed"):
            d.mask_islands(layer="interpolated")
        with pytest.raises(ValueError, match="only for the pupil"):
            pp.EyeData(left_x=x, left_y=x, left_pupil=x, sampling_rate=1000).mask_islands(
                variables=["x", "pupil"], min_dev=0.4)
        with pytest.raises(ValueError, match="pupil size"):
            pp.EyeData(left_pupil=x - 1000, sampling_rate=1000).mask_islands(min_dev=0.4)


class TestComb:
    """detect_comb() and d.pupil.mask_comb(): short drops of the pupil that
    come back up within a few samples"""

    @staticmethod
    def signal(n=4000, seed=1):
        rng = np.random.default_rng(seed)
        x = 1000 + np.cumsum(rng.normal(0, 0.3, n)) + rng.normal(0, 1, n)
        teeth = [(s, s + 3) for s in range(1000, 2000, 50)]
        for a, b in teeth:
            x[a:b] -= 50
        return x, teeth

    def test_detect_comb(self):
        from pypillometry.signal.preproc import detect_comb
        x, teeth = self.signal()
        found = detect_comb(x, 15, 30)
        expected = np.zeros(len(x), dtype=bool)
        for a, b in teeth:
            expected[a:b] = True
        np.testing.assert_array_equal(found, expected)
        # wider than the closing: not a tooth; NaN: never a tooth
        y = x.copy()
        y[3000:3030] -= 50
        y[3500:3510] = np.nan
        found = detect_comb(y, 15, 30)
        assert not found[3000:3030].any() and not found[3500:3510].any()

    def test_short_gaps(self):
        """a low sample at the edge of a short gap is a tooth (with max_gap);
        the flank next to a long gap (a blink) is not"""
        from pypillometry.signal.preproc import detect_comb
        rng = np.random.default_rng(2)
        x = 1000 + rng.normal(0, 1, 2000)
        x[500:530] = np.nan                 # a 30-sample gap with low edges
        x[499] = x[530] = 950
        x[1000:1300] = np.nan               # a blink with steep flanks
        x[990:1000] = np.linspace(1000, 800, 10)
        x[1300:1310] = np.linspace(800, 1000, 10)
        old = detect_comb(x, 15, 30)
        new = detect_comb(x, 15, 30, max_gap=50)
        assert not old[499] and not old[530]
        assert new[499] and new[530]
        assert not new[985:1315].any()      # the blink is left alone
        assert new.sum() == 2
        # a dense comb: low samples between dropouts closer than the closing
        y = 1000 + rng.normal(0, 1, 400)
        for s in range(100, 300, 8):
            y[s:s + 3] = np.nan
            y[s - 1] = y[s + 3] = 950
        found = detect_comb(y, 15, 30, max_gap=50)
        low = np.isfinite(y) & (y < 960)
        assert found[low].all() and not found[np.isfinite(y) & ~low].any()

    def test_mask_comb(self):
        x, teeth = self.signal()
        d = pp.EyeData(left_pupil=x, sampling_rate=1000, inplace=False)
        e = d.pupil.mask_comb()
        comb = e.data.get_layer("left_pupil", "comb")
        expected = np.zeros(len(x), dtype=bool)
        for a, b in teeth:
            expected[a - 2:b + 2] = True          # margin 2 ms
        np.testing.assert_array_equal(comb, expected)
        assert e.mask("left", "pupil")[comb].all()
        assert len(e.get_layer_intervals("comb", "left", "pupil")["left_pupil"]) == len(teeth)
        # in the quality report; running again gives the same; as a step
        assert e.quality_report()["artifacts"]["left"]["comb_pct"].value > 0
        np.testing.assert_array_equal(e.pupil.mask_comb().data.get_layer("left_pupil", "comb"),
                                      comb)
        np.testing.assert_array_equal(
            (d | pp.pupil.mask_comb()).data.get_layer("left_pupil", "comb"), comb)
        # deeper threshold (in % or units) finds nothing; scaled data: same teeth
        assert not d.pupil.mask_comb(depth="10%").data.get_layer("left_pupil", "comb").any()
        assert not d.pupil.mask_comb(depth=100).data.get_layer("left_pupil", "comb").any()
        np.testing.assert_array_equal(
            d.scale().pupil.mask_comb().data.get_layer("left_pupil", "comb"), comb)
        with pytest.raises(ValueError, match="depth"):
            d.pupil.mask_comb(depth="3sd")


class TestLocalLevel:
    """local_level(): a robust multi-scale moving median"""

    SCALES = [200, 400, 800, 1600, 3200]          # 2-32 s at 100 Hz

    @staticmethod
    def signal(n=60000, seed=1):
        rng = np.random.default_rng(seed)
        return 1000 + rng.normal(0, 2, n)

    def test_follows_level_changes(self):
        from pypillometry.signal.preproc import local_level
        x = self.signal()
        x[30000:] *= 0.7                          # -30 %: larger than max_dev
        lev, sc = local_level(x, self.SCALES)
        assert abs(lev[20000] - 1000) < 5 and abs(lev[40000] - 700) < 5
        assert (sc[[20000, 40000]] == 0).all()   # the finest scale

    def test_artifact_does_not_pull(self):
        from pypillometry.signal.preproc import local_level
        x = self.signal()
        x[10000:10030] -= 300                     # a box dip of 300 ms
        lev, _ = local_level(x, self.SCALES)
        assert abs(lev[10015] - 1000) < 5

    def test_gaps_and_plateaus_lead_to_coarser_scales(self):
        from pypillometry.signal.preproc import local_level
        x = self.signal()
        x[20000:20300] = np.nan                   # mostly missing: 2 s window fails
        x[40000:40150] = 600                      # a plateau of 1.5 s: 2 s window deviates
        lev, sc = local_level(x, self.SCALES)
        assert sc[20150] > 0 and abs(lev[20150] - 1000) < 5
        assert sc[40075] > 0 and abs(lev[40075] - 1000) < 50   # 4 s window: 37 % plateau

    def test_fallback_and_details(self):
        from pypillometry.signal.preproc import local_level
        x = np.full(1000, np.nan)
        x[::50] = 1000.                           # too sparse for any window
        lev, sc = local_level(x, [100, 200], min_coverage=0.5)
        assert (sc == -1).all() and np.allclose(lev, 1000)
        lev, sc = local_level(np.full(100, np.nan), [10])
        assert np.isnan(lev).all()
        x = self.signal(5000)
        lev, sc, info = local_level(x, [100, 400, 10000], details=True)
        assert info["scales"] == [100, 400]       # longer than the signal: left out
        assert len(info["median"]) == 2 and len(info["centers"][0]) == len(info["coverage"][0])


class TestLocalLevelEyeData:
    """d.local_level() and d.plot.plot_local_level()"""

    def data(self):
        x = TestLocalLevel.signal()
        x[30000:] *= 0.7
        return pp.EyeData(left_pupil=x, sampling_rate=100, inplace=False)

    def test_method(self):
        d = self.data()
        fine = ["2 s", "4 s", "8 s", "16 s", "32 s"]
        level, scale = d.local_level("left", scales=fine)
        assert abs(level[20000] - 1000) < 5 and abs(level[40000] - 700) < 5
        assert scale[20000] == 2.0                      # seconds
        assert d.local_level("left")[1][20000] in (30, 60, 120, 240)   # the default
        # masked samples do not count
        d.data.set_layer("left_pupil", "user", np.arange(len(d)) >= 30000)
        level, scale = d.local_level("left", scales=fine)
        assert abs(level[40000] - 1000) < 5 and np.isinf(scale[40000])
        lev, sc, info = d.local_level("left", scales=fine, details=True)
        assert info["scales"][0] == 2.0 and len(info["median"]) == len(info["scales"])
        with pytest.raises(KeyError):
            d.local_level("right")

    def test_plot(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = self.data().plot.plot_local_level(units="sec", plot_range=(250, 350))
        assert len(fig.axes) >= 2
        plt.close("all")


def test_local_level_on_scaled_data():
    x = TestLocalLevel.signal()
    x[30000:] *= 0.7
    d = pp.EyeData(left_pupil=x, sampling_rate=100, inplace=False)
    lev, sc = d.local_level("left")
    ds = d.scale(inplace=False)
    lev_s, sc_s = ds.local_level("left")
    s, c = ds.params["scale"]["scale"]["left_pupil"], ds.params["scale"]["center"]["left_pupil"]
    np.testing.assert_allclose(lev_s * s + c, lev, rtol=1e-9)
    np.testing.assert_array_equal(sc_s, sc)


class TestLevelSettings:
    """level= in the rate functions and plot_local_level(scales=...)"""

    def data(self):
        rng = np.random.default_rng(5)
        x = 1000 + rng.normal(0, 0.2, 60000)
        x[30000:] -= 500
        for at in (15000, 45000):                   # 2 units/ms for 20 ms
            x[at:at + 10] += np.linspace(0, 40, 10)
            x[at + 10:] += 40
        return pp.EyeData(left_pupil=x, sampling_rate=500, inplace=False)

    def test_level(self):
        d = self.data()
        kw = dict(rate="0.3%/ms", free_rate="0.3%/ms")
        local = d.pupil.mask_transients(level=dict(scales=["2 s", "4 s", "8 s"]), **kw
                                        ).data.get_layer("left_pupil", "transient")
        assert local[44990:45020].any()
        # scales longer than the recording (120 s): the median of all samples,
        # 0.3 %/ms of ~770 = 2.3 units/ms: the change is not found
        glob = d.pupil.mask_transients(level=dict(scales=["200 s"]), **kw).data.get_layer(
            "left_pupil", "transient")
        assert not glob[44990:45020].any()
        with pytest.raises(ValueError, match="level="):
            d.pupil.mask_transients(level=dict(window=3), **kw)
        # in the other functions too
        d.pupil.blinks_detect(level=dict(max_dev=0.1), flank_rate="0.3%/ms")
        d.pupil.blinks_detect_partial(level=dict(min_coverage=0.8), rate="1%/ms")
        d.pupil.blinks_interpolate(level=dict(scales=["8 s", "16 s"]), rate_onset="0.3%/ms",
                                   inplace=False)

    def test_plot_settings(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = self.data().plot.plot_local_level(scales=["8 s", "16 s"], max_dev=0.1, units="sec")
        leg = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert leg[:2] == ["8 s", "16 s"]
        plt.close("all")
