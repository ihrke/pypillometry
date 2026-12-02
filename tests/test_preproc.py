import unittest
import numpy as np
from pypillometry.signal.preproc import smooth_window, velocity_savgol, detect_blinks_velocity, detect_blinks_zero, blink_onsets_mahot, interpolate_blinks_kalman, interpolate_blinks_mahot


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


class TestDetectBlinksVelocity(unittest.TestCase):
    """Tests for detect_blinks_velocity() with asymmetric smoothing"""
    
    def test_handles_nan_without_crashing(self):
        """Should handle NaN values without crashing"""
        # Create signal with NaN gaps (typical eye tracker output)
        signal = np.ones(500) * 1000
        signal[100:150] = np.nan  # Missing data
        
        # Should not raise an error
        blinks = detect_blinks_velocity(signal, smooth_winsize=5, 
                                        vel_onset=-50, vel_offset=50,
                                        min_onset_len=1, min_offset_len=1)
        
        # Should return an array (may be empty for this signal)
        self.assertIsInstance(blinks, np.ndarray)
    
    def test_detects_velocity_based_blinks(self):
        """Should detect blinks based on velocity changes before/after invalid regions"""
        # Create signal with two blinks to avoid edge case in filtering logic
        signal = np.ones(500) * 1000
        
        # First blink
        signal[90:100] = np.linspace(1000, 100, 10)  # gradual drop
        signal[100:120] = 0  # blink
        signal[120:130] = np.linspace(100, 1000, 10)  # gradual rise
        
        # Second blink (needed to avoid edge case in onset detection)
        signal[200:210] = np.linspace(1000, 100, 10)  # gradual drop
        signal[210:230] = 0  # blink
        signal[230:240] = np.linspace(100, 1000, 10)  # gradual rise
        
        blinks = detect_blinks_velocity(signal, smooth_winsize=5, 
                                        vel_onset=-50, vel_offset=50,
                                        min_onset_len=2, min_offset_len=2)
        
        # Should detect at least one blink based on velocity changes
        self.assertGreaterEqual(len(blinks), 1)
    
    def test_all_invalid(self):
        """All samples NaN or zero: no blinks, no error"""
        for signal in [np.full(200, np.nan), np.zeros(200)]:
            blinks = detect_blinks_velocity(signal, smooth_winsize=5,
                                            vel_onset=-10, vel_offset=10)
            self.assertEqual(len(blinks), 0)

    def test_offset_inclusive_without_recovery(self):
        """Blink without offset ends at the last sample (inclusive)"""
        signal = np.ones(200) * 1000
        signal[40:50] = np.linspace(1000, 100, 10)
        signal[50:60] = 0
        signal[60:70] = np.linspace(100, 1000, 10)
        signal[140:150] = np.linspace(1000, 100, 10)
        signal[150:] = 0
        blinks = detect_blinks_velocity(signal, smooth_winsize=5,
                                        vel_onset=-50, vel_offset=50,
                                        min_onset_len=2, min_offset_len=2)
        self.assertEqual(len(blinks), 2)
        self.assertEqual(blinks[-1][1], len(signal) - 1)

    def test_min_len_counts_samples(self):
        """Runs with exactly min_onset_len/min_offset_len samples count"""
        signal = np.ones(200) * 1000
        signal[45:55] = np.linspace(1000, 100, 10)
        signal[55:80] = 100
        signal[80:90] = np.linspace(100, 1000, 10)
        kw = dict(smooth_winsize=5, vel_onset=-50, vel_offset=50)
        # the one-sided velocities of the detection are lines (polyorder 1)
        n_on = np.sum(velocity_savgol(signal, 5, polyorder=1, direction="backward") <= -50)
        n_off = np.sum(velocity_savgol(signal, 5, polyorder=1, direction="forward") >= 50)
        self.assertGreater(n_on, 1)
        self.assertGreater(n_off, 1)
        self.assertEqual(len(detect_blinks_velocity(
            signal, min_onset_len=n_on, min_offset_len=n_off, **kw)), 1)
        self.assertEqual(len(detect_blinks_velocity(
            signal, min_onset_len=n_on + 1, min_offset_len=n_off, **kw)), 0)
        # without a valid offset, the blink lasts until the end
        blinks = detect_blinks_velocity(
            signal, min_onset_len=n_on, min_offset_len=n_off + 1, **kw)
        self.assertEqual(len(blinks), 1)
        self.assertEqual(blinks[0][1], len(signal) - 1)

    def test_blink_at_end_without_offsets(self):
        """A blink without recovery is found even if there are no offsets"""
        signal = np.ones(200) * 1000
        signal[150:160] = np.linspace(1000, 100, 10)
        signal[160:] = 100
        blinks = detect_blinks_velocity(signal, smooth_winsize=5,
                                        vel_onset=-50, vel_offset=50)
        self.assertEqual(len(blinks), 1)
        self.assertLess(blinks[0][0], 160)
        self.assertEqual(blinks[0][1], len(signal) - 1)

    def test_max_blink_samples(self):
        """Onsets without an offset within max_blink_samples are dropped"""
        signal = np.ones(400) * 1000
        signal[40:50] = np.linspace(1000, 100, 10)   # onset, no offset nearby
        signal[50:200] = 100
        signal[200:210] = np.linspace(100, 1000, 10) # offset far away
        signal[300:310] = np.linspace(1000, 100, 10) # short blink
        signal[310:320] = 100
        signal[320:330] = np.linspace(100, 1000, 10)
        kw = dict(smooth_winsize=5, vel_onset=-50, vel_offset=50,
                  min_onset_len=2, min_offset_len=2)
        self.assertEqual(len(detect_blinks_velocity(signal, **kw)), 2)
        blinks = detect_blinks_velocity(signal, max_blink_samples=60, **kw)
        self.assertEqual(len(blinks), 1)
        self.assertGreater(blinks[0][0], 250)

    def test_onset_without_offset_before_next_blink(self):
        """an onset followed by another onset does not take the offset of
        the next blink (the signal between them is not a blink)"""
        signal = np.ones(400) * 1000
        signal[40:50] = np.linspace(1000, 700, 10)   # drop, slow recovery
        signal[50:150] = np.linspace(700, 1000, 100)
        signal[200:210] = np.linspace(1000, 100, 10) # blink
        signal[210:230] = 0
        signal[230:240] = np.linspace(100, 1000, 10)
        blinks = detect_blinks_velocity(signal, smooth_winsize=5, vel_onset=-20,
                                        vel_offset=50, min_onset_len=2, min_offset_len=2)
        self.assertEqual(len(blinks), 1)
        self.assertGreater(blinks[0][0], 190)
        self.assertGreaterEqual(blinks[0][1], 230)

    def test_returns_empty_for_flat_signal(self):
        """Flat signal should have no blinks"""
        signal = np.ones(200) * 100
        blinks = detect_blinks_velocity(signal, smooth_winsize=5,
                                        vel_onset=-10, vel_offset=10)
        self.assertEqual(len(blinks), 0)
    
    def test_blink_indices_valid(self):
        """Blink onset should be before offset"""
        signal = np.ones(200) * 100
        signal[50:60] = 0  # Blink
        
        blinks = detect_blinks_velocity(signal, smooth_winsize=5,
                                        vel_onset=-5, vel_offset=5,
                                        min_onset_len=1, min_offset_len=1)
        
        for onset, offset in blinks:
            self.assertLess(onset, offset)
            self.assertGreaterEqual(onset, 0)
            self.assertLess(offset, len(signal))



class TestDetectBlinksZero(unittest.TestCase):
    """Tests for detect_blinks_zero() with different missing-value codes"""

    def setUp(self):
        self.sy = np.ones(100)
        self.sy[40:50] = 0

    def test_zero_coded(self):
        blinks = detect_blinks_zero(self.sy, 1, blink_val=0)
        np.testing.assert_array_equal(blinks, [[40, 49]])

    def test_nan_coded(self):
        sy = self.sy.copy()
        sy[40:50] = np.nan
        blinks = detect_blinks_zero(sy, 1, blink_val=np.nan)
        np.testing.assert_array_equal(blinks, [[40, 49]])

    def test_nan_ignored_for_zero_code(self):
        sy = self.sy.copy()
        sy[10:20] = np.nan
        blinks = detect_blinks_zero(sy, 1, blink_val=0)
        np.testing.assert_array_equal(blinks, [[40, 49]])

    def test_nan_coded_at_start(self):
        sy = np.ones(100)
        sy[0:5] = np.nan
        sy[40:50] = np.nan
        blinks = detect_blinks_zero(sy, 1, blink_val=np.nan)
        np.testing.assert_array_equal(blinks, [[0, 4], [40, 49]])


    def test_single_run_at_end(self):
        sy = np.ones(100)
        sy[90:] = 0
        np.testing.assert_array_equal(detect_blinks_zero(sy, 1), [[90, 99]])

    def test_single_run_at_start(self):
        sy = np.ones(100)
        sy[:5] = 0
        np.testing.assert_array_equal(detect_blinks_zero(sy, 1), [[0, 4]])

    def test_runs_at_start_and_end(self):
        sy = np.ones(100)
        sy[:5] = 0
        sy[40:50] = 0
        sy[95:] = 0
        np.testing.assert_array_equal(detect_blinks_zero(sy, 1),
                                      [[0, 4], [40, 49], [95, 99]])

    def test_all_missing(self):
        np.testing.assert_array_equal(detect_blinks_zero(np.zeros(10), 1), [[0, 9]])

    def test_min_duration_counts_samples(self):
        sy = np.ones(100)
        sy[10] = 0          # 1 sample
        sy[40:50] = 0       # 10 samples
        np.testing.assert_array_equal(detect_blinks_zero(sy, 1), [[10, 10], [40, 49]])
        np.testing.assert_array_equal(detect_blinks_zero(sy, 10), [[40, 49]])
        self.assertEqual(len(detect_blinks_zero(sy, 11)), 0)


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
        b = self.detect()
        assert len(b) == 4
        # the blinks include their flanks; the flanks have no fixed length
        assert 965 <= b[0][0] <= 975 and 1105 <= b[0][1] <= 1115
        assert b[1][0] == 3000 and b[1][1] > 3100
        assert 3915 <= b[2][0] <= 3925 and b[2][1] > 4240
        assert 4995 <= b[3][0] <= 5010 and 5065 <= b[3][1] <= 5085
        # loss of tracking and the dropout at the start are no blinks
        assert not any(on <= 2000 < off for on, off in b)
        assert b[0][0] > 20

    def test_both_none_no_data(self):
        assert len(self.detect(require="both")) == 3          # not the one at 3000
        none = self.detect(require="none")                    # all dropouts, no flanks
        assert none == [(0, 20), (1000, 1050), (2000, 2050), (3000, 3050), (4000, 4050)]
        # a dropout without data on both sides (masked after it): no blink
        from pypillometry.signal.preproc import detect_blinks
        sy = 1000 + np.random.default_rng(2).normal(0, 1, 500)
        sy[:20] = np.nan
        unusable = np.zeros(500, dtype=bool)
        unusable[20:40] = True
        blinks, other = detect_blinks(sy, 11, 2.0, 5.0, -25.0, 25.0, 5, unusable=unusable)
        assert blinks.tolist() == [] and other.tolist() == [[0, 19]]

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
