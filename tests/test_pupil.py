import unittest
import sys
import numpy as np
import pytest
import scipy.optimize
import pypillometry as pp
from pypillometry.signal.pupil import (
    pupil_kernel_t, 
    lowpass_filter_iterative,
    pupil_signal_quality,
    pupil_build_design_matrix
)

class TestPupil(unittest.TestCase):
    def setUp(self):
        self.d = pp.get_example_data("rlmw_002_short")
        
    def test_pupil_kernel_t(self):
        pupil_kernel_t([1,2], 10, 900)

    def test_pupil_response_no_optimizer_warning(self):
        """Fitting npar and tmax does not pass unknown options to scipy"""
        import warnings
        from pypillometry.signal.pupil import pupil_kernel, pupil_response
        fs = 50
        tx = np.arange(0, 20000, 1000 / fs)
        x = np.zeros(tx.size)
        x[[100, 400, 700]] = 1
        sy = np.convolve(x, pupil_kernel(4000, fs=fs))[:tx.size]
        for display_progress in [True, False]:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                pred, coef, npar, tmax, _ = pupil_response(
                    tx, sy, tx[[100, 400, 700]], fs,
                    display_progress=display_progress)
            self.assertEqual(pred.shape, sy.shape)

    def test_pupil_kernel_sampling(self):
        """kernel is sampled every 1000/fs ms, starting at 0"""
        from pypillometry.signal.pupil import pupil_kernel
        for fs in [100, 1000]:
            h = pupil_kernel(4000, fs=fs, npar=10.1, tmax=930)
            self.assertEqual(h.size, 4 * fs)
            t = np.arange(h.size) * 1000. / fs
            np.testing.assert_allclose(h, pupil_kernel_t(t, 10.1, 930))


class TestLowpassFilterIterative(unittest.TestCase):
    """Tests for lowpass_filter_iterative()"""
    
    def test_no_nan_matches_regular_filter(self):
        """With no NaN, should produce similar results to regular lowpass"""
        from pypillometry.signal.baseline import butter_lowpass_filter
        
        np.random.seed(42)
        signal = np.sin(np.linspace(0, 4*np.pi, 500)) + 0.1 * np.random.randn(500)
        fs = 100
        cutoff = 2.0
        
        result_iterative = lowpass_filter_iterative(signal, cutoff, fs)
        result_regular = butter_lowpass_filter(signal, cutoff, fs, order=2)
        
        # Should be very close (not exact due to different default order)
        np.testing.assert_allclose(result_iterative, result_regular, rtol=1e-10)
    
    def test_with_nan_returns_valid_output(self):
        """With NaN values, should return array without NaN"""
        np.random.seed(42)
        signal = np.sin(np.linspace(0, 4*np.pi, 500)) + 0.1 * np.random.randn(500)
        signal[100:150] = np.nan  # Add gap
        
        result = lowpass_filter_iterative(signal, cutoff=2.0, fs=100)
        
        # Output should have no NaN
        self.assertFalse(np.any(np.isnan(result)))
        # Output should have same shape
        self.assertEqual(result.shape, signal.shape)
    
    def test_smooth_across_nan_gaps(self):
        """Output should be smooth across NaN gaps (no sharp jumps)"""
        # Create signal with a gap
        signal = np.ones(200) * 100  # Flat signal
        signal[80:120] = np.nan  # Gap in middle
        
        result = lowpass_filter_iterative(signal, cutoff=2.0, fs=100)
        
        # The filled gap should be close to 100 (the surrounding values)
        gap_values = result[80:120]
        np.testing.assert_allclose(gap_values, 100, atol=1)
    
    def test_gap_in_ramp_does_not_bias_neighbours(self):
        """Gaps are bridged linearly, not filled with the global mean
        (finding 3.3): a ramp with a gap stays a ramp next to the gap"""
        ramp = np.linspace(500, 1500, 2000)
        signal = ramp.copy()
        signal[1600:1700] = np.nan  # the global mean (1000) is far off here
        result = lowpass_filter_iterative(signal, cutoff=4.0, fs=500)
        np.testing.assert_allclose(result[1500:1800], ramp[1500:1800], atol=0.01)

    def test_all_nan_returns_copy(self):
        """All NaN input should return NaN array"""
        signal = np.full(100, np.nan)
        result = lowpass_filter_iterative(signal, cutoff=2.0, fs=100)
        
        self.assertTrue(np.all(np.isnan(result)))


class TestPupilSignalQuality(unittest.TestCase):
    """Tests for pupil_signal_quality()"""
    
    def setUp(self):
        """Create test signals"""
        np.random.seed(42)
        n = 1000
        fs = 100
        
        # Clean signal: slow sine wave
        t = np.linspace(0, 10, n)
        self.clean_signal = 500 + 50 * np.sin(2 * np.pi * 0.5 * t)
        
        # Noisy signal: same sine wave + high frequency noise
        self.noisy_signal = self.clean_signal + 20 * np.random.randn(n)
        
        # Mask (all valid)
        self.mask_none = np.zeros(n, dtype=bool)
        
        # Mask with some invalid
        self.mask_partial = np.zeros(n, dtype=bool)
        self.mask_partial[200:250] = True
        
        self.fs = fs
    
    def test_returns_correct_shape(self):
        """Output should have same shape as input"""
        for metric in ["snr", "snr_db", "noise_power", "noise_cv"]:
            result = pupil_signal_quality(
                self.noisy_signal, self.fs, 
                mask=self.mask_none, metric=metric
            )
            self.assertEqual(result.shape, self.noisy_signal.shape)
    
    def test_invalid_metric_raises_error(self):
        """Invalid metric should raise ValueError"""
        with self.assertRaises(ValueError):
            pupil_signal_quality(
                self.noisy_signal, self.fs,
                mask=self.mask_none, metric="invalid"
            )
    
    def test_missing_mask_raises_error(self):
        """Regular array without mask should raise ValueError"""
        with self.assertRaises(ValueError):
            pupil_signal_quality(self.noisy_signal, self.fs, metric="snr")
    
    def test_nan_in_valid_data_raises_error(self):
        """NaN in unmasked data should raise ValueError"""
        signal_with_nan = self.noisy_signal.copy()
        signal_with_nan[50] = np.nan  # NaN in valid region
        
        with self.assertRaises(ValueError):
            pupil_signal_quality(
                signal_with_nan, self.fs,
                mask=self.mask_none, metric="snr"
            )
    
    def test_returns_masked_array(self):
        """Output should be a masked array with same mask as input"""
        result = pupil_signal_quality(
            self.noisy_signal, self.fs,
            mask=self.mask_partial, metric="snr"
        )
        
        self.assertIsInstance(result, np.ma.MaskedArray)
        np.testing.assert_array_equal(result.mask, self.mask_partial)
    
    def test_masked_array_input(self):
        """Should accept numpy masked array and return masked array"""
        masked_signal = np.ma.array(self.noisy_signal, mask=self.mask_partial)
        
        result = pupil_signal_quality(masked_signal, self.fs, metric="snr")
        
        self.assertIsInstance(result, np.ma.MaskedArray)
        self.assertEqual(result.shape, self.noisy_signal.shape)
        np.testing.assert_array_equal(result.mask, self.mask_partial)
    
    def test_snr_positive(self):
        """SNR should be positive for valid data"""
        result = pupil_signal_quality(
            self.noisy_signal, self.fs,
            mask=self.mask_none, metric="snr"
        )
        
        self.assertTrue(np.all(result > 0))
    
    def test_noise_cv_reasonable_range(self):
        """Noise CV should be in reasonable range (0-1 for typical data)"""
        result = pupil_signal_quality(
            self.noisy_signal, self.fs,
            mask=self.mask_none, metric="noise_cv"
        )
        
        # CV should be positive and typically < 1 for reasonable data
        self.assertTrue(np.all(result >= 0))
        self.assertTrue(np.mean(result) < 1)

class TestBaselinePupilModel(unittest.TestCase):
    def test_removes_evoked_responses(self):
        """the regressor uses a 4-sec PRF, so evoked responses are removed"""
        from pypillometry.signal.baseline import baseline_pupil_model
        from pypillometry.signal.pupil import pupil_kernel
        fs = 100
        tx = np.arange(0, 60000, 10.0)
        ev = np.arange(2000, 55000, 5000.0)
        x = np.zeros(tx.size)
        x[(ev / 10).astype(int)] = 1
        sy = 5 + 2 * np.convolve(x, pupil_kernel(4000, fs=fs))[:tx.size]
        base = baseline_pupil_model(tx, sy, ev, fs=fs)
        self.assertLess(np.std(base[1000:-1000]), 0.01)


if __name__ == '__main__':
    unittest.main()


class TestNNLSGram(unittest.TestCase):
    """NNLS on the small form (x @ x.T) gives the solution of scipy's NNLS."""

    def setUp(self):
        rng = np.random.default_rng(0)
        self.x = rng.normal(size=(20, 500))
        self.y = rng.normal(size=500)

    def compare(self, x, y):
        from pypillometry.signal.pupil import _nnls_gram
        ref = scipy.optimize.nnls(x.T, y)[0]
        coef, sse = _nnls_gram(x, y)
        self.assertTrue(np.all(coef >= 0))
        np.testing.assert_allclose(coef, ref, atol=1e-8)
        self.assertAlmostEqual(sse, np.sum((y - x.T @ coef) ** 2))

    def test_random(self):
        self.compare(self.x, self.y)

    def test_zero_row(self):
        x = self.x.copy()
        x[5] = 0
        self.compare(x, self.y)

    def test_zero_row_rounding(self):
        """rounding noise in the eigenvectors (as with some BLAS builds)"""
        from unittest import mock
        eigh = np.linalg.eigh
        rng = np.random.default_rng(0)
        def noisy(g):
            s, v = eigh(g)
            return s, v + rng.normal(scale=1e-16, size=v.shape)
        x = self.x.copy()
        x[5] = 0
        with mock.patch("numpy.linalg.eigh", noisy):
            for _ in range(20):
                self.compare(x, self.y)

    def test_pupil_responses(self):
        """overlapping responses with known amplitudes"""
        from pypillometry.signal.pupil import _nnls_gram
        rng = np.random.default_rng(1)
        tx = np.arange(3000) * 20.
        x = pupil_build_design_matrix(tx, np.arange(500., 57000., 1500.), 50, 10, 900)
        amp = rng.uniform(0, 2, x.shape[0])
        y = x.T @ amp + rng.normal(0, 0.01, len(tx))
        self.compare(x, y)
        np.testing.assert_allclose(_nnls_gram(x, y)[0], amp, atol=0.05)

    def test_duplicate_rows(self):
        """singular x @ x.T: same fit (sse) as scipy, coefficients not unique"""
        from pypillometry.signal.pupil import _nnls_gram
        x = np.vstack([self.x, self.x[:3]])
        coef, sse = _nnls_gram(x, self.y)
        ref = scipy.optimize.nnls(x.T, self.y)[0]
        self.assertAlmostEqual(sse, np.sum((self.y - x.T @ ref) ** 2))

    def test_no_rows(self):
        from pypillometry.signal.pupil import _nnls_gram
        coef, sse = _nnls_gram(np.zeros((0, 500)), self.y)
        self.assertEqual(len(coef), 0)
        self.assertAlmostEqual(sse, np.sum(self.y ** 2))


@pytest.mark.parametrize("cutoff", [0, -1, 50, 300])
def test_lowpass_cutoff_outside_range_raises(cutoff):
    # finding 3.4: raw scipy message ("critical frequencies must be 0 < Wn < 1")
    d = pp.EyeData(left_pupil=np.random.default_rng(1).normal(size=500), sampling_rate=100)
    with pytest.raises(ValueError, match="fs/2 = 50 Hz"):
        d.pupil.lowpass_filter(cutoff)


def test_signal_quality_noise_power_next_to_gaps():
    """Next to a gap, the noise power is the mean over the valid samples."""
    rng = np.random.default_rng(0)
    x = 1000 + rng.normal(0, 1, 2000)
    gap = np.zeros(2000, dtype=bool)
    gap[1000:1100] = True
    nogap = pupil_signal_quality(x, fs=100, mask=np.zeros(2000, bool), metric="noise_power",
                                 window_size_ms=1000)
    withgap = pupil_signal_quality(x, fs=100, mask=gap, metric="noise_power",
                                   window_size_ms=1000)
    # the sample next to the gap: half of its window is in the gap
    assert withgap[999] == pytest.approx(np.mean(nogap[900:1000]), rel=0.5)
    assert withgap[999] > 0.6 * nogap[500]


def test_signal_quality_integer_input():
    x = np.tile([100, 102], 500)
    q = pupil_signal_quality(x, fs=100, mask=np.zeros(1000, bool), metric="noise_power")
    assert np.isfinite(q).all()


def test_blinks_detect_error_keeps_the_old_blinks():
    d = pp.EyeData(left_pupil=np.full(1000, 3.), sampling_rate=1000)
    d.set_blinks(pp.Intervals([(100, 150)], units="ms"), eyes="left", variables="pupil")
    with pytest.raises(ValueError, match="flank_rate"):
        d.pupil.blinks_detect(flank_rate="garbage", inplace=True)
    assert len(d.get_blinks("left", "pupil")["left_pupil"]) == 1
    assert d.data.mask["left_pupil"][100:150].all()
