"""
Tests for edge cases and error handling in plotting functions.
These tests verify that plotting functions handle unusual inputs gracefully.
"""
import unittest
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, "..")
import pypillometry as pp
import numpy as np


class TestPlottingEdgeCases(unittest.TestCase):
    """Test edge cases for plotting functions"""
    
    def setUp(self):
        """Create test data"""
        self.data = pp.get_example_data("rlmw_002_short")
        plt.close('all')
    
    def tearDown(self):
        """Clean up after each test"""
        plt.close('all')
    
    def test_plot_intervals_single_interval(self):
        """Test plot_intervals with Intervals object containing one interval"""
        from pypillometry.intervals import Intervals
        intervals = Intervals([(0, 1000)], units="ms", label="single")
        figs = self.data.plot.plot_intervals(intervals)
        self.assertIsNotNone(figs)
    
    def test_plot_intervals_many_intervals(self):
        """Test plot_intervals with Intervals object containing many intervals"""
        intervals = self.data.get_epochs("F", window=(-200, 200), units="ms")
        figs = self.data.plot.plot_intervals(intervals, ncols=3)
        self.assertIsNotNone(figs)
    
    def test_plot_pupil_very_short_range(self):
        """Test plot_pupil with very short time range"""
        fig = plt.figure()
        self.data.plot.plot_pupil(plot_range=(0, 1), units="sec")
        self.assertIsNotNone(plt.gcf())
    
    def test_plot_pupil_full_range(self):
        """Test plot_pupil with full data range (default)"""
        fig = plt.figure()
        self.data.plot.plot_pupil(plot_range=(-np.inf, np.inf))
        self.assertIsNotNone(plt.gcf())
    
    def test_plot_timeseries_empty_variables(self):
        """Test plot_timeseries with empty variables list"""
        # Empty list should plot all available variables
        fig = self.data.plot.plot_timeseries(variables=[])
        self.assertIsNotNone(plt.gcf())
    
    def test_plot_timeseries_empty_eyes(self):
        """Test plot_timeseries with empty eyes list"""
        # Empty list should plot all available eyes
        fig = self.data.plot.plot_timeseries(eyes=[])
        self.assertIsNotNone(plt.gcf())


class TestPlottingErrorHandling(unittest.TestCase):
    """Test error handling in plotting functions"""
    
    def setUp(self):
        """Create test data"""
        self.data = pp.get_example_data("rlmw_002_short")
        plt.close('all')
    
    def tearDown(self):
        """Clean up after each test"""
        plt.close('all')
    
    def test_show_onsets_invalid_option(self):
        """Test that invalid show_onsets raises ValueError"""
        with self.assertRaises(ValueError):
            fig = self.data.plot.plot_timeseries(show_onsets="invalid_option")
    
    def test_plot_intervals_invalid_type(self):
        """Test that invalid input type raises TypeError"""
        # Pass a list instead of Intervals object
        intervals = [(0, 1000), (2000, 3000)]
        with self.assertRaises(TypeError):
            self.data.plot.plot_intervals(intervals)

    def test_plot_intervals_time_axis(self):
        """time="absolute": the time of the recording; "relative": from the start"""
        from pypillometry.intervals import Intervals
        d = self.data
        start = float(d.tx[0])
        iv = Intervals([(start + 1000, start + 2000), (start + 5000, start + 6000)],
                       units="ms")
        fig = d.plot.plot_intervals(iv, eyes="left", variables="pupil", units="sec",
                                    time="absolute")
        x = fig.axes[1].lines[0].get_xdata()
        self.assertAlmostEqual(x[0], (start + 5000) / 1000, delta=0.01)
        fig = d.plot.plot_intervals(iv, eyes="left", variables="pupil", units="sec")
        self.assertAlmostEqual(fig.axes[1].lines[0].get_xdata()[0], 0, delta=0.01)
        with self.assertRaises(ValueError):
            d.plot.plot_intervals(iv, time="abs")

    def test_plot_intervals_absolute_epochs(self):
        """with Epochs and time="absolute", the onset line is at the event"""
        n = 1000
        d = pp.EyeData(left_pupil=np.arange(n) * 1., left_x=np.zeros(n),
                       left_y=np.zeros(n), sampling_rate=100,
                       event_onsets=[2000., 6000.], event_labels=["a", "a"])
        ep = d.get_epochs("a", window=(-200, 500))
        fig = d.plot.plot_intervals(ep, time="absolute", ncols=2)
        onset_lines = [ln for ln in fig.axes[1].lines if ln.get_linestyle() == "--"]
        self.assertEqual(list(onset_lines[0].get_xdata()), [6000., 6000.])

    def test_plot_pupil_show_masked(self):
        """show_masked=False leaves gaps at the masked samples"""
        d = self.data.pupil.blinks_detect()
        ax = d.plot.plot_pupil(eyes="left", show_events=False, show_masked=False)
        y = ax.lines[0].get_ydata()
        mask = d.data.mask["left_pupil"].astype(bool)
        self.assertTrue(np.ma.isMaskedArray(y))
        self.assertTrue(np.all(np.ma.getmaskarray(y) == mask[:len(y)]))
        plt.figure()
        ax = d.plot.plot_pupil(eyes="left", show_events=False)
        self.assertFalse(np.ma.getmaskarray(ax.lines[0].get_ydata()).any())


class TestPlottingMinimalData(unittest.TestCase):
    """Test plotting with minimal/simple data"""
    
    def setUp(self):
        """Create minimal test data"""
        self.data = pp.EyeData(
            sampling_rate=10,
            left_pupil=[1, 2, 3, 4, 5],
            right_pupil=[2, 3, 4, 5, 6]
        )
        plt.close('all')
    
    def tearDown(self):
        """Clean up after each test"""
        plt.close('all')
    
    def test_plot_pupil_minimal_data(self):
        """Test plot_pupil with minimal data (5 samples)"""
        fig = plt.figure()
        self.data.plot.plot_pupil()
        self.assertIsNotNone(plt.gcf())
    
    def test_plot_timeseries_minimal_data(self):
        """Test plot_timeseries with minimal data"""
        fig = self.data.plot.plot_timeseries()
        self.assertIsNotNone(plt.gcf())
    
    def test_plot_intervals_minimal_data(self):
        """Test plot_intervals with minimal data"""
        from pypillometry.intervals import Intervals
        intervals = Intervals([(0, 2), (2, 4)], units="samples", label="minimal")
        figs = self.data.plot.plot_intervals(intervals)
        self.assertIsNotNone(figs)


class TestPlottingSingleEye(unittest.TestCase):
    """Test plotting with single eye data"""
    
    def setUp(self):
        """Create data with only left eye"""
        self.data = pp.EyeData(
            sampling_rate=100,
            left_pupil=np.sin(np.linspace(0, 10*np.pi, 1000))
        )
        plt.close('all')
    
    def tearDown(self):
        """Clean up after each test"""
        plt.close('all')
    
    def test_plot_pupil_single_eye(self):
        """Test plot_pupil with only one eye available"""
        fig = plt.figure()
        self.data.plot.plot_pupil()
        self.assertIsNotNone(plt.gcf())
    
    def test_plot_pupil_request_missing_eye(self):
        """Test plot_pupil requesting non-existent eye"""
        fig = plt.figure()
        # Requesting 'right' eye which doesn't exist
        # Current implementation raises KeyError - this is expected behavior
        with self.assertRaises(KeyError):
            self.data.plot.plot_pupil(eyes=["right"])


class TestPlottingLargeData(unittest.TestCase):
    """Test plotting with large datasets"""
    
    def setUp(self):
        """Create large test data"""
        self.data = pp.EyeData(
            sampling_rate=1000,  # 1000 Hz
            left_pupil=np.random.randn(100000),  # 100 seconds
            right_pupil=np.random.randn(100000)
        )
        plt.close('all')
    
    def tearDown(self):
        """Clean up after each test"""
        plt.close('all')
    
    def test_plot_pupil_large_data(self):
        """Test plot_pupil with large dataset (100k samples)"""
        fig = plt.figure()
        self.data.plot.plot_pupil()
        self.assertIsNotNone(plt.gcf())
    
    def test_plot_timeseries_large_data(self):
        """Test plot_timeseries with large dataset"""
        fig = self.data.plot.plot_timeseries()
        self.assertIsNotNone(plt.gcf())


if __name__ == '__main__':
    unittest.main()

