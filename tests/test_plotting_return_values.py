"""
Tests for plotting function return values.
These tests verify that plotting functions return the expected objects and structures.
"""
import unittest
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, "..")
import pypillometry as pp
import numpy as np


class TestPlottingReturnValues(unittest.TestCase):
    """Test that plotting functions return correct types and structures"""
    
    def setUp(self):
        """Create test data"""
        self.data = pp.get_example_data("rlmw_002_short")
        plt.close('all')
    
    def tearDown(self):
        """Clean up after each test"""
        plt.close('all')
    
    def test_plot_intervals_returns_figure(self):
        """plot_intervals returns one figure with one panel per interval"""
        intervals = self.data.get_epochs("F", window=(-200, 200), units="ms")
        fig = self.data.plot.plot_intervals(intervals)
        self.assertIsInstance(fig, plt.Figure)
        self.assertEqual(len(fig.axes), len(intervals))

    def test_plot_intervals_pdf_pages(self):
        """with pdf_file: one figure per page of `per_page` intervals"""
        import os, tempfile
        intervals = self.data.get_epochs("F", window=(-200, 200), units="ms")
        intervals_subset = intervals.keep(np.arange(len(intervals)) < 5)
        with tempfile.TemporaryDirectory() as tmp:
            figs = self.data.plot.plot_intervals(intervals_subset, per_page=4,
                                                 pdf_file=os.path.join(tmp, "p.pdf"))
            self.assertEqual(len(figs), 2)
            self.assertEqual([len(f.axes) for f in figs], [4, 1])
    
    def test_plot_timeseries_creates_axes(self):
        """Test that plot_timeseries creates the correct number of axes"""
        # Get available variables
        available_vars = list(set([k.split('_')[1] for k in self.data.data.keys() if '_' in k]))
        if len(available_vars) > 0:
            fig = self.data.plot.plot_timeseries(variables=[available_vars[0]])
            # Should create 1 subplot for 1 variable
            self.assertGreaterEqual(len(fig.axes), 1)
    
    def test_plot_timeseries_segments_returns_list(self):
        """Test that plot_timeseries_segments returns a list"""
        figs = self.data.plot.plot_timeseries_segments(interv="1 min")
        self.assertIsInstance(figs, list)
    
    def test_plot_timeseries_segments_returns_figures(self):
        """Test that plot_timeseries_segments returns Figure objects"""
        figs = self.data.plot.plot_timeseries_segments(interv="1 min")
        for fig in figs:
            self.assertIsInstance(fig, plt.Figure)
    
    def test_plot_timeseries_segments_figure_count(self):
        """Test that correct number of figures are created"""
        # Calculate expected number based on data duration
        # Duration is the difference between max and min time, not just max time
        duration_min = (self.data.tx.max() - self.data.tx.min()) / 1000 / 60
        interv = 1.0  # minutes
        expected_figs = int(np.ceil(duration_min / interv))
        
        figs = self.data.plot.plot_timeseries_segments(interv=f"{interv} min")
        self.assertEqual(len(figs), expected_figs)
    
    def test_plot_pupil_segments_returns_list(self):
        """Test that plot_pupil_segments returns a list"""
        figs = self.data.plot.plot_pupil_segments(interv="1 min")
        self.assertIsInstance(figs, list)
    
    def test_plot_pupil_segments_returns_figures(self):
        """Test that plot_pupil_segments returns Figure objects"""
        figs = self.data.plot.plot_pupil_segments(interv="1 min")
        for fig in figs:
            self.assertIsInstance(fig, plt.Figure)
    
    def test_plot_blinks_returns_figure(self):
        """plot_blinks returns a figure with one panel per blink (None
        without blinks)"""
        self.assertIsNone(self.data.plot.plot_blinks())
        d = self.data.pupil.blinks_detect(inplace=False)
        fig = d.plot.plot_blinks(eyes="left")
        self.assertIsInstance(fig, plt.Figure)
        self.assertEqual(len(fig.axes), len(d.get_blinks("left", "pupil")["left_pupil"]))


class TestPlottingEmptyReturns(unittest.TestCase):
    """Test return values for edge cases"""
    
    def setUp(self):
        """Create test data"""
        self.data = pp.get_example_data("rlmw_002_short")
        plt.close('all')
    
    def tearDown(self):
        """Clean up after each test"""
        plt.close('all')
    
    def test_plot_intervals_with_intervals_object(self):
        """Test with Intervals object"""
        intervals = self.data.get_epochs("F", window=(-200, 200), units="ms")
        fig = self.data.plot.plot_intervals(intervals.to_intervals())
        self.assertIsInstance(fig, plt.Figure)
        with self.assertRaisesRegex(ValueError, "no intervals"):
            self.data.plot.plot_intervals(pp.Intervals([], units="ms"))


if __name__ == '__main__':
    unittest.main()

