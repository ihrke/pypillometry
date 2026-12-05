"""
Tests for overlay plotting functionality.
These tests verify that label and style parameters work correctly for overlaying data.
"""
import unittest
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, "..")
import pypillometry as pp
import numpy as np


class TestPlottingOverlay(unittest.TestCase):
    """Test overlay plotting with label and style parameters"""
    
    def setUp(self):
        """Create test data"""
        self.data = pp.get_example_data("rlmw_002_short")
        # Create a modified version to simulate processed data
        self.data2 = self.data.copy()
        plt.close('all')
    
    def tearDown(self):
        """Clean up after each test"""
        plt.close('all')
    
    def test_plot_timeseries_with_label(self):
        """Test plot_timeseries with label"""
        fig = self.data.plot.plot_timeseries(
            variables=['pupil'],
            label="original"
        )
        
        # Check that lines were created with correct labels
        ax = fig.axes[0]
        labels = [line.get_label() for line in ax.get_lines()]
        self.assertTrue(any('original' in label for label in labels))
    
    def test_plot_timeseries_overlay_two_datasets(self):
        """Test overlaying two datasets with different prefixes"""
        
        # Plot original data
        fig = self.data.plot.plot_timeseries(
            variables=['pupil'],
            label="original"
        )
        
        # Plot modified data on same axes
        self.data2.plot.plot_timeseries(axes=fig.axes,
            variables=['pupil'],
            label="processed"
        )
        
        # Check that both datasets are plotted
        ax = fig.axes[0]
        labels = [line.get_label() for line in ax.get_lines()]
        self.assertTrue(any('original' in label for label in labels))
        self.assertTrue(any('processed' in label for label in labels))
    
    def test_plot_timeseries_with_style(self):
        """Test plot_timeseries with custom style"""
        custom_style = {'color': 'red', 'linestyle': '--', 'alpha': 0.7}
        
        fig = self.data.plot.plot_timeseries(
            variables=['pupil'],
            style=custom_style
        )
        
        # Check that style was applied
        ax = fig.axes[0]
        line = ax.get_lines()[0]
        self.assertEqual(line.get_color(), 'red')
        self.assertEqual(line.get_linestyle(), '--')
        self.assertAlmostEqual(line.get_alpha(), 0.7)
    
    def test_plot_timeseries_overlay_with_styles(self):
        """Test overlaying with different styles"""
        
        # Plot with solid line (only left eye)
        fig = self.data.plot.plot_timeseries(
            variables=['pupil'],
            eyes=['left'],
            label="solid",
            style={'linestyle': '-', 'color': 'blue'}
        )
        
        # Plot with dashed line (only left eye)
        self.data2.plot.plot_timeseries(axes=fig.axes,
            variables=['pupil'],
            eyes=['left'],
            label="dashed",
            style={'linestyle': '--', 'color': 'red'}
        )
        
        ax = fig.axes[0]
        lines = ax.get_lines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0].get_linestyle(), '-')
        self.assertEqual(lines[1].get_linestyle(), '--')
    
    def test_plot_pupil_with_label(self):
        """Test plot_pupil with label"""
        fig = plt.figure()
        self.data.plot.plot_pupil(
            label="v1"
        )
        
        # Check that labels have prefix
        labels = [line.get_label() for line in plt.gca().get_lines()]
        self.assertTrue(any('v1' in label for label in labels))
    
    def test_plot_pupil_overlay_two_datasets(self):
        """Test overlaying two datasets with plot_pupil"""
        fig = plt.figure()
        
        self.data.plot.plot_pupil(
            label="original",
            style={'alpha': 0.8}
        )
        
        self.data2.plot.plot_pupil(
            label="interpolated",
            style={'alpha': 0.6, 'linestyle': '--'}
        )
        
        labels = [line.get_label() for line in plt.gca().get_lines()]
        self.assertTrue(any('original' in label for label in labels))
        self.assertTrue(any('interpolated' in label for label in labels))
    
    def test_plot_pupil_with_style(self):
        """Test plot_pupil with custom style"""
        fig = plt.figure()
        self.data.plot.plot_pupil(
            style={'color': 'green', 'linewidth': 2}
        )
        
        line = plt.gca().get_lines()[0]
        self.assertEqual(line.get_color(), 'green')
        self.assertEqual(line.get_linewidth(), 2)
    
    def test_overlay_without_prefix(self):
        """Test that overlay works without prefix (default behavior)"""
        
        # Without prefix
        fig = self.data.plot.plot_timeseries(variables=['pupil'])
        
        # Should still work and create labels
        ax = fig.axes[0]
        labels = [line.get_label() for line in ax.get_lines()]
        self.assertGreater(len(labels), 0)
        # Labels should not have underscores at start (no empty prefix)
        for label in labels:
            self.assertFalse(label.startswith('_'))


class TestPlottingOverlayMultipleEyes(unittest.TestCase):
    """Test overlay with multiple eyes"""
    
    def setUp(self):
        """Create test data with both eyes"""
        self.data = pp.EyeData(
            sampling_rate=100,
            left_pupil=np.sin(np.linspace(0, 10*np.pi, 1000)),
            right_pupil=np.cos(np.linspace(0, 10*np.pi, 1000))
        )
        self.data2 = self.data.copy()
        plt.close('all')
    
    def tearDown(self):
        """Clean up after each test"""
        plt.close('all')
    
    def test_overlay_both_eyes(self):
        """Test overlaying with both eyes"""
        fig = plt.figure()
        
        self.data.plot.plot_pupil(
            eyes=['left', 'right'],
            label="v1"
        )
        
        self.data2.plot.plot_pupil(
            eyes=['left', 'right'],
            label="v2"
        )
        
        labels = [line.get_label() for line in plt.gca().get_lines()]
        # Should have 4 lines: v1 (left), v1 (right), v2 (left), v2 (right)
        self.assertEqual(len(labels), 4)
        self.assertTrue('v1 (left)' in labels)
        self.assertTrue('v1 (right)' in labels)
        self.assertTrue('v2 (left)' in labels)
        self.assertTrue('v2 (right)' in labels)


class TestPlottingOverlayMultipleVariables(unittest.TestCase):
    """Test overlay with multiple variables"""
    
    def setUp(self):
        """Create test data"""
        self.data = pp.get_example_data("rlmw_002_short")
        self.data2 = self.data.copy()
        plt.close('all')
    
    def tearDown(self):
        """Clean up after each test"""
        plt.close('all')
    
    def test_overlay_multiple_variables(self):
        """Test overlaying with multiple variables"""
        
        # Get available variables
        available_vars = list(set([k.split('_')[1] for k in self.data.data.keys() if '_' in k]))
        if len(available_vars) >= 2:
            vars_to_plot = available_vars[:2]
            
            fig = self.data.plot.plot_timeseries(
                variables=vars_to_plot,
                label="original"
            )
            
            self.data2.plot.plot_timeseries(axes=fig.axes,
                variables=vars_to_plot,
                label="modified"
            )
            
            # Check each subplot has overlaid data
            for ax in fig.axes:
                labels = [line.get_label() for line in ax.get_lines()]
                self.assertTrue(any('original' in label for label in labels))
                self.assertTrue(any('modified' in label for label in labels))


if __name__ == '__main__':
    unittest.main()



class TestDeprecatedNames(unittest.TestCase):
    """The old names of the parameters still work, with a FutureWarning."""

    def setUp(self):
        self.data = pp.get_example_data("rlmw_002_short")

    def tearDown(self):
        plt.close("all")

    def test_label_prefix(self):
        with self.assertWarnsRegex(FutureWarning, "label_prefix.*use `label`"):
            ax = self.data.plot.plot_pupil(eyes="left", label_prefix="v1")
        self.assertEqual(ax.lines[0].get_label(), "v1 (left)")
        with self.assertWarnsRegex(FutureWarning, "label_prefix"):
            fig = self.data.plot.plot_timeseries(variables="pupil", eyes="left",
                                                 label_prefix="v1")
        self.assertEqual(fig.axes[0].lines[0].get_label(), "v1 (left)")

    def test_mask_shading(self):
        d = self.data.pupil.blinks_detect(inplace=False)
        with self.assertWarnsRegex(FutureWarning, "show_blinks.*use `shade_masked`"):
            ax = d.plot.plot_pupil(eyes="left", show_blinks=False)
        self.assertFalse(ax.patches)
        with self.assertWarnsRegex(FutureWarning, "show_mask_highlight"):
            fig = d.plot.plot_timeseries(variables="pupil", eyes="left",
                                         show_mask_highlight=False)
        self.assertFalse(fig.axes[0].patches)


class TestOverlayByCalls(unittest.TestCase):
    """Several datasets in one plot: the second call draws on the axes (or
    figure) of the first, and the legend lists all lines."""

    def setUp(self):
        self.d = pp.get_example_data("rlmw_002_short")
        self.d2 = self.d.pupil.blinks_detect(inplace=False).pupil.blinks_interpolate(
            inplace=False)

    def tearDown(self):
        plt.close("all")

    def test_plot_timeseries_figure(self):
        fig = self.d.plot.plot_timeseries(variables=["pupil", "x"], eyes="left",
                                          label="raw", color="0.7")
        fig2 = self.d2.plot.plot_timeseries(variables=["pupil", "x"], eyes="left",
                                            label="interpolated", axes=fig)
        self.assertIs(fig2, fig)
        self.assertEqual(len(fig.axes), 2)
        legend = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        self.assertEqual(legend, ["raw (left_pupil)", "interpolated (left_pupil)"])
        with self.assertRaisesRegex(ValueError, "axes needed"):
            self.d2.plot.plot_timeseries(variables="pupil", eyes="left", axes=fig)

    def test_plot_pupil_axes(self):
        ax = self.d.plot.plot_pupil(eyes="left", label="raw", color="0.7")
        self.d2.plot.plot_pupil(eyes="left", label="interpolated", ax=ax)
        legend = [t.get_text() for t in ax.get_legend().get_texts()]
        self.assertEqual(legend, ["raw (left)", "interpolated (left)"])
        self.assertEqual(ax.lines[0].get_color(), "0.7")


class TestHighlightLayer(unittest.TestCase):
    """highlight= with the name of a mask layer."""

    def setUp(self):
        self.d = pp.get_example_data("rlmw_002_short").pupil.blinks_detect(inplace=False)

    def tearDown(self):
        plt.close("all")

    def test_layer_name(self):
        ax = self.d.plot.plot_pupil(eyes="left", shade_masked=False, highlight="blink",
                                    show_events=False)
        n = len(self.d.get_blinks(eyes="left", variables="pupil")["left_pupil"])
        self.assertEqual(len(ax.patches), n)
        fig = self.d.plot.plot_timeseries(variables="pupil", eyes="left",
                                          shade_masked=False, highlight="blink")
        self.assertEqual(len(fig.axes[0].patches), n)

    def test_unknown_layer(self):
        with self.assertRaisesRegex(ValueError, "no mask layer 'blnk'"):
            self.d.plot.plot_pupil(highlight="blnk")
