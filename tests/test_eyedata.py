import unittest
import sys
import numpy as np

from pypillometry.eyedata.eyedatadict import EyeDataDict
from pypillometry.eyedata.eyedata import EyeData
from pypillometry.eyedata import ExperimentalSetup
sys.path.insert(0,"..")
import pypillometry as pp
from pypillometry.example_data import get_rlmw_002_short
from pypillometry.plot import PlotNamespace
import pytest
from loguru import logger

class TestEyeData(unittest.TestCase):
    def setUp(self):
        """Set up test data using the example dataset"""
        # Get example data
        self.eyedata = get_rlmw_002_short()
        
        # Store some key attributes for testing
        self.time = self.eyedata.tx
        self.left_x = self.eyedata.data['left_x']
        self.left_y = self.eyedata.data['left_y']
        self.left_pupil = self.eyedata.data['left_pupil']
        self.right_x = self.eyedata.data['right_x']
        self.right_y = self.eyedata.data['right_y']
        self.right_pupil = self.eyedata.data['right_pupil']
        self.event_onsets = self.eyedata.events.onsets
        self.event_labels = self.eyedata.events.labels

    def test_initialization(self):
        """Test basic initialization of EyeData"""
        # Test with minimal required data
        d = pp.EyeData(left_x=[1,2], left_y=[3,4], left_pupil=[5,6], sampling_rate=1000)
        self.assertEqual(d.__class__, pp.EyeData)
        self.assertIn('left_pupil', d.data)
        np.testing.assert_array_equal(d.data['left_pupil'], [5,6])
        
        # Test with invalid data (missing y coordinate)
        with self.assertRaises(ValueError):
            pp.EyeData(left_x=[1,2])
            
        # Test with complete data
        self.assertEqual(self.eyedata.name, "rlmw_002_short")
        self.assertEqual(self.eyedata.fs, 500.0)  # Updated to match actual sampling rate
        self.assertEqual(self.eyedata.experimental_setup.screen_width, 1280)  # Updated to match actual screen resolution
        self.assertEqual(self.eyedata.experimental_setup.screen_height, 1024)
        self.assertEqual(self.eyedata.experimental_setup.physical_screen_width, 300.0)  # 30 cm = 300 mm
        self.assertEqual(self.eyedata.experimental_setup.physical_screen_height, 200.0)  # 20 cm = 200 mm
        self.assertEqual(self.eyedata.experimental_setup.d, 600.0)  # 60 cm = 600 mm
    
    def test_camera_position_initialization(self):
        """Test initialization with camera position via ExperimentalSetup"""
        # Test with camera_spherical (theta, phi, r) in eye frame
        setup = ExperimentalSetup(
            camera_spherical=("20 deg", "-90 deg", "600 mm"),
            eye_to_screen_center="700 mm"
        )
        d = pp.EyeData(
            left_x=[1,2,3], 
            left_y=[3,4,5], 
            sampling_rate=1000,
            experimental_setup=setup
        )
        self.assertEqual(d.experimental_setup.r, 600.0)
        self.assertAlmostEqual(np.degrees(d.experimental_setup.theta), 20.0, places=5)
        
        # Test that it appears in summary
        summary = d.summary()
        self.assertIn('experimental_setup', summary)
        self.assertEqual(summary['experimental_setup']['camera_distance_mm'], 600.0)
    
    def test_experimental_setup_via_set_experimental_setup(self):
        """Test setting experimental setup via set_experimental_setup"""
        d = pp.EyeData(left_x=[1,2,3], left_y=[3,4,5], sampling_rate=1000)
        
        # Should be None when not set
        self.assertIsNone(d.experimental_setup)
        
        # Set via set_experimental_setup (eye frame for direct r)
        d.set_experimental_setup(
            camera_spherical=("20 deg", "-90 deg", "550 mm"),
            eye_to_screen_center="700 mm"
        )
        self.assertAlmostEqual(d.experimental_setup.r, 550.0, places=5)
        
        # Should appear in summary
        summary = d.summary()
        self.assertAlmostEqual(summary['experimental_setup']['camera_distance_mm'], 550.0, places=5)
    
    def test_set_experimental_setup_keeps_distance(self):
        """Updating one parameter keeps the eye-to-screen distance"""
        d = pp.EyeData(left_x=[1,2,3], left_y=[3,4,5], sampling_rate=1000)
        d.set_experimental_setup(
            screen_resolution=(1920, 1080),
            physical_screen_size=("52 cm", "29 cm"),
            screen_offset=("0 mm", "-100 mm"),
            eye_to_screen_center="650 mm",
            camera_offset=("0 mm", "-300 mm", "500 mm"),
        )
        d.set_experimental_setup(ipd="63 mm")
        setup = d.experimental_setup
        self.assertAlmostEqual(setup.eye_to_screen_center, 650.0, places=5)
        self.assertEqual(setup.screen_offset, (0.0, -100.0))
        self.assertEqual(setup.camera_position, (0.0, -300.0, 500.0))
        self.assertEqual(setup.ipd, 63.0)
        # a new camera position replaces the old one
        d.set_experimental_setup(camera_spherical=("20 deg", "-90 deg", "550 mm"))
        self.assertAlmostEqual(d.experimental_setup.r, 550.0, places=5)

    def test_set_experimental_setup_update_no_unit_warning(self):
        """updating an existing setup does not warn about plain numbers (bug 1.9)"""
        import warnings
        from pypillometry.units import _unit_warnings_issued
        d = pp.EyeData(left_x=[1,2,3], left_y=[3,4,5], sampling_rate=1000)
        d.set_experimental_setup(
            screen_resolution=(1920, 1080),
            physical_screen_size=("52 cm", "29 cm"),
            screen_offset=("10 mm", "-100 mm"),
            eye_to_screen_center="650 mm",
            screen_pitch="5 deg",
            ipd="63 mm",
        )
        _unit_warnings_issued.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            d.set_experimental_setup(camera_spherical=("20 deg", "-90 deg", "70 cm"))
        setup = d.experimental_setup
        self.assertEqual(setup.physical_screen_size, (520.0, 290.0))
        self.assertAlmostEqual(setup.eye_to_screen_center, 650.0, places=5)
        self.assertAlmostEqual(setup.alpha_tilt, np.radians(5))
        self.assertEqual(setup.ipd, 63.0)

    def test_ipd_initialization(self):
        """Test initialization with inter-pupillary distance via ExperimentalSetup"""
        # Test with ipd during initialization
        setup = ExperimentalSetup(ipd="65 mm")
        d = pp.EyeData(
            left_x=[1,2,3], 
            left_y=[3,4,5], 
            right_x=[4,5,6],
            right_y=[7,8,9],
            sampling_rate=1000,
            experimental_setup=setup
        )
        self.assertEqual(d.experimental_setup.ipd, 65.0)
        
        # Test that it appears in summary
        summary = d.summary()
        self.assertIn('experimental_setup', summary)
        self.assertEqual(summary['experimental_setup']['ipd_mm'], 65.0)
    
    def test_ipd_via_set_experimental_setup(self):
        """Test setting ipd via set_experimental_setup"""
        d = pp.EyeData(left_x=[1,2,3], left_y=[3,4,5], sampling_rate=1000)
        
        # experimental_setup should be None initially
        self.assertIsNone(d.experimental_setup)
        
        # Set via set_experimental_setup
        d.set_experimental_setup(ipd="63 mm")
        self.assertEqual(d.experimental_setup.ipd, 63.0)
        
        # Should appear in summary
        summary = d.summary()
        self.assertEqual(summary['experimental_setup']['ipd_mm'], 63.0)
    
    def test_all_distance_parameters_together(self):
        """Test setting all distance parameters together via ExperimentalSetup"""
        setup = ExperimentalSetup(
            screen_resolution=(1920, 1080),
            physical_screen_size=("50 mm", "30 mm"),
            eye_to_screen_center="70 mm",
            camera_spherical=("20 deg", "-90 deg", "600 mm"),
            ipd="65 mm"
        )
        d = pp.EyeData(
            left_x=[1,2,3], 
            left_y=[3,4,5], 
            right_x=[4,5,6],
            right_y=[7,8,9],
            sampling_rate=1000,
            experimental_setup=setup
        )
        
        # Check all parameters are set
        self.assertEqual(d.experimental_setup.d, 70.0)
        self.assertEqual(d.experimental_setup.r, 600.0)
        self.assertEqual(d.experimental_setup.ipd, 65.0)
        self.assertEqual(d.experimental_setup.physical_screen_width, 50.0)
        self.assertEqual(d.experimental_setup.physical_screen_height, 30.0)
        
        # Check all appear in summary
        summary = d.summary()
        setup_summary = summary['experimental_setup']
        self.assertEqual(setup_summary['eye_to_screen_distance_mm'], 70.0)
        self.assertEqual(setup_summary['camera_distance_mm'], 600.0)
        self.assertEqual(setup_summary['ipd_mm'], 65.0)
    
    def test_distance_parameters_not_set_in_summary(self):
        """Test that unset distance parameters show as 'not set' in summary"""
        d = pp.EyeData(left_x=[1,2,3], left_y=[3,4,5], sampling_rate=1000)
        
        summary = d.summary()
        self.assertEqual(summary['experimental_setup'], 'not set')

        # Test pupil data initialization
        # Check that pupil data exists for both eyes
        self.assertIn('left_pupil', self.eyedata.data)
        self.assertIn('right_pupil', self.eyedata.data)
        
        # Check pupil data shape matches time array
        self.assertEqual(len(self.eyedata.data['left_pupil']), len(self.eyedata.tx))
        self.assertEqual(len(self.eyedata.data['right_pupil']), len(self.eyedata.tx))
        
        # Check pupil data contains valid values (finite or NaN for missing values)
        # Note: the example-data loader converts Eyelink's missing-value code 0 to NaN
        left_finite = self.eyedata.data['left_pupil'][np.isfinite(self.eyedata.data['left_pupil'])]
        right_finite = self.eyedata.data['right_pupil'][np.isfinite(self.eyedata.data['right_pupil'])]
        self.assertTrue(len(left_finite) > 0)  # At least some valid data
        self.assertTrue(len(right_finite) > 0)
        
        # Check finite pupil data is positive (no zeros left after loading)
        self.assertTrue(np.all(left_finite > 0))
        self.assertTrue(np.all(right_finite > 0))

    def test_initialization_combinations(self):
        """Test initialization with different combinations of eye data"""
        # Test with only left eye data (x, y, pupil)
        d_left = pp.EyeData(left_x=[1,2], left_y=[3,4], left_pupil=[5,6], sampling_rate=1000)
        self.assertIn('left_x', d_left.data)
        self.assertIn('left_y', d_left.data)
        self.assertIn('left_pupil', d_left.data)
        self.assertNotIn('right_x', d_left.data)
        self.assertNotIn('right_y', d_left.data)
        self.assertNotIn('right_pupil', d_left.data)
        
        # Test with only right eye data (x, y, pupil)
        d_right = pp.EyeData(right_x=[1,2], right_y=[3,4], right_pupil=[5,6], sampling_rate=1000)
        self.assertNotIn('left_x', d_right.data)
        self.assertNotIn('left_y', d_right.data)
        self.assertNotIn('left_pupil', d_right.data)
        self.assertIn('right_x', d_right.data)
        self.assertIn('right_y', d_right.data)
        self.assertIn('right_pupil', d_right.data)
        
        # Test with both eyes (x, y, pupil)
        d_both = pp.EyeData(left_x=[1,2], left_y=[3,4], left_pupil=[5,6],
                           right_x=[7,8], right_y=[9,10], right_pupil=[11,12],
                           sampling_rate=1000)
        self.assertIn('left_x', d_both.data)
        self.assertIn('left_y', d_both.data)
        self.assertIn('left_pupil', d_both.data)
        self.assertIn('right_x', d_both.data)
        self.assertIn('right_y', d_both.data)
        self.assertIn('right_pupil', d_both.data)
        
        # Test with left eye (x, y) but no pupil
        d_left_no_pupil = pp.EyeData(left_x=[1,2], left_y=[3,4], sampling_rate=1000)
        self.assertIn('left_x', d_left_no_pupil.data)
        self.assertIn('left_y', d_left_no_pupil.data)
        self.assertNotIn('left_pupil', d_left_no_pupil.data)
        
        # Test with right eye (x, y) but no pupil
        d_right_no_pupil = pp.EyeData(right_x=[1,2], right_y=[3,4], sampling_rate=1000)
        self.assertIn('right_x', d_right_no_pupil.data)
        self.assertIn('right_y', d_right_no_pupil.data)
        self.assertNotIn('right_pupil', d_right_no_pupil.data)
        
        # Test with left eye (x, pupil) but no y - should raise ValueError
        with self.assertRaises(ValueError):
            pp.EyeData(left_x=[1,2], left_pupil=[5,6], sampling_rate=1000)
            
        # Test with right eye (y, pupil) but no x - should raise ValueError
        with self.assertRaises(ValueError):
            pp.EyeData(right_y=[3,4], right_pupil=[5,6], sampling_rate=1000)
            
        # Test with no eye data at all - should raise ValueError
        with self.assertRaises(ValueError):
            pp.EyeData(sampling_rate=1000)
            
        # Test with left eye (x) but no y - should raise ValueError
        with self.assertRaises(ValueError):
            pp.EyeData(left_x=[1,2], sampling_rate=1000)
            
        # Test with right eye (y) but no x - should raise ValueError
        with self.assertRaises(ValueError):
            pp.EyeData(right_y=[3,4], sampling_rate=1000)

    def test_dunder_getitem_returns_masked_array(self):
        """EyeData should return masked arrays via __getitem__."""
        masked = self.eyedata['left_pupil']
        self.assertIsInstance(masked, np.ma.MaskedArray)
        np.testing.assert_array_equal(np.ma.getdata(masked), self.left_pupil)
        np.testing.assert_array_equal(
            np.ma.getmaskarray(masked),
            self.eyedata.data.mask['left_pupil']
        )

        masked_tuple = self.eyedata['left', 'pupil']
        self.assertIsInstance(masked_tuple, np.ma.MaskedArray)
        np.testing.assert_array_equal(np.ma.getdata(masked_tuple), self.left_pupil)
        np.testing.assert_array_equal(
            np.ma.getmaskarray(masked_tuple),
            self.eyedata.data.mask['left_pupil']
        )

    def test_dunder_getitem_time_accessors(self):
        """Special time keys should return the time axis in requested units."""
        np.testing.assert_array_equal(self.eyedata['time'], self.eyedata.tx)
        np.testing.assert_allclose(self.eyedata['time_sec'], self.eyedata.tx / 1000.0)
        np.testing.assert_allclose(self.eyedata['time_min'], self.eyedata.tx / (1000.0 * 60.0))
        np.testing.assert_allclose(self.eyedata['time', 'sec'], self.eyedata.tx / 1000.0)
        
        # Test with aliases
        np.testing.assert_allclose(self.eyedata['time_seconds'], self.eyedata.tx / 1000.0)
        np.testing.assert_allclose(self.eyedata['time_s'], self.eyedata.tx / 1000.0)
        np.testing.assert_allclose(self.eyedata['time_minutes'], self.eyedata.tx / (1000.0 * 60.0))
        np.testing.assert_allclose(self.eyedata['time_hrs'], self.eyedata.tx / (1000.0 * 3600.0))
        np.testing.assert_allclose(self.eyedata['time', 'hours'], self.eyedata.tx / (1000.0 * 3600.0))

    def test_summary(self):
        """Test the summary method"""
        summary = self.eyedata.summary()
        self.assertIsInstance(summary, dict)
        self.assertIn('sampling_rate', summary)
        self.assertIn('duration_minutes', summary)  # Updated to match actual key
        self.assertIn('nevents', summary)  # Updated to match actual key

    def test_drop_gaze(self):
        """Dropping the gaze data keeps the class and the pupil data"""
        pd = self.eyedata.drop_data(variables=["x", "y"], inplace=False)
        self.assertIs(pd.__class__, pp.EyeData)
        self.assertEqual(sorted(pd.eyes), ["left", "right"])
        self.assertEqual(pd.variables, ["pupil"])
        np.testing.assert_array_equal(pd.tx, self.time)
        np.testing.assert_array_equal(pd.data['left_pupil'], self.left_pupil)

        left = self.eyedata.drop_data(eyes="right", variables=["x", "y"], inplace=False)
        self.assertEqual(left.eyes, ["left"])
        np.testing.assert_array_equal(left.data['left_pupil'], self.left_pupil)

        with self.assertRaises(ValueError):
            self.eyedata.drop_data(eyes=["left", "right"], inplace=False)

    def test_drop_data_keeps_masks_and_copies(self):
        """Masks and history are kept, and the original is unchanged"""
        d = self.eyedata.copy()
        d.data.add_mask("left_pupil", np.s_[10:20])
        pd = d.drop_data(variables=["x", "y"], inplace=False)
        np.testing.assert_array_equal(pd.data.mask["left_pupil"],
                                      d.data.mask["left_pupil"])
        self.assertEqual(pd.history[-1]["funcname"], "drop_data")
        pd.data["left_pupil"][0] = -1
        self.assertNotEqual(d.data["left_pupil"][0], -1)
        self.assertIn("left_x", d.data)

    def test_drop_pupil(self):
        """Dropping the pupil data keeps the class and the gaze data"""
        g = self.eyedata.drop_data(eyes="left", variables="pupil", inplace=False)
        self.assertIs(g.__class__, pp.EyeData)
        self.assertEqual(g.eyes, ["right"])
        self.assertEqual(sorted(g.variables), ["x", "y"])
        np.testing.assert_array_equal(g.data['right_x'], self.eyedata.data['right_x'])

    def test_correct_pupil_foreshortening(self):
        """Test the correct_pupil_foreshortening method"""
        # Test correction for both eyes

        corrected = self.eyedata.pupil.correct_foreshortening(eyes=['left', 'right'])
        self.assertEqual(corrected.__class__, pp.EyeData)
        self.assertEqual(corrected.data['left_pupil'].shape, self.left_pupil.shape)
        # Test correction for single eye
        corrected_left = self.eyedata.pupil.correct_foreshortening(eyes=['left'])
        self.assertEqual(corrected_left.__class__, pp.EyeData)
        
        # Test with custom midpoint
        corrected_custom = self.eyedata.pupil.correct_foreshortening(
            eyes=['left'], 
            midpoint=(640, 512)  # Center of 1280x1024 screen
        )
        self.assertEqual(corrected_custom.__class__, pp.EyeData)
        
        # Test inplace modification
        original_pupil = self.eyedata.data['left_pupil'].copy()
        self.eyedata.pupil.correct_foreshortening(eyes=['left'], inplace=True)
        self.assertFalse(np.array_equal(original_pupil, self.eyedata.data['left_pupil']))

    def test_reset_time_defaults(self):
        """reset_time should shift time axes in-place when inplace is None."""
        data = self.eyedata.copy()
        original_tx = data.tx.copy()
        original_onsets = data.events.onsets.copy()

        result = data.reset_time()

        self.assertIs(result, data)
        expected_shift = original_tx[0]
        np.testing.assert_allclose(data.tx, original_tx - expected_shift)
        np.testing.assert_allclose(data.events.onsets, original_onsets - expected_shift)
        self.assertAlmostEqual(data.tx[0], 0.0)

    def test_reset_time_with_t0_and_copy(self):
        """reset_time should honour t0 argument and leave original untouched when inplace=False."""
        original_tx = self.eyedata.tx.copy()
        original_onsets = self.eyedata.events.onsets.copy()
        t0 = original_tx[10]

        result = self.eyedata.reset_time(t0=t0, inplace=False)

        self.assertIsNot(result, self.eyedata)
        np.testing.assert_array_equal(self.eyedata.tx, original_tx)
        np.testing.assert_array_equal(self.eyedata.events.onsets, original_onsets)
        np.testing.assert_allclose(result.tx, original_tx - t0)
        np.testing.assert_allclose(result.events.onsets, original_onsets - t0)
        self.assertAlmostEqual(result.tx[0], original_tx[0] - t0)

    def test_plot_property(self):
        """Test the plot property"""
        plotter = self.eyedata.plot
        self.assertEqual(plotter.__class__, PlotNamespace)
        self.assertIs(plotter._d, self.eyedata)
        self.assertIs(type(self.eyedata).plot, PlotNamespace)
        self.assertNotIn("plot", vars(self.eyedata))  # a view, not stored

    def test_scale_and_unscale(self):
        """Test scaling and unscaling of data"""
        # Create artificial data with known mean and std
        original_data = np.random.normal(5.0, 2.0, len(self.eyedata))
        self.eyedata.data['left_pupil'] = original_data.copy()  # Make a copy to ensure no modifications
        
        # Test scaling with default parameters (using data's mean and std)
        scaled = self.eyedata.scale(variables=['pupil'], eyes=['left'])
        self.assertNotEqual(np.mean(scaled.data['left_pupil']), np.mean(original_data))
        self.assertAlmostEqual(np.mean(scaled.data['left_pupil']), 0.0, places=6)
        self.assertAlmostEqual(np.std(scaled.data['left_pupil']), 1.0, places=6)
        
        # Test unscaling
        unscaled = scaled.unscale(variables=['pupil'], eyes=['left'])
        np.testing.assert_array_almost_equal(unscaled.data['left_pupil'], original_data)
        
        # Test that original data is unchanged
        np.testing.assert_array_almost_equal(self.eyedata.data['left_pupil'], original_data)

    def test_downsample(self):
        """Test downsampling of data"""
        # Test downsampling to half the original sampling rate
        original_fs = self.eyedata.fs
        original_len = len(self.eyedata)
        downsampled = self.eyedata.downsample(fsd=original_fs/2)
        self.assertEqual(downsampled.fs, original_fs/2)
        # Allow for small differences in length due to rounding
        self.assertAlmostEqual(len(downsampled), original_len/2, delta=1)
        
        # Test downsampling with decimate factor
        # When dsfac=True, fsd is the decimate factor itself
        # Use a fresh object for this test
        fresh_eyedata = get_rlmw_002_short()
        original_fs = fresh_eyedata.fs
        original_len = len(fresh_eyedata)
        dsfac = 4  # Use a factor of 4 to get 125 Hz
        downsampled_factor = fresh_eyedata.downsample(fsd=dsfac, dsfac=True)
        self.assertEqual(downsampled_factor.fs, 125.0)  # fs should be 125 Hz (500/4)
        self.assertAlmostEqual(len(downsampled_factor), original_len/dsfac, delta=1)  # length should be original_len/dsfac

    def test_merge_eyes(self):
        """Test merging data from both eyes"""
        # Test merging with mean method
        merged = self.eyedata.merge_eyes(eyes=['left', 'right'], variables=['pupil'])
        self.assertIn('mean_pupil', merged.data)
        # Use masked array mean to match what merge_eyes does
        # Note: merge_eyes uses np.ma.mean which averages non-masked values
        left_ma = self.eyedata['left', 'pupil']
        right_ma = self.eyedata['right', 'pupil']
        stacked = np.ma.stack([left_ma, right_ma], axis=0)
        expected_mean = np.ma.mean(stacked, axis=0)
        valid = ~np.ma.getmaskarray(expected_mean)
        np.testing.assert_array_equal(merged.data.mask['mean_pupil'], ~valid)
        np.testing.assert_array_equal(
            merged.data['mean_pupil'][valid],
            expected_mean.data[valid]
        )
        
        # Test merging without keeping original eyes
        merged_no_keep = self.eyedata.merge_eyes(eyes=['left', 'right'], 
                                                variables=['pupil'], keep_eyes=False)
        self.assertNotIn('left_pupil', merged_no_keep.data)
        self.assertNotIn('right_pupil', merged_no_keep.data)
        self.assertIn('mean_pupil', merged_no_keep.data)
    
    def test_merge_eyes_preserves_masks(self):
        """Test that merge_eyes handles masks correctly when averaging eyes
        
        When averaging binocular data:
        - If one eye is masked, use the other eye's value (not masked in result)
        - If both eyes are masked, result is masked
        - This allows using good data from one eye when the other has a blink
        """
        # Make a copy to avoid modifying the shared test data
        data = self.eyedata.copy()
        
        # Manually mask some points in both eyes
        data.data.add_mask('left_pupil', np.s_[10])   # Masked in left only
        data.data.add_mask('left_pupil', np.s_[20])   # Masked in both
        data.data.add_mask('right_pupil', np.s_[15])  # Masked in right only
        data.data.add_mask('right_pupil', np.s_[20])  # Masked in both
        
        # Merge eyes
        merged = data.merge_eyes(eyes=['left', 'right'], variables=['pupil'], inplace=False)
        
        # Points masked in ONE eye should NOT be masked (uses the other eye's data)
        self.assertEqual(merged.data.mask['mean_pupil'][10], 0)  # Masked in left only -> use right
        self.assertEqual(merged.data.mask['mean_pupil'][15], 0)  # Masked in right only -> use left
        
        # Points masked in BOTH eyes should be masked
        self.assertEqual(merged.data.mask['mean_pupil'][20], 1)  # Masked in both
        
        # Non-masked points should remain unmasked
        self.assertEqual(merged.data.mask['mean_pupil'][0], 0)
        self.assertEqual(merged.data.mask['mean_pupil'][5], 0)
        
        # Verify the actual values make sense (using non-masked eye data)
        # At index 10: left is masked, so mean should equal right value
        np.testing.assert_almost_equal(
            merged.data['mean_pupil'][10],
            data.data['right_pupil'][10]
        )
        # At index 15: right is masked, so mean should equal left value  
        np.testing.assert_almost_equal(
            merged.data['mean_pupil'][15],
            data.data['left_pupil'][15]
        )
    
    def test_merge_eyes_all_masked_keeps_values(self):
        """Samples masked in all eyes stay masked but keep the mean value"""
        data = self.eyedata.copy()
        data.data.add_mask('left_pupil', np.s_[20])
        data.data.add_mask('right_pupil', np.s_[20])
        merged = data.merge_eyes(eyes=['left', 'right'], variables=['pupil'], inplace=False)
        self.assertEqual(merged.data.mask['mean_pupil'][20], 1)
        np.testing.assert_almost_equal(
            merged.data['mean_pupil'][20],
            (data.data['left_pupil'][20] + data.data['right_pupil'][20]) / 2)

    def test_pupil_merge_eyes_masked_keeps_values(self):
        """pupil_merge_eyes: masked samples hold merged values, not NaN"""
        n = 2000
        t = np.arange(n)
        left = 1000 + 50*np.sin(t/100)
        right = left - 20
        d = pp.EyeData(left_pupil=left, right_pupil=right, sampling_rate=100)
        d.data.add_mask('left_pupil', np.s_[100:150])
        d.data.add_mask('right_pupil', np.s_[100:150])   # e.g., interpolated in both
        d.data.add_mask('right_pupil', np.s_[300:350])   # masked in one eye
        d.data['right_pupil'][300:350] = np.nan
        for method in ["local_offset", "offset", "both_available"]:
            m = d.pupil.merge_eyes(method=method, inplace=False)
            merged = m.data['mean_pupil']
            mask = m.data.mask['mean_pupil']
            self.assertTrue(np.all(mask[100:150] == 1), method)
            np.testing.assert_allclose(merged[100:150], left[100:150] - 10, err_msg=method)
            self.assertFalse(np.any(np.isnan(merged)), method)

    def test_correct_pupil_foreshortening_preserves_masks(self):
        """Test that correct_pupil_foreshortening preserves masks from blinks/artifacts"""
        # Make a copy to avoid modifying the shared test data
        data = self.eyedata.copy()
        
        # Manually mask some points (simulating blinks)
        data.data.add_mask('left_pupil', np.s_[10])
        data.data.add_mask('left_pupil', np.s_[20])
        data.data.add_mask('right_pupil', np.s_[15])
        
        # Apply foreshortening correction
        corrected = data.pupil.correct_foreshortening(
            eyes=['left', 'right'], 
            inplace=False
        )
        
        # Masks should be preserved
        self.assertEqual(corrected.data.mask['left_pupil'][10], 1)
        self.assertEqual(corrected.data.mask['left_pupil'][20], 1)
        self.assertEqual(corrected.data.mask['right_pupil'][15], 1)
        
        # Non-masked points should remain unmasked
        self.assertEqual(corrected.data.mask['left_pupil'][0], 0)
        self.assertEqual(corrected.data.mask['right_pupil'][0], 0)
    
    def test_correct_pupil_foreshortening_with_store_as_preserves_masks(self):
        """Test mask preservation when storing to a different variable"""
        # Make a copy to avoid modifying the shared test data
        data = self.eyedata.copy()
        
        # Manually mask some points
        data.data.add_mask('left_pupil', np.s_[10])
        
        # Apply correction and store as new variable
        corrected = data.pupil.correct_foreshortening(
            eyes=['left'], 
            store_as='pupil_corrected',
            inplace=False
        )
        
        # New variable should have the same mask as original
        self.assertEqual(corrected.data.mask['left_pupil_corrected'][10], 1)
        self.assertEqual(corrected.data.mask['left_pupil_corrected'][0], 0)

    def test_layer_stats_returns_record_dict(self):
        """layer_stats returns channel -> layer -> statistics"""
        from pypillometry.intervals import Intervals
        self.eyedata.set_blinks(Intervals([(100, 200)], units="samples"),
                                eyes=['left'], variables=['pupil'])
        stats = self.eyedata.layer_stats("blink", eyes="left", variables="pupil")
        self.assertIsInstance(stats, pp.RecordDict)
        self.assertEqual(stats["left_pupil"]["blink"]["n"], 1)

    def test_detectors_have_no_apply_mask(self):
        """the detectors set their layer (no apply_mask argument)"""
        import inspect
        for f in (pp.EyeData.pupil.blinks_detect, pp.EyeData.pupil.blinks_merge_close,
                  pp.EyeData.gaze.mask_offscreen, pp.EyeData.gaze.mask_divergences):
            self.assertNotIn("apply_mask", inspect.signature(f).parameters)

    def test_blinks_merge_close(self):
        """Test merging of close blinks"""
        from pypillometry.intervals import Intervals
        
        # First create some artificial blinks
        intervals = Intervals([(100, 200), (250, 350)], units="samples")
        self.eyedata.set_blinks(intervals, eyes=['left'], variables=['pupil'])
        
        # Merge blinks that are within 100ms of each other
        merged = self.eyedata.pupil.blinks_merge_close(eyes=['left'], distance=100, units="ms")
        blinks = merged.get_blinks('left', 'pupil', units="samples")['left_pupil']
        
        # blinks is now an Intervals object
        self.assertIsInstance(blinks, Intervals)
        self.assertEqual(len(blinks), 1)  # Should merge into one blink
        
        # Convert to integer indices for indexing
        blinks_ix = np.array(blinks.to_units("indices")).astype(int)
        self.assertEqual(blinks_ix[0, 0], 100)  # Start of first blink
        self.assertEqual(blinks_ix[0, 1], 350)  # End of last blink

        # Test merging with distance specified in seconds
        intervals2 = Intervals([(100, 200), (250, 350)], units="samples")
        self.eyedata.set_blinks(intervals2, eyes=['left'], variables=['pupil'])
        merged_sec = self.eyedata.pupil.blinks_merge_close(eyes=['left'], distance=0.1, units="sec")
        blinks_sec = merged_sec.get_blinks('left', 'pupil', units="samples")['left_pupil']
        blinks_ix_sec = np.array(blinks_sec.to_units("indices")).astype(int)
        self.assertEqual(blinks_ix_sec[0, 0], 100)
        self.assertEqual(blinks_ix_sec[0, 1], 350)

        # Ensure blinks beyond distance remain separate
        intervals3 = Intervals([(100, 200), (250, 350)], units="samples")
        self.eyedata.set_blinks(intervals3, eyes=['left'], variables=['pupil'])
        separated = self.eyedata.pupil.blinks_merge_close(eyes=['left'], distance=10, units="ms")
        blinks_sep = separated.get_blinks('left', 'pupil', units="samples")['left_pupil']
        blinks_ix_sep = np.array(blinks_sep.to_units("indices")).astype(int)
        self.assertEqual(len(blinks_ix_sep), 2)
        np.testing.assert_array_equal(blinks_ix_sep[0], [100, 200])
        np.testing.assert_array_equal(blinks_ix_sep[1], [250, 350])

        # Blink extending to end of signal should convert without IndexError
        end_idx = len(self.eyedata.tx) - 1
        intervals_end = Intervals([(end_idx - 10, end_idx)], units="samples")
        self.eyedata.set_blinks(intervals_end, eyes=['left'], variables=['pupil'])
        blinks_end = self.eyedata.get_blinks('left', 'pupil', units='ms')['left_pupil']
        self.assertEqual(len(blinks_end), 1)
        self.assertLessEqual(blinks_end.intervals[0][1], self.eyedata.tx[-1])

    def test_blinks_merge_close_masks(self):
        """Test that blinks_merge_close stores the merged blinks (they mask the data)"""
        from pypillometry.intervals import Intervals
        
        data = self.eyedata.copy()
        
        # Create artificial blinks that are close together
        intervals = Intervals([(100, 200), (250, 350)], units="samples")
        data.set_blinks(intervals, eyes=['left'], variables=['pupil'])
        
        # Verify no masks are applied initially (except any pre-existing ones)
        initial_mask_count = np.sum(data.data.mask['left_pupil'])
        
        merged = data.pupil.blinks_merge_close(eyes=['left'], 
                                         distance=100, units="ms")
        
        # Should return the modified object
        self.assertIs(merged, data)
        
        # Verify masks are applied - the entire range from 100 to 350 should be masked
        final_mask_count = np.sum(data.data.mask['left_pupil'])
        self.assertGreater(final_mask_count, initial_mask_count)
        
        # Check that the merged region is masked
        self.assertTrue(np.all(data.data.mask['left_pupil'][100:350]))
        
        # Verify the blinks are stored
        blinks = data.get_blinks('left', 'pupil', units="samples")['left_pupil']
        self.assertEqual(len(blinks), 1)
        blinks_ix = np.array(blinks.to_units("indices")).astype(int)
        self.assertEqual(blinks_ix[0, 0], 100)
        self.assertEqual(blinks_ix[0, 1], 350)

    def test_blinks_merge_close_inplace_false(self):
        """Test that blinks_merge_close with inplace=False leaves the object unchanged"""
        from pypillometry.intervals import Intervals
        
        data = self.eyedata.copy()
        
        # Create artificial blinks that are close together
        intervals = Intervals([(100, 200), (250, 350)], units="samples")
        data.set_blinks(intervals, eyes=['left'], variables=['pupil'])
        
        # Get initial mask state
        initial_mask = data.data.mask['left_pupil'].copy()
        
        copy = data.pupil.blinks_merge_close(eyes=['left'], 
                                       distance=100, units="ms", inplace=False)
        self.assertIsNot(copy, data)
        result = copy.get_blinks('left', 'pupil', units="samples")
        self.assertIsInstance(result, dict)
        self.assertIn('left_pupil', result)
        self.assertIsInstance(result['left_pupil'], Intervals)
        
        # Verify the merged intervals are correct
        merged_intervals = result['left_pupil']
        self.assertEqual(len(merged_intervals), 1)
        merged_ix = np.array(merged_intervals.to_units("indices")).astype(int)
        self.assertEqual(merged_ix[0, 0], 100)
        self.assertEqual(merged_ix[0, 1], 350)
        
        # Verify masks were NOT applied to the data
        np.testing.assert_array_equal(data.data.mask['left_pupil'], initial_mask)
        
        # Verify stored blinks were not updated
        stored_blinks = data.get_blinks('left', 'pupil', units="samples")['left_pupil']
        self.assertEqual(len(stored_blinks), 2)  # Original two blinks still there

    def test_blinks_merge_close_multiple_eyes(self):
        """Test blinks_merge_close for multiple eyes"""
        from pypillometry.intervals import Intervals
        
        data = self.eyedata.copy()
        
        # Create blinks for both eyes
        intervals_left = Intervals([(100, 200), (250, 350)], units="samples")
        intervals_right = Intervals([(150, 250), (400, 500)], units="samples")
        
        data.set_blinks(intervals_left, eyes=['left'], variables=['pupil'])
        data.set_blinks(intervals_right, eyes=['right'], variables=['pupil'])
        
        result = data.pupil.blinks_merge_close(eyes=['left', 'right'], 
                                         distance=100, units="ms").get_blinks(
                                             variables='pupil', units="samples")
        
        # Should have both eyes in the result
        self.assertIn('left_pupil', result)
        self.assertIn('right_pupil', result)
        
        # Check left eye merging (100-200 and 250-350 should merge)
        left_merged = result['left_pupil']
        self.assertEqual(len(left_merged), 1)
        left_ix = np.array(left_merged.to_units("indices")).astype(int)
        self.assertEqual(left_ix[0, 0], 100)
        self.assertEqual(left_ix[0, 1], 350)
        
        # Check right eye (150-250 and 400-500 should NOT merge as they're 150ms apart)
        right_merged = result['right_pupil']
        self.assertEqual(len(right_merged), 2)
        right_ix = np.array(right_merged.to_units("indices")).astype(int)
        np.testing.assert_array_equal(right_ix[0], [150, 250])
        np.testing.assert_array_equal(right_ix[1], [400, 500])

    def test_pupil_blinks_detect_updates_mask(self):
        """Test that blink detection updates data mask correctly."""
        # Create artificial signal with values set to 0 indicating blinks
        data_copy = self.eyedata.copy()
        data_copy.data['left_pupil'][:] = 1.0
        data_copy.data['left_pupil'][100:150] = 0.0
        data_copy.data['left_pupil'][300:360] = 0.0

        # flat signal without flanks: every dropout is a blink
        result = data_copy.pupil.blinks_detect(eyes=['left'], require="none")

        blinks = result.get_blinks('left', 'pupil', units="samples")['left_pupil']
        self.assertGreater(len(blinks), 0)

        mask = result.data.mask['left_pupil']
        blink_indices = np.array(blinks.to_units("indices")).astype(int)
        for start, end in blink_indices:
            self.assertTrue(np.all(mask[start:end] == 1))
    
    def test_get_blinks_returns_empty_intervals(self):
        """Test that get_blinks returns empty Intervals when no blinks detected"""
        from pypillometry.intervals import Intervals
        
        # Get blinks for an eye that has no blinks
        blinks = self.eyedata.get_blinks('left', 'pupil', units="samples")['left_pupil']
        
        self.assertIsInstance(blinks, Intervals)
        self.assertEqual(len(blinks), 0)
    
    def test_get_blinks_with_units(self):
        """Test get_blinks with units parameter"""
        from pypillometry.intervals import Intervals
        
        # Create some artificial blinks
        intervals = Intervals([(100, 200), (250, 350)], units="samples")
        self.eyedata.set_blinks(intervals, eyes=['left'], variables=['pupil'])
        
        # Get blinks in different units
        blinks_idx = self.eyedata.get_blinks('left', 'pupil', units="samples")['left_pupil']
        blinks_ms = self.eyedata.get_blinks('left', 'pupil', units='ms')['left_pupil']
        blinks_sec = self.eyedata.get_blinks('left', 'pupil', units='sec')['left_pupil']
        
        self.assertIsInstance(blinks_idx, Intervals)
        self.assertIsInstance(blinks_ms, Intervals)
        self.assertIsInstance(blinks_sec, Intervals)
        
        self.assertEqual(blinks_idx.units, "samples")
        self.assertEqual(blinks_ms.units, 'ms')
        self.assertEqual(blinks_sec.units, 'sec')
        
        self.assertEqual(len(blinks_idx), 2)
        self.assertEqual(len(blinks_ms), 2)
        
        # Test with aliases
        blinks_seconds = self.eyedata.get_blinks('left', 'pupil', units='seconds')['left_pupil']
        blinks_s = self.eyedata.get_blinks('left', 'pupil', units='s')['left_pupil']
        blinks_minutes = self.eyedata.get_blinks('left', 'pupil', units='minutes')['left_pupil']
        
        self.assertEqual(blinks_seconds.units, 'sec')
        self.assertEqual(blinks_s.units, 'sec')
        self.assertEqual(blinks_minutes.units, 'min')
        self.assertEqual(len(blinks_seconds), 2)
        self.assertEqual(len(blinks_s), 2)
        self.assertEqual(len(blinks_sec), 2)
    
    def test_get_blinks_merged_multiple_eyes(self):
        """Test getting blinks for multiple eyes returns a dict"""
        from pypillometry.intervals import Intervals
        
        # Create blinks for both eyes
        intervals_left = Intervals([(100, 200)], units="samples")
        intervals_right = Intervals([(150, 250)], units="samples")
        self.eyedata.set_blinks(intervals_left, eyes=['left'], variables=['pupil'])
        self.eyedata.set_blinks(intervals_right, eyes=['right'], variables=['pupil'])
        
        # Get blinks for multiple eyes - should return a dict
        blinks = self.eyedata.get_blinks(['left', 'right'], 'pupil', units="samples")
        
        self.assertIsInstance(blinks, dict)
        self.assertIn('left_pupil', blinks)
        self.assertIn('right_pupil', blinks)
        self.assertIsInstance(blinks['left_pupil'], Intervals)
        self.assertIsInstance(blinks['right_pupil'], Intervals)

    def test_stat_per_event(self):
        """Test statistical analysis per event"""
        # Create some test events
        self.eyedata.set_events(pp.Events([1000, 2000, 3000], ['stim1', 'stim2', 'stim3']))
        
        # Test mean pupil size in interval around events
        stats = self.eyedata.stat_per_event(
            window=(-100, 100),
            event_select='stim',
            eyes=['left'],
            variables=['pupil'],
            statfct=np.mean
        )
        self.assertIn('left_pupil', stats)
        self.assertEqual(len(stats['left_pupil']), 3)  # One value per event

    def test_stat_per_event_units(self):
        """stat_per_event gives the same result for ms, sec and index-based intervals (H4)"""
        # 100 Hz, time starts at 5000 ms, pupil = time, so the mean over
        # [onset-200 ms, onset) is onset-105
        t = 5000 + np.arange(2000)*10.
        d = pp.EyeData(left_pupil=t.copy(), time=t, sampling_rate=100,
                         event_onsets=np.array([7000., 12000.]), event_labels=np.array(["a", "a"]))
        expected = [6895., 11895.]
        calls = [
            dict(window=(-200, 0), event_select="a", units="ms"),
            dict(window=(-.2, 0), event_select="a", units="sec"),
            dict(intervals=d.get_epochs("a", window=(-20, 0), units="samples")),
            dict(intervals=d.get_epochs("a", window=(-.2, 0), units="sec")),
        ]
        for kw in calls:
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                np.testing.assert_allclose(d.stat_per_event(**kw)["left_pupil"], expected)

    def test_stat_per_event_ignores_masked(self):
        """stat_per_event ignores masked samples; fully masked windows give NaN"""
        from pypillometry.intervals import Intervals
        t = np.arange(1000)*10.
        p = np.full(1000, 10.)
        p[110:115] = np.nan   # missing
        p[310:315] = 999.     # masked below
        p[500:520] = np.nan   # whole third window missing
        d = pp.EyeData(left_pupil=p, time=t, sampling_rate=100,
                         event_onsets=np.array([1200., 3200., 5200.]), event_labels=np.array(["a"]*3))
        d.mask_intervals(Intervals([(310, 315)], units="samples"), inplace=True)
        for f in (np.mean, np.nanmean, np.ma.median):
            with self.subTest(statfct=f.__name__):
                res = d.stat_per_event(window=(-200, 0), event_select="a", statfct=f)["left_pupil"]
                np.testing.assert_array_equal(res, [10., 10., np.nan])

    def test_get_duration(self):
        """Test getting duration in different units"""
        duration_min = self.eyedata.get_duration(units='min')
        duration_sec = self.eyedata.get_duration(units='sec')
        duration_h = self.eyedata.get_duration(units='h')
        
        # Check relationships between different units
        self.assertAlmostEqual(duration_min * 60, duration_sec)
        self.assertAlmostEqual(duration_h * 60, duration_min)
        
        # Test with aliases
        duration_seconds = self.eyedata.get_duration(units='seconds')
        duration_s = self.eyedata.get_duration(units='s')
        duration_minutes = self.eyedata.get_duration(units='minutes')
        duration_hrs = self.eyedata.get_duration(units='hrs')
        
        self.assertAlmostEqual(duration_sec, duration_seconds)
        self.assertAlmostEqual(duration_sec, duration_s)
        self.assertAlmostEqual(duration_min, duration_minutes)
        self.assertAlmostEqual(duration_h, duration_hrs)

    def test_get_size(self):
        """Test size reporting."""
        size = self.eyedata.get_size()
        self.assertIsInstance(size, (int, dict))

    def test_write_and_read_file(self):
        """Test writing and reading dataset to/from file"""
        import tempfile
        import os
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp:
            # Write dataset
            self.eyedata.write_file(tmp.name)
            
            # Read dataset back
            loaded = pp.EyeData.from_file(tmp.name)
            
            # Compare key attributes
            np.testing.assert_array_equal(loaded.tx, self.eyedata.tx)
            np.testing.assert_array_equal(loaded.data['left_pupil'], self.eyedata.data['left_pupil'])
            self.assertEqual(loaded.fs, self.eyedata.fs)
            
            # Clean up
            os.unlink(tmp.name)

    def test_merge_masks(self):
        """Test merging masks across all variables."""
        # Create test data with different masks
        data = {
            'left_pupil': np.array([1, 2, 3, 4, 5]),
            'right_pupil': np.array([1, 2, 3, 4, 5]),
            'left_x': np.array([1, 2, 3, 4, 5]),
            'left_y': np.array([1, 2, 3, 4, 5]),
            'right_x': np.array([1, 2, 3, 4, 5]),
            'right_y': np.array([1, 2, 3, 4, 5])
        }
        masks = {
            'left_pupil': np.array([0, 1, 0, 1, 0]),
            'right_pupil': np.array([1, 0, 1, 0, 1]),
            'left_x': np.array([0, 0, 1, 1, 0]),
            'left_y': np.array([0, 0, 1, 1, 0]),
            'right_x': np.array([0, 0, 1, 1, 0]),
            'right_y': np.array([0, 0, 1, 1, 0])
        }
        
        # Create EyeData object
        obj = pp.EyeData(
            left_x=data['left_x'],
            left_y=data['left_y'],
            left_pupil=data['left_pupil'],
            right_x=data['right_x'],
            right_y=data['right_y'],
            right_pupil=data['right_pupil'],
            sampling_rate=1000
        )
        
        # Set masks directly on the EyeData object
        for k, v in masks.items():
            obj.data.set_mask(k, v)
        
        # Test in-place merging
        obj.merge_masks(inplace=True)
        
        # Expected joint mask (logical OR of all masks)
        expected_mask = np.array([1, 1, 1, 1, 1])
        
        # Check that all variables have the joint mask
        for key in data.keys():
            np.testing.assert_array_equal(obj.data.mask[key], expected_mask)
            
        # Test copy behavior
        obj2 = obj.merge_masks(inplace=False)
        self.assertIsNot(obj, obj2)  # Should be different objects
        
        # Check that original object still has joint mask
        for key in data.keys():
            np.testing.assert_array_equal(obj.data.mask[key], expected_mask)
            
        # Check that copy also has joint mask
        for key in data.keys():
            np.testing.assert_array_equal(obj2.data.mask[key], expected_mask)
    
    def test_mask_intervals_single(self):
        """Test mask_intervals with a single Intervals object"""
        from pypillometry.intervals import Intervals
        
        # Create test intervals
        intervals = Intervals([(100, 200), (300, 400)], units="samples")
        
        # Apply intervals as mask to left eye pupil
        result = self.eyedata.mask_intervals(intervals, eyes=['left'], variables=['pupil'])
        
        # Check that mask was applied
        mask = result.data.mask['left_pupil']
        self.assertTrue(np.all(mask[100:200] == 1))
        self.assertTrue(np.all(mask[300:400] == 1))
        self.assertTrue(np.all(mask[0:100] == 0))
        
    def test_mask_intervals_dict(self):
        """Test mask_intervals with a dict of Intervals"""
        from pypillometry.intervals import Intervals
        
        # Create intervals for different variables
        intervals_dict = {
            'left_pupil': Intervals([(100, 200)], units="samples"),
            'right_pupil': Intervals([(150, 250)], units="samples")
        }
        
        # Apply intervals
        result = self.eyedata.mask_intervals(intervals_dict)
        
        # Check that masks were applied correctly
        self.assertTrue(np.all(result.data.mask['left_pupil'][100:200] == 1))
        self.assertTrue(np.all(result.data.mask['right_pupil'][150:250] == 1))

    def test_interpolate_intervals_single(self):
        """Test interpolate_intervals with a single Intervals object"""
        from pypillometry.intervals import Intervals
        
        # Create test data with a gap
        data_copy = self.eyedata.copy()
        original_values = data_copy.data['left_pupil'].copy()
        
        # Set known values at boundaries and create a gap
        data_copy.data['left_pupil'][99] = 100.0
        data_copy.data['left_pupil'][200] = 200.0
        data_copy.data['left_pupil'][100:200] = np.nan  # Gap to interpolate
        
        # Create interval for the gap
        intervals = Intervals([(100, 200)], units="samples")
        
        # Interpolate
        result = data_copy.interpolate_intervals(intervals, eyes=['left'], variables=['pupil'])
        
        # Check that values were interpolated (linear interpolation between 100 and 200)
        interpolated = result.data['left_pupil'][100:200]
        self.assertFalse(np.any(np.isnan(interpolated)))
        
        # Check that the interpolated region is marked (masked under the
        # strict policy, used under the default one)
        mask = result.mask('left_pupil', policy="strict")
        self.assertTrue(np.all(mask[100:200] == 1))
        self.assertFalse(np.any(result.data.mask['left_pupil'][100:200]))
        
    def test_interpolate_intervals_dict(self):
        """Test interpolate_intervals with a dict of Intervals"""
        from pypillometry.intervals import Intervals
        
        # Create test data with gaps
        data_copy = self.eyedata.copy()
        
        # Set up left eye gap
        data_copy.data['left_pupil'][99] = 100.0
        data_copy.data['left_pupil'][150] = 150.0
        data_copy.data['left_pupil'][100:150] = np.nan
        
        # Set up right eye gap
        data_copy.data['right_pupil'][149] = 200.0
        data_copy.data['right_pupil'][250] = 300.0
        data_copy.data['right_pupil'][150:250] = np.nan
        
        # Create intervals dict
        intervals_dict = {
            'left_pupil': Intervals([(100, 150)], units="samples"),
            'right_pupil': Intervals([(150, 250)], units="samples")
        }
        
        # Interpolate
        result = data_copy.interpolate_intervals(intervals_dict)
        
        # Check that gaps were filled
        self.assertFalse(np.any(np.isnan(result.data['left_pupil'][100:150])))
        self.assertFalse(np.any(np.isnan(result.data['right_pupil'][150:250])))
        
        # Check masks (interpolated: masked under the strict policy)
        self.assertTrue(np.all(result.mask('left_pupil', policy="strict")[100:150]))
        self.assertTrue(np.all(result.mask('right_pupil', policy="strict")[150:250]))
        
    def test_interpolate_intervals_store_as_suffix(self):
        """Test interpolate_intervals with store_as_suffix creates new variable"""
        from pypillometry.intervals import Intervals
        
        # Create test data with a gap
        data_copy = self.eyedata.copy()
        original_values = data_copy.data['left_pupil'].copy()
        
        # Set known values at boundaries and create a gap
        data_copy.data['left_pupil'][99] = 100.0
        data_copy.data['left_pupil'][200] = 200.0
        data_copy.data['left_pupil'][100:200] = np.nan
        
        intervals = Intervals([(100, 200)], units="samples")
        
        # Interpolate with suffix
        result = data_copy.interpolate_intervals(intervals, eyes=['left'], variables=['pupil'],
                                                  store_as_suffix="_interp")
        
        # Check that new variable was created
        self.assertIn('left_pupil_interp', result.data.data)
        
        # Original should still have NaN
        self.assertTrue(np.any(np.isnan(result.data['left_pupil'][100:200])))
        
        # New variable should be interpolated
        self.assertFalse(np.any(np.isnan(result.data['left_pupil_interp'][100:200])))
        
    def test_interpolate_intervals_method_linear(self):
        """Test interpolate_intervals with linear method produces correct values"""
        from pypillometry.intervals import Intervals
        
        # Create test data with a gap
        data_copy = self.eyedata.copy()
        
        # Set known values at boundaries
        data_copy.data['left_pupil'][99] = 0.0
        data_copy.data['left_pupil'][110] = 100.0
        data_copy.data['left_pupil'][100:110] = np.nan
        
        intervals = Intervals([(100, 110)], units="samples")
        
        # Interpolate with linear method
        result = data_copy.interpolate_intervals(intervals, eyes=['left'], variables=['pupil'],
                                                  method="linear")
        
        # Values should be linearly interpolated
        interpolated = result.data['left_pupil'][100:110]
        # Linear interpolation between 0 and 100 over 10 points
        self.assertFalse(np.any(np.isnan(interpolated)))
        # Check monotonically increasing
        self.assertTrue(np.all(np.diff(interpolated) >= 0))
        
    def test_interpolate_intervals_method_cubic(self):
        """Test interpolate_intervals with cubic method"""
        from pypillometry.intervals import Intervals
        
        # Create test data with a gap
        data_copy = self.eyedata.copy()
        
        # Set known values at boundaries
        data_copy.data['left_pupil'][99] = 50.0
        data_copy.data['left_pupil'][150] = 100.0
        data_copy.data['left_pupil'][100:150] = np.nan
        
        intervals = Intervals([(100, 150)], units="samples")
        
        # Interpolate with cubic method
        result = data_copy.interpolate_intervals(intervals, eyes=['left'], variables=['pupil'],
                                                  method="cubic")
        
        # Values should be filled (cubic with 2 points is essentially linear)
        interpolated = result.data['left_pupil'][100:150]
        self.assertFalse(np.any(np.isnan(interpolated)))
        
    def test_interpolate_intervals_multiple_intervals(self):
        """Test interpolate_intervals with multiple intervals"""
        from pypillometry.intervals import Intervals
        
        # Create test data with multiple gaps
        data_copy = self.eyedata.copy()
        
        # Set up first gap
        data_copy.data['left_pupil'][99] = 100.0
        data_copy.data['left_pupil'][150] = 150.0
        data_copy.data['left_pupil'][100:150] = np.nan
        
        # Set up second gap
        data_copy.data['left_pupil'][199] = 200.0
        data_copy.data['left_pupil'][250] = 250.0
        data_copy.data['left_pupil'][200:250] = np.nan
        
        intervals = Intervals([(100, 150), (200, 250)], units="samples")
        
        # Interpolate
        result = data_copy.interpolate_intervals(intervals, eyes=['left'], variables=['pupil'])
        
        # Both gaps should be filled
        self.assertFalse(np.any(np.isnan(result.data['left_pupil'][100:150])))
        self.assertFalse(np.any(np.isnan(result.data['left_pupil'][200:250])))
        
        # Masks should be applied (interpolated: masked under the strict policy)
        self.assertTrue(np.all(result.mask('left_pupil', policy="strict")[100:150]))
        self.assertTrue(np.all(result.mask('left_pupil', policy="strict")[200:250]))
        
    def test_interpolate_intervals_inplace_false(self):
        """Test interpolate_intervals with inplace=False returns copy"""
        from pypillometry.intervals import Intervals
        
        data_copy = self.eyedata.copy()
        data_copy.data['left_pupil'][99] = 100.0
        data_copy.data['left_pupil'][150] = 150.0
        data_copy.data['left_pupil'][100:150] = np.nan
        
        intervals = Intervals([(100, 150)], units="samples")
        
        # Interpolate with inplace=False
        result = data_copy.interpolate_intervals(intervals, eyes=['left'], variables=['pupil'],
                                                  inplace=False)
        
        # Original should still have NaN
        self.assertTrue(np.any(np.isnan(data_copy.data['left_pupil'][100:150])))
        
        # Result should be interpolated
        self.assertFalse(np.any(np.isnan(result.data['left_pupil'][100:150])))
        
    def test_interpolate_intervals_invalid_type(self):
        """Test interpolate_intervals raises error on invalid type"""
        with self.assertRaises(TypeError):
            self.eyedata.interpolate_intervals("not an interval")
            
    def test_interpolate_intervals_nan_boundary_warning(self):
        """Test interpolate_intervals warns when boundary values are NaN"""
        from pypillometry.intervals import Intervals
        import warnings
        
        data_copy = self.eyedata.copy()
        # Set entire left margin to NaN (default margin is 20ms, so ~10 samples at 500Hz)
        # This ensures no valid boundary points are available on the left side
        data_copy.data['left_pupil'][80:100] = np.nan  # Left margin all NaN
        data_copy.data['left_pupil'][100:150] = np.nan  # Gap to interpolate
        data_copy.data['left_pupil'][150] = 150.0  # Right boundary valid
        
        intervals = Intervals([(100, 150)], units="samples")
        
        # Should not raise but should not interpolate (left boundary margin is all NaN)
        result = data_copy.interpolate_intervals(intervals, eyes=['left'], variables=['pupil'])
        # The interval should still have NaN since left boundary margin was all NaN
        self.assertTrue(np.any(np.isnan(result.data['left_pupil'][100:150])))
        
    def test_interpolate_intervals_ignores_masked_anchors(self):
        """Masked samples (e.g., other blinks) are not used as anchor points"""
        from pypillometry.intervals import Intervals
        d = pp.EyeData(sampling_rate=100, left_pupil=np.full(300, 10.0))
        d.data['left_pupil'][100:150] = np.nan
        d.data['left_pupil'][150:152] = 1000.0   # artifact right after the gap
        d.data.add_mask('left_pupil', np.s_[150:152])
        intervals = Intervals([(100, 150)], units="samples")
        res = d.interpolate_intervals(intervals, margin=(-50, 50), inplace=False)
        np.testing.assert_allclose(res.data['left_pupil'][100:150], 10.0)

    def test_interpolate_intervals_margin_sign(self):
        """margin is relative to start/end; wrong signs raise"""
        from pypillometry.intervals import Intervals
        d = pp.EyeData(sampling_rate=100, left_pupil=np.full(300, 10.0))
        d.data['left_pupil'][100:150] = np.nan
        intervals = Intervals([(100, 150)], units="samples")
        for margin in [(20, 20), (-20, -20)]:
            with self.assertRaises(ValueError):
                d.interpolate_intervals(intervals, margin=margin, inplace=False)
        # no points after the end -> not interpolated
        res = d.interpolate_intervals(intervals, margin=(-50, 0), inplace=False)
        self.assertTrue(np.all(np.isnan(res.data['left_pupil'][100:150])))

    def test_interpolate_intervals_empty_eyes(self):
        """Test interpolate_intervals with empty eyes applies to all eyes"""
        from pypillometry.intervals import Intervals
        
        data_copy = self.eyedata.copy()
        
        # Set up gaps in both eyes
        for eye in ['left', 'right']:
            data_copy.data[f'{eye}_pupil'][99] = 100.0
            data_copy.data[f'{eye}_pupil'][150] = 150.0
            data_copy.data[f'{eye}_pupil'][100:150] = np.nan
        
        intervals = Intervals([(100, 150)], units="samples")
        
        # Interpolate with empty eyes (should apply to all)
        result = data_copy.interpolate_intervals(intervals, eyes=[], variables=['pupil'])
        
        # Both eyes should be interpolated
        self.assertFalse(np.any(np.isnan(result.data['left_pupil'][100:150])))
        self.assertFalse(np.any(np.isnan(result.data['right_pupil'][100:150])))
        
    def test_pupil_blinks_detect_stores_blinks(self):
        """pupil_blinks_detect returns the object with the blinks"""
        from pypillometry.intervals import Intervals
        
        # Create artificial signal with blinks
        data_copy = self.eyedata.copy()
        data_copy.data['left_pupil'][:] = 1.0
        data_copy.data['left_pupil'][100:150] = 0.0
        
        # flat signal without flanks: every dropout is a blink
        result = data_copy.pupil.blinks_detect(eyes=['left'], require="none")
        self.assertIs(result, data_copy)
        blinks = result.get_blinks('left', 'pupil', units="samples")['left_pupil']
        self.assertIsInstance(blinks, Intervals)
        self.assertGreater(len(blinks), 0)
        
        # the stored blinks mask the data
        self.assertTrue(np.all(data_copy.data.mask['left_pupil'][100:150] == 1))
        
    def test_pupil_blinks_detect_multiple_eyes(self):
        """pupil_blinks_detect stores the blinks of both eyes"""
        from pypillometry.intervals import Intervals
        
        # Create artificial signal with blinks
        data_copy = self.eyedata.copy()
        data_copy.data['left_pupil'][:] = 1.0
        data_copy.data['left_pupil'][100:150] = 0.0
        data_copy.data['right_pupil'][:] = 1.0
        data_copy.data['right_pupil'][200:250] = 0.0
        
        result = data_copy.pupil.blinks_detect(eyes=['left', 'right'])
        result = result.get_blinks(variables='pupil', units="samples")
        self.assertIsInstance(result, dict)
        self.assertIn('left_pupil', result)
        self.assertIn('right_pupil', result)
        self.assertIsInstance(result['left_pupil'], Intervals)
        self.assertIsInstance(result['right_pupil'], Intervals)

    def _blinks_with_margin(self, gaps, margin):
        """blinks (in samples) of a flat signal with zero `gaps`"""
        data_copy = self.eyedata.copy()
        data_copy.data['left_pupil'][:] = 1.0
        for start, end in gaps:
            data_copy.data['left_pupil'][start:end] = 0.0
        data_copy.pupil.blinks_detect(eyes=['left'], require="none",
                                      margin=margin, inplace=True)
        return data_copy.get_blinks('left', 'pupil', units="samples")['left_pupil'].intervals

    def test_pupil_blinks_detect_margin(self):
        """margin extends the blinks on both sides"""
        self.assertEqual(self.eyedata.fs, 500)
        self.assertEqual(self._blinks_with_margin([(100, 150)], 0), [(100, 150)])
        self.assertEqual(self._blinks_with_margin([(100, 150)], 10), [(95, 155)])
        self.assertEqual(self._blinks_with_margin([(100, 150)], (10, 30)), [(95, 165)])
        self.assertEqual(self._blinks_with_margin([(100, 150)], "20 ms"), [(90, 160)])

    def test_pupil_blinks_detect_margin_merge_and_clip(self):
        """extended blinks that overlap are merged and clipped to the data"""
        self.assertEqual(self._blinks_with_margin([(100, 150), (160, 200)], 10),
                         [(95, 205)])
        self.assertEqual(self._blinks_with_margin([(2, 50)], 10), [(0, 55)])

    def test_pupil_blinks_detect_margin_invalid(self):
        """negative margins and tuples with other than two values are errors"""
        for margin in (-10, (10, 20, 30)):
            with self.assertRaises(ValueError):
                self.eyedata.pupil.blinks_detect(margin=margin, inplace=False)

    def test_setitem_masked_array(self):
        """Test __setitem__ with masked array"""
        data = {
            'left_pupil': np.array([1, 2, 3, 4, 5]),
            'right_pupil': np.array([1, 2, 3, 4, 5]),
            'left_x': np.array([1, 2, 3, 4, 5]),
            'left_y': np.array([1, 2, 3, 4, 5]),
            'right_x': np.array([1, 2, 3, 4, 5]),
            'right_y': np.array([1, 2, 3, 4, 5])
        }
        
        # Test with no masks
        obj3 = pp.EyeData(
            left_x=data['left_x'],
            left_y=data['left_y'],
            left_pupil=data['left_pupil'],
            right_x=data['right_x'],
            right_y=data['right_y'],
            right_pupil=data['right_pupil'],
            sampling_rate=1000
        )
        
        # Should not raise any errors
        obj3.merge_masks()
        
        # Check that all masks are empty (all zeros)
        expected_empty_mask = np.zeros(len(data['left_pupil']))
        for key in data.keys():
            np.testing.assert_array_equal(obj3.data.mask[key], expected_empty_mask)


class TestEyeDataSetitem(unittest.TestCase):
    """Test __setitem__ accessor for setting data arrays"""
    
    def setUp(self):
        """Set up test data"""
        self.eyedata = get_rlmw_002_short()
        self.original_tx = self.eyedata.tx.copy()
        self.original_left_pupil = self.eyedata.data['left_pupil'].copy()
    
    def test_setitem_regular_array(self):
        """Setting a regular numpy array should work and create zero mask"""
        new_data = np.array([100.0, 200.0, 300.0] + [400.0] * (len(self.eyedata) - 3))
        self.eyedata['left_pupil'] = new_data
        
        np.testing.assert_array_equal(self.eyedata.data['left_pupil'], new_data)
        # Mask should be all zeros (no masked values)
        np.testing.assert_array_equal(
            self.eyedata.data.mask['left_pupil'], 
            np.zeros(len(new_data), dtype=int)
        )
    
    def test_setitem_masked_array(self):
        """Setting a masked array should preserve both data and mask"""
        data_part = np.array([100.0, 200.0, 300.0] + [400.0] * (len(self.eyedata) - 3))
        mask_part = np.array([0, 1, 0] + [0] * (len(self.eyedata) - 3), dtype=bool)
        masked_arr = np.ma.masked_array(data_part, mask=mask_part)
        
        self.eyedata['left_pupil'] = masked_arr
        
        np.testing.assert_array_equal(self.eyedata.data['left_pupil'], data_part)
        np.testing.assert_array_equal(
            self.eyedata.data.mask['left_pupil'], 
            mask_part.astype(int)
        )
    
    def test_setitem_with_tuple_key(self):
        """Setting with tuple key should work like string key"""
        new_data = np.array([500.0, 600.0] + [700.0] * (len(self.eyedata) - 2))
        self.eyedata['left', 'pupil'] = new_data
        
        np.testing.assert_array_equal(self.eyedata.data['left_pupil'], new_data)
    
    def test_setitem_time_default_ms(self):
        """Setting 'time' should update tx (assumes milliseconds)"""
        new_time = np.arange(len(self.eyedata)) * 2.0  # 0, 2, 4, 6, ...
        self.eyedata['time'] = new_time
        
        np.testing.assert_array_equal(self.eyedata.tx, new_time)
    
    def test_setitem_time_with_sec_conversion(self):
        """Setting 'time_sec' should convert from seconds to milliseconds"""
        new_time_sec = np.arange(len(self.eyedata)) * 0.002  # 0, 0.002, 0.004, ...
        self.eyedata['time_sec'] = new_time_sec
        
        expected_ms = new_time_sec * 1000.0
        np.testing.assert_allclose(self.eyedata.tx, expected_ms)
    
    def test_setitem_time_with_min_conversion(self):
        """Setting 'time_min' should convert from minutes to milliseconds"""
        new_time_min = np.arange(len(self.eyedata)) / 30000.0  # Small fractions of minutes
        self.eyedata['time_min'] = new_time_min
        
        expected_ms = new_time_min * 60.0 * 1000.0
        np.testing.assert_allclose(self.eyedata.tx, expected_ms)
    
    def test_setitem_time_with_h_conversion(self):
        """Setting 'time_h' should convert from hours to milliseconds"""
        new_time_h = np.arange(len(self.eyedata)) / 1800000.0  # Tiny fractions of hours
        self.eyedata['time_h'] = new_time_h
        
        expected_ms = new_time_h * 3600.0 * 1000.0
        np.testing.assert_allclose(self.eyedata.tx, expected_ms)
    
    def test_setitem_time_with_tuple_key(self):
        """Setting ('time', 'sec') should work like 'time_sec'"""
        new_time_sec = np.arange(len(self.eyedata)) * 0.002
        self.eyedata['time', 'sec'] = new_time_sec
        
        expected_ms = new_time_sec * 1000.0
        np.testing.assert_allclose(self.eyedata.tx, expected_ms)
    
    def test_setitem_time_with_aliases(self):
        """Setting time with unit aliases should work"""
        # Test "seconds" alias
        new_time = np.arange(len(self.eyedata)) * 0.002
        self.eyedata['time_seconds'] = new_time
        np.testing.assert_allclose(self.eyedata.tx, new_time * 1000.0)
        
        # Test "s" alias
        self.eyedata['time_s'] = new_time
        np.testing.assert_allclose(self.eyedata.tx, new_time * 1000.0)
        
        # Test "minutes" alias
        new_time_min = np.arange(len(self.eyedata)) / 30000.0
        self.eyedata['time_minutes'] = new_time_min
        np.testing.assert_allclose(self.eyedata.tx, new_time_min * 60000.0)
        
        # Test "hrs" alias
        new_time_h = np.arange(len(self.eyedata)) / 1800000.0
        self.eyedata['time_hrs'] = new_time_h
        np.testing.assert_allclose(self.eyedata.tx, new_time_h * 3600000.0)
    
    def test_setitem_new_variable(self):
        """Setting a new variable should add it to the data dict"""
        new_var = np.ones(len(self.eyedata)) * 999.0
        self.eyedata['left_new_variable'] = new_var
        
        self.assertIn('left_new_variable', self.eyedata.data)
        np.testing.assert_array_equal(self.eyedata.data['left_new_variable'], new_var)
    
    def test_setitem_retrieval_roundtrip(self):
        """Setting then getting should return the same masked array"""
        data_part = np.array([111.0, 222.0] + [333.0] * (len(self.eyedata) - 2))
        mask_part = np.array([1, 0] + [0] * (len(self.eyedata) - 2), dtype=bool)
        masked_arr = np.ma.masked_array(data_part, mask=mask_part)
        
        self.eyedata['right_pupil'] = masked_arr
        retrieved = self.eyedata['right_pupil']
        
        self.assertIsInstance(retrieved, np.ma.MaskedArray)
        np.testing.assert_array_equal(retrieved.data, data_part)
        np.testing.assert_array_equal(retrieved.mask, mask_part)


class TestEyeDataDelitem(unittest.TestCase):
    """Test __delitem__ accessor for deleting data arrays"""
    
    def setUp(self):
        """Set up test data"""
        self.eyedata = get_rlmw_002_short()
    
    def test_delitem_string_key(self):
        """Deleting with string key should remove data and mask"""
        # Verify it exists first
        self.assertIn('left_pupil', self.eyedata.data)
        
        # Delete it
        del self.eyedata['left_pupil']
        
        # Verify it's gone
        self.assertNotIn('left_pupil', self.eyedata.data)
        self.assertNotIn('left_pupil', self.eyedata.data.mask)
    
    def test_delitem_tuple_key(self):
        """Deleting with tuple key should work like string key"""
        # Verify it exists first
        self.assertIn('right_x', self.eyedata.data)
        
        # Delete with tuple key
        del self.eyedata['right', 'x']
        
        # Verify it's gone
        self.assertNotIn('right_x', self.eyedata.data)
    
    def test_delitem_nonexistent_key_raises(self):
        """Deleting a nonexistent key should raise KeyError"""
        with self.assertRaises(KeyError):
            del self.eyedata['nonexistent_key']
    
    def test_delitem_time_raises_error(self):
        """Deleting time array should raise KeyError (time not in data dict)"""
        with self.assertRaises(KeyError):
            del self.eyedata['time']
    
    def test_delitem_time_with_unit_raises_error(self):
        """Deleting time_* keys should raise KeyError (not in data dict)"""
        with self.assertRaises(KeyError):
            del self.eyedata['time_sec']
        
        with self.assertRaises(KeyError):
            del self.eyedata['time_ms']
    
    def test_delitem_time_tuple_raises_error(self):
        """Deleting ('time', 'sec') should raise ValueError"""
        with self.assertRaises(ValueError) as cm:
            del self.eyedata['time', 'sec']
        self.assertIn("Cannot delete time array", str(cm.exception))
    
    def test_delitem_empty_tuple_raises(self):
        """Deleting with empty tuple should raise KeyError"""
        with self.assertRaises(KeyError) as cm:
            del self.eyedata[()]
        self.assertIn("Empty key tuple", str(cm.exception))
    
    def test_delitem_then_setitem(self):
        """After deleting, should be able to set a new value"""
        # Delete
        del self.eyedata['left_x']
        self.assertNotIn('left_x', self.eyedata.data)
        
        # Set new value
        new_data = np.ones(len(self.eyedata)) * 555.0
        self.eyedata['left_x'] = new_data
        
        # Verify it's back
        self.assertIn('left_x', self.eyedata.data)
        np.testing.assert_array_equal(self.eyedata.data['left_x'], new_data)
    
    def test_pupil_blinks_interpolate_max_duration(self):
        """Blinks longer than max_duration (with their margins) are not interpolated"""
        p = 1000 + 50 * np.sin(np.arange(10000) / 500)
        p[2000:2100] = np.nan                    # 100 ms
        p[5000:6500] = np.nan                    # 1.5 s
        d = pp.EyeData(left_pupil=p, sampling_rate=1000).pupil.blinks_detect(require="none")
        self.assertEqual(len(d.get_blinks("left", "pupil")["left_pupil"]), 2)
        for max_duration, long_done in ((None, True), (2000, True), (1000, False)):
            r = d.pupil.blinks_interpolate(max_duration=max_duration, inplace=False)
            self.assertFalse(np.isnan(r.data["left_pupil"][2000:2100]).any())
            self.assertEqual(not np.isnan(r.data["left_pupil"][5000:6500]).any(), long_done)

    def test_pupil_blinks_interpolate_preserves_mask(self):
        """Test that blink interpolation preserves original mask and marks interpolated regions"""
        # Create pupil data with some manually masked regions (a little
        # seeded noise; much noise would be full of velocity "blinks" that
        # merge into one stretch that is too long to interpolate)
        rng = np.random.default_rng(1)
        pd = pp.EyeData(
            left_pupil=rng.normal(0, 1, 1000) + 3000,
            sampling_rate=100
        )
        
        # Manually mask some regions (not blinks)
        manual_mask_indices = slice(100, 120)
        pd.data.add_mask('left_pupil', np.s_[manual_mask_indices])
        
        # Add some blinks (zeros) - need enough zeros to be detected as blinks
        blink_indices = slice(500, 520)  # 20 samples at 100Hz = 200ms
        pd.data['left_pupil'][blink_indices] = 0
        
        # Store original mask
        original_mask = pd.data.mask['left_pupil'].copy()
        
        # First detect blinks, then interpolate
        pd = pd.pupil.blinks_detect(eyes=["left"], min_duration=50, require="none", inplace=True)
        pd_interp = pd.pupil.blinks_interpolate(eyes=['left'], store_as='pupil', inplace=False)
        
        # Verify manual mask is preserved (strict policy: interpolated
        # samples count as masked)
        np.testing.assert_array_equal(
            pd_interp.mask('left_pupil', policy="strict")[manual_mask_indices],
            original_mask[manual_mask_indices],
            err_msg="Manually masked regions should be preserved"
        )
        
        # Verify blink regions are now masked (interpolated regions are marked)
        # Note: not all indices might be interpolated depending on the algorithm
        self.assertTrue(
            np.any(pd_interp.mask('left_pupil', policy="strict")[blink_indices]),
            "At least some interpolated blink regions should be masked"
        )
        
        # Verify data was interpolated (not all zeros anymore)
        self.assertTrue(
            np.any(pd_interp.data['left_pupil'][blink_indices] > 0),
            "Blink regions should be interpolated (not all zero)"
        )
    
    def test_pupil_lowpass_preserves_mask(self):
        """Test that lowpass filtering preserves existing mask"""
        # Create pupil data
        pd = pp.EyeData(
            left_pupil=np.random.rand(1000) * 100 + 3000,
            sampling_rate=100
        )
        
        # Manually mask some regions
        mask_indices = slice(200, 250)
        pd.data.add_mask('left_pupil', np.s_[mask_indices])
        original_mask = pd.data.mask['left_pupil'].copy()
        
        # Apply lowpass filter
        pd_filtered = pd.pupil.lowpass_filter(cutoff=10, order=4, eyes=['left'], inplace=False)
        
        # Verify mask is preserved
        np.testing.assert_array_equal(
            pd_filtered.data.mask['left_pupil'],
            original_mask,
            err_msg="Lowpass filtering should preserve the mask"
        )
        
        # Verify data was actually filtered (changed)
        self.assertFalse(
            np.array_equal(pd.data['left_pupil'], pd_filtered.data['left_pupil']),
            "Data should be filtered (changed)"
        )
    
    def test_pupil_smooth_preserves_mask(self):
        """Test that smoothing preserves existing mask"""
        # Create pupil data
        pd = pp.EyeData(
            left_pupil=np.random.rand(1000) * 100 + 3000,
            sampling_rate=100
        )
        
        # Manually mask some regions
        mask_indices = slice(300, 350)
        pd.data.add_mask('left_pupil', np.s_[mask_indices])
        original_mask = pd.data.mask['left_pupil'].copy()
        
        # Apply smoothing
        pd_smoothed = pd.pupil.smooth_window(eyes=['left'], window='hanning', winsize=50, inplace=False)
        
        # Verify mask is preserved
        np.testing.assert_array_equal(
            pd_smoothed.data.mask['left_pupil'],
            original_mask,
            err_msg="Smoothing should preserve the mask"
        )
        
        # Verify data was actually smoothed (changed)
        self.assertFalse(
            np.array_equal(pd.data['left_pupil'], pd_smoothed.data['left_pupil']),
            "Data should be smoothed (changed)"
        )


class TestEventsIntegration(unittest.TestCase):
    """Test the events property and set_events()"""
    
    def setUp(self):
        """Set up test data"""
        self.data = get_rlmw_002_short()
        self.original_event_count = self.data.nevents()
    
    def test_events_returns_events_object(self):
        """Test that events returns an Events object"""
        from pypillometry.events import Events
        
        events = self.data.events
        
        self.assertIsInstance(events, Events)
        self.assertEqual(len(events), self.original_event_count)
    
    def test_events_default_units(self):
        """Test that events defaults to ms units"""
        events = self.data.events
        
        self.assertEqual(events.units, "ms")
        np.testing.assert_array_equal(events.onsets, self.data.events.onsets)
        np.testing.assert_array_equal(events.labels, self.data.events.labels)
    
    def test_events_with_different_units(self):
        """Test events with different units"""
        events_ms = self.data.events.to_units("ms")
        events_sec = self.data.events.to_units("sec")
        events_min = self.data.events.to_units("min")
        
        self.assertEqual(events_sec.units, "sec")
        self.assertEqual(events_min.units, "min")
        
        # Check conversion accuracy
        np.testing.assert_array_almost_equal(
            events_sec.onsets, events_ms.onsets / 1000.0, decimal=6
        )
        np.testing.assert_array_almost_equal(
            events_min.onsets, events_ms.onsets / 60000.0, decimal=9
        )
        
        # Test with aliases
        events_seconds = self.data.events.to_units("seconds")
        events_s = self.data.events.to_units("s")
        events_minutes = self.data.events.to_units("minutes")
        events_hrs = self.data.events.to_units("hrs")
        
        self.assertEqual(events_seconds.units, "sec")
        self.assertEqual(events_s.units, "sec")
        self.assertEqual(events_minutes.units, "min")
        self.assertEqual(events_hrs.units, "h")
        
        np.testing.assert_array_almost_equal(
            events_seconds.onsets, events_sec.onsets, decimal=9
        )
        np.testing.assert_array_almost_equal(
            events_s.onsets, events_sec.onsets, decimal=9
        )
    
    def test_events_have_no_time_range(self):
        """The time range of the data is not stored with the events"""
        self.assertIsNone(self.data.events.data_time_range)
        ev = pp.Events([self.data.tx[0]], ["x"], data_time_range=(0, 1))
        self.assertIsNone(self.data.set_events(ev).events.data_time_range)
    
    def test_set_events_round_trip(self):
        """Test that events -> set_events preserves data"""
        events = self.data.events
        original_onsets = self.data.events.onsets.copy()
        original_labels = self.data.events.labels.copy()
        
        # Set the same events back
        result = self.data.set_events(events)
        
        np.testing.assert_array_equal(result.events.onsets, original_onsets)
        np.testing.assert_array_equal(result.events.labels, original_labels)
        self.assertIs(result, self.data)
    
    def test_set_events_with_filtered_events(self):
        """Test setting filtered events"""
        events = self.data.events
        filtered = events.filter("F")
        
        result = self.data.set_events(filtered)
        
        self.assertEqual(result.nevents(), len(filtered))
        np.testing.assert_array_equal(result.events.onsets, filtered.onsets)
        np.testing.assert_array_equal(result.events.labels, filtered.labels)
        # Should return self (inplace by default)
        self.assertIs(result, self.data)
    
    def test_set_events_with_different_units(self):
        """Test that set_events handles unit conversion"""
        # Get events in seconds
        events_sec = self.data.events.to_units("sec")
        original_onsets_ms = self.data.events.onsets.copy()
        
        # Set them back (should convert to ms internally)
        result = self.data.set_events(events_sec)
        
        # Should match original (within floating point precision)
        np.testing.assert_array_almost_equal(
            result.events.onsets, original_onsets_ms, decimal=3
        )
        self.assertIs(result, self.data)
    
    def test_set_events_invalid_type(self):
        """Test that set_events rejects non-Events objects"""
        with self.assertRaises(TypeError):
            self.data.set_events([100, 200, 300])
        
        with self.assertRaises(TypeError):
            self.data.set_events({"onsets": [100, 200], "labels": ["A", "B"]})
    
    def test_events_empty(self):
        """Test events with no events"""
        # Create data with no events
        data = pp.EyeData(
            left_x=[1, 2, 3],
            left_y=[4, 5, 6],
            left_pupil=[7, 8, 9],
            sampling_rate=1000,
            event_onsets=None,
            event_labels=None
        )
        
        events = data.events
        
        self.assertEqual(len(events), 0)
        self.assertEqual(events.units, "ms")
    
    def test_set_events_empty(self):
        """Test setting empty events"""
        from pypillometry.events import Events
        
        empty_events = Events([], [], units="ms")
        result = self.data.set_events(empty_events)
        
        self.assertEqual(result.nevents(), 0)
        self.assertIs(result, self.data)
    
    def test_filter_and_set_workflow(self):
        """Test typical workflow: get -> filter -> set"""
        # Get events, filter them, and set back
        events = self.data.events
        stim_events = events.filter("F")
        
        original_count = len(events)
        filtered_count = len(stim_events)
        
        self.assertLess(filtered_count, original_count)
        
        # Set filtered events
        result = self.data.set_events(stim_events)
        self.assertEqual(result.nevents(), filtered_count)
        self.assertIs(result, self.data)
        
        # Verify all events match the filter
        for label in result.events.labels:
            self.assertIn("F", label)
    
    def test_events_labels_preserved(self):
        """Test that event labels are properly preserved"""
        events = self.data.events
        
        # All labels should be strings
        for label in events.labels:
            self.assertIsInstance(label, (str, np.str_))
        
        # Should match original labels
        for orig_label, event_label in zip(self.data.events.labels, events.labels):
            self.assertEqual(str(orig_label), str(event_label))
    
    def test_set_events_in_place(self):
        """set_events always works in place and returns the object"""
        events = self.data.events
        filtered = events.filter("F")
        data_copy1 = self.data.copy()
        result1 = data_copy1.set_events(filtered)
        self.assertIs(result1, data_copy1)
        self.assertEqual(result1.nevents(), len(filtered))
    
    def test_set_events_keeps_history(self):
        """Test that set_events adds to history"""
        events = self.data.events
        filtered = events.filter("F")
        
        original_history_len = len(self.data.history)
        self.data.set_events(filtered)
        
        # History should have increased
        self.assertGreater(len(self.data.history), original_history_len)
        # Last entry should be set_events
        self.assertEqual(self.data.history[-1]["funcname"], "set_events")


class TestGetEpochsWithEvents(unittest.TestCase):
    """Test get_epochs() with Events objects"""
    
    def setUp(self):
        """Set up test data"""
        self.data = get_rlmw_002_short()
    
    def test_get_epochs_with_events_object(self):
        """Test that get_epochs accepts Events object"""
        events = self.data.events
        intervals = self.data.get_epochs(events, window=(-200, 200), units="ms")
        
        self.assertIsInstance(intervals, pp.Epochs)
        self.assertEqual(len(intervals), len(events))
        np.testing.assert_array_equal(intervals.onsets, events.onsets)
        self.assertEqual(intervals.window, (-200, 200))
    
    def test_get_epochs_with_filtered_events(self):
        """Test get_epochs with filtered Events object"""
        events = self.data.events
        filtered = events.filter("F")
        
        intervals = self.data.get_epochs(filtered, window=(-200, 200), units="ms")
        
        # Should have same number of intervals as filtered events
        self.assertEqual(len(intervals), len(filtered))
        
        # Compare with string selector
        intervals_str = self.data.get_epochs("F", window=(-200, 200), units="ms")
        self.assertEqual(len(intervals), len(intervals_str))
    
    def test_get_epochs_events_vs_string(self):
        """Test that Events and string selector give same results"""
        events = self.data.events
        filtered = events.filter("F")
        
        intervals_events = self.data.get_epochs(filtered, window=(-200, 200), units="ms")
        intervals_str = self.data.get_epochs("F", window=(-200, 200), units="ms")
        
        # Should have same number of intervals
        self.assertEqual(len(intervals_events), len(intervals_str))
        
        # Should have same event labels
        np.testing.assert_array_equal(intervals_events.labels, intervals_str.labels)
    
    def test_get_epochs_with_events_different_units(self):
        """Test get_epochs with Events in different units"""
        events = self.data.events
        events_sec = events.to_units("sec")
        
        intervals = self.data.get_epochs(events_sec, window=(-0.2, 0.2), units="sec")
        
        self.assertEqual(len(intervals), len(events))
        # Epochs are in ms
        np.testing.assert_allclose(intervals.onsets, events.onsets)
        np.testing.assert_allclose(intervals.window, (-200, 200))
    
    def test_get_epochs_with_events_custom_label(self):
        """Test that custom label works with Events object"""
        events = self.data.events
        intervals = self.data.get_epochs(events, window=(-200, 200), units="ms", label="custom_label")
        
        self.assertEqual(intervals.label, "custom_label")
    
    def test_get_epochs_with_events_automatic_label(self):
        """Test that automatic label is generated when not provided"""
        events = self.data.events
        filtered = events.filter("F")
        
        intervals = self.data.get_epochs(filtered, window=(-200, 200), units="ms")
        
        # Should have automatic label
        self.assertIsNotNone(intervals.label)
        self.assertIn("events", intervals.label.lower())
    
    def test_get_epochs_with_events_units_consistency(self):
        """Test that units are consistent between Events and resulting Intervals"""
        events = self.data.events.to_units("sec")
        
        intervals = self.data.get_epochs(events, window=(-0.2, 0.2), units="sec")
        
        np.testing.assert_allclose(intervals.window, (-200, 200))
        self.assertEqual(events.units, "sec")
    
    def test_get_epochs_with_events_indices(self):
        """Test get_epochs with Events using index units"""
        events = self.data.events
        
        intervals = self.data.get_epochs(events, window=(-10, 10), units="samples")
        
        # the window in samples is converted to ms
        np.testing.assert_allclose(intervals.window, (-10000 / self.data.fs, 10000 / self.data.fs))
        self.assertEqual(len(intervals), len(events))
    
    def test_get_epochs_with_empty_events(self):
        """Test get_epochs with empty Events object"""
        from pypillometry.events import Events
        
        empty_events = Events([], [], units="ms")
        
        intervals = self.data.get_epochs(empty_events, window=(-200, 200), units="ms")
        
        self.assertEqual(len(intervals), 0)
    
    def test_get_epochs_events_preserves_labels(self):
        """Test that event labels are preserved in intervals"""
        events = self.data.events
        filtered = events.filter("F")
        
        intervals = self.data.get_epochs(filtered, window=(-200, 200), units="ms")
        
        # Should have event labels
        self.assertEqual(len(intervals.labels), len(filtered))
        
        # Labels should match
        for interval_label, event_label in zip(intervals.labels, filtered.labels):
            self.assertEqual(interval_label, event_label)
    
    def test_get_epochs_string_and_function_selectors(self):
        """String and function selectors select the same events"""
        # String selector
        intervals_str = self.data.get_epochs("F", window=(-200, 200), units="ms")
        self.assertIsNotNone(intervals_str)
        
        # Function selector
        intervals_func = self.data.get_epochs(lambda label: "F" in label, window=(-200, 200), units="ms")
        self.assertIsNotNone(intervals_func)
        
        # Should have same number of intervals
        self.assertEqual(len(intervals_str), len(intervals_func))

    def test_mask_as_intervals_single_eye_variable(self):
        """Test mask_as_intervals with single eye/variable"""
        data = self.data.copy()
        data.pupil.blinks_detect()
        
        # Test single eye/variable returns Intervals object
        intervals = data.mask_as_intervals('left', 'pupil', units="samples")['left_pupil']
        self.assertEqual(intervals.__class__.__name__, 'Intervals')
        self.assertEqual(intervals.units, "samples")  # Default is indices
        self.assertEqual(intervals.label, 'left_pupil_mask')
        
    def test_mask_as_intervals_multiple_eyes(self):
        """Test mask_as_intervals with multiple eyes returns dict"""
        data = self.data.copy()
        data.pupil.blinks_detect()
        
        # Test multiple eyes returns dict
        intervals_dict = data.mask_as_intervals(['left', 'right'], 'pupil', units="samples")
        self.assertIsInstance(intervals_dict, dict)
        self.assertIn('left_pupil', intervals_dict)
        self.assertIn('right_pupil', intervals_dict)
        
        # Each value should be an Intervals object
        for key, intervals in intervals_dict.items():
            self.assertEqual(intervals.__class__.__name__, 'Intervals')
            self.assertEqual(intervals.units, "samples")
            
    def test_mask_as_intervals_multiple_variables(self):
        """Test mask_as_intervals with multiple variables returns dict"""
        data = self.data.copy()
        data.pupil.blinks_detect()
        
        # Test multiple variables returns dict
        intervals_dict = data.mask_as_intervals('left', ['pupil', 'x'], units="samples")
        self.assertIsInstance(intervals_dict, dict)
        self.assertIn('left_pupil', intervals_dict)
        self.assertIn('left_x', intervals_dict)
        
    def test_mask_as_intervals_with_units_ms(self):
        """Test mask_as_intervals with units='ms'"""
        data = self.data.copy()
        data.pupil.blinks_detect()
        
        intervals = data.mask_as_intervals('left', 'pupil', units='ms')['left_pupil']
        self.assertEqual(intervals.units, 'ms')
        # Use approximate comparison since sampling_rate conversion may differ slightly
        
        # If there are intervals, check they're in milliseconds
        if len(intervals) > 0:
            # Values should be larger than indices
            first_interval = intervals.intervals[0]
            self.assertGreater(first_interval[0], 10)  # Should be in ms range
            
    def test_mask_as_intervals_with_units_sec(self):
        """Test mask_as_intervals with units='sec'"""
        data = self.data.copy()
        data.pupil.blinks_detect()
        
        intervals = data.mask_as_intervals('left', 'pupil', units='sec')['left_pupil']
        self.assertEqual(intervals.units, 'sec')
        
    def test_mask_as_intervals_with_custom_label(self):
        """Test mask_as_intervals with custom label"""
        data = self.data.copy()
        data.pupil.blinks_detect()
        
        intervals = data.mask_as_intervals('left', 'pupil', label='my_custom_label', units="samples")['left_pupil']
        self.assertEqual(intervals.label, 'my_custom_label')
        
    def test_mask_as_intervals_empty_mask(self):
        """Test mask_as_intervals with empty mask (no masked data)"""
        # Create data without zero pupil values to test truly empty mask
        data = pp.EyeData(
            left_x=np.arange(100),
            left_y=np.arange(100),
            left_pupil=np.ones(100) * 500,  # No zeros, all valid pupil sizes
            sampling_rate=1000
        )
        # Don't detect blinks, so mask should be all zeros (no zero pupil values)
        
        intervals = data.mask_as_intervals('left', 'pupil', units="samples")['left_pupil']
        self.assertEqual(len(intervals), 0)
        self.assertEqual(intervals.intervals, [])
        
    def test_mask_as_intervals_nonexistent_key(self):
        """Test mask_as_intervals with non-existent key"""
        data = self.data.copy()
        
        # a key that does not exist is an error
        with self.assertRaises(KeyError):
            data.mask_as_intervals('nonexistent', 'variable', units="samples")['nonexistent_variable']
        
    def test_mask_as_intervals_with_actual_mask(self):
        """Test mask_as_intervals correctly identifies masked intervals"""
        data = self.data.copy()
        # no NaN (NaN values are always masked)
        data["left_pupil"] = np.nan_to_num(data.data["left_pupil"])
        
        # Manually create a mask with known intervals
        mask = np.zeros(len(data.tx), dtype=int)
        mask[100:150] = 1  # First interval (indices 100-149)
        mask[200:250] = 1  # Second interval (indices 200-249)
        data.data.set_mask('left_pupil', mask)
        
        intervals = data.mask_as_intervals('left', 'pupil', units="samples")['left_pupil']
        self.assertEqual(len(intervals), 2)
        
        # Check intervals match what we set
        # Note: intervals use exclusive end indices (like Python slicing)
        # mask[100:150] sets indices 100-149, returned as (100, 150)
        self.assertEqual(intervals.intervals[0], (100, 150))
        self.assertEqual(intervals.intervals[1], (200, 250))
        
    def test_mask_as_intervals_multiple_eyes_with_units(self):
        """Test mask_as_intervals with multiple eyes and units"""
        data = self.data.copy()
        data.pupil.blinks_detect()
        
        intervals_dict = data.mask_as_intervals(['left', 'right'], 'pupil', units='ms')
        
        for key, intervals in intervals_dict.items():
            self.assertEqual(intervals.units, 'ms')
            # Use approximate comparison since sampling_rate conversion may differ slightly
            
    def test_mask_as_intervals_all_eyes_all_variables(self):
        """Test mask_as_intervals with default (all eyes and variables)"""
        data = self.data.copy()
        data.pupil.blinks_detect()
        
        # Empty lists should get all available eyes and variables
        intervals_dict = data.mask_as_intervals([], [], units="samples")
        self.assertIsInstance(intervals_dict, dict)
        
        # Should have entries for multiple combinations
        self.assertGreater(len(intervals_dict), 1)
    
    def test_set_experimental_setup_with_string_units(self):
        """Test set_experimental_setup with string format units"""
        data = pp.EyeData(left_x=[1,2], left_y=[3,4], left_pupil=[5,6], sampling_rate=1000)
        
        # Set with string format - eye frame for direct r value
        data.set_experimental_setup(
            camera_spherical=("20 deg", "-90 deg", "60 cm"),
            eye_to_screen_center="70 cm",
            physical_screen_size=("52 cm", "29 cm")
        )
        
        # All should be stored in mm
        self.assertEqual(data.experimental_setup.r, 600.0)
        self.assertEqual(data.experimental_setup.d, 700.0)
        self.assertEqual(data.experimental_setup.physical_screen_width, 520.0)
        self.assertEqual(data.experimental_setup.physical_screen_height, 290.0)
    
    def test_set_experimental_setup_with_unit_quantities(self):
        """Test set_experimental_setup with Pint Quantities"""
        data = pp.EyeData(left_x=[1,2], left_y=[3,4], left_pupil=[5,6], sampling_rate=1000)
        
        # Set with Pint Quantities - eye frame for direct r value
        data.set_experimental_setup(
            camera_spherical=(20 * pp.u.deg, -90 * pp.u.deg, 60 * pp.u.cm),
            ipd=65 * pp.u.mm,
            eye_to_screen_center=70 * pp.u.cm
        )
        
        # All should be stored in mm
        self.assertEqual(data.experimental_setup.r, 600.0)
        self.assertEqual(data.experimental_setup.ipd, 65.0)
        self.assertEqual(data.experimental_setup.d, 700.0)
    
    def test_set_experimental_setup_mixed_units(self):
        """Test set_experimental_setup with mixed unit formats"""
        data = pp.EyeData(left_x=[1,2], left_y=[3,4], left_pupil=[5,6], sampling_rate=1000)
        
        # Mix plain numbers, strings, and Quantities - eye frame for direct r
        data.set_experimental_setup(
            camera_spherical=("20 deg", "-90 deg", "600 mm"),
            eye_to_screen_center="0.7 m",
            physical_screen_size=(52 * pp.u.cm, "290 mm")
        )
        
        # All should be stored in mm
        self.assertEqual(data.experimental_setup.r, 600.0)
        self.assertEqual(data.experimental_setup.d, 700.0)
        self.assertEqual(data.experimental_setup.physical_screen_width, 520.0)
        self.assertEqual(data.experimental_setup.physical_screen_height, 290.0)


if __name__ == '__main__':
    unittest.main() 

class TestGetIntervalsBetweenEvents(unittest.TestCase):
    """get_intervals() between start and end events"""

    def make(self, onsets, labels):
        tx = np.arange(0, 10000, 10.)  # 100 Hz, sample i at 10*i ms
        o = np.ones(len(tx))
        return pp.EyeData(time=tx, left_pupil=o, left_x=o, left_y=o,
                          sampling_rate=100, event_onsets=np.array(onsets, float),
                          event_labels=labels)

    def test_indices_one_pair(self):
        d = self.make([1000, 2000], ["start", "resp"])
        iv = d.get_intervals(start="start", end="resp", window=(-5, 5), units="samples")
        self.assertEqual([tuple(map(int, i)) for i in iv.intervals], [(95, 205)])

    def test_indices_several_pairs(self):
        d = self.make([1000, 2000, 5000, 6000, 7000, 8000],
                      ["start", "resp"] * 3)
        iv = d.get_intervals(start="start", end="resp", window=(-5, 5), units="samples")
        self.assertEqual([tuple(map(int, i)) for i in iv.intervals],
                         [(95, 205), (495, 605), (695, 805)])
        self.assertEqual(iv.event_onsets, [100, 500, 700])

    def test_indices_match_ms(self):
        d = self.make([1000, 2000, 5000, 6000], ["start", "resp"] * 2)
        ix = d.get_intervals(start="start", end="resp", window=(-5, 5), units="samples")
        ms = d.get_intervals(start="start", end="resp", window=(-50, 50), units="ms")
        for (a, b), (c, e) in zip(ix.intervals, ms.intervals):
            self.assertEqual((a * 10, b * 10), (c, e))

    def test_indices_not_clipped(self):
        # finding 2.6: intervals in samples are not clipped to the data (as in ms)
        d = self.make([20, 9980], ["start", "resp"])
        iv = d.get_intervals(start="start", end="resp", window=(-10, 10), units="samples")
        self.assertEqual([tuple(map(int, i)) for i in iv.intervals], [(-8, 1008)])
        self.assertEqual(iv.to_mask(d).sum(), 1000)

    def test_zero_window(self):
        d = self.make([1000, 2000], ["start", "resp"])
        iv = d.get_intervals(start="start", end="resp", window=(0, 0), units="samples")
        self.assertEqual([tuple(map(int, i)) for i in iv.intervals], [(100, 200)])

    def warnings_of(self, f):
        """Result of f() and the warnings logged during it."""
        messages = []
        hid = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
        try:
            result = f()
        finally:
            logger.remove(hid)
        return result, messages

    def test_unpaired_events_skipped_with_warning(self):
        # "resp" before the first "start", a "start" after the last "resp"
        d = self.make([500, 1000, 2000, 5000], ["resp", "start", "resp", "start"])
        iv, msgs = self.warnings_of(
            lambda: d.get_intervals(start="start", end="resp", window=(0, 0), units="ms"))
        self.assertEqual(iv.intervals, [(1000.0, 2000.0)])
        self.assertEqual(len(msgs), 2)
        self.assertIn("1 'start' event(s) with no 'resp' event after them", msgs[0])
        self.assertIn("[5000.0]", msgs[0])
        self.assertIn("1 'resp' event(s) with no 'start' event before them", msgs[1])
        self.assertIn("[500.0]", msgs[1])

    def test_skipped_events_listed_up_to_ten(self):
        # the warning listed every skipped onset (1071 on real data)
        d = self.make(list(range(100, 2500, 100)), ["start"] * 23 + ["resp"])
        _, msgs = self.warnings_of(
            lambda: d.get_intervals(start="start", end="resp", window=(0, 0), units="ms"))
        self.assertIn("22 'start' event(s)", msgs[0])
        self.assertIn("at [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, "
                      "1000.0, ...] ms", msgs[0])

    def test_no_warning_without_skipped_events(self):
        d = self.make([1000, 2000, 5000, 6000], ["start", "resp"] * 2)
        _, msgs = self.warnings_of(lambda: d.get_intervals(start="start", end="resp", window=(0, 0), units="samples"))
        self.assertEqual(msgs, [])

    def test_breaks_between_blocks(self):
        d = self.make([1000, 2000, 3000, 4000, 5000, 6000],
                      ["Start Block", "End Block"] * 3)
        iv = d.get_intervals(start="End Block", end="Start Block", window=(0, 0), units="ms")
        self.assertEqual(iv.intervals, [(2000.0, 3000.0), (4000.0, 5000.0)])
        self.assertEqual(iv.event_labels, ["End Block to Start Block"] * 2)
        self.assertEqual(list(iv.event_onsets), [2000.0, 4000.0])

    def test_closest_first_event_used(self):
        # missing "resp" after the first "start": the second "start" is used
        d = self.make([1000, 2000, 2500], ["start", "start", "resp"])
        iv, msgs = self.warnings_of(
            lambda: d.get_intervals(start="start", end="resp", window=(0, 0), units="ms"))
        self.assertEqual(iv.intervals, [(2000.0, 2500.0)])
        self.assertIn("[1000.0]", msgs[0])

    def test_second_event_used_once(self):
        d = self.make([1000, 2000, 3000], ["start", "resp", "resp"])
        iv, msgs = self.warnings_of(
            lambda: d.get_intervals(start="start", end="resp", window=(0, 0), units="ms"))
        self.assertEqual(iv.intervals, [(1000.0, 2000.0)])
        self.assertIn("[3000.0]", msgs[0])

    def test_same_time_not_paired(self):
        d = self.make([1000, 1000, 2000], ["start", "resp", "resp"])
        iv, _ = self.warnings_of(
            lambda: d.get_intervals(start="start", end="resp", window=(0, 0), units="ms"))
        self.assertEqual(iv.intervals, [(1000.0, 2000.0)])

    def test_no_pairs_raises(self):
        d = self.make([1000, 2000], ["resp", "start"])
        with self.assertRaisesRegex(ValueError, "is followed by"):
            self.warnings_of(lambda: d.get_intervals(start="start", end="resp", window=(0, 0), units="samples"))

    def test_recording_start(self):
        d = self.make([1000, 2000, 3000], ["Start Block", "End Block", "Start Block"])
        iv, msgs = self.warnings_of(
            lambda: d.get_intervals(start="<start>", end="Start Block", window=(0, 0), units="ms"))
        self.assertEqual(iv.intervals, [(0.0, 1000.0)])
        self.assertEqual(iv.event_labels, ["<start> to Start Block"])
        self.assertEqual(msgs, [])

    def test_recording_end(self):
        # the end is one sample past the last one (end-exclusive)
        d = self.make([1000, 2000, 3000], ["End Block", "Start Block", "End Block"])
        iv, msgs = self.warnings_of(
            lambda: d.get_intervals(start="End Block", end="<end>", window=(0, 0), units="samples"))
        self.assertEqual([tuple(map(int, i)) for i in iv.intervals], [(300, 1000)])
        ms = d.get_intervals(start="End Block", end="<end>", window=(0, 0), units="ms")
        self.assertEqual(ms.intervals, [(3000.0, 10000.0)])
        self.assertEqual(msgs, [])
        self.assertEqual(iv.to_mask(d)[300:].sum(), 700)

    def test_recording_start_alone(self):
        d = self.make([1000], ["x"])
        ep = d.get_epochs("<start>", (0, 50), units="samples")
        self.assertEqual(ep.to_intervals("samples", d).intervals, [(0, 50)])

    def test_exact(self):
        d = self.make([1000, 2000, 3000], ["Start", "Start Block", "End"])
        ep = d.get_epochs("Start", (0, 10), exact=True, units="ms")
        self.assertEqual(list(ep), [(1000.0, 1010.0)])
        self.assertEqual(len(d.get_epochs("Start", (0, 10))), 2)

    def test_empty_interval_raises(self):
        d = self.make([1000, 2000], ["start", "resp"])
        with self.assertRaisesRegex(ValueError, "empty intervals"):
            d.get_intervals(start="start", end="resp", window=(0, -2000), units="ms")

    def test_default_window_between_events(self):
        d = self.make([1000, 2000], ["start", "resp"])
        iv = d.get_intervals(start="start", end="resp", units="ms")
        self.assertEqual(iv.intervals, [(1000.0, 2000.0)])

    def test_single_event_needs_window(self):
        d = self.make([1000, 2000], ["start", "resp"])
        with self.assertRaisesRegex(TypeError, "window"):
            d.get_epochs("start")
        with self.assertRaisesRegex(TypeError, "window"):
            d.get_epochs(d.events)
        # unknown keyword arguments are only allowed for function selectors
        with self.assertRaisesRegex(TypeError, "interval"):
            d.get_intervals(start="start", end="resp", interval=(0, 10))
        iv = d.get_epochs(lambda lab, x: lab == x, (0, 10), x="resp")
        self.assertEqual(len(iv), 1)

    def test_epochs_and_intervals_are_separate(self):
        d = self.make([1000, 2000], ["start", "resp"])
        # spans between two events are not epochs
        with self.assertRaisesRegex(TypeError, "get_intervals"):
            d.get_epochs(("start", "resp"), (0, 10))
        # start and end are keywords; single events need get_epochs()
        with self.assertRaises(TypeError):
            d.get_intervals("start", (0, 10))
        with self.assertRaises(TypeError):
            d.get_intervals(("start", "resp"))
        self.assertIsInstance(d.get_epochs("start", (0, 10)), pp.Epochs)
        self.assertIsInstance(d.get_intervals(start="start", end="resp"), pp.Intervals)

    def test_single_event_window_still_checked(self):
        d = self.make([1000, 2000], ["start", "resp"])
        with self.assertRaises(ValueError):
            d.get_epochs("start", window=(0, 0))


class TestPupilBlinksDetectZero(unittest.TestCase):
    """Missing samples (NaN or 0) are dropouts (H3)."""

    def make(self, pupil):
        t = np.arange(len(pupil))
        return pp.EyeData(left_pupil=pupil, time=t, sampling_rate=1000)

    def signal(self):
        return 1000 + 50*np.sin(np.arange(5000)/500)

    def test_zero_coded_blink(self):
        p = self.signal(); p[1000:1100] = 0
        iv = self.make(p).pupil.blinks_detect(eyes=["left"], require="none").get_blinks("left", "pupil", units="samples")["left_pupil"]
        self.assertEqual(list(iv.intervals), [(1000, 1100)])

    def test_nan_coded_blink(self):
        p = self.signal(); p[3000:3080] = np.nan
        iv = self.make(p).pupil.blinks_detect(eyes=["left"], require="none").get_blinks("left", "pupil", units="samples")["left_pupil"]
        self.assertEqual(list(iv.intervals), [(3000, 3080)])

    def test_same_with_raw_policy(self):
        p = self.signal(); p[1000:1100] = 0
        for policy in ("strict", "raw"):
            iv = self.make(p).pupil.blinks_detect(eyes=["left"], require="none",
                                                  policy=policy).get_blinks("left", "pupil", units="samples")["left_pupil"]
            self.assertEqual(list(iv.intervals), [(1000, 1100)])

    def test_long_missing_runs_are_not_blinks(self):
        # longer than max_duration (default 2 s): stays missing, not a blink
        p = self.signal(); p[500:600] = np.nan; p[1000:3500] = np.nan
        d = self.make(p).pupil.blinks_detect(eyes=["left"], require="none")
        iv = d.get_blinks("left", "pupil", units="samples")["left_pupil"]
        self.assertEqual(list(iv.intervals), [(500, 600)])
        self.assertTrue(np.isnan(d.data["left_pupil"][1000:3500]).all())
        iv = self.make(p).pupil.blinks_detect(eyes=["left"], require="none",
                                              max_duration=None).get_blinks(
            "left", "pupil", units="samples")["left_pupil"]
        self.assertEqual(list(iv.intervals), [(500, 600), (1000, 3500)])

    def test_other_masks_are_not_blinks(self):
        # a masked region with valid data must not be detected by "zero"
        d = self.make(self.signal())
        d.data.add_mask("left_pupil", np.s_[2000:2100])
        iv = d.pupil.blinks_detect(eyes=["left"], require="none").get_blinks("left", "pupil", units="samples")["left_pupil"]
        self.assertEqual(len(iv), 0)


class TestMissingPupilOnImport(unittest.TestCase):
    """0 -> NaN is an explicit import step, not done by EyeDataDict."""

    def fake_edf(self, ps):
        from types import SimpleNamespace
        n = len(ps)
        samples = np.vstack([np.full(n, 100.), np.full(n, 200.), ps])
        msgs = {"stime": np.array([0.001]), "msg": np.array([b"start"])}
        return {"info": {"sample_fields": ["xpos", "ypos", "ps"], "eye": "LEFT",
                         "sfreq": 1000., "filename": "fake.edf",
                         "screen_coords": None, "calibrations": []},
                "samples": samples, "times": np.arange(n)/1000.,
                "discrete": {"messages": msgs}}

    def test_from_eyelink_converts_zero_pupil(self):
        from unittest.mock import patch
        ps = np.array([500., 0., 0., 510., 520.])
        with patch("pypillometry.io.read_eyelink", return_value=self.fake_edf(ps)):
            d = pp.EyeData.from_eyelink("fake.edf")
        np.testing.assert_array_equal(np.isnan(d.data["left_pupil"]), ps == 0)
        np.testing.assert_array_equal(d.data.mask["left_pupil"], (ps == 0).astype(int))
        # gaze is not touched
        np.testing.assert_array_equal(d.data["left_x"], 100.)

    def test_constructor_keeps_zero_pupil(self):
        p = np.array([1., 0., -1., 0., 2.])  # e.g. baseline-corrected data
        d = pp.EyeData(left_pupil=p, time=np.arange(5), sampling_rate=1000)
        np.testing.assert_array_equal(d.data["left_pupil"], p)
        self.assertEqual(d.data.mask["left_pupil"].sum(), 0)

    def test_fill_time_discontinuities_nan_for_all_variables(self):
        t = np.r_[np.arange(0, 100), np.arange(200, 300)].astype(float)
        d = pp.EyeData(left_x=np.ones(200), left_y=np.ones(200), left_pupil=np.ones(200),
                       time=t, sampling_rate=1000)
        for k in ["left_x", "left_y", "left_pupil"]:
            self.assertEqual(np.isnan(d.data[k]).sum(), 100)  # t=100..199
            self.assertEqual(d.data.mask[k].sum(), 100)


class TestMasksAndBlinksKept(unittest.TestCase):
    """Operations that change the samples keep masks and stored blinks (H7)."""

    def make(self):
        from pypillometry.intervals import Intervals
        t = np.arange(1000)*10.  # 100 Hz
        p = np.full(1000, 10.)
        p[400:410] = np.nan
        d = pp.EyeData(left_pupil=p, time=t, sampling_rate=100)
        blinks = Intervals([(490, 520), (600, 620)], units="samples")
        d.set_blinks(blinks, eyes=["left"], variables=["pupil"])
        return d

    def test_crop(self):
        d = self.make()
        s = d.crop(5000, 10000, inplace=False)
        # masks are sliced with the data
        np.testing.assert_array_equal(s.data.mask["left_pupil"], d.data.mask["left_pupil"][500:])
        # blinks are shifted; the one across the start is cut
        self.assertEqual(list(s.get_blinks("left", "pupil", units="samples")["left_pupil"].intervals), [(0, 20), (100, 120)])
        # original unchanged
        self.assertEqual(list(d.get_blinks("left", "pupil", units="samples")["left_pupil"].intervals), [(490, 520), (600, 620)])
        # blinks outside the slice are dropped
        s = d.crop(0, 4000, inplace=False)
        self.assertEqual(list(s.get_blinks("left", "pupil", units="samples")["left_pupil"].intervals), [])
        # the call is recorded in the history
        self.assertEqual(s.history[-1]["funcname"], "crop")

    def test_crop_to_nothing_raises(self):
        # finding 4.7: an empty object, which then crashed in repr etc.
        d = self.make()
        for start, end in [(20000, 30000), (5000, 1000), (5001, 5009)]:
            with self.assertRaises(ValueError):
                d.crop(start, end)
        self.assertEqual(len(d), 1000)
        self.assertEqual(len(d.crop(5000, 5000, inplace=False)), 1)

    def test_downsample(self):
        d = self.make()
        d.data["left_pupil"][490:520] = 999.  # junk under the blink mask
        d.data.add_mask("left_pupil", np.s_[701])     # half of a window masked
        d.data["left_pupil"][701] = 999.
        x = d.downsample(10, inplace=False)    # factor 10
        m = x.data.mask["left_pupil"]
        # fully masked windows stay masked: NaN 400-410, blinks 490-520, 600-620
        np.testing.assert_array_equal(np.where(m)[0], [40, 49, 50, 51, 60, 61])
        # partly masked windows use the valid samples only
        self.assertEqual(x.data["left_pupil"][70], 10.)
        self.assertEqual(x.data["left_pupil"][48], 10.)
        # fully masked windows hold the mean of the stored values (NaN if NaN)
        self.assertTrue(np.isnan(x.data["left_pupil"][40]))
        self.assertEqual(x.data["left_pupil"][50], 999.)
        # blinks are rescaled and still cover the blink
        self.assertEqual(list(x.get_blinks("left", "pupil", units="samples")["left_pupil"].intervals), [(49, 52), (60, 62)])

    def test_downsample_keeps_interpolated(self):
        d = self.make()
        d.data["left_pupil"][490:520] = np.linspace(20., 50., 30)  # interpolated, masked
        x = d.downsample(10, inplace=False)
        np.testing.assert_allclose(x.data["left_pupil"][49:52],
                                   [d.data["left_pupil"][490:500].mean(),
                                    d.data["left_pupil"][500:510].mean(),
                                    d.data["left_pupil"][510:520].mean()])
        self.assertTrue(np.all(x.data.mask["left_pupil"][49:52] == 1))

    def test_fill_time_discontinuities(self):
        from pypillometry.intervals import Intervals
        # 100 Hz with samples 550-579 missing (a 300 ms gap)
        keep = np.r_[0:550, 580:1000]
        g = pp.EyeData(left_pupil=np.full(970, 10.), time=(np.arange(1000)*10.)[keep],
                         sampling_rate=100, fill_time_discontinuities=False)
        g.data.add_mask("left_pupil", np.s_[300])
        # blinks in the gapped data (570-590 = original samples 600-620)
        g.set_blinks(Intervals([(490, 520), (570, 590)], units="samples"),
                     eyes=["left"], variables=["pupil"])
        g.fill_time_discontinuities()
        self.assertEqual(len(g.tx), 1000)
        m = g.data.mask["left_pupil"]
        self.assertEqual(m[300], 1)                # existing mask kept
        self.assertTrue(np.all(m[550:580] == 1))   # filled samples masked
        self.assertTrue(np.all(m[600:620] == 1))   # blink mask moved with the data
        self.assertEqual(int(m.sum()), 1 + 30 + 30 + 20)
        # blinks after the gap move by the 30 inserted samples
        self.assertEqual(list(g.get_blinks("left", "pupil", units="samples")["left_pupil"].intervals), [(490, 520), (600, 620)])

    def test_fill_time_discontinuities_rounding(self):
        # 60 Hz: a gap of 3 steps is 2.9999... steps in floating point
        tx = np.arange(20) * 1000. / 60.
        keep = np.r_[0:12, 14:20]
        g = pp.EyeData(left_pupil=np.ones(18), time=tx[keep], sampling_rate=60)
        self.assertEqual(len(g), 20)
        np.testing.assert_allclose(g.tx, tx)


class TestHistoryLog(unittest.TestCase):
    """The history is a text log of the calls made by the user (M2)."""

    def make(self):
        p = np.full(1000, 10.)
        p[300:330] = np.nan
        return pp.EyeData(left_pupil=p, time=np.arange(1000)*10., sampling_rate=100)

    def test_nested_calls_not_recorded(self):
        d = self.make()
        d.pupil.blinks_detect(inplace=True)
        names = [h["funcname"] for h in d.history]
        self.assertEqual(names[-1], "pupil.blinks_detect")
        self.assertNotIn("mask_intervals", names)  # called internally

    def test_entries_are_text_only(self):
        from pypillometry.intervals import Intervals
        d = self.make()
        iv = Intervals([(10, 20), (50, 60)], units="samples")
        d.mask_intervals(iv, eyes=["left"], inplace=True)
        h = d.history[-1]
        self.assertEqual(set(h), {"funcname", "funcstring"})
        self.assertEqual(h["funcstring"], "mask_intervals(Intervals(2),eyes=['left'])")

    def test_failed_call_does_not_break_recording(self):
        d = self.make()
        with self.assertRaises(Exception):
            d.crop(0, 1000, units="no-such-unit", inplace=True)
        d.crop(0, 5000, inplace=True)
        self.assertEqual(d.history[-1]["funcname"], "crop")

    def test_setters_recorded(self):
        from pypillometry.intervals import Intervals
        d = pp.EyeData(left_x=np.ones(100), left_y=np.ones(100), left_pupil=np.ones(100),
                       sampling_rate=100)
        self.assertEqual(d.history, [])
        d["left_pupil"] = np.full(100, 2.)
        d.set_blinks(Intervals([(10, 20)], units="samples"), eyes=["left"], variables=["pupil"])
        d.set_events(pp.Events([100., 200.], ["a", "b"]))
        d.set_experimental_setup(screen_resolution=(1280, 1024))
        d2 = d.drop_data(variables=["x"], inplace=False)
        del d2["left_y"]
        self.assertEqual([h["funcstring"] for h in d.history],
                         ["__setitem__('left_pupil',array(100,))",
                          "set_blinks(Intervals(1),eyes=['left'],variables=['pupil'])",
                          "set_events(Events: 2 events | units=ms)",
                          "set_experimental_setup(screen_resolution=(1280, 1024))"])
        self.assertEqual([h["funcname"] for h in d2.history][-2:], ["drop_data", "__delitem__"])


def test_summary_keys():
    d = pp.EyeData(left_x=np.ones(100), left_y=np.ones(100),
                   left_pupil=np.ones(100), sampling_rate=100)
    g = pp.EyeData(left_x=np.ones(100), left_y=np.ones(100), sampling_rate=100)
    for obj in [d, d.drop_data(variables=["x", "y"], inplace=False), g]:
        s = obj.summary()
        assert "params" in s
        assert "parameters" not in s
        assert "glimpse" not in s
        assert "glimpse" in repr(obj)


class TestRenameCopyVariable:
    """d.rename_variable(), d.copy_variable()"""

    def make(self):
        import pypillometry as pp
        d = pp.EyeData(left_pupil=np.arange(10.), right_pupil=np.arange(10.),
                       left_x=np.zeros(10), left_y=np.zeros(10), sampling_rate=10,
                       inplace=False)
        d.data.set_layer("left_pupil", "blink", np.arange(10) == 3)
        d["left_pupil_lower"] = np.zeros(10)
        d["left_pupil_upper"] = np.ones(10)
        return d.scale("pupil")

    def test_rename(self):
        d = self.make().rename_variable("pupil", "pupilraw")
        assert set(d.data.keys()) == {"left_pupilraw", "right_pupilraw", "left_x", "left_y",
                                      "left_pupilraw_lower", "left_pupilraw_upper"}
        assert d.data.get_layer("left_pupilraw", "blink")[3]
        assert set(d.params["scale"]["center"]) == {"left_pupilraw", "right_pupilraw"}
        assert "rename_variable" in str(d.history)
        # one eye
        d = self.make().rename_variable("pupil", "pupilraw", eyes="right")
        assert "left_pupil" in d.data and "right_pupilraw" in d.data

    def test_copy_and_pipe(self):
        import pypillometry as pp
        d0 = self.make()
        d = d0 | pp.copy_variable("pupil", "pupilraw")
        assert "left_pupil" in d.data and "left_pupilraw_upper" in d.data
        assert d.params["scale"]["scale"]["left_pupilraw"] == d.params["scale"]["scale"]["left_pupil"]
        d.data["left_pupilraw"][0] = 99
        assert d.data["left_pupil"][0] != 99
        assert "left_pupilraw" not in d0.data

    def test_errors_and_overwrite(self):
        d = self.make()
        with pytest.raises(KeyError):
            d.rename_variable("pupilsmooth", "a")
        d = d.copy_variable("pupil", "x", eyes="right")
        with pytest.raises(ValueError, match="exists already"):
            d.copy_variable("pupil", "x")
        assert "left_pupil" in d.data and "right_x" in d.data    # nothing changed
        # overwrite: the band of the replaced variable goes, if the new one has none
        d = self.make().copy_variable("pupil", "smooth")
        d = d.rename_variable("x", "smooth", overwrite=True)
        assert "left_smooth_lower" not in d.data and "left_smooth" in d.data


class TestRenameCopyEye:
    """d.rename_eye(), d.copy_eye()"""

    make = TestRenameCopyVariable.make

    def test_copy(self):
        import pypillometry as pp
        d0 = self.make()
        d = d0 | pp.copy_eye("left", "mean")
        for v in ["pupil", "pupil_lower", "pupil_upper", "x", "y"]:
            np.testing.assert_array_equal(d.data[f"mean_{v}"], d.data[f"left_{v}"])
        assert d.data.get_layer("mean_pupil", "blink")[3]
        sc = d.params["scale"]
        assert sc["scale"]["mean_pupil"] == sc["scale"]["left_pupil"]
        assert sc["center"]["mean_pupil"] == sc["center"]["left_pupil"]
        d.data["mean_pupil"][0] = 99
        d.data.set_layer("mean_pupil", "blink", np.zeros(10, dtype=bool))
        assert d.data["left_pupil"][0] != 99
        assert d.data.get_layer("left_pupil", "blink")[3]
        assert "mean_pupil" not in d0.data
        assert "copy_eye" in str(d.history)

    def test_copy_variables(self):
        d = self.make().copy_eye("left", "mean", variables="pupil")
        assert set(d.data.select("mean")) == {("mean", "pupil"), ("mean", "pupil_lower"),
                                              ("mean", "pupil_upper")}
        d = self.make().copy_eye("right", "mean", variables=["pupil"])
        assert d.data.select("mean") == [("mean", "pupil")]

    def test_rename(self):
        d = self.make().rename_eye("left", "right2")
        assert set(d.eyes) == {"right", "right2"}
        assert not any(k.startswith("left_") for k in d.data)
        assert "right2_pupil_upper" in d.data
        assert set(d.params["scale"]["center"]) == {"right2_pupil", "right_pupil"}
        # only some variables
        d = self.make().rename_eye("left", "mean", variables="x")
        assert "mean_x" in d.data and "left_x" not in d.data and "left_pupil" in d.data

    def test_errors_and_overwrite(self):
        d = self.make()
        with pytest.raises(KeyError):
            d.copy_eye("mean", "other")
        with pytest.raises(KeyError):
            d.copy_eye("right", "other", variables="x")
        with pytest.raises(ValueError, match="eye name"):
            d.copy_eye("left", "my_eye")
        with pytest.raises(ValueError, match="exists already"):
            d.copy_eye("left", "right")
        assert "left_x" in d.data and "right_x" not in d.data    # nothing changed
        d = d.copy_eye("left", "right", variables="pupil", overwrite=True)
        np.testing.assert_array_equal(d.data["right_pupil_upper"], np.ones(10))
        # overwrite: the band of the replaced variable goes, if the new one has none
        d = self.make().copy_eye("left", "mean").rename_eye("right", "mean", overwrite=True)
        assert "mean_pupil_lower" not in d.data and "mean_x" in d.data


def test_failed_downsample_leaves_the_data_unchanged():
    d = pp.EyeData(left_pupil=np.ones(5), sampling_rate=1000)
    with pytest.raises(ValueError):
        d.downsample(2, dsfac=True, policy=["nonexistent"], inplace=True)
    assert len(d.tx) == len(d["left_pupil"]) == 5 and d.fs == 1000


@pytest.mark.parametrize("n", [5, 11, 20])
def test_downsample_partial_last_window(n):
    """The last (shorter) window: the time of a full window; the events of
    the original samples stay within the data."""
    d = pp.EyeData(left_pupil=np.arange(n, dtype=float), sampling_rate=1000,
                   event_onsets=[0, n - 1], event_labels=["a", "b"])
    r = d.downsample(4, dsfac=True, inplace=False)
    np.testing.assert_allclose(r.tx, np.arange(0, n, 4) + 1.5)
    assert r.fs == 250
    r.set_events(r.events)
