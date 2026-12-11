import unittest

import numpy as np

import pypillometry as pp
from pypillometry.quality import (DEFAULT_QUALITY_THRESHOLDS, _label, _run_lengths,
                                  _diff_noise, _jumps)


def _make_data(n=10000, fs=500, missing=None, seed=1):
    """EyeData with smooth pupil, fixation-like gaze and optional NaN periods."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs * 1000
    pupil = 1000 + 50 * np.sin(t / 1000) + rng.normal(0, 1, n)
    x = 500 + rng.normal(0, 0.5, n)
    y = 400 + rng.normal(0, 0.5, n)
    lp, rp = pupil.copy(), pupil.copy() + rng.normal(0, 1, n)
    for start, end in (missing or []):
        lp[start:end] = np.nan
        x[start:end] = np.nan
    return pp.EyeData(time=t, left_x=x, left_y=y, left_pupil=lp,
                      right_x=x + 2, right_y=y.copy(), right_pupil=rp,
                      sampling_rate=fs, name="test")


class TestHelpers(unittest.TestCase):
    def test_label_lower_is_better(self):
        b = (5, 15, 30)
        self.assertEqual(_label(1, b), "good")
        self.assertEqual(_label(5, b), "good")
        self.assertEqual(_label(10, b), "ok")
        self.assertEqual(_label(20, b), "poor")
        self.assertEqual(_label(50, b), "bad")
        self.assertIsNone(_label(np.nan, b))
        self.assertIsNone(_label(10, None))

    def test_label_higher_is_better(self):
        b = (0.9, 0.8, 0.6)
        self.assertEqual(_label(0.95, b), "good")
        self.assertEqual(_label(0.85, b), "ok")
        self.assertEqual(_label(0.7, b), "poor")
        self.assertEqual(_label(0.1, b), "bad")

    def test_run_lengths(self):
        m = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 1], dtype=bool)
        np.testing.assert_array_equal(_run_lengths(m), [2, 1, 3])
        self.assertEqual(len(_run_lengths(np.zeros(5, bool))), 0)

    def test_diff_noise(self):
        rng = np.random.default_rng(0)
        v = np.cumsum(rng.normal(0, 0.01, 20000)) + rng.normal(0, 2, 20000)
        self.assertAlmostEqual(_diff_noise(v), 2, delta=0.1)

    def test_jumps(self):
        v = np.full(1000, 100.0)
        missing = np.zeros(1000, bool)
        v[200] = 110       # spike (up and back): one jump
        v[500:600] = 90    # step down and back up: two jumps
        self.assertEqual(_jumps(v, missing, 5, 10), 3)
        # changes next to missing data are ignored
        v[800:820] = np.nan
        missing = np.isnan(v)
        v[825] = 120
        self.assertEqual(_jumps(v, missing, 5, 10), 3)
        self.assertEqual(_jumps(v, missing, 5, 0), 4)


class TestQualityReport(unittest.TestCase):
    def test_raw_measures(self):
        d = _make_data(missing=[(1000, 1500), (5000, 5100)])
        r = d.quality_report()
        self.assertIsInstance(r, pp.QualityReport)
        self.assertIn("pupil", r)
        self.assertIn("gaze", r)
        self.assertIn("binocular", r)
        for section in ("blinks", "artifacts", "calibration"):
            self.assertNotIn(section, r)
        m = r["pupil"]["left"]["missing_pct"]
        self.assertAlmostEqual(m.value, 6.0)
        self.assertEqual(m.label, "good")
        self.assertAlmostEqual(r["pupil"]["left"]["longest_dropout"].value, 1.0)
        self.assertAlmostEqual(r["pupil"]["left"]["dropout_rate"].value, 2 / (20 / 60))
        self.assertEqual(r["pupil"]["right"]["missing_pct"].value, 0)
        self.assertEqual(r["pupil"]["right"]["missing_pct"].label, "good")
        self.assertEqual(r["binocular"]["left/right"]["pupil_correlation"].label, "good")
        # no screen size/distance: precision in pixels and without label
        self.assertIn("precision_px", r["gaze"]["left"])
        self.assertIsNone(r["gaze"]["left"]["precision_px"].label)
        # gaze dropouts only reported for eyes without pupil
        self.assertNotIn("dropout_rate", r["gaze"]["left"])
        self.assertEqual(r.overall, "good")
        # smooth data with noise of ~0.1%: no jumps
        self.assertEqual(r["pupil"]["left"]["jump_rate"].value, 0)
        self.assertEqual(r["pupil"]["left"]["jump_rate"].label, "good")
        self.assertNotIn("jump_rate", r["gaze"]["left"])

    def test_jump_rate(self):
        d = _make_data()
        d.data["left_pupil"][[1000, 3000, 6000]] = 1200  # 3 spikes in 20 s
        r = d.quality_report()
        self.assertAlmostEqual(r["pupil"]["left"]["jump_rate"].value, 3 / (20 / 60))
        self.assertEqual(r["pupil"]["left"]["jump_rate"].label, "ok")
        self.assertEqual(r["pupil"]["right"]["jump_rate"].value, 0)

    def test_setup_measures(self):
        d = _make_data()
        d.set_experimental_setup(screen_resolution=(1000, 800),
                                 physical_screen_size=("40 cm", "30 cm"),
                                 eye_to_screen_center="60 cm")
        r = d.quality_report()
        self.assertEqual(r["gaze"]["left"]["offscreen_pct"].value, 0)
        self.assertIn("precision_deg", r["gaze"]["left"])
        self.assertIsNotNone(r["gaze"]["left"]["precision_deg"].label)
        self.assertIn("gaze_disparity_deg", r["binocular"]["left/right"])

    def test_preprocessing_measures(self):
        d = _make_data(missing=[(1000, 1100), (5000, 5100)])
        d.pupil.blinks_detect(require="none")
        r = d.quality_report()
        self.assertIn("blinks", r)
        self.assertEqual(r["blinks"]["left"]["n"].value, len(d.get_blinks("left", "pupil")["left_pupil"]))
        self.assertIn("artifacts", r)
        self.assertGreaterEqual(r["artifacts"]["left"]["pupil_masked_pct"].value, 2.0)
        d.pupil.blinks_interpolate()
        r = d.quality_report()
        self.assertIn("interpolated_pct", r["artifacts"]["left"])
        # the interpolation margins are not "other artifacts" (finding 5.8)
        self.assertGreater(r["artifacts"]["left"]["interpolated_pct"].value,
                           r["blinks"]["left"]["time_pct"].value)
        self.assertEqual(r["artifacts"]["left"]["other_pct"].value, 0)

    def test_partial_blinks(self):
        d = _make_data(missing=[(1000, 1100)])
        lp = d.data["left_pupil"].copy()
        lp[5000:5030] -= np.linspace(0, 200, 30)       # a partial blink
        lp[5030:5080] -= np.linspace(200, 0, 50)
        d["left_pupil"] = lp
        d.pupil.blinks_detect(require="none").pupil.blinks_detect_partial(eyes="left")
        r = d.quality_report()
        bl = r["blinks"]["left"]
        self.assertEqual(bl["n_partial"].value, 1)
        part = d.data.get_layer("left_pupil", "partial_blink")
        self.assertAlmostEqual(bl["partial_time_pct"].value, 100 * part.mean())
        self.assertNotIn("partial_blink_pct", r["artifacts"]["left"])   # not a layer of your own
        self.assertEqual(r["artifacts"]["left"]["other_pct"].value, 0)

    def test_masked_time_by_layer(self):
        d = _make_data()
        d.set_experimental_setup(screen_resolution=(1000, 800))
        x = d.data["left_x"].copy()
        x[2000:2500] = 5000  # 5 % off-screen
        d["left_x"] = x
        d.gaze.mask_offscreen(eyes="left")
        d.mask_intervals(pp.Intervals([(10000, 12000)], "ms"), eyes="left", variables="pupil")  # 10 %
        a = d.quality_report()["artifacts"]["left"]
        self.assertAlmostEqual(a["offscreen_pct"].value, 5)
        self.assertAlmostEqual(a["user_pct"].value, 10)
        self.assertAlmostEqual(a["other_pct"].value, 10)  # pupil: the user mask
        self.assertAlmostEqual(a["gaze_masked_pct"].value, 5)
        self.assertNotIn("divergence_pct", a)
        # a layer of your own
        sig = np.zeros(len(d))
        sig[6000:6500] = 1    # 5 %
        d.mask_signal(sig, upper=.5, layer="distance", eyes="left", variables="pupil")
        a = d.quality_report()["artifacts"]["left"]
        self.assertAlmostEqual(a["distance_pct"].value, 5)
        self.assertEqual(a["distance_pct"].title, "masked: distance")
        self.assertAlmostEqual(a["other_pct"].value, 15)

    def test_calibration(self):
        d = _make_data()
        errors = np.c_[np.full(9, 0.7), np.zeros((9, 2))]
        d.calibration = {"left": pp.SpatialCalibration("left", "HV9", np.zeros((9, 2)),
                                                       np.zeros((9, 2)), errors)}
        r = d.quality_report()
        self.assertEqual(r["calibration"]["left"]["mean_error"].label, "ok")
        self.assertEqual(r["calibration"]["left"]["model"].value, "HV9")

    def test_pupil_only_and_gaze_only(self):
        d = _make_data()
        r = d.drop_data(eyes="right", variables=["x", "y"], inplace=False).quality_report()
        self.assertIn("pupil", r)
        self.assertNotIn("gaze", r)
        self.assertNotIn("binocular", r)
        g = pp.EyeData(time=d.tx, left_x=d.data["left_x"], left_y=d.data["left_y"],
                        sampling_rate=d.fs)
        r = g.quality_report()
        self.assertNotIn("pupil", r)
        self.assertIn("dropout_rate", r["gaze"]["left"])

    def test_eyes(self):
        r = _make_data().quality_report(eyes="right")
        self.assertEqual(list(r["pupil"].keys()), ["right"])
        self.assertNotIn("binocular", r)

    def test_thresholds(self):
        d = _make_data(missing=[(1000, 1500)])
        r = d.quality_report(thresholds={"pupil.missing_pct": (0.5, 1, 2)})
        self.assertEqual(r["pupil"]["left"]["missing_pct"].label, "bad")
        self.assertEqual(r.thresholds["pupil.missing_pct"], (0.5, 1, 2))
        r = d.quality_report(thresholds={"pupil.missing_pct": None})
        self.assertIsNone(r["pupil"]["left"]["missing_pct"].label)
        # defaults are not changed
        self.assertEqual(DEFAULT_QUALITY_THRESHOLDS["pupil.missing_pct"], (10, 20, 40))
        with self.assertRaises(ValueError):
            d.quality_report(thresholds={"pupil.nonsense": (1, 2, 3)})
        with self.assertRaises(ValueError):
            d.quality_report(thresholds={"pupil.missing_pct": (1, 2)})
        with self.assertRaises(ValueError):
            d.quality_report(thresholds={"pupil.missing_pct": (1, 5, 2)})
        # a single number (was a TypeError "'int' object is not iterable")
        for bad in (5, "5", ("a", 1, 2)):
            with self.assertRaisesRegex(ValueError, "pupil.missing_pct"):
                d.quality_report(thresholds={"pupil.missing_pct": bad})

    def test_representations(self):
        d = _make_data(missing=[(1000, 4000)])
        r = d.quality_report()
        txt = r.to_text(color=False)
        self.assertNotIn("\033[", txt)
        self.assertIn("missing data", txt)
        self.assertIn("Issues", txt)
        self.assertIn("\033[", r.to_text(color=True))
        html = r._repr_html_()
        self.assertIn("<table", html)
        self.assertIn("Quality report", html)
        nested = r.to_dict()
        self.assertEqual(nested["overall"], r.overall)
        self.assertEqual(nested["pupil"]["left"]["missing_pct"]["label"], "poor")
        flat = r.to_dict(flat=True)
        self.assertAlmostEqual(flat["pupil.left.missing_pct"], 30.0)
        self.assertEqual(flat["pupil.left.missing_pct.label"], "poor")
        self.assertIsInstance(flat["info.all.n_samples"], int)
        issues = r.issues()
        self.assertTrue(all(m.label in ("poor", "bad") for _, _, m in issues))
        self.assertIn("pupil", r.labels())


    def test_summary(self):
        from pypillometry.quality import _summary_text, _html_page
        good = _make_data().quality_report()
        bad = _make_data(missing=[(1000, 6000)]).quality_report()
        txt = _summary_text(["a", "b"], [good, bad], color=False)
        lines = txt.splitlines()
        self.assertEqual(lines[0], "Summary of 2 files")
        self.assertIn("Pupil", lines[1])
        self.assertNotIn("Blinks", lines[1])  # no report has blinks
        self.assertTrue(lines[3].startswith("b "))
        self.assertIn("bad", lines[3])
        html = _html_page([("A", good), ("B", bad)], names=["a", "b"],
                          tooltips=["dir/a", "dir/b"])
        self.assertIn('<a href="#report-1">b</a>', html)
        self.assertIn('id="report-1"', html)
        self.assertIn('title="dir/b"', html)
        self.assertNotIn("Summary", _html_page([("A", good)]))

    def test_descriptions(self):
        d = _make_data()
        d.calibration = {"left": pp.SpatialCalibration(
            "left", "HV9", np.zeros((9, 2)), np.zeros((9, 2)),
            np.c_[np.full(9, 0.3), np.zeros((9, 2))])}
        d.pupil.blinks_detect()
        r = d.quality_report()
        for section, group, m in r.metrics():
            self.assertTrue(m.description, f"{section}.{m.name} has no description")
        txt = r.to_text(color=False)
        self.assertNotIn("percentage of samples without valid pupil data", txt)
        txt = r.to_text(color=False, descriptions=True)
        self.assertIn("percentage of samples without valid pupil data", txt)
        self.assertIn("labels: good <= 10%, ok <= 20%, poor <= 40%, else bad", txt)
        self.assertTrue(all(len(line) <= 80 for line in txt.splitlines()
                            if line.startswith("    ")))
        html = r._repr_html_()
        self.assertIn('cursor:help;">missing data</span>', html)
        self.assertIn("(labels: good &lt;= 10%", html)

    def test_html_is_escaped(self):
        d = _make_data()
        d.name = "<b>x&y</b>"
        html = d.quality_report()._repr_html_()
        self.assertIn("&lt;b&gt;x&amp;y&lt;/b&gt;", html)
        self.assertNotIn("<b>x", html)


if __name__ == "__main__":
    unittest.main()


class TestExcludedPeriods(unittest.TestCase):
    """Measures refer to the included samples only (step: excluded periods)."""

    def make(self):
        # 20 s at 500 Hz; a "break" from 8 to 12 s (samples 4000-6000) with
        # the gaze off the screen, a different pupil level and missing data
        d = _make_data()
        for eye in ("left", "right"):
            d.data[f"{eye}_x"][4000:6000] = 5000.
            d.data[f"{eye}_pupil"][4000:6000] = 2000.
        d.data["left_pupil"][3900:4100] = np.nan   # dropout into the break
        d.data["left_pupil"][5000:5500] = np.nan   # missing during the break
        d.set_experimental_setup(screen_resolution=(1000, 800),
                                 physical_screen_size=("52 cm", "29 cm"),
                                 eye_to_screen_center="60 cm")
        return d

    def test_included_measures(self):
        d = self.make()
        r0 = d.quality_report()
        self.assertNotIn("included_duration", r0["info"]["all"])
        self.assertGreater(r0["gaze"]["left"]["offscreen_pct"].value, 10)
        self.assertGreater(r0["pupil"]["right"]["jump_rate"].value, 0)

        e = d.exclude_intervals([(8000, 12000)], inplace=False)
        r = e.quality_report()
        info = r["info"]["all"]
        self.assertAlmostEqual(info["duration"].value, 20 / 60)
        self.assertAlmostEqual(info["included_duration"].value, 16 / 60)
        self.assertEqual(info["n_samples"].value, 10000)
        # off-screen and jumps only from the break: gone
        self.assertEqual(r["gaze"]["left"]["offscreen_pct"].value, 0)
        self.assertEqual(r["pupil"]["right"]["jump_rate"].value, 0)
        # missing data and dropouts: only samples 3900-4000 are left, over 16 s
        left = r["pupil"]["left"]
        self.assertAlmostEqual(left["missing_pct"].value, 100 * 100 / 8000)
        self.assertAlmostEqual(left["longest_dropout"].value, 100 / 500)
        self.assertAlmostEqual(left["dropout_rate"].value, 1 / (16 / 60))
        # the excluded samples are masked, but not counted as artifacts
        e.pupil.blinks_detect(inplace=True)
        r = e.quality_report()
        self.assertAlmostEqual(r["blinks"]["left"]["rate"].value,
                               len(e.get_blinks("left", "pupil")["left_pupil"]) / (16 / 60))
        self.assertLess(r["artifacts"]["right"]["pupil_masked_pct"].value, 1)
        self.assertLess(r["artifacts"]["right"]["other_pct"].value, 1)


def test_blinks_in_excluded_time_are_not_counted():
    """A blink entirely inside an excluded period: as in blink_stats()."""
    d = pp.EyeData(left_pupil=np.full(1000, 3.), sampling_rate=1000)
    d.set_blinks(pp.Intervals([(400, 430)], units="ms"), eyes="left", variables="pupil")
    d.exclude_intervals(pp.Intervals([(300, 500)], units="ms"), inplace=True)
    bl = d.quality_report()["blinks"]["left"]
    assert bl["n"].value == 0 and bl["rate"].value == 0
    assert d.blink_stats()["left_pupil"]["n"] == 0
