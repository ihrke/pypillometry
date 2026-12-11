"""
Tests for the layers of SegmentedEyeData: missing(), drop_missing(),
with_policy(), and the layers through keep/filter/average/concat and files.
"""
import os
import tempfile
import unittest

import numpy as np
import numpy.ma as ma

import pypillometry as pp
from pypillometry import state
from pypillometry.segmented import SegmentedEyeData


def eyedata(order=("blink", "interpolated"), custom=None):
    """EyeData (100 Hz, 10 s) with four events and layers of the left pupil:
    a blink in the first trial (interpolated), an uninterpolated blink in
    the second; `order` is the order in which the layers are registered."""
    n = 1000
    d = pp.EyeData(sampling_rate=100, event_onsets=[1000, 3000, 5000, 7000],
                   event_labels=["a", "b", "a", "b"],
                   left_pupil=np.linspace(400, 600, n), right_pupil=np.full(n, 500.))
    blink = np.zeros(n, dtype=bool)
    interp = np.zeros(n, dtype=bool)
    blink[110:130] = True    # trial 1 (1000-2000 ms): 20 % of its samples
    interp[110:130] = True
    blink[350:360] = True    # trial 2 (3000-4000 ms): 10 %, not interpolated
    masks = {"blink": blink, "interpolated": interp}
    for name in order:
        d.data.set_layer("left_pupil", name, masks[name])
    if custom is not None:
        mine = np.zeros(n, dtype=bool)
        mine[520:530] = True  # trial 3
        d.data.set_layer("left_pupil", custom, mine)
    return d


def epochs(d):
    return d.get_epochs("", window=(0, 1000), units="ms")


class TestFromEyeData(unittest.TestCase):

    def setUp(self):
        self.d = eyedata()
        self.seg = self.d.get_segments(epochs(self.d))

    def test_layers_and_policy(self):
        self.assertEqual(self.seg.layer_names, ["blink", "interpolated"])
        self.assertEqual(self.seg.policy.name, "default")
        self.assertEqual(self.seg.layers["left_pupil"].shape, self.seg["left_pupil"].shape)
        self.assertEqual(self.seg.layers["left_pupil"].dtype, np.uint16)

    def test_missing(self):
        np.testing.assert_allclose(self.seg.missing("left_pupil"), [0, .1, 0, 0])
        np.testing.assert_allclose(self.seg.missing("left_pupil", policy="strict"),
                                   [.2, .1, 0, 0])
        np.testing.assert_allclose(self.seg.missing("left_pupil", policy="raw"), 0)
        np.testing.assert_allclose(self.seg.missing("left_pupil", policy=["interpolated"]),
                                   [.2, 0, 0, 0])
        np.testing.assert_allclose(self.seg.missing("right_pupil", policy="strict"), 0)

    def test_missing_window(self):
        np.testing.assert_allclose(
            self.seg.missing("left_pupil", policy="strict", window=(100, 300)), [1, 0, 0, 0])
        np.testing.assert_allclose(
            self.seg.missing("left_pupil", policy="strict", window=(500, None)), [0, .2, 0, 0])

    def test_same_as_cut_with_policy(self):
        strict = self.d.get_segments(epochs(self.d), policy="strict")
        for ch in self.seg.channels:
            np.testing.assert_array_equal(ma.getmaskarray(self.seg.with_policy("strict")[ch]),
                                          ma.getmaskarray(strict[ch]))
            np.testing.assert_allclose(self.seg.missing(ch, policy="strict"),
                                       strict.missing(ch))
        self.assertEqual(self.seg.with_policy("strict").policy.name, "strict")

    def test_with_policy_back_and_forth(self):
        back = self.seg.with_policy("strict").with_policy("default")
        np.testing.assert_array_equal(ma.getmaskarray(back["left_pupil"]),
                                      ma.getmaskarray(self.seg["left_pupil"]))
        # values unchanged
        np.testing.assert_array_equal(ma.getdata(back["left_pupil"]),
                                      ma.getdata(self.seg["left_pupil"]))

    def test_excluded(self):
        excl = np.zeros(1000, dtype=bool)
        excl[700:750] = True  # trial 4
        self.d.data.set_rec_layer("excluded", excl)
        seg = self.d.get_segments(epochs(self.d))
        np.testing.assert_allclose(seg.missing("right_pupil", policy="strict"),
                                   [0, 0, 0, .5])
        np.testing.assert_allclose(seg.missing("right_pupil"), [0, 0, 0, .5])

    def test_outside_of_data(self):
        ep = self.d.get_epochs("", window=(0, 4000), units="ms")
        seg = self.d.get_segments(ep, policy="strict")
        self.assertGreater(seg.missing("right_pupil", policy="default")[-1], 0)
        self.assertGreater(seg.missing("right_pupil", policy="strict")[-1], 0)

    def test_unknown_layer(self):
        with self.assertRaises(ValueError):
            self.seg.missing("left_pupil", policy=["nonsense"])

    def test_unknown_channel(self):
        with self.assertRaises(KeyError):
            self.seg.missing("left_x", policy="strict")


class TestKeepLayers(unittest.TestCase):

    def setUp(self):
        d = eyedata()
        self.seg = d.get_segments(epochs(d))

    def test_keep_and_filter(self):
        kept = self.seg.keep(np.array([False, True, True, False]))
        np.testing.assert_allclose(kept.missing("left_pupil", "strict"), [.1, 0])
        b = self.seg.filter("b")
        np.testing.assert_allclose(b.missing("left_pupil", "strict"), [.1, 0])

    def test_select_channels(self):
        left = self.seg.select_channels(eyes="left")
        self.assertEqual(list(left.layers), ["left_pupil"])
        left.layers["left_pupil"][:] = 0
        self.assertTrue(self.seg.layers["left_pupil"].any())  # copies

    def test_set_channel_keeps_layers(self):
        self.seg["left_pupil"] = ma.getdata(self.seg["left_pupil"])
        np.testing.assert_allclose(self.seg.missing("left_pupil"), 0)
        np.testing.assert_allclose(self.seg.missing("left_pupil", "strict"), [.2, .1, 0, 0])

    def test_new_channel_has_no_layers(self):
        self.seg["left_new"] = ma.getdata(self.seg["left_pupil"]) * 2
        self.assertNotIn("left_new", self.seg.layers)
        with self.assertRaises(ValueError):
            self.seg.missing("left_new", policy="strict")
        out = self.seg.with_policy("strict")  # warns: left_new keeps its mask
        self.assertFalse(ma.getmaskarray(out["left_new"]).any())

    def test_baseline_correct(self):
        bc = self.seg.pupil.baseline_correct((0, 200), inplace=False)
        self.assertIn("left_pupil", bc.layers)
        np.testing.assert_allclose(bc.missing("left_pupil", "strict"), [.2, .1, 0, 0])

    def test_later_masks_stay(self):
        seg = self.seg.pupil.baseline_correct((0, 200), inplace=False)
        seg["left_pupil"][:, 3] = ma.masked  # e.g., a missing baseline
        for policy in ("strict", "default", "raw"):
            self.assertEqual(seg.missing("left_pupil", policy)[3], 1)
        x = seg.with_policy("strict").with_policy("raw").with_policy("default")
        self.assertTrue(ma.getmaskarray(x["left_pupil"])[:, 3].all())
        np.testing.assert_allclose(x.missing("left_pupil", "raw"), [0, 0, 0, 1])
        self.assertIn("_masked", x.layer_names)

    def test_average_has_no_layers(self):
        avg = self.seg.average(by="label")
        self.assertEqual(avg.layers, {})
        with self.assertRaises(ValueError):
            avg.missing("left_pupil", policy="strict")
        with self.assertRaises(ValueError):
            avg.with_policy("strict")
        self.assertEqual(avg.missing("left_pupil").shape, (2,))


class TestDropMissing(unittest.TestCase):

    def setUp(self):
        d = eyedata()
        self.seg = d.get_segments(epochs(d))

    def test_drop(self):
        self.assertEqual(self.seg.drop_missing(.15, policy="strict").n_segments, 3)
        self.assertEqual(self.seg.drop_missing(.05, policy="strict").n_segments, 2)
        self.assertEqual(self.seg.drop_missing(.05).n_segments, 3)
        self.assertEqual(self.seg.drop_missing(1).n_segments, 4)
        # the remaining trials, all channels
        out = self.seg.drop_missing(.05, policy="strict")
        self.assertEqual(out.epochs.onsets.tolist(), [5000, 7000])
        self.assertEqual(out.channels, self.seg.channels)

    def test_channels(self):
        self.assertEqual(self.seg.drop_missing(0, policy="strict", eyes="right").n_segments, 4)
        self.assertEqual(
            self.seg.drop_missing(0, policy="strict", channels="left_pupil").n_segments, 2)
        with self.assertRaises(ValueError):
            self.seg.drop_missing(0, channels="left_pupil", eyes="left")

    def test_window(self):
        self.assertEqual(
            self.seg.drop_missing(0, policy="strict", window=(600, 1000)).n_segments, 4)

    def test_max_share(self):
        for bad in (-.1, 1.5):
            with self.assertRaises(ValueError):
                self.seg.drop_missing(bad)


class TestConcat(unittest.TestCase):

    def test_union_of_layers(self):
        d1 = eyedata(order=("interpolated", "blink"))
        d2 = eyedata(order=("blink", "interpolated"), custom="mine")
        s1, s2 = d1.get_segments(epochs(d1)), d2.get_segments(epochs(d2))
        self.assertEqual(s1.layer_names, ["interpolated", "blink"])
        both = pp.concat_segments({"S1": s1, "S2": s2})
        self.assertEqual(both.layer_names, ["blink", "interpolated", "mine"])
        np.testing.assert_allclose(both.missing("left_pupil", "strict"),
                                   [.2, .1, 0, 0, .2, .1, .1, 0])
        np.testing.assert_allclose(both.missing("left_pupil", ["interpolated"]),
                                   [.2, 0, 0, 0, .2, 0, 0, 0])
        np.testing.assert_allclose(both.missing("left_pupil", ["mine"]),
                                   [0, 0, 0, 0, 0, 0, .1, 0])
        sub = both.drop_missing(.05, policy="strict").epochs.meta["subject"]
        self.assertEqual(sub.tolist(), ["S1", "S1", "S2"])

    def test_too_many_layers(self):
        d = eyedata()
        segs = []
        for i in range(15):
            s = d.get_segments(epochs(d), variables="pupil")
            s.layer_names = s.layer_names + [f"custom{i}"]
            segs.append(s)
        with self.assertRaises(ValueError):
            pp.concat_segments(segs)

    def test_different_policies(self):
        d = eyedata()
        a = d.get_segments(epochs(d))
        b = d.get_segments(epochs(d), policy="strict")
        both = pp.concat_segments([a, b])
        self.assertEqual(both.layers, {})
        self.assertIsNone(both.policy)
        both = pp.concat_segments([a.with_policy("strict"), b])
        self.assertEqual(both.policy.name, "strict")
        self.assertIn("left_pupil", both.layers)

    def test_group_segments(self):
        d = eyedata()
        s = d.get_segments(epochs(d))
        self.assertEqual(pp.group_segments([s, s]).layers, {})


class TestConstructorAndFiles(unittest.TestCase):

    def test_constructor_checks(self):
        tx = np.arange(3.)
        x = np.ones((3, 2))
        bits = np.zeros((3, 2), dtype=np.uint16)
        with self.assertRaises(ValueError):  # no policy
            SegmentedEyeData("s", tx, {"left_pupil": x}, layers={"left_pupil": bits},
                             layer_names=["blink"])
        with self.assertRaises(ValueError):  # shape
            SegmentedEyeData("s", tx, {"left_pupil": x}, layers={"left_pupil": bits[:2]},
                             layer_names=["blink"], policy="default")
        with self.assertRaises(ValueError):  # bit 1 without a name
            SegmentedEyeData("s", tx, {"left_pupil": x}, layers={"left_pupil": bits + 2},
                             layer_names=["blink"], policy="default")
        seg = SegmentedEyeData("s", tx, {"left_pupil": x}, layers={"left_pupil": bits + 1},
                               layer_names=["blink"], policy="default")
        np.testing.assert_allclose(seg.missing("left_pupil", "strict"), [1, 1])

    def test_files(self):
        d = eyedata(custom="mine")
        seg = d.get_segments(epochs(d))
        with tempfile.TemporaryDirectory() as tmp:
            for ext in ("pkl", "h5"):
                fn = os.path.join(tmp, f"seg.{ext}")
                seg.write_file(fn)
                r = SegmentedEyeData.from_file(fn)
                self.assertEqual(r.layer_names, seg.layer_names)
                self.assertEqual(r.policy.name, "default")
                np.testing.assert_array_equal(r.layers["left_pupil"], seg.layers["left_pupil"])
                np.testing.assert_allclose(r.missing("left_pupil", "strict"),
                                           seg.missing("left_pupil", "strict"))

    def test_custom_policy_in_file(self):
        d = eyedata()
        seg = d.get_segments(epochs(d), policy=pp.MaskPolicy(["blink"], exclude="x"))
        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, "seg.h5")
            seg.write_file(fn)
            r = SegmentedEyeData.from_file(fn)
        self.assertEqual(r.policy.layers, ("blink",))
        self.assertEqual(r.policy.exclude, ("x",))
        self.assertIsNone(r.policy.name)

    def test_old_state(self):
        d = eyedata()
        st = state.to_state(d.get_segments(epochs(d)))
        for key in ("layers", "layer_names", "policy"):
            del st[key]
        st["format_version"] = 5
        seg = state.from_state(st)
        self.assertEqual(seg.layers, {})
        self.assertIsNone(seg.policy)
        np.testing.assert_allclose(seg.missing("left_pupil"), [0, .1, 0, 0])
        with self.assertRaises(ValueError):
            seg.missing("left_pupil", policy="strict")


if __name__ == "__main__":
    unittest.main()


def test_with_policy_keeps_excluded_interpolated_samples_masked():
    """Excluded periods mask regardless of `unless`, also after with_policy."""
    d = pp.EyeData(left_pupil=np.arange(20, dtype=float), sampling_rate=100)
    d.data.set_layer("left_pupil", "interpolated", np.arange(20) == 5)
    d = d.exclude_intervals(pp.Intervals([(40, 60)], units="ms"), inplace=False)
    ep = pp.Epochs([0], (0, 100))
    direct = d.get_segments(ep)
    converted = d.get_segments(ep, policy="strict").with_policy("default")
    assert direct["left_pupil"].mask[5, 0]
    np.testing.assert_array_equal(converted["left_pupil"].mask, direct["left_pupil"].mask)
