import unittest

pytest = __import__("pytest")
pytest.importorskip("vispy")

import numpy as np

from pypillometry import Intervals
from pypillometry.viewer._lines import LineEditor, Stroke, simplify
from pypillometry.viewer._reference import ReferenceLine
from pypillometry.viewer._regions import Region
from pypillometry.viewer import _selections_to_intervals, _intervals_to_axis, _highlight_by_panel


class TestViewerSelections(unittest.TestCase):
    def test_seconds(self):
        res = _selections_to_intervals({"pupil": [Region([(1.0, 2.0)], note="a")]})
        self.assertEqual(res["pupil"].units, "sec")
        self.assertEqual(res["pupil"].intervals, [(1.0, 2.0)])
        self.assertEqual(list(res["pupil"].event_meta["note"]), ["a"])

    def test_sample_index(self):
        """raw arrays without time: selections are sample indices"""
        res = _selections_to_intervals({"Signal": [Region([(10, 20)])]}, sample_index=True)
        self.assertEqual(res["Signal"].units, "samples")
        self.assertEqual(res["Signal"].label, "selected_Signal")


class TestViewerHighlight(unittest.TestCase):
    def test_index_on_sample_axis(self):
        """arrays without time: index intervals are not converted"""
        iv = Intervals([(10, 20)], units="samples")
        res = _intervals_to_axis(iv, np.arange(100), sample_index=True)
        self.assertEqual(res, [(10, 20)])

    def test_time_units_on_sample_axis(self):
        """without a time vector, time units cannot be placed"""
        iv = Intervals([(10, 20)], units="ms")
        with self.assertRaises(ValueError):
            _intervals_to_axis(iv, np.arange(100), sample_index=True)

    def test_index_on_time_axis(self):
        """index intervals are placed using the time vector"""
        t = 5.0 + np.arange(100) * 0.01
        iv = Intervals([(10, 20), (90, 100)], units="samples")
        res = _intervals_to_axis(iv, t)
        np.testing.assert_allclose(res, [(5.1, 5.2), (5.9, 6.0)])

    def test_ms_on_time_axis(self):
        iv = Intervals([(100, 200)], units="ms")
        self.assertEqual(_intervals_to_axis(iv, np.arange(10)), [(0.1, 0.2)])

    def test_intervals_not_modified(self):
        iv = Intervals([(10, 20)], units="samples")
        _intervals_to_axis(iv, np.arange(100) * 0.01)
        self.assertEqual(iv.units, "samples")
        self.assertEqual(iv.intervals, [(10, 20)])


class TestViewerUnits(unittest.TestCase):
    """units= of view: the time axis, Intervals and selections in that unit"""

    def test_eyedata_axis(self):
        from types import SimpleNamespace
        from pypillometry.viewer import _normalize_input
        d = SimpleNamespace(tx=np.array([0., 60000., 120000.]), data={})
        _, _, t = _normalize_input(d, units="min")
        np.testing.assert_allclose(t, [0., 1., 2.])
        _, _, t = _normalize_input(d)
        np.testing.assert_allclose(t, [0., 60., 120.])

    def test_intervals_on_minute_axis(self):
        t = np.arange(1200) / 600.           # 2 min, 10 Hz
        iv = Intervals([(30, 90)], units="sec")
        np.testing.assert_allclose(_intervals_to_axis(iv, t, units="min"),
                                   [(0.5, 1.5)])
        iv = Intervals([(300, 900)], units="samples")
        np.testing.assert_allclose(_intervals_to_axis(iv, t, units="min"),
                                   [(0.5, 1.5)])

    def test_selections(self):
        res = _selections_to_intervals({"pupil": [Region([(1.0, 2.0)])]}, units="min")
        self.assertEqual(res["pupil"].units, "min")
        self.assertEqual(res["pupil"].to_units("sec").intervals, [(60.0, 120.0)])

    def test_samples_refused(self):
        import pypillometry as pp
        with self.assertRaises(ValueError):
            pp.view(np.zeros(10), units="samples")
        with self.assertRaises(ValueError):
            pp.view(np.zeros(10), units="weeks")


class TestHighlightByPanel(unittest.TestCase):
    PANELS = ["pupil", "x", "extra_vel"]

    def test_intervals_to_all_panels(self):
        iv = Intervals([(1, 2)], units="sec")
        res = _highlight_by_panel(iv, self.PANELS)
        self.assertEqual(set(res), set(self.PANELS))
        self.assertEqual(_highlight_by_panel(None, self.PANELS), {})

    def test_panel_keys(self):
        iv = Intervals([(1, 2)], units="sec")
        res = _highlight_by_panel({"pupil": iv, "extra_vel": iv}, self.PANELS)
        self.assertEqual(set(res), {"pupil", "extra_vel"})

    def test_eye_keys_are_combined(self):
        """keys from get_blinks() go to the plot of the variable"""
        left = Intervals([(100, 200)], units="ms")
        right = Intervals([(500, 600)], units="ms")
        res = _highlight_by_panel({"left_pupil": left, "right_pupil": right,
                                   "left_x": Intervals([], units="ms"),
                                   "left_y": left}, self.PANELS)    # y not shown: fine
        self.assertEqual(set(res), {"pupil", "x"})
        self.assertEqual(res["pupil"].intervals, [(100, 200), (500, 600)])
        self.assertEqual(left.intervals, [(100, 200)])

    def test_unknown_keys_warn(self):
        from loguru import logger
        messages = []
        sink = logger.add(messages.append, level="WARNING")
        try:
            res = _highlight_by_panel({"blinks": Intervals([(1, 2)], units="sec")},
                                      self.PANELS)
        finally:
            logger.remove(sink)
        self.assertEqual(res, {})
        self.assertTrue(any("'blinks'" in m for m in messages))
        with self.assertRaises(TypeError):
            _highlight_by_panel([(1, 2)], self.PANELS)


class TestTweakKeys(unittest.TestCase):
    def press(self, key, text):
        from types import SimpleNamespace
        from unittest import mock
        from vispy.util import keys
        from pypillometry.viewer.tweak_canvas import TweakCanvas
        canvas = mock.Mock()
        canvas.navigation.handle_key_press.return_value = None
        event = SimpleNamespace(key=keys.Key(key), text=text, modifiers=[])
        TweakCanvas.on_key_press(canvas, event)
        return canvas._show_help.called

    def test_help_keys(self):
        self.assertTrue(self.press('H', 'h'))
        self.assertTrue(self.press('?', '?'))
        self.assertFalse(self.press('/', '/'))


if __name__ == '__main__':
    unittest.main()


class TestAxisWidget(unittest.TestCase):
    def test_domain_follows_layout(self):
        """axis ticks match the view after the layout moves view and axis
        (wrong time axis in pp.tweak(), bug 1.10)"""
        from vispy import scene
        from vispy.geometry import Rect
        from pypillometry.viewer.visuals import _AxisWidget

        root = scene.Widget()
        vb = scene.ViewBox(parent=root)
        vb.camera = scene.PanZoomCamera(aspect=None)
        ax = _AxisWidget(orientation="bottom")
        ax.parent = root
        ax.link_view(vb)
        vb.rect = Rect(0, 0, 1000, 500)
        ax.size, ax.pos = (1000, 50), (0, 500)
        vb.camera.set_range(x=(0, 10), y=(0, 1))
        cam = vb.camera.rect
        # the layout moves the view and the axis (grid sets the size of
        # the axis before its position), then the window is resized
        for x, w in [(100, 1000), (100, 500)]:
            vb.rect = Rect(x, 0, w, 500)
            ax.size, ax.pos = (w, 50), (x, 500)
            np.testing.assert_allclose(ax.axis.domain, (cam.left, cam.right), atol=1e-4)


class TestTicks(unittest.TestCase):
    """few round ticks, and the units of the time axis"""

    def axis(self, units, lo, hi, width=1200):
        from pypillometry.viewer.visuals import _TimeAxisWidget
        ax = _TimeAxisWidget(units)
        ax.size = (width, 50)
        ax.axis.domain = (lo, hi)
        return ax

    def labels(self, ax):
        return ax.axis.ticker.ticks(*ax.axis.domain)[1]

    def test_step(self):
        from pypillometry.viewer.visuals import _nice_step
        for least, step in ((0.3, 0.5), (1, 1), (1.1, 2), (7, 10), (0.02, 0.02)):
            self.assertAlmostEqual(_nice_step(least), step)
        for least, step in ((0.3, 0.5), (11, 15), (61, 120), (1000, 1800), (4000, 7200)):
            self.assertAlmostEqual(_nice_step(least, clock=True), step)

    def test_cycle(self):
        ax = self.axis("sec", 0, 1200)
        self.assertEqual(self.labels(ax)[:3], ["0", "200", "400"])
        ax.cycle_units()
        self.assertEqual(ax.axis.axis_label, "Time (min:s)")
        self.assertEqual(self.labels(ax)[:3], ["0:00", "2:00", "4:00"])
        ax.cycle_units()
        # all digits
        self.assertEqual(self.labels(ax)[-1], "1200000")
        # the positions stay in the units of the data
        np.testing.assert_allclose(ax.axis.ticker.ticks(0, 1200)[0][:3], [0, 200, 400])
        ax.cycle_units()
        self.assertEqual(ax.shown_units, "sec")

    def test_hours(self):
        ax = self.axis("h", 1.2, 1.3)
        self.assertIn("1:15:00", self.labels(ax))
        seen = []
        for _ in range(4):
            ax.cycle_units()
            seen.append(ax.shown_units)
        self.assertEqual(seen, ["ms", "sec", "min", "h"])

    def test_samples(self):
        """sample indices have no other units"""
        ax = self.axis(None, 0, 1000)
        ax.cycle_units()
        self.assertEqual(ax.axis.axis_label, "Sample")

    def test_clock_label(self):
        from pypillometry.viewer.visuals import _clock_label
        self.assertEqual(_clock_label(750, 0, False), "12:30")
        self.assertEqual(_clock_label(59.96, 1, False), "1:00.0")
        self.assertEqual(_clock_label(-2.5, 1, False), "-0:02.5")
        self.assertEqual(_clock_label(4500, 0, True), "1:15:00")

    def test_exponent(self):
        """very small and large values of a y-axis"""
        from pypillometry.viewer.visuals import _AxisWidget
        ax = _AxisWidget('left')
        ax.size = (80, 200)
        for lo, hi, label in ((0, 4e-6, "1e-06"), (0, 4, "1"), (0, 4e8, "1e+08")):
            self.assertIn(label, ax.axis.ticker.ticks(lo, hi)[1])


class TestRegions(unittest.TestCase):
    """selected and stored regions: notes, deleting"""

    def canvas(self, regions=()):
        """the parts of a ViewerCanvas that handle the regions (no window)"""
        from types import SimpleNamespace
        from unittest import mock
        from vispy import scene
        from pypillometry.viewer.canvas import ViewerCanvas
        views = []
        for _ in range(2):
            view = scene.ViewBox()
            view.camera = scene.PanZoomCamera(aspect=None)
            view.size = (100, 50)
            view.camera.rect = (0, 0, 10, 1)      # 10 pixels per second
            views.append(view)
        canvas = SimpleNamespace(
            viewboxes=views, view_types=["pupil", "x"], selection_regions={},
            regions=list(regions), _mouse_pos=None, selection_mode=True,
            selection_drag_start=None, selection_preview=None, eyedata=None,
            MIN_DRAG=ViewerCanvas.MIN_DRAG, update=lambda: None,
            _x_axis=None, _overview_x_at=lambda pos: None, _clear_preview=lambda: None,
            # the plots are next to each other
            _local_pos=lambda view, pos: np.array([pos[0] - 100 * views.index(view), pos[1]]),
            _confirm_delete=mock.Mock(return_value=True), _ask_note=mock.Mock())
        canvas._get_viewbox_at_pos = lambda pos: (
            int(pos[0] // 100), views[int(pos[0] // 100)], pos[0] % 100 / 10)
        for name in ("_add_selection_region", "_create_selection_regions", "_region_at",
                     "_remove_selection", "_edit_note", "get_selections", "on_mouse_press",
                     "on_mouse_release", "on_mouse_double_click"):
            setattr(canvas, name, getattr(ViewerCanvas, name).__get__(canvas))
        canvas.units = "sec"
        canvas.line_editor = LineEditor(canvas)
        canvas._create_selection_regions()
        return canvas

    def drag(self, canvas, x0, x1):
        from types import SimpleNamespace
        canvas.on_mouse_press(SimpleNamespace(button=1, pos=(x0, 10)))
        canvas.on_mouse_release(SimpleNamespace(button=1, pos=(x1, 10)))

    def double_click(self, canvas, x):
        from types import SimpleNamespace
        canvas.on_mouse_double_click(SimpleNamespace(button=1, pos=(x, 10)))

    def test_select(self):
        c = self.canvas()
        self.drag(c, 20, 40)
        self.drag(c, 160, 130)
        self.drag(c, 50, 52)        # a click
        sel = _selections_to_intervals(c.get_selections())
        self.assertEqual(sel["pupil"].intervals, [(2., 4.)])
        self.assertEqual(sel["x"].intervals, [(3., 6.)])
        self.assertEqual(list(sel["x"].event_meta["note"]), [""])

    def test_note(self):
        c = self.canvas()
        self.drag(c, 20, 40)
        c._ask_note.return_value = "a note"
        self.double_click(c, 60)    # no region there
        c._ask_note.assert_not_called()
        self.double_click(c, 30)
        self.assertEqual(c.regions[0].note, "a note")
        self.assertEqual(list(c.selection_regions["pupil"].text.text), ["a note"])
        c._ask_note.return_value = None     # cancelled
        self.double_click(c, 30)
        self.assertEqual(c.regions[0].note, "a note")
        c._ask_note.return_value = ""
        self.double_click(c, 30)
        self.assertEqual(c.regions[0].note, "")
        self.assertFalse(c.selection_regions["pupil"].text.visible)

    def test_stored(self):
        """shown in their plot (or in all), not returned; asks to delete"""
        one = Region([(1, 2)], plots=("x",), stored=True)
        both = Region([(3, 4), (6, 7)], plots=("y",), stored=True)
        c = self.canvas([one, both])
        self.assertEqual(c.selection_regions["pupil"].regions, [both])
        self.assertEqual(c.selection_regions["x"].regions, [one, both])
        self.assertEqual(c.get_selections(), {})
        c._mouse_pos = (65, 10)
        c._confirm_delete.return_value = False
        c._remove_selection()
        self.assertFalse(both.deleted)
        c._confirm_delete.return_value = True
        c._remove_selection()
        self.assertTrue(both.deleted)
        self.assertEqual(c.regions, [one])
        self.assertEqual(c.selection_regions["x"].regions, [one])
        # never by the key alone
        c._remove_selection()
        self.assertFalse(one.deleted)

    def test_locked(self):
        r = Region([(1, 2)], stored=True, locked=True)
        c = self.canvas([r])
        self.double_click(c, 15)
        c._mouse_pos = (15, 10)
        c._remove_selection()
        c._ask_note.assert_not_called()
        self.assertFalse(r.deleted)

    def test_remove(self):
        """the region under the mouse, else the last one"""
        c = self.canvas()
        for x in (110, 10, 40, 70):
            self.drag(c, x, x + 10)
        c._mouse_pos = (45, 10)
        c._remove_selection()
        c._mouse_pos = None
        c._remove_selection()
        self.assertEqual([r.spans for r in c.regions], [[(1., 2.)], [(1., 2.)]])
        c._remove_selection()
        self.assertEqual(list(c.get_selections()), ["x"])
        c._confirm_delete.assert_not_called()

    def test_overlapping(self):
        """the region added last; a narrow one also next to it"""
        from pypillometry.viewer.visuals import SelectionRegion
        c = self.canvas([Region([(1, 5)]), Region([(2, 3)]), Region([(8, 8.01)])])
        shown: SelectionRegion = c.selection_regions["pupil"]
        self.assertIs(shown.region_at(2.5), c.regions[1])
        self.assertIs(shown.region_at(4), c.regions[0])
        self.assertIsNone(shown.region_at(8.2))
        self.assertIs(shown.region_at(8.2, 0.3), c.regions[2])


class TestReferenceLines(unittest.TestCase):
    """drawing, changing and deleting reference lines"""

    def canvas(self, lines=None, off=()):
        """the parts of a ViewerCanvas used by the LineEditor (no window)"""
        from types import SimpleNamespace
        from unittest import mock
        from vispy import scene
        import pypillometry as pp
        from pypillometry.viewer.canvas import ViewerCanvas
        view = scene.ViewBox()
        view.camera = scene.PanZoomCamera(aspect=None)
        view.size = (100, 50)
        view.camera.rect = (0, 0, 10, 50)      # 10 pixels per second, 1 per unit
        n = 1000
        data = pp.EyeData(sampling_rate=100, left_pupil=np.full(n, 10.),
                          right_pupil=np.full(n, 30.), name="x", inplace=False)
        shown = {k: SimpleNamespace(viewbox=view, line_normal=SimpleNamespace(opacity=1.),
                                    line_masked=SimpleNamespace(opacity=1.))
                 for k in ("left_pupil", "right_pupil")}
        canvas = SimpleNamespace(
            viewboxes=[view], view_types=["pupil"], eyedata=data, units="sec",
            available_modalities={"pupil": list(shown)}, channel_lines=shown,
            overlay_info=[("raw left", "gray", "pupil"), ("raw right", "gray", "pupil")],
            overlay_lines=[SimpleNamespace(line_normal=SimpleNamespace(opacity=1.),
                                           line_masked=SimpleNamespace(opacity=1.))
                           for _ in range(2)],
            time_axis=data.tx / 1000, data_min=0., data_max=9.99, _mouse_pos=None, title="",
            MIN_DRAG=ViewerCanvas.MIN_DRAG, update=lambda: None, native=mock.Mock(),
            _channel_color=lambda channel: "#0066CC",
            _local_pos=lambda view, pos: np.array(pos, dtype=float),
            _get_viewbox_at_pos=lambda pos: (0, view, pos[0] / 10),
            _confirm_delete=mock.Mock(return_value=True), _ask_note=mock.Mock())
        canvas.line_editor = LineEditor(canvas, lines, off)
        return canvas

    def drag(self, editor, points):
        editor.press(points[0], False)
        for p in points[1:]:
            editor.move(p)
        editor.release()

    def test_simplify(self):
        x = np.arange(101.)
        self.assertEqual(simplify(x, 2 * x, 1e-6).tolist(), [0, 100])
        self.assertEqual(simplify(x, np.abs(x - 50), 0.1).tolist(), [0, 50, 100])
        y = np.sin(x / 10)
        keep = simplify(x, y, 0.05)
        self.assertLess(len(keep), 30)
        self.assertLessEqual(np.abs(np.interp(x, x[keep], y[keep]) - y).max(), 0.05)

    def test_stroke(self):
        def stroke(*points):
            s = Stroke()
            for p in points:
                s.add(*p)
            return [a.tolist() for a in s.arrays()]
        self.assertEqual(stroke((0, 1), (1, 2), (2, 3)), [[0, 1, 2], [1, 2, 3]])
        # to the left; going back draws again; not beyond the start
        self.assertEqual(stroke((2, 1), (1, 2), (0, 3)), [[0, 1, 2], [3, 2, 1]])
        self.assertEqual(stroke((0, 1), (1, 2), (2, 3), (1, 5), (3, 6)), [[0, 1, 3], [1, 5, 6]])
        self.assertEqual(stroke((0, 1), (1, 2), (-1, 3), (2, 4)), [[0, 2], [1, 4]])
        self.assertEqual(stroke((0, 1), (0, 2), (1, 3)), [[0, 1], [2, 3]])

    def test_freehand(self):
        lines = []
        c = self.canvas(lines)
        e = c.line_editor
        e.toggle()
        e.press((20, 38), False)                    # 2 s, 12: near the left eye
        self.assertEqual(e.channel, "left_pupil")
        self.assertEqual(c.channel_lines["right_pupil"].line_normal.opacity, e.DIMMED)
        self.assertEqual(c.channel_lines["left_pupil"].line_normal.opacity, 1.)
        self.assertEqual([o.line_normal.opacity for o in c.overlay_lines], [1., e.DIMMED])
        for x in range(21, 41):
            e.move((x, 38 - (x - 20)))
        e.release()
        line, = lines
        self.assertEqual((line.eye, line.variable, line.stored), ("left", "pupil", False))
        np.testing.assert_allclose(line.x, [2000, 4000])
        np.testing.assert_allclose(line.y, [12, 32])
        self.assertEqual(c.channel_lines["right_pupil"].line_normal.opacity, 1.)
        self.assertEqual([o.line_normal.opacity for o in c.overlay_lines], [1., 1.])
        self.drag(e, [(50, 22), (51, 22)])          # a click
        self.drag(e, [(50, 22), (70, 22)])          # 28: the right eye
        self.assertEqual([ln.eye for ln in lines], ["left", "right"])
        e.press((50, 22), False)
        e.cancel()                                  # Esc
        e.release()
        self.assertEqual(len(lines), 2)

    def test_straight(self):
        lines = []
        e = self.canvas(lines).line_editor
        e.toggle()
        for pos in ((20, 40), (30, 30), (40, 40)):
            e.press(pos, True)
            e.release()
            e.move((pos[0] + 5, 20))
        self.assertEqual(lines, [])
        e.shift_released()
        np.testing.assert_allclose(lines[0].x, [2000, 3000, 4000])
        np.testing.assert_allclose(lines[0].y, [10, 20, 10])
        e.press((60, 40), True)                     # a single corner
        e.shift_released()
        self.assertEqual(len(lines), 1)

    def test_change(self):
        stored = ReferenceLine([1000, 3000], [20, 20], "left", stored=True)
        locked = ReferenceLine([6000, 8000], [20, 20], "left", stored=True, locked=True)
        lines = [stored, locked]
        c = self.canvas(lines, off=[stored])
        e = c.line_editor
        self.assertEqual(len(e._visuals[id(stored)]), 2)    # with the color for "off"
        self.assertEqual(len(e._visuals[id(locked)]), 1)
        self.assertIs(e.line_at((20, 33)), stored)
        self.assertIsNone(e.line_at((20, 40)))
        # the eye of a new line, not of a stored one
        e.switch_eye()
        self.assertEqual(stored.eye, "left")
        e.toggle()
        self.drag(e, [(40, 10), (50, 10)])
        e.switch_eye()
        self.assertEqual([ln.eye for ln in lines], ["left", "left", "left"])
        # notes
        c._ask_note.return_value = "slow"
        self.assertTrue(e.edit_note((20, 30)))
        self.assertTrue(e.edit_note((70, 30)))
        self.assertFalse(e.edit_note((20, 45)))
        self.assertEqual([ln.note for ln in lines], ["slow", "", ""])
        # deleting: the last new one, the one under the mouse, not a locked one
        self.assertTrue(e.remove())
        self.assertEqual(lines, [stored, locked])
        c._mouse_pos = (70, 30)
        self.assertTrue(e.remove())
        c._mouse_pos = (20, 30)
        c._confirm_delete.return_value = False
        e.remove()
        self.assertEqual(lines, [stored, locked])
        c._confirm_delete.return_value = True
        e.remove()
        self.assertEqual(lines, [locked])
        e.toggle()
        self.assertFalse(e.remove())                # D is for the regions

    def test_not_possible(self):
        e = self.canvas().line_editor           # not from a dataset
        e.toggle()
        self.assertFalse(e.active)
        c = self.canvas([])                     # only in the pupil plot
        c.view_types, c.available_modalities = ["x"], {"x": ["left_x"]}
        c.line_editor.toggle()
        c.line_editor.press((20, 38), False)
        self.assertIsNone(c.line_editor.stroke)

    def test_marks(self):
        from pypillometry.viewer import _line_marks
        d = self.canvas().eyedata
        good = ReferenceLine([1000, 3000], [10, 10], "left")
        bad = ReferenceLine([4000, 5000], [20, 20], "right")
        other = ReferenceLine([4000, 5000], [20, 20], "right", "x")
        marks, off = _line_marks(d, [good, bad, other], None)
        self.assertEqual(off, [bad])
        self.assertEqual([(n, iv.intervals) for n, iv in marks],
                         [("lines off", [(4000, 5000)]),
                          ("lines", [(1000, 3000), (4000, 5000)])])
        self.assertEqual(_line_marks(d, [bad], dict(threshold=60))[1], [])
        self.assertEqual(_line_marks(d, [bad], False)[1], [])
        self.assertEqual(_line_marks(d, [bad], None, eyes="left"), ([], []))


class TestMinMaxDownsample(unittest.TestCase):
    def downsample(self, data, mask=None, factor=4):
        from pypillometry.viewer.visuals import _minmax_downsample
        data = np.asarray(data, dtype=np.float32)
        time = np.arange(len(data), dtype=np.float32)
        if mask is None:
            mask = np.zeros(len(data), dtype=bool)
        return _minmax_downsample(time, data, np.asarray(mask, dtype=bool), factor)

    def test_min_and_max_in_order(self):
        """each chunk gives its minimum and maximum, in order of occurrence;
        samples after the last full chunk are dropped"""
        normal, masked = self.downsample([1, 5, 0, 2,  3, -1, 7, 4,  9])
        np.testing.assert_array_equal(normal, [(1, 5), (2, 0), (5, -1), (6, 7)])
        self.assertTrue(np.all(np.isnan(masked[:, 1])))
        self.assertEqual(normal.dtype, np.float32)

    def test_non_finite(self):
        """non-finite samples are ignored, chunks without finite samples
        are NaN"""
        nan, inf = np.nan, np.inf
        normal, _ = self.downsample([nan, 2, inf, 1,  nan, inf, -inf, nan])
        np.testing.assert_array_equal(normal, [(1, 2), (3, 1), (4, nan), (7, nan)])

    def test_mask(self):
        """masked samples are in `masked`, the others in `normal`"""
        nan = np.nan
        normal, masked = self.downsample([1, 5, 0, 2], mask=[0, 1, 0, 0])
        np.testing.assert_array_equal(normal, [(1, nan), (2, 0)])
        np.testing.assert_array_equal(masked, [(1, 5), (2, nan)])

    def test_shorter_than_chunk(self):
        normal, _ = self.downsample([3, 1, 2], factor=10)
        np.testing.assert_array_equal(normal, [(0, 3), (1, 1)])


class TestShareFonts(unittest.TestCase):
    def test_one_font_manager(self):
        """text, tick labels and axis labels use the same font manager"""
        from types import SimpleNamespace
        from vispy import scene
        from pypillometry.viewer.visuals import _share_fonts

        root = scene.Widget()
        ax = scene.AxisWidget(orientation="left", axis_label="y")
        ax.parent = root
        text = scene.Text("label", parent=root)
        _share_fonts(SimpleNamespace(scene=root))
        fonts = {id(t._font) for t in (text, ax.axis._text, ax.axis._axis_label_vis)}
        self.assertEqual(len(fonts), 1)


class TestLineOrder(unittest.TestCase):
    def test_order_without_depth_test(self):
        """lines are drawn by `order` (the last on top): no depth test, which
        would keep the first line drawn on top (all lie at z=0)"""
        from types import SimpleNamespace
        from vispy import scene
        from pypillometry.viewer.visuals import LODLine
        line = LODLine(SimpleNamespace(scene=scene.Node()), np.arange(10.0),
                       np.ones(10), order=2001, lod_factors=(1,))
        for vis in (line.line_normal, line.line_masked):
            self.assertEqual(vis.order, 2001)
            for sub in vis._subvisuals:
                self.assertFalse(sub._vshare.gl_state["depth_test"])


class TestTweakResult(unittest.TestCase):
    """the result of func is checked before the viewer opens"""

    def test_none(self):
        import pypillometry as pp
        with self.assertRaisesRegex(TypeError, "return its result"):
            pp.tweak(np.zeros(10), lambda x, a=1: None, {"a": 1})

    def test_scalar(self):
        import pypillometry as pp
        with self.assertRaisesRegex(TypeError, "1-d array"):
            pp.tweak(np.zeros(10), lambda x, a=1: 3.0, {"a": 1})

    def test_func_fails(self):
        import pypillometry as pp
        with self.assertRaises(RuntimeError):
            pp.tweak(np.zeros(10), lambda x, a=1: 1 / 0, {"a": 1})


class TestTweakPlots(unittest.TestCase):
    """which channels tweak() shows, and where results, marks= and overlay= go"""

    def setUp(self):
        import pypillometry as pp
        from pypillometry.viewer._tweak_plots import TweakPlots
        self.pp, self.Plots = pp, TweakPlots
        ones = np.ones(20)
        self.d = pp.EyeData(sampling_rate=10, left_pupil=np.arange(20.), right_pupil=ones,
                            left_x=ones, left_y=ones, right_x=ones, right_y=ones, name="d", inplace=False)
        self.d.aux["left_distance"] = ones

    def where(self, items):
        return [(t.name, t.panel, t.channel) for t in items]

    def test_channels(self):
        both = {"pupil": ["left_pupil", "right_pupil"]}
        self.assertEqual(self.Plots(self.d).panels, both)
        self.assertEqual(self.Plots(self.d, eyes=[], variables=[]).panels, both)
        self.assertEqual(self.Plots(self.d, "right").panels, {"pupil": ["right_pupil"]})
        self.assertEqual(self.Plots(self.d, "left", ["x", "distance"]).panels,
                         {"x": ["left_x"], "distance": ["left_distance"]})
        gaze = self.pp.EyeData(sampling_rate=10, left_x=np.ones(5), left_y=np.ones(5))
        self.assertEqual(self.Plots(gaze).panels, {"x": ["left_x"], "y": ["left_y"]})
        for kwargs, message in ((dict(variables="nothing"), "nothing"),
                                (dict(eyes="third"), "available: left, right")):
            with self.assertRaisesRegex(ValueError, message):
                self.Plots(self.d, **kwargs)
        with self.assertRaisesRegex(TypeError, "EyeData"):
            self.Plots(np.zeros(5), eyes="left")

    def test_result(self):
        plots = self.Plots(self.d, variables=["pupil", "x"])
        traces, _ = plots.result(self.d)
        self.assertEqual(self.where(traces), [
            ("left_pupil", "pupil", "left_pupil"), ("right_pupil", "pupil", "right_pupil"),
            ("left_x", "x", "left_x"), ("right_x", "x", "right_x")])
        line, iv = np.ones(20), self.pp.Intervals([(100, 300)], units="ms")
        traces, highlights = plots.result(
            {"right_x": line, "left_y": line, "smooth": line, "left_pupil": iv, "all": iv,
             "left_y2": iv})
        self.assertEqual(self.where(traces), [("right_x", "x", "right_x"),
                                              ("smooth", "pupil", None)])
        self.assertEqual(self.where(highlights), [
            ("left_pupil", "pupil", "left_pupil"), ("all", None, None), ("left_y2", None, None)])
        np.testing.assert_allclose(highlights[0].spans, [(0.1, 0.3)])
        with self.assertRaisesRegex(ValueError, "several plots"):
            plots.result(line)
        with self.assertRaisesRegex(ValueError, "no plot to draw it on"):
            self.Plots(self.d, variables=["x", "y"]).result({"smooth": line})
        with self.assertRaisesRegex(ValueError, "length 3"):
            plots.result({"smooth": np.ones(3)})
        self.assertEqual(self.where(self.Plots(self.d).result(line)[0]),
                         [("tweaked", "pupil", None)])
        self.assertEqual(self.where(self.Plots(np.zeros(5)).result({"a": np.ones(5)})[0]),
                         [("a", "Value", None)])

    def test_marks(self):
        d = self.d.mask_intervals([(500, 800)], eyes="left", variables="pupil")
        layer = next(n for n in d.data.layer_names if d.data.get_layer("left_pupil", n).any())
        iv = self.pp.Intervals([(100, 300)], units="ms", label="lines")
        mark, = self.Plots(d).marks(iv)
        self.assertEqual((mark.name, mark.panel), ("lines", None))
        np.testing.assert_allclose(mark.spans, [(0.1, 0.3)])
        for eyes, n in ((None, 1), ("left", 1), ("right", 0)):
            self.assertEqual(len(self.Plots(d, eyes).marks(layer)[0].spans), n)
        mark, = self.Plots(np.zeros(5)).marks({"m": np.arange(5) == 2})
        self.assertEqual((mark.name, mark.spans), ("m", [(2, 3)]))
        with self.assertRaisesRegex(ValueError, "unknown layer"):
            self.Plots(d).marks("nothing")
        self.assertEqual(self.Plots(d).marks(None), [])

    def test_overlay(self):
        line = np.full(20, 5.)
        lines = {"left_pupil": line, "right_pupil": line}
        both = [("left_pupil", "pupil", "left_pupil"), ("right_pupil", "pupil", "right_pupil")]
        self.assertEqual(self.where(self.Plots(self.d).overlay(lines)), both)
        self.assertEqual(self.where(self.Plots(self.d, "left").overlay(lines)), both[:1])
        out = self.Plots(self.d, "left", ["pupil", "x"]).overlay([self.d, {"target": line}])
        self.assertCountEqual(self.where(out), [
            ("d left", "pupil", "left_pupil"), ("d left", "x", "left_x"),
            ("target", "pupil", None)])
        # lines of the pupil do not belong on the gaze
        with self.assertRaisesRegex(ValueError, "only left_pupil, right_pupil; shown: left_x"):
            self.Plots(self.d, variables="x").overlay(lines)
        self.assertEqual(self.Plots(self.d, variables="x").overlay({}), [])
        with self.assertRaisesRegex(ValueError, "samples"):
            self.Plots(self.d).overlay({"target": np.ones(3)})
        with self.assertRaisesRegex(TypeError, "EyeData"):
            self.Plots(np.zeros(5)).overlay({"target": np.ones(5)})


class TestOverlayEyeData(unittest.TestCase):
    """overlay=: other EyeData objects on the plots of the same variables"""

    @classmethod
    def setUpClass(cls):
        import pypillometry as pp
        cls.pp = pp
        cls.d = pp.get_example_data("rlmw_002_short").pupil.blinks_detect()
        cls.k = cls.d.pupil.blinks_interpolate(method="kalman", inplace=False)
        cls.k.name = "kalman"

    def test_lines_per_eye_and_variable(self):
        from pypillometry.viewer import _overlays_from_eyedata
        res = _overlays_from_eyedata(self.k, self.d.tx)
        self.assertEqual(set(res), {"pupil", "x", "y"})
        self.assertEqual(set(res["pupil"]), {"kalman left", "kalman right"})
        np.testing.assert_array_equal(res["pupil"]["kalman left"], self.k.data["left_pupil"])
        # only the given eyes; the same name twice is numbered
        res = _overlays_from_eyedata([self.k, self.k], self.d.tx, eyes="left")
        self.assertEqual(set(res["pupil"]), {"kalman left", "kalman (2) left"})

    def test_other_time_axis(self):
        from pypillometry.viewer import _overlays_from_eyedata, _on_time_axis
        # cropped: NaN outside, the same values inside
        c = self.k.crop(0, 10, units="sec", inplace=False)
        res = _overlays_from_eyedata(c, self.d.tx)["pupil"]["kalman left"]
        self.assertEqual(len(res), len(self.d.tx))
        inside = (self.d.tx >= c.tx[0]) & (self.d.tx <= c.tx[-1])
        self.assertTrue(np.isnan(res[~inside]).all())
        np.testing.assert_allclose(res[inside], c.data["left_pupil"])
        # other sampling rate: linear interpolation, gaps not bridged
        tx_from = np.arange(0, 100, 10.)
        v = np.arange(10.)
        v[5] = np.nan
        out = _on_time_axis(tx_from, v, np.array([5., 15., 45., 55., 95.]))
        np.testing.assert_array_equal(out[:2], [0.5, 1.5])
        self.assertTrue(np.isnan(out[2:]).all())

    def test_errors(self):
        from pypillometry.viewer import _overlays_from_eyedata
        with self.assertRaisesRegex(TypeError, "EyeData"):
            _overlays_from_eyedata(np.zeros(10), np.arange(10.))
        # checked before the viewer opens
        with self.assertRaisesRegex(TypeError, "overlay_pupil must be a dict"):
            self.pp.view(self.d, overlay_pupil=self.k)
        with self.assertRaisesRegex(TypeError, "only be used when viewing an EyeData"):
            self.pp.view(np.zeros(10), overlay=self.k)


class TestAuxVariables(unittest.TestCase):
    """variables=: names not of the eyes are looked up in aux"""

    def setUp(self):
        import pypillometry as pp
        n = 20
        self.d = pp.EyeData(left_pupil=np.ones(n), right_pupil=np.ones(n),
                            sampling_rate=10, name="d",
                            aux={"left_distance": np.arange(n), "right_distance": np.ones(n),
                                 "env_temp": np.zeros(n)})

    def test_split(self):
        from pypillometry.viewer import _aux_variables
        keep, plots = _aux_variables(self.d, ["pupil", "distance", "env_temp"])
        self.assertEqual(keep, ["pupil"])
        self.assertEqual(list(plots), ["distance", "env_temp"])
        self.assertEqual(list(plots["distance"]), ["left_distance", "right_distance"])
        np.testing.assert_array_equal(plots["distance"]["left_distance"], np.arange(20))
        self.assertEqual(list(plots["env_temp"]), ["env_temp"])
        # a single string; prefix match
        self.assertEqual(_aux_variables(self.d, "env")[1]["env"].keys(), {"env_temp"})

    def test_eyes(self):
        from pypillometry.viewer import _aux_variables
        _, plots = _aux_variables(self.d, ["distance", "env_temp"], eyes=["left"])
        self.assertEqual(list(plots["distance"]), ["left_distance"])
        self.assertIn("env_temp", plots)

    def test_unknown_warns(self):
        from loguru import logger
        from pypillometry.viewer import _aux_variables
        messages = []
        sink = logger.add(messages.append, level="WARNING")
        try:
            keep, plots = _aux_variables(self.d, ["pupil", "camdist"])
        finally:
            logger.remove(sink)
        self.assertEqual((keep, plots), (["pupil"], {}))
        self.assertTrue(any("'camdist'" in m and "left_distance" in m for m in messages))


class TestQtBinding(unittest.TestCase):
    """the Qt binding: the imported one, or the first installed one"""

    def setUp(self):
        from pypillometry.viewer import _qt
        self.q = _qt
        self.saved = _qt._binding

    def tearDown(self):
        self.q._binding = self.saved

    def test_installed(self):
        self.q._binding = None
        name = self.q.binding()
        self.assertIn(name, self.q._BINDINGS)
        self.assertTrue(hasattr(self.q.qt("QtWidgets"), "QApplication"))

    def test_none_installed(self):
        from unittest import mock
        self.q._binding = None
        missing = lambda name: (_ for _ in ()).throw(
            ModuleNotFoundError(f"No module named {name.split('.')[0]!r}",
                                name=name.split(".")[0]))
        with mock.patch("importlib.import_module", side_effect=missing):
            with self.assertRaisesRegex(ImportError, "install one of") as cm:
                self.q.binding()
        self.assertNotIn("cannot be loaded", str(cm.exception))

    def test_installed_but_not_loadable(self):
        # e.g. a system library of Qt is missing: the reason is in the message
        from unittest import mock

        def load(name):
            if name.startswith("PySide6"):
                raise ImportError("libEGL.so.1: cannot open shared object file")
            raise ModuleNotFoundError(f"No module named {name.split('.')[0]!r}",
                                      name=name.split(".")[0])
        self.q._binding = None
        with mock.patch("importlib.import_module", side_effect=load):
            with self.assertRaisesRegex(ImportError, "PySide6: libEGL.so.1"):
                self.q.binding()
class TestTweakBlinkInterpolation(unittest.TestCase):
    """pp.tweak_blink_interpolation(), with tweak() replaced (no window)"""

    @classmethod
    def setUpClass(cls):
        import pypillometry as pp
        cls.pp = pp
        cls.d = pp.get_example_data("rlmw_002_short").pupil.blinks_detect()

    def run_tweak(self, **kw):
        import pypillometry.viewer as V
        calls = {}

        def fake(data, func, params, variables=None, eyes=None, auto_update=True):
            calls.update(data=data, params=dict(params), shown=(eyes, variables),
                         auto_update=auto_update, result=func(data, **params))
            out = dict(params)
            out["margin_after"] = params["margin_after"] + 10
            return out
        orig = V.tweak
        V.tweak = fake
        try:
            res = self.pp.tweak_blink_interpolation(self.d, **kw)
        finally:
            V.tweak = orig
        return res, calls

    def test_mahot(self):
        res, calls = self.run_tweak(seed=1)
        self.assertFalse(calls["auto_update"])
        self.assertEqual(calls["shown"], ("left", "pupil"))
        self.assertEqual(set(calls["params"]), {"winsize", "rate_onset", "rate_offset",
                                                "margin_before", "margin_after",
                                                "blinkwindow", "max_duration"})
        # 30 s around a blink
        part = calls["data"]
        self.assertAlmostEqual((part.tx[-1] - part.tx[0]) / 1000, 30, delta=0.1)
        self.assertTrue(len(part.get_blinks("left", "pupil")["left_pupil"]) > 0)
        self.assertTrue(calls["result"].data.get_layer("left_pupil", "interpolated").any())
        self.assertEqual(res["method"], "mahot")
        self.assertEqual(res["margin"], (10.0, 40.0))
        self.assertEqual(res["interp_type"], "cubic")
        # usable as arguments
        self.d.pupil.blinks_interpolate(eyes="left", inplace=False, **res)

    def test_kalman_from_pars_and_interval(self):
        pars = dict(method="kalman", margin=(80, 200))
        res, calls = self.run_tweak(pars=pars, eye="right", interval=(10, 20))
        self.assertEqual(set(calls["params"]), {"margin_before", "margin_after", "blinkwindow"})
        self.assertEqual(calls["shown"], ("right", "pupil"))
        part = calls["data"]
        self.assertAlmostEqual((part.tx[-1] - part.tx[0]) / 1000, 10, delta=0.1)
        self.assertEqual(res, dict(method="kalman", optimize=False, margin=(80.0, 210.0),
                                   blinkwindow=500.0))

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "unknown parameter"):
            self.run_tweak(pars=dict(method="kalman", rate_onset=5))
        with self.assertRaisesRegex(ValueError, "robust SD"):
            self.run_tweak(pars=dict(rate_onset="5%"))
        with self.assertRaisesRegex(ValueError, "detect the blinks"):
            self.pp.tweak_blink_interpolation(self.pp.get_example_data("rlmw_002_short"))


class TestLayerPanel(unittest.TestCase):
    """the layer panel of the viewer (show_layers), without a window"""

    def test_lane_colors(self):
        from pypillometry.viewer.visuals import layer_lane_colors
        pal = ["a", "b", "c", "d"]
        # one variable: by eye, as the lines
        self.assertEqual(layer_lane_colors(["left_pupil", "right_pupil"], pal),
                         {"left_pupil": "a", "right_pupil": "b"})
        # several variables: one color per channel
        self.assertEqual(list(layer_lane_colors(["left_pupil", "left_x", "right_x"],
                                                pal).values()), ["a", "b", "c"])

    def test_short_labels(self):
        from pypillometry.viewer.canvas import _short_label
        from pypillometry.plot._layers import LayerRow
        self.assertEqual(_short_label(LayerRow('unusable, "default"', "policy", "k")),
                         'policy "default"')
        self.assertEqual(_short_label(LayerRow("blink", "layer", "r")), "blink")

    def test_lanes_mesh(self):
        from vispy import scene
        import pypillometry as pp
        from pypillometry.plot._layers import layer_rows
        from pypillometry.viewer.visuals import LayerLanes
        d = pp.EyeData(left_pupil=np.ones(100), right_pupil=np.ones(100), sampling_rate=10)
        d.mask_intervals(pp.Intervals([(10, 20), (50, 60)], "samples"), eyes="left")
        d.exclude_intervals(pp.Intervals([(70, 80)], "samples"))
        keys = ["left_pupil", "right_pupil"]
        rows = layer_rows(d, keys, policies="default")
        self.assertEqual([r.label for r in rows], ["user", "excluded", 'unusable, "default"'])
        vb = scene.ViewBox()
        lanes = LayerLanes(vb, d.tx / 1000., rows, keys, {k: "red" for k in keys})
        # user: 2 bars, excluded: 1, default: 3 (left) + 1 (right) bars
        self.assertEqual(len(lanes.mesh.mesh_data.get_faces()), 2 * (2 + 1 + 4))
        self.assertIsNotNone(lanes.separator)
        lanes.set_visible(False)
        self.assertFalse(lanes.mesh.visible)

    def test_errors_before_window(self):
        import pypillometry as pp
        with self.assertRaises(TypeError):
            pp.view(np.ones(10), show_layers=True)
        d = pp.EyeData(left_pupil=np.ones(10), sampling_rate=10)
        with self.assertRaises(TypeError):
            pp.view(d, show_layers=True, layers_kw=dict(nope=1))


class TestDetectModalities(unittest.TestCase):
    """variables of the eyes other than pupil, x and y are shown when asked for"""

    def detect(self, variables, eyes=("left", "right")):
        from types import SimpleNamespace
        import pypillometry as pp
        from pypillometry.viewer.canvas import ViewerCanvas
        d = pp.EyeData(left_pupil=np.ones(10), right_pupil=np.ones(10),
                       left_x=np.ones(10), left_y=np.ones(10), sampling_rate=10)
        d["left_pupilsmooth"] = np.ones(10)
        d["right_pupilsmooth"] = np.ones(10)
        d["left_pupil_lp"] = np.ones(10)
        canvas = SimpleNamespace(STANDARD_VARIABLES=ViewerCanvas.STANDARD_VARIABLES,
                                 variables_filter=variables, eyes_filter=list(eyes),
                                 eyedata=d)
        return ViewerCanvas._detect_modalities(canvas)

    def test_default_standard_variables(self):
        self.assertEqual(self.detect(None),
                         {"pupil": ["left_pupil", "right_pupil"], "x": ["left_x"],
                          "y": ["left_y"]})

    def test_other_variables(self):
        got = self.detect(["pupil", "pupilsmooth", "pupil_lp"])
        self.assertEqual(got["pupilsmooth"], ["left_pupilsmooth", "right_pupilsmooth"])
        self.assertEqual(got["pupil_lp"], ["left_pupil_lp"])
        self.assertEqual(list(got)[:3], ["pupil", "x", "y"])  # standard ones first
        self.assertEqual(self.detect(["pupilsmooth"], eyes=["right"])["pupilsmooth"],
                         ["right_pupilsmooth"])

    def test_view_keeps_other_variables(self):
        """view() passes other variables of the eyes on (not to aux)"""
        import pypillometry as pp
        from pypillometry.viewer import _aux_variables
        d = pp.EyeData(left_pupil=np.ones(10), sampling_rate=10)
        d["left_pupilsmooth"] = np.ones(10)
        self.assertEqual(_aux_variables(d, ["pupil", "pupilsmooth"]),
                         (["pupil", "pupilsmooth"], {}))


class TestOverlayDict(unittest.TestCase):
    """overlay= with dicts of arrays and EyeData with other variables"""

    def test_panel_of_key(self):
        from pypillometry.viewer import _overlay_panel
        eyes = ["left", "right"]
        three = ["pupil", "x", "pupilsmooth"]
        cases = {"pupil": "pupil", "x": "x", "pupilsmooth": "pupilsmooth",
                 "left_pupilsmooth": "pupilsmooth", "right_x": "x",
                 "left": "pupil", "smoothed": "pupil", "left_other": "pupil"}
        for key, panel in cases.items():
            with self.subTest(key):
                self.assertEqual(_overlay_panel(key, three, eyes), panel)
        # variables without a plot of their own go to the pupil plot
        self.assertEqual(_overlay_panel("pupilsmooth", ["pupil", "x"], eyes), "pupil")
        self.assertEqual(_overlay_panel("left_pupilsmooth", ["pupil"], eyes), "pupil")
        # an eye with only one plot: that plot
        self.assertEqual(_overlay_panel("left", ["pupilsmooth"], eyes), "pupilsmooth")
        # no pupil plot and several plots: nowhere
        self.assertIsNone(_overlay_panel("other", ["x", "y"], eyes))
        self.assertEqual(_overlay_panel("left_y", ["x", "y"], eyes), "y")

    def test_split(self):
        import pypillometry as pp
        from pypillometry.viewer import _split_overlay
        d = pp.EyeData(left_pupil=np.ones(10), sampling_rate=10, name="other")
        d["left_pupilsmooth"] = np.zeros(10)
        a = np.arange(10.)
        from_data, arrays = _split_overlay([d, {"left": a, "pupilsmooth": list(a)}], d.tx)
        self.assertEqual(set(from_data), {"pupil", "pupilsmooth"})
        self.assertEqual(list(from_data["pupilsmooth"]), ["other left"])
        self.assertEqual(list(arrays), ["left", "pupilsmooth"])
        np.testing.assert_array_equal(arrays["pupilsmooth"], a)
        masked = np.ma.masked_array(a, mask=a > 7)
        _, arrays = _split_overlay({"x": masked}, d.tx)
        self.assertTrue(np.isnan(arrays["x"][8:]).all())
        with self.assertRaises(ValueError):
            _split_overlay({"left": np.ones(9)}, d.tx)
        with self.assertRaises(TypeError):
            _split_overlay([np.ones(10)], d.tx)

    def test_place_on_canvas(self):
        """the arrays go into the overlays of their plots"""
        from types import SimpleNamespace
        import pypillometry as pp
        from pypillometry.viewer.canvas import ViewerCanvas
        d = pp.EyeData(left_pupil=np.ones(10), right_pupil=np.ones(10), sampling_rate=10)
        canvas = SimpleNamespace(available_modalities={"pupil": ["left_pupil"]},
                                 eyedata=d, overlays={"pupil": {"a": 1}})
        ViewerCanvas._place_overlay_arrays(canvas, {"left": 2, "pupilsmooth": 3})
        self.assertEqual(canvas.overlays, {"pupil": {"a": 1, "left": 2, "pupilsmooth": 3}})


class TestUnionMask(unittest.TestCase):
    """the orange shading of a row: the union of the masks of its channels"""

    def test_union(self):
        from pypillometry.viewer.canvas import _union_mask
        left = np.array([1, 1, 0, 0, 0], dtype=bool)
        right = np.array([0, 0, 0, 1, 0], dtype=bool)
        np.testing.assert_array_equal(_union_mask([left, right]), [1, 1, 0, 1, 0])
        # only the second channel masked: still shaded
        np.testing.assert_array_equal(_union_mask([None, right]), right)
        self.assertIsNone(_union_mask([None, np.zeros(5, dtype=bool)]))
        self.assertFalse(left[3])                     # inputs unchanged

    def test_arrays(self):
        """data arrays (arrays, extra_plots): with and without a mask"""
        from pypillometry.viewer.canvas import _union_mask_of
        left, right = np.zeros((2, 5), dtype=bool)
        left[:2] = right[3] = True
        arrs = [np.ma.MaskedArray(np.arange(5.)),
                np.ma.MaskedArray(np.arange(5.), mask=left),
                np.ma.MaskedArray(np.arange(5.), mask=right)]
        np.testing.assert_array_equal(_union_mask_of(arrs), [1, 1, 0, 1, 0])
        # the values of a plain array are not a mask
        np.testing.assert_array_equal(_union_mask_of([np.arange(5.), arrs[2]]), right)
        self.assertIsNone(_union_mask_of([np.arange(5.), arrs[0]]))


class TestColors(unittest.TestCase):
    """colors= of view: the color of each trace by its name"""

    def canvas(self, colors):
        from pypillometry.viewer.canvas import ViewerCanvas
        c = object.__new__(ViewerCanvas)
        c.colors, c.used_color_keys, c.eyes_filter = colors, set(), ["left", "right"]
        return c

    def test_channels(self):
        c = self.canvas({"left": "gray", "left_x": "black"})
        self.assertEqual(c._channel_color("left_x"), "black")
        self.assertEqual(c._channel_color("left_pupil"), "gray")
        self.assertEqual(c._channel_color("right_pupil"), c._get_modality_color("right_pupil"))

    def test_overlays(self):
        from pypillometry.viewer.canvas import OVERLAY_COLORS
        c = self.canvas({"kalman": "red", "smooth": "blue", "mahot right": "green"})
        self.assertEqual(c._overlay_color("kalman left", 0), "red")      # EyeData name
        self.assertEqual(c._overlay_color("mahot right", 0), "green")    # its label
        self.assertEqual(c._overlay_color("smooth", 0), "blue")
        self.assertEqual(c._overlay_color("other", 1), OVERLAY_COLORS[1])

    def test_arrays(self):
        from pypillometry.viewer.canvas import ARRAY_COLORS
        c = self.canvas({"left": "gray", "dist": "yellow", "Signal #2": "black"})
        self.assertEqual(c._array_traces("dist", [1, 2], ["left_distance", "right_distance"]),
                         [("left_distance", "gray"), ("right_distance", "yellow")])
        self.assertEqual(c._array_traces("Signal", [1, 2]),
                         [("Signal #1", ARRAY_COLORS[0]), ("Signal #2", "black")])
        self.assertEqual(c.used_color_keys, {"left", "dist", "Signal #2"})

    def test_check(self):
        from pypillometry.viewer import _check_colors
        self.assertEqual(_check_colors(None), {})
        self.assertEqual(_check_colors({"a": (0.5, 0.5, 0.5)}), {"a": (0.5, 0.5, 0.5)})
        with self.assertRaises(TypeError):
            _check_colors(["red"])
        with self.assertRaises(TypeError):
            _check_colors({1: "red"})
        with self.assertRaises(ValueError):
            _check_colors({"a": "notacolor"})


class TestBands(unittest.TestCase):
    """uncertainty bands in the viewer (show_bands)"""

    def test_band_mesh(self):
        from pypillometry.viewer.visuals import _band_mesh
        t = np.arange(8, dtype=np.float32)
        lo = np.array([0, 1, 2, np.nan, 4, 5, 6, 7], dtype=np.float32)
        hi = lo + 1
        v, f = _band_mesh(t, lo, hi, 1)
        self.assertEqual(v.shape, (16, 2))
        # no faces across the NaN: pairs 0-1, 1-2, 4-5, 5-6, 6-7
        self.assertEqual(len(f), 2 * 5)
        # downsampled: the envelope of each chunk
        v, f = _band_mesh(t, lo, hi, 4)
        np.testing.assert_array_equal(v[:, 1], [0, 3, 4, 8])
        self.assertEqual(len(f), 2)

    def test_lod_band(self):
        from vispy import scene
        from pypillometry.viewer.visuals import LODBand
        t = np.arange(1000, dtype=np.float32)
        band = LODBand(scene.ViewBox(), t, np.zeros(1000), np.ones(1000), "red",
                       lod_factors=(1, 10))
        self.assertEqual(band.current_lod, 10)
        self.assertLess(band.mesh.color.alpha, 0.5)
        band.update_for_view(0, 10)
        self.assertEqual(band.current_lod, 1)
        band.set_visible(False)
        self.assertFalse(band.mesh.visible)

    def test_band_variables_not_shown_alone(self):
        from types import SimpleNamespace
        import pypillometry as pp
        from pypillometry.viewer.canvas import ViewerCanvas
        from pypillometry.plot._bands import without_band_variables
        d = pp.EyeData(left_pupil=np.ones(10), sampling_rate=10)
        for v in ("pupilsmooth", "pupilsmooth_lower", "pupilsmooth_upper"):
            d["left_" + v] = np.ones(10)
        variables = without_band_variables(["pupil", "pupilsmooth", "pupilsmooth_lower",
                                            "pupilsmooth_upper"])
        canvas = SimpleNamespace(STANDARD_VARIABLES=ViewerCanvas.STANDARD_VARIABLES,
                                 variables_filter=variables, eyes_filter=["left"], eyedata=d)
        self.assertEqual(list(ViewerCanvas._detect_modalities(canvas)), ["pupil", "pupilsmooth"])


class TestOverlayBehind(unittest.TestCase):
    """overlay_behind=: overlays drawn behind the data"""

    def test_order(self):
        from types import SimpleNamespace
        from pypillometry.viewer.canvas import ViewerCanvas
        c = SimpleNamespace(overlay_behind={"raw", "k"}, used_behind_keys=set(),
                            eyes_filter=["left", "right"], overlay_lines=[1, 2])
        order = ViewerCanvas._overlay_order.__get__(c)
        self.assertEqual(order("raw left"), 502)        # EyeData name
        self.assertEqual(order("k"), 502)               # label
        self.assertEqual(order("other left"), 2002)     # on top
        self.assertEqual(c.used_behind_keys, {"raw", "k"})


class TestOverlayBands(unittest.TestCase):
    """the bands of overlays: EyeData, dicts of arrays and keys of the data"""

    def canvas(self, overlays=None):
        from types import SimpleNamespace
        import pypillometry as pp
        from pypillometry.viewer.canvas import ViewerCanvas
        d = pp.EyeData(left_pupil=np.ones(10), sampling_rate=10)
        for v in ("pupilsmooth", "pupilsmooth_lower", "pupilsmooth_upper"):
            d["left_" + v] = np.ones(10)
        c = SimpleNamespace(eyedata=d, overlays=overlays or {}, overlay_bands={},
                            available_modalities={"pupil": ["left_pupil"]})
        c._overlay_band = ViewerCanvas._overlay_band.__get__(c)
        c._place_overlay_arrays = ViewerCanvas._place_overlay_arrays.__get__(c)
        return c

    def test_eyedata_overlay(self):
        import pypillometry as pp
        from pypillometry.viewer import _overlays_from_eyedata
        o = pp.EyeData(left_pupil=np.ones(10), sampling_rate=10, name="m")
        o["left_pupil_lower"] = np.zeros(10)
        o["left_pupil_upper"] = 2 * np.ones(10)
        c = self.canvas(_overlays_from_eyedata(o, o.tx))
        lo, hi = c._overlay_band("pupil", "m left", c.overlays["pupil"]["m left"])
        np.testing.assert_array_equal(hi, 2 * np.ones(10))
        self.assertIsNone(c._overlay_band("x", "m left", np.ones(10)))

    def test_dict_overlay(self):
        c = self.canvas()
        c._place_overlay_arrays({"k": np.ones(10), "k_lower": np.zeros(10),
                                 "k_upper": 2 * np.ones(10), "alone_lower": np.ones(10)})
        # the limits are not drawn as lines; a limit without its array is
        self.assertEqual(list(c.overlays["pupil"]), ["k", "alone_lower"])
        self.assertIsNotNone(c._overlay_band("pupil", "k", c.overlays["pupil"]["k"]))
        self.assertIsNone(c._overlay_band("pupil", "alone_lower", np.ones(10)))

    def test_key_of_the_data(self):
        c = self.canvas()
        self.assertIsNotNone(c._overlay_band("pupil", "sm", "left_pupilsmooth"))
        self.assertIsNone(c._overlay_band("pupil", "raw", "left_pupil"))


class TestOverviewBand(unittest.TestCase):
    """the overview band at the bottom of the viewer"""

    def band(self, **kw):
        from vispy import scene
        from pypillometry.viewer.visuals import OverviewBand
        time = np.arange(1000) / 10.
        data = np.ma.masked_array(np.sin(time), mask=time > 90)
        return OverviewBand(scene.ViewBox(), time, [(data, "red")], **kw)

    def test_visuals(self):
        from vispy import scene
        bad = np.zeros(1000, dtype=bool)
        bad[100:200] = bad[500:510] = True
        band = self.band(bad=bad, event_times=[1., 2.], highlight=[(5., 3.)])
        meshes = [c for c in band.viewbox.scene.children if isinstance(c, scene.Mesh)]
        # highlight, bad samples (2 runs) and the view
        self.assertEqual([len(m.mesh_data.get_faces()) for m in meshes], [2, 4, 2])
        self.assertEqual(band.x_range, (0., 99.9))
        line = [c for c in band.viewbox.scene.children
                if isinstance(c, scene.Line) and c.order == 500][0]
        y = line.pos[:, 1]
        lo, hi = band.signal
        self.assertTrue(np.all((y[np.isfinite(y)] >= lo) & (y[np.isfinite(y)] <= hi)))
        # masked samples are not drawn
        self.assertTrue(np.isnan(y[line.pos[:, 0] > 90.05]).all())

    def test_set_view(self):
        band = self.band()
        band.set_view(10., 20.)
        np.testing.assert_allclose(band.view_frame.pos[:, 0], [10, 20, 20, 10, 10])

    def test_constant_and_empty(self):
        from vispy import scene
        from pypillometry.viewer.visuals import OverviewBand
        time = np.arange(10.)
        OverviewBand(scene.ViewBox(), time, [(np.ones(10), "red")])
        OverviewBand(scene.ViewBox(), time, [(np.full(10, np.nan), "red")])
        OverviewBand(scene.ViewBox(), time, [])

    def test_center_view(self):
        """a click centers the view, which stays within the data"""
        from types import SimpleNamespace
        from pypillometry.viewer.canvas import ViewerCanvas
        canvas = SimpleNamespace(_last_x_range=(0., 10.), data_min=0., data_max=100.,
                                 calls=[])
        canvas._apply_x_range = lambda a, b: canvas.calls.append((a, b))
        for x in (50., 2., 99.):
            ViewerCanvas._center_view_on(canvas, x)
        self.assertEqual(canvas.calls, [(45., 55.), (0., 10.), (90., 100.)])

    def test_traces_eyedata(self):
        """first plot: its channels, unusable samples masked"""
        from types import SimpleNamespace
        import pypillometry as pp
        from pypillometry.viewer.canvas import ViewerCanvas
        d = pp.EyeData(left_pupil=np.ones(100), right_pupil=np.ones(100), sampling_rate=10)
        d.mask_intervals(pp.Intervals([(10, 20)], "samples"), eyes="left")
        canvas = SimpleNamespace(mode="eyedata", view_types=["pupil", "x"],
                                 available_modalities={"pupil": ["left_pupil", "right_pupil"]},
                                 eyedata=d, _channel_color=lambda k: k)
        traces, bad = ViewerCanvas._overview_traces(canvas)
        self.assertEqual([c for _, c in traces], ["left_pupil", "right_pupil"])
        self.assertEqual(traces[0][0].mask.sum(), 10)
        self.assertFalse(traces[1][0].mask.any())
        np.testing.assert_array_equal(np.flatnonzero(bad), np.arange(10, 20))

    def test_toggle_key(self):
        from unittest import mock
        from types import SimpleNamespace
        from vispy.util import keys
        from pypillometry.viewer.canvas import ViewerCanvas
        canvas = mock.Mock()
        event = SimpleNamespace(key=keys.Key('V'), text='v', modifiers=[])
        ViewerCanvas.on_key_press(canvas, event)
        self.assertTrue(canvas._toggle_overview.called)

    def test_frame(self):
        """the box follows the size of the frame; the view fills it"""
        from vispy import scene
        from vispy.geometry import Rect
        from pypillometry.viewer.visuals import OverviewFrame
        view = scene.ViewBox()
        frame = OverviewFrame(view, margin=6, padding=6)
        frame.rect = Rect(0, 0, 500, 62)
        self.assertEqual((frame.box.width, frame.box.height), (488, 50))
        self.assertEqual(tuple(view.size), (476, 38))

    def test_mark_lanes(self):
        """one lane per set of marks; the band grows with them"""
        from vispy import scene
        from pypillometry.viewer.visuals import mark_lanes
        self.assertEqual(mark_lanes(2, 10.), [(17., 22.), (10., 15.)])
        h0 = self.band().height
        band = self.band(marks=[("a", [(1., 2.)], "red"), ("b", [], "blue")])
        self.assertEqual(band.height, h0 + 2 * (band.MARK_LANE + band.MARK_GAP))
        self.assertEqual(len(band.lanes), 2)
        meshes = [c for c in band.viewbox.scene.children
                  if isinstance(c, scene.Mesh) and c.order == 250]
        self.assertEqual(len(meshes), 1)


class TestMarks(unittest.TestCase):
    """marks= of view(): checked before the window, then spans on the axis"""

    def setUp(self):
        import pypillometry as pp
        self.d = pp.EyeData(left_pupil=np.ones(100), right_pupil=np.ones(100),
                            sampling_rate=10)
        self.d.mask_intervals(pp.Intervals([(10, 20)], "samples"), eyes="left")
        self.d.mask_intervals(pp.Intervals([(50, 60)], "samples"), eyes="right")
        self.time = self.d.tx / 1000.

    def check(self, marks, mode="eyedata"):
        from pypillometry.viewer import _check_marks
        return _check_marks(marks, mode, self.d, self.time)

    def test_names(self):
        import pypillometry as pp
        self.assertEqual(self.check(None), [])
        self.assertEqual(self.check("user"), [("user", "user")])
        iv = pp.Intervals([(1, 2)], "sec", label="art")
        self.assertEqual(self.check(iv)[0][0], "art")
        self.assertEqual(self.check(np.zeros(100, bool))[0][0], "marks")
        self.assertEqual([n for n, _ in self.check({"a": "user", "b": iv})], ["a", "b"])

    def test_errors(self):
        import pypillometry as pp
        with self.assertRaises(ValueError):
            self.check("nolayer")
        with self.assertRaises(TypeError):
            self.check("user", mode="arrays")
        with self.assertRaises(ValueError):
            self.check(np.zeros(5, bool))
        with self.assertRaises(TypeError):
            self.check(np.zeros(100))
        with self.assertRaises(TypeError):
            self.check(3)
        from pypillometry.viewer import _check_marks
        with self.assertRaises(ValueError):   # time units on a sample axis
            _check_marks(pp.Intervals([(1, 2)], "sec"), "arrays", None,
                         np.arange(100.), sample_index=True)

    def test_spans(self):
        """layer: union of the shown channels; Intervals; boolean array"""
        from types import SimpleNamespace
        import pypillometry as pp
        from pypillometry.viewer.canvas import ViewerCanvas, OVERLAY_COLORS
        bad = np.zeros(100, bool)
        bad[95:] = True
        marks = self.check({"user": "user", "iv": pp.Intervals([(1., 2.)], "sec"),
                            "arr": bad})
        canvas = SimpleNamespace(_marks_spec=marks, time_axis=self.time, units="sec",
                                 sample_index=False, eyedata=self.d,
                                 layer_keys=["left_pupil", "right_pupil"],
                                 _color=lambda keys, default: default)
        out = ViewerCanvas._mark_spans(canvas)
        self.assertEqual([n for n, _, _ in out], ["user", "iv", "arr"])
        np.testing.assert_allclose(out[0][1], [(1., 2.), (5., 6.)])
        np.testing.assert_allclose(out[1][1], [(1., 2.)])
        np.testing.assert_allclose(out[2][1], [(9.5, 10.)])
        self.assertEqual([c for _, _, c in out][1:], OVERLAY_COLORS[:2])
        canvas.layer_keys = ["left_pupil"]
        np.testing.assert_allclose(ViewerCanvas._mark_spans(canvas)[0][1], [(1., 2.)])

    def test_mark_labels(self):
        """names left of the band, next to their lanes"""
        from vispy import scene
        from vispy.geometry import Rect
        from pypillometry.viewer.visuals import OverviewFrame
        view = scene.ViewBox()
        frame = OverviewFrame(view, margin=6, padding=6)
        frame.rect = Rect(0, 0, 500, 92)
        frame.set_labels([("abc", "red", 10.)])
        self.assertEqual(tuple(view.pos), (12 + frame.label_width, 12))
        self.assertEqual(view.size[0], 476 - frame.label_width)
        text, _ = frame.labels[0]
        np.testing.assert_allclose(text.pos[0, :2], (12 + frame.label_width - 4, 12 + 68 - 10))
        frame.set_labels([])
        self.assertEqual(tuple(view.pos), (12, 12))
        self.assertIsNone(text.parent)


class TestMarkKeys(unittest.TestCase):
    """K: active set of marks; N, P: center the next and previous mark"""

    def canvas(self):
        from types import SimpleNamespace
        from pypillometry.viewer.canvas import ViewerCanvas
        c = SimpleNamespace(marks=[("a", [(50., 52.), (10., 12.), (30., 32.)], "red"),
                                   ("b", [], "blue")],
                            active_mark=0, _mark_jump=None, _last_x_range=(0., 10.),
                            data_min=0., data_max=100., _strip_parent=None,
                            _overview_frame=None, update=lambda: None,
                            _current_mark_visuals=[], current=[])
        c._show_current_mark = lambda span, color=None: c.current.append(span)

        def apply(a, b):
            c._last_x_range = (a, b)
        c._apply_x_range = apply
        for name in ("_center_view_on", "_step_mark", "_set_active_mark", "_cycle_marks",
                     "_active_spans", "_go_to_mark"):
            setattr(c, name, getattr(ViewerCanvas, name).__get__(c))
        return c

    def test_step(self):
        c = self.canvas()
        centers = []
        for d in (1, 1, 1, 1, -1, -1, -1):
            c._step_mark(d)
            centers.append(sum(c._last_x_range) / 2)
        self.assertEqual(centers, [11., 31., 51., 51., 31., 11., 11.])
        self.assertEqual(c.current, [(10., 12.), (30., 32.), (50., 52.), (30., 32.), (10., 12.)])

    def test_step_from_the_view(self):
        """after moving the view, from its center"""
        c = self.canvas()
        c._step_mark(1)
        c._last_x_range = (35., 45.)
        c._step_mark(-1)
        self.assertEqual(c._last_x_range, (26., 36.))

    def test_step_at_the_edge(self):
        """a mark near the start can't be centered; the next one follows"""
        c = self.canvas()
        c.marks[0] = ("a", [(1., 2.), (3., 4.), (30., 31.)], "red")
        c._last_x_range = (50., 60.)
        for _ in range(3):
            c._step_mark(-1)
        self.assertEqual((c._last_x_range, c._mark_jump[1]), ((0., 10.), 0))
        c._step_mark(1)   # to the second mark, though the view stays
        self.assertEqual((c._last_x_range, c._mark_jump[1]), ((0., 10.), 1))
        c._step_mark(1)
        self.assertEqual(c._last_x_range, (25.5, 35.5))

    def test_cycle(self):
        c = self.canvas()
        c._step_mark(1)
        c._cycle_marks()
        self.assertEqual((c.active_mark, c._mark_jump), (1, None))
        c._step_mark(1)   # no marks in the set
        self.assertEqual(c._last_x_range, (6., 16.))
        c._cycle_marks()
        self.assertEqual(c.active_mark, 0)

    def test_keys(self):
        from unittest import mock
        from types import SimpleNamespace
        from vispy.util import keys
        from pypillometry.viewer.canvas import ViewerCanvas
        for key, method, args in (("K", "_cycle_marks", ()), ("N", "_step_mark", (1,)),
                                  ("P", "_step_mark", (-1,))):
            canvas = mock.Mock()
            ViewerCanvas.on_key_press(canvas, SimpleNamespace(key=keys.Key(key),
                                                              text=key.lower(), modifiers=[]))
            getattr(canvas, method).assert_called_once_with(*args)


class TestRobustYLim(unittest.TestCase):
    """Y key: y-limits from the local level +- 4 robust SDs"""

    def canvas(self, arrays, time=None):
        from types import SimpleNamespace
        from pypillometry.viewer.canvas import ViewerCanvas
        n = len(arrays[0])
        c = SimpleNamespace(mode="arrays", plot_spec={"a": arrays},
                            time_axis=np.arange(n) / 100. if time is None else time,
                            sample_index=False, _robust_cache={},
                            ROBUST_K=4., ROBUST_SCALES=ViewerCanvas.ROBUST_SCALES,
                            robust_k={},
                            ROBUST_MAX_SAMPLES=ViewerCanvas.ROBUST_MAX_SAMPLES,
                            ROBUST_MIN_SAMPLES=50, ROBUST_PADDING=0.05,
                            _robust_sds=ViewerCanvas._robust_sds)
        for name in ("_panel_arrays", "_robust_stats", "_robust_y_range"):
            setattr(c, name, getattr(ViewerCanvas, name).__get__(c))
        return c

    def test_outliers_ignored(self):
        rng = np.random.default_rng(1)
        x = 100. + rng.normal(0, 1, 20000)
        x[::500] = -1000.         # spikes
        c = self.canvas([x])
        lo, hi = c._robust_y_range("a", 0, 20000)
        # 4 SDs down; up: the maximum (less than 4 SDs); 5% padding
        top = x.max()
        self.assertAlmostEqual(lo, 96. - 0.05 * (top - 96.), delta=0.6)
        self.assertAlmostEqual(hi, top + 0.05 * (top - 96.), delta=0.6)
        self.assertEqual(len(c._robust_cache), 1)   # cached

    def test_follows_view(self):
        """level and SDs of the view: a slow trend is not noise; the
        result is cached for the last view"""
        rng = np.random.default_rng(4)
        x = np.linspace(0., 1000., 100000) + rng.normal(0, 1, 100000)
        x[::200] -= 500.            # blinks
        c = self.canvas([x])
        lo, hi = c._robust_y_range("a", 50000, 51000)    # trend 500-510 there
        self.assertGreater(lo, 490.)
        self.assertLess(hi, 520.)
        key = ("a", 0)
        self.assertEqual(c._robust_cache[key][0], (50000, 51000))
        self.assertEqual(len(c._robust_cache[key][1][0]), 1000)
        c._robust_y_range("a", 0, 100000)    # every 20th sample
        self.assertEqual(len(c._robust_cache[key][1][0]), 5000)

    def test_asymmetric(self):
        """one-sided artifacts widen only their side"""
        rng = np.random.default_rng(2)
        x = 100. + rng.normal(0, 1, 20000)
        x[::4] -= np.abs(rng.normal(0, 10, 5000))   # downward noise
        x[0], x[1] = -1000., 1000.                  # far outside
        sd_down, sd_up = self.canvas([x])._robust_sds(x - np.median(x))
        self.assertGreater(sd_down, 1.3 * sd_up)
        lo, hi = self.canvas([x])._robust_y_range("a", 0, 20000)
        self.assertLess(100. - lo, 1000.)
        self.assertGreater(100. - lo, 1.5 * (hi - 100.))

    def test_clipped_to_data(self):
        """not beyond the minimum and maximum in the view"""
        x = np.random.default_rng(3).normal(0, 1, 20000)
        lo, hi = self.canvas([x])._robust_y_range("a", 0, 100)   # +- 4 SD beyond the data
        mn, mx = x[:100].min(), x[:100].max()
        self.assertAlmostEqual(lo, mn - 0.05 * (mx - mn))
        self.assertAlmostEqual(hi, mx + 0.05 * (mx - mn))

    def test_masked_and_union(self):
        """masked samples are not used; the range covers all arrays"""
        x = np.ma.masked_array(np.full(1000, 5.), mask=np.zeros(1000, bool))
        x.data[:100] = 1e6
        x.mask[:100] = True
        y = np.full(1000, 10.)
        c = self.canvas([x, y])
        lo, hi = c._robust_y_range("a", 0, 1000)
        self.assertEqual((lo, hi), (4.75, 10.25))

    def test_no_data(self):
        c = self.canvas([np.full(100, np.nan)])
        self.assertIsNone(c._robust_y_range("a", 0, 100))
        c = self.canvas([np.ones(100)])
        self.assertEqual(c._robust_y_range("a", 0, 100), (0.5, 1.5))

    def test_eyedata_policy(self):
        """channels: the samples unusable under the default policy are
        left out; overlays count too"""
        from types import SimpleNamespace
        import pypillometry as pp
        from pypillometry.viewer.canvas import ViewerCanvas
        x = np.full(1000, 5.)
        x[100:200] = 1e6
        d = pp.EyeData(left_pupil=x, sampling_rate=100)
        d.mask_intervals(pp.Intervals([(100, 200)], "samples"), eyes="left")
        c = SimpleNamespace(mode="eyedata", eyedata=d, time_axis=d.tx / 1000., units="sec",
                            available_modalities={"pupil": ["left_pupil"]},
                            overlays={"pupil": {"o": np.full(1000, 7.)}})
        arrays = ViewerCanvas._panel_arrays(c, "pupil")
        self.assertEqual([k for k, _, _ in arrays], ["left_pupil", ("pupil", "overlay", "o")])
        self.assertFalse(arrays[0][2][100:200].any())
        self.assertTrue(arrays[0][2][:100].all())

    def test_key(self):
        from unittest import mock
        from types import SimpleNamespace
        from vispy.util import keys
        from pypillometry.viewer.canvas import ViewerCanvas
        canvas = mock.Mock()
        ViewerCanvas.on_key_press(canvas, SimpleNamespace(key=keys.Key("Y"), text="y",
                                                          modifiers=[]))
        canvas._toggle_ylim.assert_called_once_with()

    def test_k_per_plot(self):
        """Shift+Up/Down: k of the plot under the mouse, within 1-20; a
        range set by hand is dropped"""
        from types import SimpleNamespace
        from pypillometry.viewer.canvas import ViewerCanvas
        x = np.random.default_rng(5).normal(0, 1, 2000)
        c = self.canvas([x])
        c.view_types, c.viewboxes = ["a", "layers"], [SimpleNamespace(camera=None)] * 2
        c.manual_y_ranges = {0: (0, 1)}
        c._last_x_range = (0., 19.99)
        c.ROBUST_K_RANGE = ViewerCanvas.ROBUST_K_RANGE
        ranges = []
        c._safe_set_camera_range = lambda cam, a, b, lo, hi: ranges.append((lo, hi))
        c._get_y_range = lambda v, a, b: c._robust_y_range(v, 0, 2000)
        c.update = lambda: None
        ViewerCanvas._scale_robust_k(c, 0, 0.8)
        self.assertEqual(c.robust_k, {"a": 3.2})
        self.assertEqual(c.manual_y_ranges, {})
        for _ in range(20):
            ViewerCanvas._scale_robust_k(c, 0, 0.8)
        self.assertEqual(c.robust_k["a"], 1.)
        for _ in range(30):
            ViewerCanvas._scale_robust_k(c, 0, 1.25)
        self.assertEqual(c.robust_k["a"], 20.)
        ViewerCanvas._scale_robust_k(c, 1, 0.8)     # not the layer panel
        ViewerCanvas._scale_robust_k(c, None, 0.8)
        self.assertEqual(list(c.robust_k), ["a"])
        self.assertEqual(len(ranges), 1 + 20 + 30)
        self.assertGreater(ranges[-1][1] - ranges[-1][0], ranges[1][1] - ranges[1][0])

    def test_shift_keys(self):
        """robust: Shift+Up/Down change k; else they zoom"""
        from unittest import mock
        from types import SimpleNamespace
        from vispy.util import keys
        from pypillometry.viewer.canvas import ViewerCanvas
        for robust in (True, False):
            for key, factor in ((keys.UP, 0.8), (keys.DOWN, 1.25)):
                canvas = mock.Mock(ylim_robust=robust)
                canvas._get_viewbox_idx_at_mouse.return_value = 1
                ViewerCanvas.on_key_press(canvas, SimpleNamespace(key=key, text="",
                                                                  modifiers=["Shift"]))
                called = canvas._scale_robust_k if robust else canvas._zoom_y_axis
                called.assert_called_once_with(1, factor)


class TestCurrentMark(unittest.TestCase):
    def test_visuals(self):
        """area and lines in each plot, a frame in the strip; removed again"""
        from types import SimpleNamespace
        from vispy import scene
        from pypillometry.viewer.canvas import ViewerCanvas
        vbs = [scene.ViewBox(), scene.ViewBox()]
        strip = scene.ViewBox()
        c = SimpleNamespace(viewboxes=vbs, _current_mark_visuals=[], active_mark=0,
                            _marks_view=(strip, 20.), _mark_strip_lanes=[(3., 7.)],
                            update=lambda: None)
        before = [len(v.scene.children) for v in vbs + [strip]]
        ViewerCanvas._show_current_mark(c, (1., 2.), "red")
        self.assertEqual(len(c._current_mark_visuals), 5)
        self.assertEqual([len(v.scene.children) for v in vbs + [strip]],
                         [b + 2 for b in before[:2]] + [before[2] + 1])
        ViewerCanvas._show_current_mark(c, None)
        self.assertEqual(c._current_mark_visuals, [])
        self.assertEqual([len(v.scene.children) for v in vbs + [strip]], before)
