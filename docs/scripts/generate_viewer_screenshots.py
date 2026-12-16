#!/usr/bin/env python
"""Generate the screenshots of pp.view() and pp.tweak() in the docs.

Each function below opens the example of the docs that its image belongs to
(with the Qt binding the viewer uses); the window is captured and closed as
soon as it is shown. This needs a display (on Linux X11 or XWayland).

Usage:
    python generate_viewer_screenshots.py [name ...]

The screenshots (all, or only those named, e.g. ``viewer_arrays``) are saved
in docs/images/ as ``screenshot_<name>.png`` (files with this prefix get a window
frame, see docs/_static/custom.css).
"""

import os
import sys

docs_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(docs_dir))

# the same pixels on every desktop: no scaling (Wayland scales the windows)
if sys.platform.startswith("linux"):
    os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"

import numpy as np
from imageio import imwrite

import pypillometry as pp
from pypillometry.viewer import _qt

OUTPUT_DIR = os.path.join(docs_dir, 'images')

# Other file names. The README links to this one on master, also that of
# released versions (PyPI): do not rename it. In the docs, it gets its frame by
# the class pp-window.
FILES = {"viewer_eyedata": "viewer_eyedata.png"}


def capture(name, size, x_range, show, *args, **kwargs):
    """Call `show` (``pp.view`` or ``pp.tweak``), save its window as
    ``screenshot_<name>.png`` and close it.

    Parameters
    ----------
    name : str
        name of the image
    size : tuple of int
        width and height of the window (pixels)
    x_range : tuple of float or None
        visible part of the x-axis (None: as the window opens)
    show : callable
        called with `args` and `kwargs`; blocks until the window is closed
    """
    QtCore = _qt.qt("QtCore")
    QApplication, QWidget = (getattr(_qt.qt("QtWidgets"), w) for w in ("QApplication", "QWidget"))
    app = QApplication.instance() or QApplication([])
    errors = []

    Type = QtCore.QEvent.Type
    user_input = (Type.KeyPress, Type.KeyRelease, Type.ShortcutOverride, Type.Wheel,
                  Type.MouseButtonPress, Type.MouseButtonRelease,
                  Type.MouseButtonDblClick, Type.MouseMove)

    class Filter(QtCore.QObject):
        """Gives the window its size before it is shown, without the window
        manager (which may tile it), and ignores the keyboard and mouse."""
        def eventFilter(self, obj, event) -> bool:
            if event.type() in user_input:
                return True
            if event.type() == Type.Polish and obj.isWidgetType() and obj.isWindow():
                obj.setWindowFlag(QtCore.Qt.WindowType.X11BypassWindowManagerHint)
                obj.setFixedSize(*size)
            return False

    def shoot():
        # only in the event loop of the window (not while it is being set up)
        if QtCore.QThread.currentThread().loopLevel() < 1:
            return
        timer.stop()
        window = next(w for w in app.topLevelWidgets() if w.isVisible())
        try:
            settle(app)
            canvas = next(w for w in [window] + window.findChildren(QWidget)
                          if hasattr(w, "_vispy_canvas"))._vispy_canvas
            if x_range is not None:
                canvas._set_view_range(*x_range)
                settle(app)
            fname = os.path.join(OUTPUT_DIR, FILES.get(name, f"screenshot_{name}.png"))
            imwrite(fname, picture(window, canvas, size))
            print(f"Saved: {fname}")
        except Exception as e:
            errors.append(e)
        finally:
            window.close()

    event_filter = Filter()
    app.installEventFilter(event_filter)
    timer = QtCore.QTimer()
    timer.timeout.connect(shoot)
    timer.start(200)
    show(*args, **kwargs)
    app.removeEventFilter(event_filter)
    if errors:
        raise errors[0]


def picture(window, canvas, size):
    """The contents of `window` as an RGB array: the plots drawn by vispy
    (Qt does not grab OpenGL reliably), with the other widgets around them."""
    plots = canvas.render()[..., :3]
    if canvas.native is window:
        return plots
    QtGui, QtCore = _qt.qt("QtGui"), _qt.qt("QtCore")
    image = QtGui.QImage(*size, QtGui.QImage.Format.Format_RGB888)
    image.fill(window.palette().window().color())
    painter = QtGui.QPainter(image)
    for child in window.centralWidget().children():
        if child.isWidgetType() and child is not canvas.native:
            child.render(painter, child.mapTo(window, QtCore.QPoint(0, 0)))
    painter.end()
    out = np.array(image.constBits(), dtype=np.uint8)
    out = out.reshape(size[1], image.bytesPerLine())[:, :3 * size[0]]
    out = out.reshape(size[1], size[0], 3).copy()
    pos = canvas.native.mapTo(window, QtCore.QPoint(0, 0))
    h, w = plots.shape[:2]
    out[pos.y():pos.y() + h, pos.x():pos.x() + w] = plots
    return out


def settle(app, n=10):
    """Let Qt lay out and draw the window."""
    QThread = _qt.qt("QtCore").QThread
    for _ in range(n):
        app.processEvents()
        QThread.msleep(20)


VIEW, TWEAK = (1400, 800), (1400, 600)
PART = (6., 16.)    # sec, some blinks of the example recording


def example():
    return pp.get_example_data("rlmw_002_short")


# docs/user_guide/viewer.rst

def viewer_eyedata(name):
    d = example()
    d.pupil.blinks_detect()
    capture(name, VIEW, (9.5, 14.5), pp.view, d)


def viewer_arrays(name):
    np.random.seed(42)
    t = np.linspace(0, 10, 1000)
    signal_a = np.sin(2 * np.pi * 0.5 * t) + np.random.randn(1000) * 0.1
    signal_b = np.cos(2 * np.pi * 0.3 * t) + np.random.randn(1000) * 0.1
    capture(name, VIEW, None, pp.view, {"Signal A": signal_a, "Signal B": signal_b}, time=t)


def viewer_pupil_only(name):
    capture(name, VIEW, PART, pp.view, example(), variables=["pupil"])


def viewer_overlay(name):
    d = example()
    smoothed = d | pp.pupil.lowpass_filter(cutoff=2)
    capture(name, VIEW, PART, pp.view, d, variables=["pupil"],
            overlay_pupil={"smoothed": smoothed["left_pupil"]})


def viewer_extra_plots(name):
    d = example()
    velocity = np.gradient(np.array(d["left_pupil"]))
    capture(name, VIEW, PART, pp.view, d, variables=["pupil"],
            extra_plots={"velocity": velocity})


def viewer_highlight(name):
    d = example()
    blinks = d.pupil.blinks_detect(eyes="left").get_blinks("left", "pupil")["left_pupil"]
    capture(name, VIEW, PART, pp.view, d, variables=["pupil"], highlight=blinks)


# docs/getting_started/cli.rst

def pypilview(name):
    d = example()
    d.pupil.blinks_detect()
    capture(name, (1400, 700), PART, pp.view, d, variables=["pupil", "x"])


# docs/user_guide/tweak.rst

def tweak_basic(name):
    np.random.seed(42)
    t = np.linspace(0, 10, 1000)
    signal = np.sin(2 * np.pi * 0.5 * t) + np.random.randn(1000) * 0.3

    def smooth(data, window_size=20):
        kernel = np.ones(int(window_size)) / int(window_size)
        return np.convolve(data, kernel, mode='same')

    capture(name, TWEAK, None, pp.tweak, signal, smooth, {'window_size': 20}, time=t)


def tweak_eyedata(name):
    def lowpass(data, cutoff=4.0):
        return data | pp.pupil.lowpass_filter(cutoff=cutoff)

    capture(name, TWEAK, PART, pp.tweak, example(), lowpass, {'cutoff': 4.0},
            variable='left_pupil')


def tweak_intervals(name):
    def detect_blinks(data, rate=0.1, z=4.0):
        d = data.pupil.blinks_detect(flank_rate=f"{rate}%/ms", z=z, inplace=False)
        return d.get_blinks("left", "pupil")["left_pupil"]

    capture(name, TWEAK, PART, pp.tweak, example(), detect_blinks,
            {'rate': 0.1, 'z': 4.0}, variable='left_pupil')


SCREENSHOTS = {f.__name__: f for f in (
    viewer_eyedata, viewer_arrays, viewer_pupil_only, viewer_overlay,
    viewer_extra_plots, viewer_highlight, pypilview,
    tweak_basic, tweak_eyedata, tweak_intervals)}


def main(names):
    unknown = [n for n in names if n not in SCREENSHOTS]
    if unknown:
        sys.exit(f"unknown: {', '.join(unknown)}; possible: {', '.join(SCREENSHOTS)}")
    for name in names or SCREENSHOTS:
        SCREENSHOTS[name](name)


if __name__ == '__main__':
    main(sys.argv[1:])
