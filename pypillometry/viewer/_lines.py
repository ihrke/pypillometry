"""Reference lines in the viewer (:class:`._reference.ReferenceLine`):
showing, drawing and deleting them."""

from typing import TYPE_CHECKING, Optional

import numpy as np

from ._reference import ReferenceLine
from ..units import _ms_to

if TYPE_CHECKING:
    from .canvas import ViewerCanvas

#: color within the lines that the data deviate from, and of their marks
OFF_COLOR = "#FF00AA"

#: names and colors of the marks of the reference lines (those the data
#: deviate from, and all)
LINES_OFF, LINES = "lines off", "lines"
LINE_MARK_COLORS = {LINES_OFF: OFF_COLOR, LINES: "#444444"}


#: the variable lines are drawn for
VARIABLE = "pupil"


#: brightness of the lines, relative to the color of their channel
SHADE = 0.55


def shaded(color) -> tuple:
    """The darker shade of the color of a channel that lines on it have."""
    from vispy.color import Color
    r, g, b, _ = Color(color).rgba
    return SHADE * r, SHADE * g, SHADE * b, 1.


def simplify(x, y, tolerance: float) -> np.ndarray:
    """Indices of the points needed so that straight lines between them are
    at most `tolerance` from all values `y` (Douglas-Peucker, with the
    distance in y; `x` must increase)."""
    keep, todo = {0, len(x) - 1}, [(0, len(x) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        dist = np.abs(y[a:b + 1] - np.interp(x[a:b + 1], x[[a, b]], y[[a, b]]))
        k = int(np.argmax(dist))
        if dist[k] > tolerance:
            keep.add(a + k)
            todo += [(a, a + k), (a + k, b)]
    return np.array(sorted(keep))


class Stroke:
    """A line while it is drawn: one value per time. The first points give
    the direction; going back removes the points that are passed, so that
    this part is drawn again."""

    def __init__(self) -> None:
        self.points: list[tuple[float, float]] = []
        self.direction = 0

    def add(self, x: float, y: float) -> None:
        if len(self.points) == 1 and x != self.points[0][0]:
            self.direction = 1 if x > self.points[0][0] else -1
        while self.points and (x - self.points[-1][0]) * self.direction <= 0:
            if len(self.points) == 1:
                if x == self.points[0][0]:
                    break
                return      # before the start
            self.points.pop()
        if self.points and x == self.points[-1][0]:
            self.points.pop()
        self.points.append((x, y))

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Times (increasing) and values."""
        x, y = np.array(self.points, dtype=float).reshape(-1, 2).T
        return (x, y) if self.direction >= 0 else (x[::-1], y[::-1])


class LineEditor:
    """The reference lines of a :class:`ViewerCanvas`.

    Parameters
    ----------
    canvas : ViewerCanvas
    lines : list of ReferenceLine or None
        the lines, in ms; those drawn are added to this list, those deleted
        removed from it. None: no drawing.
    off : list of ReferenceLine
        those of `lines` that the data deviate from
    """
    #: largest distance of the mouse from a line to be on it (pixels)
    NEAR = 5.
    #: width of the lines (pixels; the data: 2)
    WIDTH = 6.
    #: width of the color on those that are off (on top: drivers do not draw
    #: much wider lines, which could be seen behind them)
    OFF_WIDTH = 2.
    #: opacity of the other eyes while a line is drawn
    DIMMED = 0.08

    def __init__(self, canvas: "ViewerCanvas", lines: Optional[list] = None, off=()) -> None:
        self.canvas = canvas
        self.lines = lines
        self.off = list(off)
        self.active = False     # drawing mode
        self.stroke: Optional[Stroke] = None
        self.straight = False   # the stroke has corners (Shift) instead of being freehand
        self.channel = ""       # what the stroke is for
        self._scale = float(_ms_to(1., canvas.units))
        self._visuals: dict[int, list] = {}     # id of the line -> its visuals
        self._preview = None
        for line in lines or []:
            self._show(line)

    # ------------------------------------------------------------------
    # places

    def _viewbox_of(self, channel: str):
        """The plot that shows `channel` (None: not shown)."""
        for var, channels in (self.canvas.available_modalities or {}).items():
            if channel in channels and var in self.canvas.view_types:
                return self.canvas.viewboxes[self.canvas.view_types.index(var)]
        return None

    def _channels_at(self, canvas_pos) -> list[str]:
        """The channels of the eyes that can have a line in the plot at
        `canvas_pos`: only those of the pupil plot."""
        idx, _, _ = self.canvas._get_viewbox_at_pos(canvas_pos)
        if idx is None or self.canvas.view_types[idx] != VARIABLE:
            return []
        return list(self.canvas.available_modalities[VARIABLE])

    def _pixel(self, viewbox) -> np.ndarray:
        """Size of a pixel of the plot in x and y."""
        rect = viewbox.camera.rect
        return np.array([rect.width / viewbox.size[0], rect.height / viewbox.size[1]])

    def _data_pos(self, viewbox, canvas_pos) -> tuple[float, float]:
        """`canvas_pos` in data coordinates of `viewbox` (within the plot)."""
        size = np.array(viewbox.size, dtype=float)
        px = np.clip(self.canvas._local_pos(viewbox, canvas_pos), 0, size)
        rect, (dx, dy) = viewbox.camera.rect, self._pixel(viewbox)
        x = min(max(rect.left + px[0] * dx, self.canvas.data_min), self.canvas.data_max)
        return float(x), float(rect.top - px[1] * dy)

    def _nearest_channel(self, channels, viewbox, x: float, y: float) -> str:
        """The one of `channels` that comes closest to `y` within 15 pixels
        of `x`."""
        time, width = self.canvas.time_axis, 15 * self._pixel(viewbox)[0]
        part = slice(*np.searchsorted(time, [x - width, x + width]))

        def distance(channel) -> float:
            dist = np.abs(np.asarray(self.canvas.eyedata.data[channel][part], dtype=float) - y)
            dist = dist[np.isfinite(dist)]
            return dist.min() if dist.size else np.inf
        return min(channels, key=distance)

    def line_at(self, canvas_pos) -> Optional[ReferenceLine]:
        """The line at most `NEAR` pixels from `canvas_pos`."""
        if canvas_pos is None or not self.lines:
            return None
        idx, viewbox, _ = self.canvas._get_viewbox_at_pos(canvas_pos)
        best, best_dist = None, self.NEAR
        for line in self.lines:
            if idx is None or self._viewbox_of(line.channel) is not viewbox:
                continue
            pixel = self._pixel(viewbox)
            pos = (np.column_stack([line.x * self._scale, line.y])
                   - self._data_pos(viewbox, canvas_pos)) / pixel
            # distance of the origin from each piece of the line
            a, step = pos[:-1], np.diff(pos, axis=0)
            length = np.maximum((step ** 2).sum(axis=1), 1e-12)
            at = np.clip(-(a * step).sum(axis=1) / length, 0, 1)[:, None]
            dist = np.sqrt(((a + at * step) ** 2).sum(axis=1)).min()
            if dist <= best_dist:
                best, best_dist = line, dist
        return best

    # ------------------------------------------------------------------
    # visuals

    def _color(self, channel: str) -> tuple:
        """A darker shade of the color of the channel (a lighter one is used
        for its masked samples)."""
        return shaded(self.canvas._channel_color(channel))

    def _draw(self, viewbox, x, y, color, width: float, order: int):
        from vispy import scene
        vis = scene.Line(pos=np.column_stack([x, y]).astype(np.float32), color=color,
                         width=width, connect="strip", parent=viewbox.scene)
        vis.order = order
        vis.set_gl_state("translucent", depth_test=False)
        return vis

    def _show(self, line: ReferenceLine) -> None:
        self._hide(line)
        viewbox = self._viewbox_of(line.channel)
        if viewbox is None:
            return
        x = line.x * self._scale
        visuals = [self._draw(viewbox, x, line.y, self._color(line.channel), self.WIDTH, 3000)]
        if line in self.off:
            visuals.append(self._draw(viewbox, x, line.y, OFF_COLOR, self.OFF_WIDTH, 3001))
        self._visuals[id(line)] = visuals

    def _hide(self, line: ReferenceLine) -> None:
        for vis in self._visuals.pop(id(line), []):
            vis.parent = None

    def _show_stroke(self, mouse=None) -> None:
        """Draw the stroke (with the next piece to `mouse`, a position in
        data coordinates)."""
        if self._preview is not None:
            self._preview.parent = None
            self._preview = None
        if self.stroke is not None:
            x, y = self.stroke.arrays()
            if mouse is not None:
                at = len(x) if self.stroke.direction >= 0 and mouse[0] >= x[-1] else 0
                x, y = np.insert(x, at, mouse[0]), np.insert(y, at, mouse[1])
            if len(x) > 1:
                self._preview = self._draw(self._viewbox_of(self.channel), x, y,
                                           self._color(self.channel), self.WIDTH, 3002)
        self.canvas.update()

    def _dim_others(self) -> None:
        """Dim the other eyes while a line is drawn: their signal, their
        overlays (e.g. the raw data) and their reference lines."""
        drawing, eye = self.stroke is not None, self.channel.split("_", 1)[0]
        others = [e for e in self.canvas.eyedata.eyes if e != eye]

        def dim(visuals, of_other: bool) -> None:
            for vis in visuals:
                vis.opacity = self.DIMMED if drawing and of_other else 1.
        for channel, shown in self.canvas.channel_lines.items():
            dim((shown.line_normal, shown.line_masked), channel.split("_", 1)[0] in others)
        for (label, *_), shown in zip(self.canvas.overlay_info, self.canvas.overlay_lines):
            # "<name> <eye>", "<eye>_<variable>" or "<eye>"
            dim((shown.line_normal, shown.line_masked),
                label.rsplit(" ", 1)[-1].split("_", 1)[0] in others)
        for line in self.lines or []:
            dim(self._visuals.get(id(line), []), line.eye in others)

    def _title(self) -> None:
        name = getattr(self.canvas.eyedata, "name", "")
        self.canvas.title = f"Viewer - {name}" + ("" if not self.active else (
            f" [REFERENCE LINE (pupil){' for ' + self.channel if self.stroke is not None else ''} - "
            "drag: freehand, Shift+click: straight lines, E: other eye, I: done]"))

    # ------------------------------------------------------------------
    # drawing

    def toggle(self) -> None:
        """Enter or leave the drawing mode (I key)."""
        if self.lines is None:
            from loguru import logger
            logger.warning("Reference lines can only be drawn in the view() of a dataset")
            return
        self.cancel()
        self.active = not self.active
        from . import _qt
        shape = _qt.qt("QtCore").Qt.CursorShape
        self.canvas.native.setCursor(shape.CrossCursor if self.active else shape.ArrowCursor)
        self._title()

    def press(self, pos, shift: bool) -> None:
        """Left mouse button: start a freehand line, or add a corner (with
        Shift)."""
        if self.stroke is not None and not shift:
            self.finish()       # e.g. Shift was released in another window
        if self.stroke is None:
            channels = self._channels_at(pos)
            if not channels:
                return
            viewbox = self._viewbox_of(channels[0])
            self.channel = self._nearest_channel(channels, viewbox,
                                                 *self._data_pos(viewbox, pos))
            self.stroke, self.straight = Stroke(), shift
            self._dim_others()
            self._title()
        self.stroke.add(*self._data_pos(self._viewbox_of(self.channel), pos))
        self._show_stroke()

    def move(self, pos) -> None:
        """The mouse moves (while a line is drawn)."""
        if self.stroke is None:
            return
        at = self._data_pos(self._viewbox_of(self.channel), pos)
        if self.straight:
            self._show_stroke(at)
        else:
            self.stroke.add(*at)
            self._show_stroke()

    def release(self) -> None:
        """The left mouse button is released: ends a freehand line."""
        if self.stroke is not None and not self.straight:
            self.finish()

    def shift_released(self) -> None:
        """Ends straight lines."""
        if self.stroke is not None and self.straight:
            self.finish()

    def finish(self) -> None:
        """Keep the line drawn (if it is wider than a click)."""
        (x, y), straight = self.stroke.arrays(), self.straight
        channel, viewbox = self.channel, self._viewbox_of(self.channel)
        self.cancel()
        dx, dy = self._pixel(viewbox)
        if x[-1] - x[0] < self.canvas.MIN_DRAG * dx:
            return
        if not straight:
            keep = simplify(x, y, dy)
            x, y = x[keep], y[keep]
        eye, variable = channel.split("_", 1)
        line = ReferenceLine(x / self._scale, y, eye, variable)
        self.lines.append(line)
        self._show(line)

    def cancel(self) -> None:
        """Forget the line that is being drawn."""
        self.stroke = None
        self._show_stroke()
        self._dim_others()
        self._title()

    # ------------------------------------------------------------------
    # changing

    def _last_new(self) -> Optional[ReferenceLine]:
        return next((ln for ln in reversed(self.lines or []) if not ln.stored
                     and not ln.locked), None)

    def switch_eye(self) -> None:
        """E key: the line that is drawn, else the new one under the mouse,
        else the last new one, is for the next eye."""
        line = None
        if self.stroke is None:
            line = self.line_at(self.canvas._mouse_pos) or self._last_new()
            if line is None or line.stored or line.locked:
                return
        channel = self.channel if line is None else line.channel
        variable = channel.split("_", 1)[1]
        channels = self.canvas.available_modalities[variable]
        channel = channels[(channels.index(channel) + 1) % len(channels)]
        if line is None:
            self.channel = channel
            self._dim_others()
            self._show_stroke()
            self._title()
        else:
            line.eye = channel.split("_", 1)[0]
            self._show(line)
            self.canvas.update()

    def remove(self) -> bool:
        """D key: remove the line under the mouse (a stored one after
        asking), or in the drawing mode the last new one. Returns whether
        the key was for a line."""
        line = self.line_at(self.canvas._mouse_pos)
        if line is None:
            if not self.active:
                return False
            line = self._last_new()
        if line is not None and not line.locked and (
                not line.stored or self.canvas._confirm_delete(line, "reference line")):
            self.lines.remove(line)
            self._hide(line)
            self.canvas.update()
        return True

    def edit_note(self, pos) -> bool:
        """Double click: edit the note of the line at `pos`; False if there
        is none."""
        line = self.line_at(pos)
        if line is None:
            return False
        if not line.locked:
            note = self.canvas._ask_note(line.note)
            line.note = line.note if note is None else note
        return True
