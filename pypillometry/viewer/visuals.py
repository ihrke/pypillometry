"""GPU visual elements for the viewer (lines, masks, events) with LOD support."""

import numpy as np
from vispy import scene
from vispy.color import Color
from vispy.geometry import Rect
from vispy.visuals.text.text import TextVisual, FontManager
from typing import TYPE_CHECKING, Iterator, List, Tuple, Dict
import numpy.ma as ma

from ..units import _ms_to, _to_ms
from ._regions import Region

if TYPE_CHECKING:
    from vispy.visuals import LineVisual, MeshVisual, RectangleVisual


class _AxisWidget(scene.AxisWidget):
    """Axis that also updates its ticks when it or its view is moved or resized.

    vispy's AxisWidget only updates its domain when the camera of the
    linked view changes. If the layout moves or resizes the axis or the
    view afterwards (e.g. when the window is first shown), the ticks show
    a wrong range.

    The ticks are those of a :class:`_NiceTicker`; the style is the same
    for all axes (`STYLE`, changed by `kwargs`).
    """
    STYLE = dict(text_color='#222222', axis_color='#444444', tick_color='#444444',
                 tick_font_size=10, axis_font_size=10, axis_width=1, tick_width=1,
                 major_tick_length=6, minor_tick_length=3)
    #: least distance (pixels) between labels, by orientation
    LABEL_DISTANCE = {'bottom': 120, 'left': 40}

    def __init__(self, orientation, **kwargs) -> None:
        super().__init__(orientation=orientation, **{**self.STYLE, **kwargs})
        self.axis.ticker = _NiceTicker(self.axis, self.LABEL_DISTANCE[orientation])

    def link_view(self, view) -> None:
        if view is self._linked_view:
            return
        if self._linked_view is not None:
            self._linked_view.events.resize.disconnect(self._view_changed)
        else:
            # the layout sets the position of an axis after its size,
            # without a resize event
            self.transform.changed.connect(self._view_changed)
        super().link_view(view)
        view.events.resize.connect(self._view_changed)

    def on_resize(self, event) -> None:
        super().on_resize(event)
        if self._linked_view is not None:
            self._view_changed()


class _TimeAxisWidget(_AxisWidget):
    """The x-axis of the plots: time in `units`, shown in units that can be
    changed (:meth:`cycle_units`; the data and the view stay as they are),
    or sample indices (`units` None).
    """
    HEIGHT = 50     # pixels
    _LABELS = {"ms": "Time (ms)", "sec": "Time (s)", "min": "Time (min:s)",
               "h": "Time (h:min:s)"}

    def __init__(self, units) -> None:
        super().__init__('bottom', axis_label="Sample", axis_label_margin=38,
                         tick_label_margin=16)
        self.unfreeze()
        self.units = units
        self.shown_units = None
        self.freeze()
        self.height_min = self.height_max = self.HEIGHT
        self.stretch = (1, 0.0001)      # fixed height
        if units is not None:
            self.show_units(units)

    def show_units(self, shown: str) -> None:
        """Show the time in the unit `shown`."""
        # minutes and hours are shown as a clock: ticks at round seconds
        base = "sec" if shown in ("min", "h") else shown
        ticker = self.axis.ticker
        ticker.scale = float(_ms_to(_to_ms(1., self.units), base))
        ticker.clock = shown if base != shown else None
        ticker.exponent = False
        self.shown_units = shown
        self.axis.axis_label = self._LABELS[shown]      # also updates the ticks

    def cycle_units(self) -> None:
        """Show the next unit: ms, s, min (and h if it is the unit of the
        axis); nothing for sample indices."""
        if self.units is None:
            return
        cycle = ["ms", "sec", "min"] + (["h"] if self.units == "h" else [])
        self.show_units(cycle[(cycle.index(self.shown_units) + 1) % len(cycle)])

    def contains(self, canvas, pos) -> bool:
        """Whether the position `pos` of `canvas` is on the axis."""
        x, y = canvas.scene.node_transform(self).map(pos)[:2]
        return bool(0 <= x < self.size[0] and 0 <= y < self.size[1])


def _share_fonts(canvas) -> None:
    """Let all text visuals of `canvas` use the same font manager.

    Each vispy text visual (also the tick and axis labels) has its own font
    manager and renders every character it shows into its own texture when
    it is first drawn. With one font manager, each character is rendered
    once, which shortens the first draw of the canvas.

    This sets private attributes of vispy's text visuals; visuals without
    them keep their own font manager.
    """
    def text_visuals(node) -> Iterator[TextVisual]:
        if isinstance(node, TextVisual):
            yield node
        axis = getattr(node, 'axis', None)      # AxisWidget
        for name in ('_text', '_axis_label_vis'):
            if isinstance(getattr(axis, name, None), TextVisual):
                yield getattr(axis, name)
        for child in node.children:
            yield from text_visuals(child)

    font_manager = FontManager()
    for text in text_visuals(canvas.scene):
        if hasattr(text, '_font_manager') and hasattr(text, '_update_font'):
            text._font_manager = font_manager
            text._update_font()


def _minmax_downsample(time, data, mask, factor) -> tuple[np.ndarray, np.ndarray]:
    """Downsample a line by keeping the minimum and maximum of each chunk.

    The data is split into chunks of `factor` samples (samples after the
    last full chunk are dropped). Each chunk gives two points, its minimum
    and its maximum in the order in which they occur; non-finite samples
    are ignored and a chunk without finite samples gives two NaN points.

    Parameters
    ----------
    time, data : ndarray of float32
        Time and value of each sample.
    mask : ndarray of bool
        True where a sample is masked.
    factor : int
        Number of samples per chunk.

    Returns
    -------
    normal, masked : ndarray of float32, shape (2 * n_chunks, 2)
        Columns are time and value; `normal` is NaN where the selected
        sample is masked, `masked` is NaN where it is not.
    """
    n = len(data)
    size = min(factor, n)       # data shorter than a chunk: a single chunk
    n_out = n // size
    chunks = data[:n_out * size].reshape(n_out, size)
    valid = np.isfinite(chunks)
    min_idx = np.argmin(np.where(valid, chunks, np.inf), axis=1)
    max_idx = np.argmax(np.where(valid, chunks, -np.inf), axis=1)

    # chunks without finite samples span the whole chunk (values are NaN)
    empty = ~valid.any(axis=1)
    first = np.where(empty, 0, np.minimum(min_idx, max_idx))
    second = np.where(empty, size - 1, np.maximum(min_idx, max_idx))

    start = np.arange(n_out) * size
    idx = np.column_stack([start + first, start + second]).ravel()
    values = data[idx]
    values[np.repeat(empty, 2)] = np.nan
    masked_sample = mask[idx]

    time_ds = time[idx]
    normal = np.where(masked_sample, np.nan, values)
    masked = np.where(masked_sample, values, np.nan)
    return (np.column_stack([time_ds, normal]).astype(np.float32),
            np.column_stack([time_ds, masked]).astype(np.float32))


class LODLine:
    """Line visual with LOD - normal color + lighter color in masked regions."""
    
    def __init__(
        self,
        viewbox: scene.ViewBox,
        time: np.ndarray,
        data: np.ndarray,
        color: str = '#0000FF',
        mask: np.ndarray = None,
        width: float = 2.0,
        lod_factors: Tuple[int, ...] = (1, 10, 100, 1000),
        order: int = 1000
    ) -> None:
        self.viewbox = viewbox
        self.order = order
        self.time_full = time.astype(np.float32)
        self.width = width
        self.lod_factors = lod_factors
        self.n_points = len(time)
        self.color = color
        
        # Create lighter version of color for masked regions
        c = Color(color)
        # Blend with white to make lighter
        light_rgba = (
            min(1.0, c.rgba[0] * 0.5 + 0.5),
            min(1.0, c.rgba[1] * 0.5 + 0.5),
            min(1.0, c.rgba[2] * 0.5 + 0.5),
            1.0
        )
        self.light_color = Color(light_rgba)
        
        # Get raw data and mask
        if ma.is_masked(data):
            self.data_full = data.data.copy().astype(np.float32)
            self.mask = np.asarray(data.mask, dtype=bool)
        else:
            self.data_full = np.asarray(data, dtype=np.float32)
            self.mask = np.zeros(len(data), dtype=bool)
        
        # Override with explicit mask if provided
        if mask is not None:
            self.mask = np.asarray(mask, dtype=bool)
        
        # Pre-compute LOD levels for both normal and masked
        self.lod_normal: Dict[int, np.ndarray] = {}
        self.lod_masked: Dict[int, np.ndarray] = {}
        self._precompute_lods()
        
        # Create lines
        self.current_lod = max(lod_factors)
        self.line_normal = None
        self.line_masked = None
        self._create_lines()
    
    def _precompute_lods(self) -> None:
        """Pre-compute downsampled versions for normal and masked."""
        for factor in self.lod_factors:
            if factor == 1:
                # Full resolution
                data_normal = self.data_full.copy()
                data_normal[self.mask] = np.nan
                
                data_masked = self.data_full.copy()
                data_masked[~self.mask] = np.nan
                
                self.lod_normal[1] = np.column_stack([self.time_full, data_normal]).astype(np.float32)
                self.lod_masked[1] = np.column_stack([self.time_full, data_masked]).astype(np.float32)
            else:
                self.lod_normal[factor], self.lod_masked[factor] = _minmax_downsample(
                    self.time_full, self.data_full, self.mask, factor
                )
    
    def _create_lines(self) -> None:
        """Create two line visuals - normal and masked (lighter)."""
        # Normal line (full color)
        self.line_normal = scene.Line(
            pos=self.lod_normal[self.current_lod],
            color=self.color,
            width=self.width,
            connect='strip',
            antialias=False,
            parent=self.viewbox.scene
        )
        self.line_normal.order = self.order
        # all lines lie at z=0: without the depth test, the line drawn last
        # (highest order) is on top
        self.line_normal.set_gl_state('translucent', depth_test=False)
        
        # Masked line (lighter color)
        self.line_masked = scene.Line(
            pos=self.lod_masked[self.current_lod],
            color=self.light_color.rgba,
            width=self.width,
            connect='strip',
            antialias=False,
            parent=self.viewbox.scene
        )
        self.line_masked.order = self.order
        # all lines lie at z=0: without the depth test, the line drawn last
        # (highest order) is on top
        self.line_masked.set_gl_state('translucent', depth_test=False)
    
    def update_for_view(self, x_min: float, x_max: float) -> None:
        """Update LOD based on current view range."""
        view_span = x_max - x_min
        total_span = self.time_full[-1] - self.time_full[0]
        zoom_ratio = total_span / max(view_span, 1e-6)
        
        if zoom_ratio > 50:
            target_lod = 1
        elif zoom_ratio > 10:
            target_lod = 10
        elif zoom_ratio > 2:
            target_lod = 100
        else:
            target_lod = 1000
        
        available = [f for f in self.lod_factors if f <= target_lod]
        new_lod = max(available) if available else min(self.lod_factors)
        
        if new_lod != self.current_lod:
            self.current_lod = new_lod
            self.line_normal.set_data(pos=self.lod_normal[self.current_lod])
            self.line_masked.set_data(pos=self.lod_masked[self.current_lod])
    
    def set_mask_visible(self, visible: bool) -> None:
        """Show/hide the masked (lighter) line."""
        if self.line_masked is not None:
            self.line_masked.visible = visible


def _band_mesh(time, lower, upper, factor) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and faces of a band from `lower` to `upper` (triangle
    strip), downsampled by `factor`: per chunk of `factor` samples, the
    minimum of `lower` and the maximum of `upper` (so that the band covers
    all of its samples); no faces between points without a finite value."""
    n = len(time)
    size = max(1, min(factor, n))
    n_out = n // size
    if n_out == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 3), np.uint32)
    lo = lower[:n_out * size].reshape(n_out, size)
    hi = upper[:n_out * size].reshape(n_out, size)
    with np.errstate(all="ignore"):
        valid = np.isfinite(lo) & np.isfinite(hi)
        lo = np.where(valid, lo, np.inf).min(axis=1)
        hi = np.where(valid, hi, -np.inf).max(axis=1)
    ok = valid.any(axis=1)
    t = time[:n_out * size].reshape(n_out, size)[:, size // 2]
    vertices = np.zeros((2 * n_out, 2), dtype=np.float32)
    vertices[0::2, 0] = t
    vertices[1::2, 0] = t
    vertices[0::2, 1] = np.where(ok, lo, 0.0)
    vertices[1::2, 1] = np.where(ok, hi, 0.0)
    i = np.flatnonzero(ok[:-1] & ok[1:]).astype(np.uint32)
    faces = np.empty((2 * len(i), 3), dtype=np.uint32)
    faces[0::2] = np.column_stack([2 * i, 2 * i + 1, 2 * i + 2])
    faces[1::2] = np.column_stack([2 * i + 1, 2 * i + 3, 2 * i + 2])
    return vertices, faces


class LODBand:
    """Uncertainty band (from a lower to an upper limit) with LOD: a light
    area in the color of its line, behind the lines."""

    def __init__(self, viewbox: scene.ViewBox, time: np.ndarray, lower: np.ndarray,
                 upper: np.ndarray, color: str = '#0000FF', alpha: float = 0.15,
                 lod_factors: Tuple[int, ...] = (1, 10, 100, 1000)) -> None:
        self.viewbox = viewbox
        self.time_full = np.asarray(time, dtype=np.float32)
        self.lod_factors = lod_factors
        lower = np.asarray(ma.getdata(lower), dtype=np.float32)
        upper = np.asarray(ma.getdata(upper), dtype=np.float32)
        self.lods = {f: _band_mesh(self.time_full, lower, upper, f) for f in lod_factors}
        rgba = list(Color(color).rgba)
        rgba[3] = alpha
        self.rgba = rgba
        self.current_lod = max(lod_factors)
        self.mesh = None
        self.visible = True
        self._set(self.current_lod)

    def _set(self, factor) -> None:
        vertices, faces = self.lods[factor]
        if len(faces) == 0:
            if self.mesh is not None:
                self.mesh.visible = False
            return
        if self.mesh is None:
            self.mesh = scene.Mesh(vertices=vertices, faces=faces, color=self.rgba,
                                   parent=self.viewbox.scene)
            self.mesh.order = 0                # behind the lines, before the masks
            self.mesh.set_gl_state('translucent', depth_test=False)
        else:
            self.mesh.set_data(vertices=vertices, faces=faces, color=self.rgba)
        self.mesh.visible = self.visible

    def update_for_view(self, x_min: float, x_max: float) -> None:
        """Update the LOD based on the current view range (as :class:`LODLine`)."""
        total_span = self.time_full[-1] - self.time_full[0]
        zoom_ratio = total_span / max(x_max - x_min, 1e-6)
        target = 1 if zoom_ratio > 50 else 10 if zoom_ratio > 10 else \
            100 if zoom_ratio > 2 else 1000
        available = [f for f in self.lod_factors if f <= target]
        new = max(available) if available else min(self.lod_factors)
        if new != self.current_lod:
            self.current_lod = new
            self._set(new)

    def set_visible(self, visible: bool) -> None:
        self.visible = visible
        if self.mesh is not None:
            self.mesh.visible = visible


class DynamicMaskRegions:
    """Mask regions that update based on visible range."""
    
    def __init__(
        self,
        viewbox: scene.ViewBox,
        time: np.ndarray,
        mask: np.ndarray,
        color: str = '#FFA500',
        alpha: float = 0.25
    ) -> None:
        self.viewbox = viewbox
        self.time = time.astype(np.float32)
        self.color = color
        self.alpha = alpha
        self.visible = True
        
        mask_arr = np.asarray(mask, dtype=bool)
        mask_diff = np.diff(np.concatenate([[False], mask_arr, [False]]).astype(int))
        self.starts = np.where(mask_diff == 1)[0]
        self.ends = np.where(mask_diff == -1)[0]
        
        self.start_times = self.time[np.clip(self.starts, 0, len(self.time)-1)]
        self.end_times = self.time[np.clip(self.ends - 1, 0, len(self.time)-1)]
        
        self.mesh = None
        self._create_mesh_for_range(self.time[0], self.time[-1])
    
    def _create_mesh_for_range(self, x_min: float, x_max: float, max_regions: int = 500) -> None:
        if not self.visible:
            if self.mesh is not None:
                self.mesh.visible = False
            return
        
        visible = (self.end_times >= x_min) & (self.start_times <= x_max)
        vis_starts = self.start_times[visible]
        vis_ends = self.end_times[visible]
        
        if len(vis_starts) == 0:
            if self.mesh is not None:
                self.mesh.visible = False
            return
        
        if len(vis_starts) > max_regions:
            indices = np.linspace(0, len(vis_starts)-1, max_regions, dtype=int)
            vis_starts = vis_starts[indices]
            vis_ends = vis_ends[indices]
        
        n_rects = len(vis_starts)
        y_min, y_max = -1e9, 1e9
        
        vertices = np.zeros((n_rects * 4, 2), dtype=np.float32)
        vertices[0::4, 0] = vis_starts
        vertices[0::4, 1] = y_min
        vertices[1::4, 0] = vis_ends
        vertices[1::4, 1] = y_min
        vertices[2::4, 0] = vis_ends
        vertices[2::4, 1] = y_max
        vertices[3::4, 0] = vis_starts
        vertices[3::4, 1] = y_max
        
        base_indices = np.arange(n_rects, dtype=np.uint32) * 4
        faces = np.zeros((n_rects * 2, 3), dtype=np.uint32)
        faces[0::2, 0] = base_indices
        faces[0::2, 1] = base_indices + 1
        faces[0::2, 2] = base_indices + 2
        faces[1::2, 0] = base_indices
        faces[1::2, 1] = base_indices + 2
        faces[1::2, 2] = base_indices + 3
        
        c = Color(self.color)
        rgba = list(c.rgba)
        rgba[3] = self.alpha
        
        if self.mesh is None:
            self.mesh = scene.Mesh(
                vertices=vertices, faces=faces, color=rgba,
                parent=self.viewbox.scene
            )
            self.mesh.order = -1000  # Way behind
            # Enable proper alpha blending
            self.mesh.set_gl_state('translucent', depth_test=False)
        else:
            self.mesh.set_data(vertices=vertices, faces=faces, color=rgba)
            self.mesh.visible = True
    
    def update_for_view(self, x_min: float, x_max: float) -> None:
        self._create_mesh_for_range(x_min, x_max)
    
    def set_visible(self, visible: bool) -> None:
        self.visible = visible
        if self.mesh is not None:
            self.mesh.visible = visible


class DynamicEventMarkers:
    """Event markers with rotated labels when zoomed in."""
    
    MAX_LABELS = 10
    
    def __init__(
        self,
        viewbox: scene.ViewBox,
        event_times: np.ndarray,
        event_labels: List[str],
        color: str = '#666666',
        alpha: float = 0.7,
        show_labels: bool = False
    ) -> None:
        self.viewbox = viewbox
        self.event_times = np.asarray(event_times, dtype=np.float32)
        self.event_labels = list(event_labels)
        self.color = color
        self.alpha = alpha
        self.show_labels = show_labels
        self.visible = True
        self._current_y_bottom = 0
        
        c = Color(self.color)
        self.rgba = list(c.rgba)
        self.rgba[3] = self.alpha
        
        self.line = None
        self.text_visuals: List[TextVisual] = []
        self._last_update_hash = None
        
        if self.show_labels:
            for _ in range(self.MAX_LABELS):
                text = scene.Text(
                    text='',
                    pos=(0, 0),
                    color='black',
                    font_size=12,
                    anchor_x='left',
                    anchor_y='bottom',
                    rotation=-90,
                    parent=self.viewbox.scene
                )
                text.order = 10
                text.visible = False
                self.text_visuals.append(text)
        
        self._create_line_for_all()
    
    def _create_line_for_all(self) -> None:
        if len(self.event_times) == 0:
            return
        
        y_min, y_max = -1e9, 1e9
        n_events = len(self.event_times)
        
        pos = np.zeros((n_events * 3, 2), dtype=np.float32)
        pos[0::3, 0] = self.event_times
        pos[0::3, 1] = y_min
        pos[1::3, 0] = self.event_times
        pos[1::3, 1] = y_max
        pos[2::3, 0] = np.nan
        pos[2::3, 1] = np.nan
        
        self.line = scene.Line(
            pos=pos, color=self.rgba, width=1.0,
            connect='strip', antialias=False,
            parent=self.viewbox.scene
        )
        self.line.order = -5
    
    def update_for_view(self, x_min: float, x_max: float, y_bottom: float = None) -> None:
        if not self.show_labels:
            return
        
        if y_bottom is None:
            try:
                rect = self.viewbox.camera.rect
                y_bottom = rect.bottom
            except:
                y_bottom = 0
        self._current_y_bottom = y_bottom
        
        visible_mask = (self.event_times >= x_min) & (self.event_times <= x_max)
        vis_indices = np.where(visible_mask)[0]
        n_visible = len(vis_indices)
        
        update_hash = (round(x_min, 1), round(x_max, 1), n_visible, round(y_bottom, 0))
        if update_hash == self._last_update_hash:
            return
        self._last_update_hash = update_hash
        
        for text in self.text_visuals:
            text.visible = False
        
        if not self.visible or n_visible == 0 or n_visible > self.MAX_LABELS:
            return
        
        for i, event_idx in enumerate(vis_indices[:self.MAX_LABELS]):
            t = self.event_times[event_idx]
            label = self.event_labels[event_idx]
            
            text = self.text_visuals[i]
            text.text = str(label)[:25]
            text.pos = (t, y_bottom)
            text.visible = True
    
    def set_visible(self, visible: bool) -> None:
        self.visible = visible
        if self.line is not None:
            self.line.visible = visible
        
        if not visible:
            for text in self.text_visuals:
                text.visible = False
        else:
            self._last_update_hash = None


class SelectionRegion:
    """The regions selected in a plot (:class:`~pypillometry.viewer._regions.Region`):
    green semi-transparent rectangles with their notes at the top."""

    #: longest note shown (characters); longer ones are cut
    NOTE_LENGTH = 40

    def __init__(self, viewbox: scene.ViewBox, color: str = '#00CC00', alpha: float = 0.3) -> None:
        """
        Initialize selection region visual.
        
        Parameters
        ----------
        viewbox : scene.ViewBox
            The viewbox to draw selections in
        color : str
            Color for selection regions (default green)
        alpha : float
            Transparency (0-1)
        """
        self.viewbox = viewbox
        self.color = color
        self.alpha = alpha
        self.regions: List[Region] = []     # in x-axis units
        self.mesh = None
        self.text = None    # the notes
        # the notes stay at the top of the view
        viewbox.camera.transform.changed.connect(self._place_notes)
        viewbox.events.resize.connect(self._place_notes)
    
    def add(self, region: Region) -> None:
        """Add a region."""
        self.regions.append(region)
        self.update()
    
    def remove(self, region: Region) -> None:
        """Remove a region (if it is there)."""
        if region in self.regions:
            self.regions.remove(region)
            self.update()
    
    def region_at(self, x: float, tolerance: float = 0.) -> "Region | None":
        """The region at `x`, else the nearest one within `tolerance`; of
        several, the one added last."""
        near = [(r.distance(x), -i, r) for i, r in enumerate(self.regions)]
        near = [n for n in near if n[0] <= tolerance]
        return min(near)[2] if near else None
    
    def update(self) -> None:
        """Draw the regions and notes again (after a change)."""
        self._update_mesh()
        self._place_notes()
    
    def _update_mesh(self) -> None:
        """Recreate mesh from current regions."""
        spans = [span for r in self.regions for span in r.spans]
        if self.mesh is not None:
            self.mesh.parent = None
            self.mesh = None
        if spans:
            x0, x1 = np.array(spans, dtype=np.float64).T
            rgba = list(Color(self.color).rgba)
            rgba[3] = self.alpha
            # above mask regions, below signal lines
            self.mesh = _rect_mesh(x0, x1, -1e9, 1e9, rgba, self.viewbox.scene, 500)
    
    def _place_notes(self, event=None) -> None:
        """Write the notes at the top left of the visible parts of their
        regions."""
        rect, (w, h) = self.viewbox.camera.rect, self.viewbox.size
        notes, pos = [], []
        if w > 0 and h > 0:
            for r in self.regions:
                spans = [s for s in r.spans if s[1] > rect.left and s[0] < rect.right]
                if r.note and spans:
                    note = r.note
                    if len(note) > self.NOTE_LENGTH:
                        note = note[:self.NOTE_LENGTH - 1].rstrip() + "…"
                    notes.append(note)
                    pos.append((max(spans[0][0], rect.left) + 4 * rect.width / w,
                                rect.top - 4 * rect.height / h))
        if self.text is None:
            if not notes:
                return
            self.text = scene.Text(color='#005500', font_size=10, anchor_x='left',
                                   anchor_y='bottom', parent=self.viewbox.scene)
            self.text.order = 600
        self.text.visible = bool(notes)
        if notes:
            self.text.text = notes
            self.text.pos = np.array(pos)


class HighlightRegion:
    """Visual for pre-defined highlight regions (semi-transparent rectangles)."""
    
    def __init__(self, viewbox: scene.ViewBox, intervals: List[Tuple[float, float]], 
                 color: str = 'lightblue', alpha: float = 0.3) -> None:
        """
        Initialize highlight region visual with pre-defined intervals.
        
        Parameters
        ----------
        viewbox : scene.ViewBox
            The viewbox to draw highlights in
        intervals : list of tuples
            List of (start, end) tuples in x-axis units
        color : str
            Color for highlight regions (default 'lightblue')
        alpha : float
            Transparency (0-1)
        """
        self.viewbox = viewbox
        self.color = color
        self.alpha = alpha
        self.intervals = [(min(s, e), max(s, e)) for s, e in intervals]
        self.mesh = None
        self._create_mesh()
    
    def _create_mesh(self) -> None:
        """Create mesh from intervals."""
        if not self.intervals:
            return
        
        n_rects = len(self.intervals)
        y_min, y_max = -1e9, 1e9
        
        vertices = np.zeros((n_rects * 4, 2), dtype=np.float32)
        for i, (start, end) in enumerate(self.intervals):
            vertices[i*4 + 0] = [start, y_min]
            vertices[i*4 + 1] = [end, y_min]
            vertices[i*4 + 2] = [end, y_max]
            vertices[i*4 + 3] = [start, y_max]
        
        base_indices = np.arange(n_rects, dtype=np.uint32) * 4
        faces = np.zeros((n_rects * 2, 3), dtype=np.uint32)
        faces[0::2, 0] = base_indices
        faces[0::2, 1] = base_indices + 1
        faces[0::2, 2] = base_indices + 2
        faces[1::2, 0] = base_indices
        faces[1::2, 1] = base_indices + 2
        faces[1::2, 2] = base_indices + 3
        
        c = Color(self.color)
        rgba = list(c.rgba)
        rgba[3] = self.alpha
        
        self.mesh = scene.Mesh(
            vertices=vertices, faces=faces, color=rgba,
            parent=self.viewbox.scene
        )
        self.mesh.order = 400  # Below selection regions, above mask regions
        self.mesh.set_gl_state('translucent', depth_test=False)
    
    def set_visible(self, visible: bool) -> None:
        """Show/hide the highlight regions."""
        if self.mesh is not None:
            self.mesh.visible = visible


def _nice_step(least: float, clock: bool = False) -> float:
    """The smallest round step (1, 2 or 5 times a power of ten) that is not
    below `least`; with `clock` (`least` in seconds), from 1 s to 1 h one of
    the steps of a clock (e.g., 15 s or 10 min), and whole hours above."""
    if clock and least > 1:
        for step in (2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600):
            if step >= least * (1 - 1e-9):
                return float(step)
        return 3600. * _nice_step(least / 3600)
    power = 10. ** np.floor(np.log10(least))
    return next(float(m * power) for m in (1, 2, 5, 10)
                if m * power >= least * (1 - 1e-9))


def _decimals(step: float) -> int:
    """Number of decimals of the multiples of a round `step`."""
    return max(0, -int(np.floor(np.log10(step) + 1e-9)))


def _clock_label(seconds: float, decimals: int, hours: bool) -> str:
    """`seconds` as ``min:s`` (or ``h:min:s``), e.g. ``12:30`` or ``0:02.5``."""
    ticks = round(abs(seconds) * 10 ** decimals)
    sec, frac = divmod(ticks, 10 ** decimals)
    minutes, sec = divmod(sec, 60)
    text = f"{minutes // 60}:{minutes % 60:02d}" if hours else f"{minutes}"
    text += f":{sec:02d}" + (f".{frac:0{decimals}d}" if decimals else "")
    return "-" + text if seconds < 0 and ticks else text


class _Ticker:
    """Base class of the tickers: replaces the ticker of a vispy AxisVisual
    (``axis.ticker``). Subclasses give the ticks in :meth:`ticks`."""

    def __init__(self, axis) -> None:
        from vispy.visuals.axis import Ticker
        self._ticker = Ticker(axis)
        self.axis = axis

    def ticks(self, lo: float, hi: float) -> tuple[np.ndarray, List[str], np.ndarray]:
        """Positions and labels of the major ticks and positions of the
        minor ones, for an axis from `lo` to `hi` (data coordinates; `lo`
        < `hi`). Those outside are not shown."""
        raise NotImplementedError

    def get_update(self):
        lo, hi = self.axis.domain
        frac, labels, minor = np.zeros(0), [], np.zeros(0)
        if hi != lo and np.isfinite([lo, hi]).all():
            def shown(x):
                f = (np.asarray(x, dtype=float) - lo) / (hi - lo)
                return f, (f > -1e-4) & (f < 1 + 1e-4)
            major, names, minor = self.ticks(min(lo, hi), max(lo, hi))
            frac, keep = shown(major)
            frac = frac[keep]
            labels = [name for name, k in zip(names, keep) if k]
            minor, keep = shown(minor)
            minor = minor[keep] if len(frac) else np.zeros(0)
        tick_pos, label_pos, axis_label_pos, anchors = \
            self._ticker._get_tick_positions(frac, minor)
        return tick_pos, labels, label_pos, anchors, axis_label_pos


class _NiceTicker(_Ticker):
    """A few round ticks, as many as fit with at least `distance` pixels
    between the labels, and one minor tick between them.

    The labels are in other units than the data if `scale` is not 1 (label =
    `scale` * data), and times (then in seconds) if `clock` is ``"min"``
    (``12:30``) or ``"h"`` (``1:12:30``). Very large and small numbers
    have an exponent unless `exponent` is False.
    """

    def __init__(self, axis, distance: float) -> None:
        super().__init__(axis)
        self.distance = distance
        self.scale = 1.
        self.clock = None
        self.exponent = True

    def ticks(self, lo, hi):
        lo, hi = lo * self.scale, hi * self.scale
        pixels = np.linalg.norm(self.axis.pos[1] - self.axis.pos[0])
        step = _nice_step((hi - lo) / max(pixels / self.distance, 2.),
                          clock=self.clock is not None)
        k = np.arange(np.floor(lo / step), np.ceil(hi / step) + 1)
        major = k * step
        return (major / self.scale, self._labels(major, step),
                (major + step / 2) / self.scale)

    def _labels(self, values, step) -> List[str]:
        decimals = _decimals(step)
        if self.clock is not None:
            return [_clock_label(v, decimals, self.clock == "h") for v in values]
        largest = np.max(np.abs(values))
        if self.exponent and (largest >= 1e7 or decimals > 4):
            digits = max(0, int(np.floor(np.log10(largest)) - np.floor(np.log10(step) + 1e-9)))
            return [f"{v:.{digits}e}" if v else "0" for v in values]
        return [f"{round(v, decimals) + 0.:.{decimals}f}" for v in values]


class _RowTicker(_Ticker):
    """Ticker of a y-axis with a label at each row (the layer panel): the
    labels are at the data coordinates `positions`, without minor ticks.
    """

    def __init__(self, axis, positions, labels) -> None:
        super().__init__(axis)
        self.positions = np.asarray(positions, dtype=float)
        self.labels = list(labels)

    def ticks(self, lo, hi):
        return self.positions, self.labels, np.zeros(0)


def layer_lane_colors(keys, palette) -> Dict[str, str]:
    """Colors of the channels' lanes in the viewer: by eye (as the lines)
    if all channels are of one variable, else one color per channel."""
    keys = list(keys)
    eyes = list(dict.fromkeys(k.split("_", 1)[0] for k in keys))
    one_var = len({k.split("_", 1)[1] for k in keys}) == 1
    return {k: palette[(eyes.index(k.split("_", 1)[0]) if one_var else i) % len(palette)]
            for i, k in enumerate(keys)}


class LayerLanes:
    """The rows of the layer panel (see :mod:`pypillometry.plot._layers`):
    one bar per run of each row and channel, drawn as one static mesh."""

    def __init__(self, viewbox: scene.ViewBox, time: np.ndarray, rows, keys,
                 colors: Dict[str, str]) -> None:
        from ..plot._layers import lanes
        self.viewbox = viewbox
        self.visible = True
        keys = list(keys)
        single = len(keys) == 1
        time = np.asarray(time, dtype=np.float64)
        step = time[-1] - time[-2] if len(time) > 1 else 1.
        edges = np.append(time, time[-1] + step)
        n = len(rows)
        x0s, x1s, y0s, y1s, cols = [], [], [], [], []
        for i, row in enumerate(rows):
            y = n - 1 - i
            for key, ymin, h in lanes(row, [None] if single else keys, y):
                if row.shared or single:
                    color = row.color
                    key = None if row.shared else keys[0]
                else:
                    color = colors[key]
                starts, ends = row.runs[key]
                if not len(starts):
                    continue
                x0s.append(edges[starts])
                x1s.append(edges[ends])
                y0s.append(np.full(len(starts), ymin))
                y1s.append(np.full(len(starts), ymin + h))
                cols.append(np.tile(Color(color).rgba, (len(starts), 1)))
        self.mesh = None
        if x0s:
            x0, x1 = np.concatenate(x0s), np.concatenate(x1s)
            y0, y1 = np.concatenate(y0s), np.concatenate(y1s)
            m = len(x0)
            vertices = np.empty((4 * m, 2), dtype=np.float32)
            vertices[0::4] = np.column_stack([x0, y0])
            vertices[1::4] = np.column_stack([x1, y0])
            vertices[2::4] = np.column_stack([x1, y1])
            vertices[3::4] = np.column_stack([x0, y1])
            base = np.arange(m, dtype=np.uint32) * 4
            faces = np.empty((2 * m, 3), dtype=np.uint32)
            faces[0::2] = np.column_stack([base, base + 1, base + 2])
            faces[1::2] = np.column_stack([base, base + 2, base + 3])
            face_colors = np.repeat(np.concatenate(cols), 2, axis=0).astype(np.float32)
            self.mesh = scene.Mesh(vertices=vertices, faces=faces, face_colors=face_colors,
                                   parent=viewbox.scene)
            self.mesh.set_gl_state('translucent', depth_test=False)
        # line between the layers and the policies
        self.separator = None
        npol = sum(row.kind == "policy" for row in rows)
        if 0 < npol < n:
            pos = np.array([[time[0], npol - 0.5], [edges[-1], npol - 0.5]], dtype=np.float32)
            self.separator = scene.Line(pos=pos, color='#bbbbbb', width=1,
                                        parent=viewbox.scene)

    def set_visible(self, visible: bool) -> None:
        self.visible = visible
        for vis in (self.mesh, self.separator):
            if vis is not None:
                vis.visible = visible


def _rect_mesh(x0, x1, y0, y1, color, parent, order) -> "MeshVisual":
    """Rectangles from `x0` to `x1` and `y0` to `y1` (arrays, or scalars
    for y) in one color, as one mesh."""
    x0, x1 = np.asarray(x0, dtype=np.float32), np.asarray(x1, dtype=np.float32)
    m = len(x0)
    y0, y1 = np.broadcast_to(y0, (m,)), np.broadcast_to(y1, (m,))
    vertices = np.empty((4 * m, 2), dtype=np.float32)
    vertices[0::4] = np.column_stack([x0, y0])
    vertices[1::4] = np.column_stack([x1, y0])
    vertices[2::4] = np.column_stack([x1, y1])
    vertices[3::4] = np.column_stack([x0, y1])
    base = np.arange(m, dtype=np.uint32) * 4
    faces = np.empty((2 * m, 3), dtype=np.uint32)
    faces[0::2] = np.column_stack([base, base + 1, base + 2])
    faces[1::2] = np.column_stack([base, base + 2, base + 3])
    mesh = scene.Mesh(vertices=vertices, faces=faces, color=color, parent=parent)
    mesh.order = order
    mesh.set_gl_state('translucent', depth_test=False)
    return mesh


def _bars(x0, x1, y0, y1, color, parent, order) -> List["MeshVisual | LineVisual"]:
    """Bars from `x0` to `x1` (arrays) and `y0` to `y1` (scalars): a mesh
    and, so that bars narrower than a pixel do not disappear, a vertical
    line of one pixel in the middle of each."""
    if not len(x0):
        return []
    x0, x1 = np.asarray(x0, dtype=np.float32), np.asarray(x1, dtype=np.float32)
    mesh = _rect_mesh(x0, x1, y0, y1, color, parent, order)
    pos = np.empty((2 * len(x0), 2), dtype=np.float32)
    pos[0::2, 0] = pos[1::2, 0] = (x0 + x1) / 2
    pos[0::2, 1], pos[1::2, 1] = y0, y1
    line = scene.Line(pos=pos, color=color, width=1, connect='segments', parent=parent)
    line.order = order
    return [mesh, line]


def mark_lanes(n: int, bottom: float, lane: float = 5., gap: float = 2.
               ) -> List[Tuple[float, float]]:
    """y-ranges of `n` lanes of marks from `bottom` upwards, the first mark
    on top."""
    return [(bottom + (n - 1 - i) * (lane + gap), bottom + (n - 1 - i) * (lane + gap) + lane)
            for i in range(n)]


#: font size of the names of the marks
MARK_FONT_SIZE = 8


def _label_width(names) -> float:
    """Width (pixels) of a column with the names of the marks."""
    return min(180., 10. + 7.5 * max((len(n) for n in names), default=0)) if names else 0.


def label_box(parent, name: str, x_right: float, y: float, color,
              box=None) -> "RectangleVisual":
    """A frame around the name of a set of marks (its text drawn with
    `MARK_FONT_SIZE`, anchored right at `x_right` and centered at `y`, in
    the coordinates of `parent`); moves `box` if given."""
    w = 6.5 * len(name) + 10.
    if box is None:
        box = scene.Rectangle(center=(x_right - w / 2 + 3., y), width=w, height=15.,
                              radius=3., color=(1., 1., 1., 0.85), border_color=color,
                              border_width=1.5, parent=parent)
        box.order = 5
    else:
        box.border_color = color
        box.center, box.width = (x_right - w / 2 + 3., y), w
    return box


class OverviewFrame(scene.Widget):
    """A rounded box around the view of the overview band (which fills
    the box inside its padding, right of a column with the names of the
    marks; see `set_labels`)."""

    def __init__(self, view: scene.ViewBox, color: str = '#ececec',
                 border_color: str = '#c8c8c8', radius: float = 8.,
                 padding: float = 6., **kw) -> None:
        super().__init__(padding=padding, **kw)
        self.unfreeze()
        self.box = None
        self.radius = radius
        self.box = scene.Rectangle(center=(1., 1.), width=2., height=2., radius=0.,
                                   color=color, border_color=border_color,
                                   parent=self)
        self.box.order = -10
        self.view = view
        self.labels: List[Tuple[TextVisual, float]] = []
        self.label_width = 0.
        self.active = None          # index of the active label (framed)
        self.active_box = None
        self.add_widget(view)
        self.freeze()
        self._update_child_widgets()

    def set_labels(self, labels) -> None:
        """Names next to the lanes: `labels` a list of (text, color, y),
        `y` in the coordinates of the band (pixels from its bottom)."""
        for text, _ in self.labels:
            text.parent = None
        self.label_width = _label_width([t for t, _, _ in labels])
        self.labels = []
        for t, color, y in labels:
            text = scene.Text(t, color=color, font_size=MARK_FONT_SIZE, bold=True,
                              anchor_x="right",
                              anchor_y='center', parent=self)
            text.order = 10
            self.labels.append((text, y))
        self.set_active(None)
        self._update_child_widgets()

    def set_active(self, idx) -> None:
        """Frame the label `idx` (None: no label)."""
        self.active = idx
        if self.active_box is not None:
            self.active_box.visible = idx is not None
        self._place_active_box()

    def _place_active_box(self) -> None:
        if self.active is None or self.active >= len(self.labels):
            return
        text, _ = self.labels[self.active]
        x, y = text.pos[0, :2]
        self.active_box = label_box(self, text.text, x, y, text.color, self.active_box)
        self.active_box.visible = True

    def _update_child_widgets(self) -> None:
        super()._update_child_widgets()
        if getattr(self, 'box', None) is None:
            return
        if self.label_width:
            r = self.rect.padded(self.padding + self.margin)
            self.view.rect = Rect((r.pos[0] + self.label_width, r.pos[1]),
                                  (max(r.width - self.label_width, 1.), r.height))
        vx, vy = self.view.pos
        vh = self.view.size[1]
        for text, y in self.labels:
            # widget coordinates: y downwards from the top
            text.pos = (vx - 4., vy + vh - y)
        if getattr(self, 'active', None) is not None:
            self._place_active_box()
        w, h = self.size
        m = self.margin
        if w - 2 * m < 2 or h - 2 * m < 2:
            return
        r = min(self.radius, (w - 2 * m) / 2 - 1, (h - 2 * m) / 2 - 1)
        self.box.center = (w / 2, h / 2)
        self.box.width, self.box.height = w - 2 * m, h - 2 * m
        self.box.radius = max(r, 0.)


class OverviewBand:
    """The overview band of the viewer: the whole recording at a glance.

    From bottom to top: a bar with the unusable samples, ticks at the
    events, one lane per set of marks and the signal of the first plot (one
    line per array, scaled to the band); highlighted regions are shaded and
    the current view is a framed rectangle. Everything except the view
    rectangle is static.

    The y-coordinates of the band are pixels from 0 (bottom) to `height`
    (top).
    """

    #: y-ranges of the parts of the band (pixels)
    BAD = (2., 8.)
    EVENTS = (10., 14.)
    #: bottom of the lanes of the marks
    MARKS = 17.
    #: height of the signal
    SIGNAL_HEIGHT = 32.
    #: height of a lane of the marks and gap between the lanes
    MARK_LANE, MARK_GAP = 5., 7.
    #: maximum number of points of a line
    MAX_POINTS = 4000
    #: opacity of the lines of the signal
    TRACE_ALPHA = 0.6

    def __init__(self, viewbox: scene.ViewBox, time: np.ndarray, traces,
                 bad=None, event_times=None, highlight=None,
                 highlight_color: str = 'lightblue', marks=None) -> None:
        """
        Parameters
        ----------
        viewbox : scene.ViewBox
            the view of the band
        time : ndarray
            x-values of the samples
        traces : list of (data, color)
            the arrays of the signal (masked samples are not drawn)
        bad : ndarray of bool, optional
            the unusable samples
        event_times : ndarray, optional
            x-values of the events
        highlight : list of (start, end), optional
            highlighted regions
        marks : list of (name, spans, color), optional
            sets of marks, `spans` a list of (start, end); one lane each
        """
        marks = list(marks or [])
        lanes = mark_lanes(len(marks), self.MARKS, self.MARK_LANE, self.MARK_GAP)
        #: y-ranges of the lanes of the marks
        self.lanes = lanes
        top = lanes[0][1] if lanes else self.MARKS - self.MARK_GAP
        self.signal = (top + 3., top + 3. + self.SIGNAL_HEIGHT)
        #: height of the band (pixels)
        self.height = self.signal[1] + 2.
        self.viewbox = viewbox
        self.x_range = (float(time[0]), float(time[-1]))
        time = np.asarray(time, dtype=np.float32)
        parent = viewbox.scene
        self.view_fill = None
        self.view_frame = None

        if highlight:
            starts, ends = zip(*[(min(s, e), max(s, e)) for s, e in highlight])
            c = list(Color(highlight_color).rgba)
            c[3] = 0.5
            _rect_mesh(starts, ends, 0., self.height, c, parent, 100)

        if bad is not None and np.any(bad):
            from ..plot._layers import runs_of
            step = time[-1] - time[-2] if len(time) > 1 else 1.
            edges = np.append(time, time[-1] + step)
            starts, ends = runs_of(bad)
            _bars(edges[starts], edges[ends], *self.BAD, '#444444', parent, 200)

        for (_, spans, color), (y0, y1) in zip(marks, lanes):
            if spans:
                x0, x1 = np.array(spans, dtype=np.float32).T
                _bars(np.minimum(x0, x1), np.maximum(x0, x1), y0, y1, color, parent, 250)

        if event_times is not None and len(event_times):
            ev = np.asarray(event_times, dtype=np.float32)
            pos = np.empty((2 * len(ev), 2), dtype=np.float32)
            pos[0::2, 0] = pos[1::2, 0] = ev
            pos[0::2, 1], pos[1::2, 1] = self.EVENTS
            line = scene.Line(pos=pos, color='#888888', width=1, connect='segments',
                              parent=parent)
            line.order = 300

        self._add_traces(time, traces, parent)

        self.view_fill = _rect_mesh([0.], [1.], 0., self.height, (0.2, 0.2, 0.2, 0.15),
                                    parent, 1000)
        self.view_frame = scene.Line(pos=np.zeros((5, 2), dtype=np.float32),
                                     color='#222222', width=1.5, parent=parent)
        self.view_frame.order = 1001

    def _add_traces(self, time, traces, parent) -> None:
        """The lines of the signal, downsampled and scaled into `signal`
        (the range of the valid values without the extreme 0.5% on
        either side)."""
        lines = []
        for data, color in traces:
            if ma.is_masked(data):
                values = np.where(np.asarray(data.mask, dtype=bool), np.nan,
                                  np.asarray(data.data, dtype=np.float32))
            else:
                values = np.asarray(data, dtype=np.float32)
            values = np.asarray(values, dtype=np.float32)
            factor = max(1, len(values) // (self.MAX_POINTS // 2))
            pos, _ = _minmax_downsample(time, values, np.zeros(len(values), dtype=bool),
                                        factor)
            lines.append((pos, color))
        if not lines:
            return
        ys = np.concatenate([pos[:, 1] for pos, _ in lines])
        ys = ys[np.isfinite(ys)]
        if not len(ys):
            return
        lo, hi = np.percentile(ys, [0.5, 99.5])
        if hi - lo < 1e-10:
            lo, hi = lo - 0.5, hi + 0.5
        b, t = self.signal
        for pos, color in lines:
            color = list(Color(color).rgba)
            color[3] = self.TRACE_ALPHA
            pos = pos.copy()
            pos[:, 1] = b + (t - b) * (np.clip(pos[:, 1], lo, hi) - lo) / (hi - lo)
            line = scene.Line(pos=pos, color=color, width=1, connect='strip',
                              antialias=False, parent=parent)
            line.order = 500
            line.set_gl_state('translucent', depth_test=False)

    def set_view(self, x_min: float, x_max: float) -> None:
        """Show the current view from `x_min` to `x_max`."""
        y0, y1 = 0.5, self.height - 0.5
        self.view_fill.set_data(
            vertices=np.array([[x_min, y0], [x_max, y0], [x_max, y1], [x_min, y1]],
                              dtype=np.float32),
            faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
            color=(0.2, 0.2, 0.2, 0.15))
        self.view_frame.set_data(pos=np.array(
            [[x_min, y0], [x_max, y0], [x_max, y1], [x_min, y1], [x_min, y0]],
            dtype=np.float32))
