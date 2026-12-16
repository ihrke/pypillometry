"""Main VisPy canvas with subplot grid for GPU viewer with LOD support."""

import numpy as np
from vispy import scene
from vispy.scene import SceneCanvas
from typing import List, Dict, Optional

from .visuals import (LODLine, LODBand, DynamicMaskRegions, DynamicEventMarkers, SelectionRegion,
                      HighlightRegion, LayerLanes, OverviewBand, OverviewFrame,
                      _RowTicker, _bars, mark_lanes, label_box, MARK_FONT_SIZE,
                      _AxisWidget, _TimeAxisWidget,
                      _share_fonts, layer_lane_colors)
from .navigation import NavigationHandler
from ._lines import LINE_MARK_COLORS, LINES_OFF, LineEditor
from ._regions import Region
from . import _qt
from ..units import _ms_to


# Color palette for eyes - each eye gets a distinct color
# Supports arbitrary number of eyes by cycling through the palette
EYE_COLOR_PALETTE = [
    '#0066CC',  # Blue
    '#CC0000',  # Red
    '#00AA00',  # Green
    '#AA00AA',  # Purple
    '#00AAAA',  # Cyan
    '#AAAA00',  # Yellow/Olive
    '#FF6600',  # Orange
    '#6600FF',  # Violet
]

# default colors of the arrays in a plot (arrays and extra_plots)
ARRAY_COLORS = EYE_COLOR_PALETTE

# default colors of the overlays (distinct from the colors of the eyes)
OVERLAY_COLORS = [
    '#00AA00',  # Green
    '#AA00AA',  # Purple
    '#00AAAA',  # Cyan
    '#AAAA00',  # Yellow
    '#FF6600',  # Orange
    '#6600FF',  # Violet
    '#FF0066',  # Pink
    '#006666',  # Teal
]


def _union_mask(masks) -> Optional[np.ndarray]:
    """The union of the masks of the channels in one row (None if nothing
    is masked); None stands for a channel without a mask."""
    out = None
    for m in masks:
        if m is None:
            continue
        m = np.asarray(m, dtype=bool)
        out = m.copy() if out is None else out | m
    return out if out is not None and out.any() else None


def _union_mask_of(arrays) -> Optional[np.ndarray]:
    """The union of the masks of the (data) arrays in one row; only masked
    arrays have one."""
    return _union_mask([None if np.ma.getmask(a) is np.ma.nomask else a.mask
                        for a in arrays])


def _short_label(row) -> str:
    """Label of a row of the layer panel; policies are shortened to fit
    the width of the y-axes (e.g., 'policy "default"')."""
    if row.kind == "policy":
        return "policy " + row.label.split(", ", 1)[-1]
    return row.label


class ViewerCanvas(SceneCanvas):
    """GPU-accelerated viewer canvas with Level of Detail support."""
    
    def __init__(self, data, mode='eyedata', time_axis=None, variables=None,
                 eyes=None, overlays=None, extra_plots=None, extra_labels=None, highlight=None, highlight_color='lightblue',
                 sample_index=False, show_layers=False, layers_kw=None,
                 overlay_arrays=None, colors=None, show_bands=True,
                 overlay_behind=None, show_overview=True, marks=None,
                 units="sec", regions=None, lines=None, lines_off=()) -> None:
        """Initialize the viewer canvas.
        
        Parameters
        ----------
        data : EyeData or dict
            In 'eyedata' mode: EyeData object with tx and data attributes.
            In 'arrays' mode: dict mapping plot labels to lists of arrays.
        mode : str
            'eyedata' for EyeData objects, 'arrays' for raw numpy arrays.
        time_axis : ndarray
            Time vector (in `units`).
        variables : list of str, optional
            For EyeData mode: filter modalities to display ('pupil', 'x', 'y').
        eyes : list of str, optional
            For EyeData mode: filter which eyes to display.
            If None, all available eyes are detected and displayed.
        overlays : dict, optional
            Overlays for EyeData mode.
        extra_plots : dict, optional
            For EyeData mode: additional arrays to plot as separate subplots.
            Dict mapping label to list of arrays.
        extra_labels : dict, optional
            For EyeData mode: legend names of the arrays in `extra_plots`
            (dict mapping label to list of names); default "<label> #i".
        highlight : Intervals or dict, optional
            Intervals to highlight.
        highlight_color : str
            Color for highlighted regions.
        sample_index : bool
            True if the x-axis is in sample indices (arrays without time).
        show_layers : bool
            For EyeData mode: start with the panel with the mask layers of
            the shown channels (see
            :meth:`~pypillometry.plot.PlotNamespace.plot_masked`); the L key
            shows or hides it.
        layers_kw : dict, optional
            options of the layer panel: `layers`, `policies`, `show_nan`
            and `colors` (dict channel -> color).
        overlay_arrays : dict, optional
            For EyeData mode: arrays to overlay, ``{key: array}``; the key
            says on which plot (see `_overlay_panel`) and is the label.
        colors : dict, optional
            Colors of the traces, ``{name: color}`` (see `view`); the
            keys used are collected in `used_color_keys`.
        show_bands : bool
            For EyeData mode: start with the uncertainty bands of the
            channels shown (``<key>_lower`` to ``<key>_upper``); the B key
            shows or hides them.
        overlay_behind : list of str, optional
            overlays drawn behind the data (see `view`); the names used are
            collected in `used_behind_keys`.
        show_overview : bool
            Start with the overview band at the bottom (see
            `_build_overview`); the V key shows or hides it.
        marks : list of (name, spec), optional
            Sets of marks (see `view`, checked by `_check_marks`): `spec`
            is a layer name, Intervals or a boolean array; shown as lanes
            in a strip above the plots and in the overview band.
        regions : list of Region, optional
            regions shown as selected from the start (in `units`)
        lines : list of ReferenceLine, optional
            reference lines (ms); those drawn are added, see `LineEditor`
        lines_off : list of ReferenceLine
            those the data deviate from; the view starts at the first one
        """
        self.mode = mode
        
        if mode == 'eyedata':
            title = f'Viewer - {getattr(data, "name", "Unknown")}'
            self.eyedata = data
            # Auto-detect eyes if not provided
            if eyes is None:
                self.eyes_filter = data.eyes  # Use the eyes property to get all available eyes
            else:
                self.eyes_filter = eyes
        else:
            title = 'Viewer - Arrays'
            self.eyedata = None
            self.plot_spec = data  # dict of {label: [arrays]}
            self.eyes_filter = None
        
        super().__init__(
            keys='interactive',
            size=(1400, 800),
            bgcolor='white',
            title=title
        )
        
        self.unfreeze()
        self.colors = dict(colors or {})
        self.used_color_keys = set()
        self.overlay_behind = set(overlay_behind or [])
        self.used_behind_keys = set()
        self.overlays = {var: dict(d) for var, d in (overlays or {}).items()}
        self.overlay_bands = {}     # label -> (lower, upper) of dict overlays
        self.extra_plots = extra_plots or {}  # {label: [arrays]} for extra subplots
        self.extra_labels = extra_labels or {}  # {label: [names]} for the legend
        self.highlight = highlight
        self.highlight_color = highlight_color
        self.sample_index = sample_index
        if variables is not None:   # the limits of a band are drawn as the band
            from ..plot._bands import without_band_variables
            variables = without_band_variables(list(variables))
        self.variables_filter = variables  # Store the filter for later use
        
        self.time_axis = time_axis
        self.units = units
        self.data_min = float(self.time_axis[0])
        self.data_max = float(self.time_axis[-1])
        
        if mode == 'eyedata':
            self.available_modalities = self._detect_modalities()
            # Apply variables filter
            if variables is not None:
                self.available_modalities = {
                    k: v for k, v in self.available_modalities.items() 
                    if k in variables
                }
            self._place_overlay_arrays(overlay_arrays or {})
        else:
            # For array mode, plot_spec keys become the "modalities"
            self.available_modalities = None

        # mask layers of the shown channels (EyeData mode): the panel is
        # built when it is first shown (show_layers or the L key)
        self.layer_rows = None
        self.layer_lanes: Optional[LayerLanes] = None
        self.layer_panel = None  # (y_axis, viewbox) once built
        self.layers_visible = False
        self._layers_kw = dict(layers_kw or {})
        self.layer_keys = []
        self.layer_colors: Dict[str, str] = {}
        self._layer_row = None
        self._legend_view = None
        self._x_axis = None
        # overview band at the bottom (built when it is first shown)
        self.overview: Optional[OverviewBand] = None
        self._overview_view = None
        self._overview_frame = None
        self.overview_visible = bool(show_overview)
        self._marks_spec = list(marks or [])
        self.marks: List[tuple] = []   # [(name, spans, color)]
        self._marks_view = None
        self._strip_labels: List[tuple] = []   # [(name, x, y, color)] above the plots
        self._strip_box = None
        self._strip_parent = None
        self.active_mark: Optional[int] = None   # set of marks of N and P (K)
        self._mark_jump = None   # (set, index, x-range) of the last jump
        self._current_mark_visuals: List = []   # the current mark (last jump)
        self._mark_strip_lanes: List[tuple] = []   # y-ranges of the lanes above the plots
        if mode == 'eyedata':
            self.layer_keys = [m for mods in self.available_modalities.values()
                               for m in mods]
        
        self.has_events = (
            mode == 'eyedata' and
            len(data.events) > 0
        )
        
        # Visibility states
        self.events_visible = True
        self.masks_visible = True
        self.bands_visible = bool(show_bands)
        self.bands: List[LODBand] = []
        
        # Selection mode state
        self.selection_mode = False
        self.selection_drag_start = None  # (viewbox_idx, x_time, viewbox, position) or None
        self.selection_preview = None  # Temporary preview rectangle
        self.selection_regions: Dict[str, SelectionRegion] = {}  # var_type -> SelectionRegion
        self.regions: List[Region] = list(regions or [])   # in the order they were added
        
        # Y-axis zoom state
        self.manual_y_ranges: Dict[int, tuple] = {}  # {vb_idx: (y_min, y_max)} for manual Y ranges
        # robust y-limits (Y key): local level +- ROBUST_K robust SDs
        self.ylim_robust = False
        self._robust_cache: Dict[tuple, tuple] = {}
        self.robust_k: Dict[str, float] = {}   # plot -> k (Shift+Up/Down), else ROBUST_K
        self._mouse_pos = None  # Track last mouse position for Y-axis zoom
        
        # Storage for visuals
        self.lod_lines: List[LODLine] = []
        self.channel_lines: Dict[str, LODLine] = {}   # those of the eyes by channel
        self.overlay_lines: List[LODLine] = []
        self.overlay_info: List[tuple] = []  # [(label, color, var_type), ...]
        self.mask_regions: List[DynamicMaskRegions] = []
        self.event_markers: List[DynamicEventMarkers] = []
        self.highlight_regions: Dict[str, HighlightRegion] = {}  # var_type -> HighlightRegion
        
        self.grid = self.central_widget.add_grid(spacing=0)
        self.marks = self._mark_spans()
        
        self.viewboxes: List[scene.ViewBox] = []
        self.view_types: List[str] = []
        self._create_subplots()
        
        self.navigation = NavigationHandler(
            self.viewboxes, 
            data_min=self.data_min,
            data_max=self.data_max
        )
        
        self._plot_all_data()
        self._plot_overlays()
        self._create_selection_regions()
        self._create_highlight_regions()
        self._create_legend()
        self._last_x_range = (self.data_min, self.data_max)
        self._place_overview()
        _share_fonts(self)
        self._set_initial_view()  # sets _last_x_range
        if show_layers and self.layer_keys:
            self._show_layer_panel()
        self.line_editor = LineEditor(self, lines, lines_off)
        if self.marks and self.marks[0][0] == LINES_OFF:
            self._go_to_mark(0)
        
        self.freeze()
    
    #: variables of the eyes shown by default, and their axis labels
    STANDARD_VARIABLES = {'pupil': 'Pupil', 'x': 'Gaze X', 'y': 'Gaze Y'}

    def _detect_modalities(self) -> Dict[str, List[str]]:
        """Channels to show for each variable: ``{variable: [channels]}``
        (e.g., ``{'pupil': ['left_pupil', 'right_pupil']}``) of the eyes in
        `eyes_filter`.

        The variables are pupil, x and y, and other variables of the eyes
        in `variables_filter` (e.g., ``"pupilsmooth"`` for
        ``left_pupilsmooth``), in this order.
        """
        variables = list(self.STANDARD_VARIABLES)
        variables += [v for v in (self.variables_filter or []) if v not in variables]
        grouped = {}
        for var in variables:
            for eye in self.eyes_filter:
                key = f"{eye}_{var}"
                if key in self.eyedata.data and len(self.eyedata.data[key]) > 0:
                    grouped.setdefault(var, []).append(key)
        return grouped
    
    def _place_overlay_arrays(self, arrays) -> None:
        """Add the overlay `arrays` (``{key: array}``) to the overlays of
        the plots their keys name (see `_overlay_panel`)."""
        from . import _overlay_panel
        from ..plot._bands import BAND_SUFFIXES
        panels = list(self.available_modalities)
        for key, arr in arrays.items():
            # the limits of the band of another array are drawn as its band
            if any(key.endswith(s) and key[:-len(s)] in arrays for s in BAND_SUFFIXES):
                continue
            band = tuple(arrays.get(key + s) for s in BAND_SUFFIXES)
            if all(b is not None for b in band):
                self.overlay_bands[key] = band
            panel = _overlay_panel(key, panels, list(self.eyedata.eyes)) if panels else None
            if panel is None:
                print(f"Warning: overlay {key!r}: no plot to draw it on "
                      f"(plots: {', '.join(panels) or 'none'})")
                continue
            self.overlays.setdefault(panel, {})[key] = arr

    def _get_modality_color(self, modality: str) -> str:
        """Get color for a modality based on its eye's position in eyes_filter.
        
        Parameters
        ----------
        modality : str
            Modality name like 'left_pupil', 'right_x', etc.
            
        Returns
        -------
        str
            Hex color code for the modality.
        """
        # Extract eye name from modality (e.g., 'left_pupil' -> 'left')
        parts = modality.split('_', 1)
        if len(parts) == 2:
            eye = parts[0]
            try:
                eye_idx = self.eyes_filter.index(eye)
                return EYE_COLOR_PALETTE[eye_idx % len(EYE_COLOR_PALETTE)]
            except (ValueError, AttributeError):
                pass
        return '#666666'  # Fallback color
    
    def _color(self, keys, default) -> str:
        """Color of a trace: that of the first of `keys` in `colors`, else
        `default`."""
        for key in keys:
            if key in self.colors:
                self.used_color_keys.add(key)
                return self.colors[key]
        return default

    def _channel_color(self, modality: str) -> str:
        """Color of a channel of the eyes (e.g., 'left_pupil'): given for
        the channel or its eye, else the color of the eye."""
        return self._color([modality, modality.split('_', 1)[0]],
                           self._get_modality_color(modality))

    def _array_traces(self, label: str, arrays, names=None) -> List[tuple]:
        """Legend names and colors of the `arrays` in the plot `label`
        (arrays or extra_plots): the color given for the name of the array
        (`names`, e.g. channels in aux, else "<label> #i"), its eye (channels
        in aux) or the plot, else from `ARRAY_COLORS`."""
        out = []
        for i in range(len(arrays)):
            if names:
                name = names[i]
            else:
                name = label if len(arrays) == 1 else f"{label} #{i+1}"
            keys = [name]
            eye = name.split('_', 1)[0]
            if names and self.eyes_filter and eye in self.eyes_filter:
                keys.append(eye)
            keys.append(label)
            out.append((name, self._color(keys, ARRAY_COLORS[i % len(ARRAY_COLORS)])))
        return out

    def _overlay_color(self, label: str, idx: int) -> str:
        """Color of the overlay `label`: given for the label or, for an
        overlay from an EyeData object ("<name> <eye>"), for the name of the
        object, else the `idx`-th of `OVERLAY_COLORS`."""
        keys = [label]
        base, _, eye = label.rpartition(' ')
        if base and self.eyes_filter and eye in self.eyes_filter:
            keys.append(base)
        return self._color(keys, OVERLAY_COLORS[idx % len(OVERLAY_COLORS)])

    def _create_subplots(self) -> None:
        row = 0
        if self.marks:
            self._create_marks_strip()
            row = 1
        
        if self.mode == 'eyedata':
            # EyeData mode: one subplot per variable (standard labels for
            # pupil, x and y, the name for other variables)
            for var_type in self.available_modalities:
                label = self.STANDARD_VARIABLES.get(var_type, var_type)
                self._add_subplot(row, label, var_type)
                row += 1
            
            # Add extra_plots subplots (additional arrays below EyeData)
            for label in self.extra_plots.keys():
                # Use 'extra_<label>' as var_type to distinguish from EyeData modalities
                self._add_subplot(row, label, f'extra_{label}')
                row += 1

            # row of the layer panel; while it is hidden, the x-axis and
            # the legend move up (an empty row of the grid takes space)
            self._layer_row = row
        else:
            # Array mode: use dict keys as labels
            for label in self.plot_spec.keys():
                self._add_subplot(row, label, label)
                row += 1
        
        if self.viewboxes:
            x_axis = _TimeAxisWidget(None if self.sample_index else self.units)
            self.grid.add_widget(x_axis, row=row, col=1)
            x_axis.link_view(self.viewboxes[-1])  # the panels share the x range
            self._x_axis = x_axis
            self._x_axis_row = row
    
    def _mark_spans(self) -> List[tuple]:
        """The marks as ``[(name, spans, color)]``, `spans` a list of
        (start, end) in x-axis units: a layer where it is set in any of
        the shown channels, Intervals, or the runs of a boolean array. The
        color is given in `colors` for the name, else that of the layer or
        one of `OVERLAY_COLORS` in turn."""
        from ..plot._layers import LAYER_COLORS, runs_of
        from ..eyedata.eyedatadict import REC_LAYERS
        from . import _intervals_to_axis
        time = np.asarray(self.time_axis, dtype=np.float64)
        step = time[-1] - time[-2] if len(time) > 1 else 1.
        edges = np.append(time, time[-1] + step)
        out, i = [], 0
        for name, spec in self._marks_spec:
            if isinstance(spec, str):
                dd = self.eyedata.data
                if spec in REC_LAYERS:
                    mask = np.asarray(dd.get_rec_layer(spec), dtype=bool)
                else:
                    mask = np.zeros(len(time), dtype=bool)
                    for k in self.layer_keys:
                        mask |= np.asarray(dd.get_layer(k, spec), dtype=bool)
                default = LAYER_COLORS.get(spec)
            elif hasattr(spec, 'intervals'):
                spans = _intervals_to_axis(spec, self.time_axis, self.sample_index,
                                           self.units)
                mask, default = None, None
            else:
                mask, default = np.asarray(spec, dtype=bool), None
            if mask is not None:
                starts, ends = runs_of(mask)
                spans = list(zip(edges[starts].tolist(), edges[ends].tolist()))
            if hasattr(spec, 'intervals'):
                default = LINE_MARK_COLORS.get(name)
            if default is None:
                default = OVERLAY_COLORS[i % len(OVERLAY_COLORS)]
                i += 1
            out.append((name, spans, self._color([name], default)))
        return out

    #: height of a lane of the marks strip, and the gap between lanes (pixels)
    MARK_LANE, MARK_GAP = 4., 8.

    def _create_marks_strip(self) -> None:
        """The strip with the lanes of the marks above the plots (grid row
        0); its x-range follows the plots (`_update_lod_visuals`)."""
        n = len(self.marks)
        lanes = mark_lanes(n, 3., self.MARK_LANE, self.MARK_GAP)
        self._mark_strip_lanes = lanes
        height = lanes[0][1] + 7.   # room for the frame of the active set
        # the view in a widget that does not clip its children: the names
        # are left of it, in the column of the y-axes (a widget in that
        # column of the grid upsets the layout of the plots)
        box = scene.Widget()
        box.height_min = box.height_max = height
        box.stretch = (1, 0.0001)
        self.grid.add_widget(box, row=0, col=1)
        view = scene.ViewBox()
        view.camera = scene.PanZoomCamera(aspect=None)
        view.camera.interactive = False
        box.add_widget(view)
        for (_, spans, color), (y0, y1) in zip(self.marks, lanes):
            if spans:
                x0, x1 = np.array(spans, dtype=np.float64).T
                _bars(np.minimum(x0, x1), np.maximum(x0, x1), y0, y1, color,
                      view.scene, 100)
        self._marks_view = (view, height)
        for (name, _, color), (y0, y1) in zip(self.marks, lanes):
            # widget coordinates: y downwards from the top
            pos = (-6., height - (y0 + y1) / 2)
            text = scene.Text(name, pos=pos, color=color,
                              font_size=MARK_FONT_SIZE, bold=True, anchor_x="right",
                              anchor_y="center", parent=box)
            text.order = 10   # above the frame of the active set
            self._strip_labels.append((name, *pos, color))
        self._strip_parent = box
        self._set_active_mark(0)

    def _set_active_mark(self, idx: Optional[int]) -> None:
        """Make the set of marks `idx` the one of the N and P keys; its
        names are framed above the plots and in the overview band."""
        self.active_mark = idx
        self._mark_jump = None
        if self._current_mark_visuals:
            self._show_current_mark(None)
        if self._strip_parent is not None and idx is not None:
            name, x, y, color = self._strip_labels[idx]
            self._strip_box = label_box(self._strip_parent, name, x, y, color,
                                        self._strip_box)
        if self._overview_frame is not None:
            self._overview_frame.set_active(idx)

    def _cycle_marks(self) -> None:
        """The next set of marks becomes the active one (K key)."""
        if not self.marks:
            return
        idx = 0 if self.active_mark is None else (self.active_mark + 1) % len(self.marks)
        self._set_active_mark(idx)
        self.update()

    def _step_mark(self, direction: int) -> None:
        """Center the view (same width) on the next (`direction` 1) or
        previous (-1) mark of the active set (N and P keys): the one after
        the last jump if the view has not moved since, else the first
        whose center is right (left) of the center of the view."""
        if self.active_mark is None or not self.marks:
            return
        spans = self._active_spans()
        if not spans:
            return
        centers = np.array([(s + e) / 2 for s, e in spans])
        jump = self._mark_jump
        if jump is not None and jump[0] == self.active_mark and \
                jump[2] == self._last_x_range:
            idx = jump[1] + direction
        else:
            x_min, x_max = self._last_x_range
            center = (x_min + x_max) / 2
            eps = 1e-9 * max(1., abs(center))
            if direction > 0:
                idx = int(np.searchsorted(centers, center + eps, side='left'))
            else:
                idx = int(np.searchsorted(centers, center - eps, side='right')) - 1
        if 0 <= idx < len(centers):
            self._go_to_mark(idx)

    def _active_spans(self) -> List[tuple]:
        """The marks of the active set, in order."""
        return sorted((min(s, e), max(s, e)) for s, e in self.marks[self.active_mark][1])

    def _go_to_mark(self, idx: int) -> None:
        """Center the view (same width) on the mark `idx` of the active set."""
        spans = self._active_spans()
        self._center_view_on(sum(spans[idx]) / 2)
        self._mark_jump = (self.active_mark, idx, self._last_x_range)
        self._show_current_mark(spans[idx], self.marks[self.active_mark][2])

    def _show_current_mark(self, span: Optional[tuple], color=None) -> None:
        """Show the mark `span` (start, end) as the current one: a light
        area with a thin line at either end in the plots and a frame around
        its bar above the plots (None: no current mark)."""
        from vispy.color import Color
        from .visuals import _rect_mesh
        for vis in self._current_mark_visuals:
            vis.parent = None
        self._current_mark_visuals = []
        if span is None:
            self.update()
            return
        x0, x1 = span
        fill = list(Color(color).rgba)
        fill[3] = 0.12
        for viewbox in self.viewboxes:
            mesh = _rect_mesh([x0], [x1], -1e9, 1e9, fill, viewbox.scene, 450)
            pos = np.array([[x0, -1e9], [x0, 1e9], [x1, -1e9], [x1, 1e9]], dtype=np.float32)
            line = scene.Line(pos=pos, color=color, width=1.5, connect='segments',
                              parent=viewbox.scene)
            line.order = 460
            line.set_gl_state('translucent', depth_test=False)
            self._current_mark_visuals += [mesh, line]
        if self._marks_view is not None and self.active_mark is not None:
            view, _ = self._marks_view
            y0, y1 = self._mark_strip_lanes[self.active_mark]
            y0, y1 = y0 - 2., y1 + 2.
            pos = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]],
                           dtype=np.float32)
            frame = scene.Line(pos=pos, color='#222222', width=1.5, parent=view.scene)
            frame.order = 200
            self._current_mark_visuals.append(frame)
        self.update()

    def _add_subplot(self, row: int, label: str,
                     var_type: str) -> tuple[scene.AxisWidget, scene.ViewBox]:
        """Add a single subplot with y-axis and viewbox."""
        y_axis = _AxisWidget(
            orientation='left',
            axis_label=label,
            axis_label_margin=55,
            tick_label_margin=5,
        )
        y_axis.stretch = (0.08, 1)
        self.grid.add_widget(y_axis, row=row, col=0)
        
        viewbox = self.grid.add_view(row=row, col=1, border_color='#cccccc')
        viewbox.stretch = (1, 1)  # Equal vertical stretch for all plot viewboxes
        viewbox.height_min = 50   # Minimum height to prevent zero-size during layout
        
        camera = scene.PanZoomCamera(aspect=None)
        camera.interactive = False
        viewbox.camera = camera
        
        y_axis.link_view(viewbox)
        y_axis.stretch = (0.08, 1)  # Fixed width, equal vertical stretch
        y_axis.height_min = 50     # Match viewbox min height
        
        self.viewboxes.append(viewbox)
        self.view_types.append(var_type)
        return y_axis, viewbox
    
    def _plot_all_data(self) -> None:
        time = self.time_axis
        
        n_points = len(time)
        lod_factors = self._get_lod_factors(n_points)
        
        if self.mode == 'eyedata':
            self._plot_eyedata(time, lod_factors)
        else:
            self._plot_arrays(time, lod_factors)
    
    def _get_lod_factors(self, n_points: int) -> tuple[int, ...]:
        """Determine LOD factors based on data length."""
        if n_points > 1000000:
            return (1, 10, 100, 1000)
        elif n_points > 100000:
            return (1, 10, 100)
        elif n_points > 10000:
            return (1, 10)
        else:
            return (1,)
    
    def _plot_eyedata(self, time: np.ndarray, lod_factors: tuple) -> None:
        """Plot EyeData modalities with masks, events and uncertainty bands."""
        from ..plot._bands import band_keys
        event_times = None
        event_labels = None
        if self.has_events:
            event_times = _ms_to(self.eyedata.events.onsets, self.units).astype(np.float32)
            event_labels = list(self.eyedata.events.labels)
        
        for idx, (viewbox, var_type) in enumerate(zip(self.viewboxes, self.view_types)):
            # Check if this is an extra_plots subplot
            if var_type.startswith('extra_'):
                # Extract the label from 'extra_<label>'
                label = var_type[6:]  # Remove 'extra_' prefix
                arrays = self.extra_plots.get(label, [])
                
                # Add mask regions (orange highlights): union of all arrays
                mask = _union_mask_of(arrays)
                if mask is not None:
                    self.mask_regions.append(DynamicMaskRegions(viewbox, time, mask))
                
                # Add event markers to extra plots too
                if event_times is not None:
                    event_vis = DynamicEventMarkers(
                        viewbox, event_times, event_labels, 
                        show_labels=False  # No labels on extra plots
                    )
                    self.event_markers.append(event_vis)
                
                # Plot the arrays
                traces = self._array_traces(label, arrays, self.extra_labels.get(label))
                for arr, (_, color) in zip(arrays, traces):
                    
                    # Handle masked arrays
                    mask = None
                    if isinstance(arr, np.ma.MaskedArray):
                        mask = arr.mask.astype(int) if arr.mask is not np.ma.nomask else None
                        arr = arr.data
                    
                    # Convert to float32 for GPU rendering
                    arr = np.asarray(arr, dtype=np.float32)
                    
                    lod_line = LODLine(
                        viewbox, time, arr, color,
                        mask=mask,
                        lod_factors=lod_factors
                    )
                    self.lod_lines.append(lod_line)
                continue
            
            # Standard EyeData modality plotting
            modalities = self.available_modalities.get(var_type, [])
            
            # Add mask regions: union of the masks of all channels in the row
            masks = []
            for modality in modalities:
                try:
                    masks.append(self.eyedata.data.mask.get(modality))
                except (AttributeError, KeyError):
                    pass
            mask = _union_mask(masks)
            if mask is not None:
                self.mask_regions.append(DynamicMaskRegions(viewbox, time, mask))
            
            # Add event markers (labels only in first plot)
            if event_times is not None:
                show_labels = (idx == 0)  # Only first viewbox shows labels
                event_vis = DynamicEventMarkers(
                    viewbox, event_times, event_labels, 
                    show_labels=show_labels
                )
                self.event_markers.append(event_vis)
            
            # Add LOD lines
            for modality in modalities:
                data = self.eyedata[modality]
                color = self._channel_color(modality)
                
                # Get mask for this modality
                mask = None
                try:
                    mask = self.eyedata.data.mask.get(modality)
                except (AttributeError, KeyError):
                    pass
                
                lod_line = LODLine(
                    viewbox, time, data, color,
                    mask=mask,
                    lod_factors=lod_factors
                )
                self.lod_lines.append(lod_line)
                self.channel_lines[modality] = lod_line
                band = band_keys(self.eyedata.data, modality)
                if band is not None:
                    vis = LODBand(viewbox, time, self.eyedata.data[band[0]],
                                  self.eyedata.data[band[1]], color, lod_factors=lod_factors)
                    vis.set_visible(self.bands_visible)
                    self.bands.append(vis)
    
    def _plot_arrays(self, time: np.ndarray, lod_factors: tuple) -> None:
        """Plot raw numpy arrays."""
        for viewbox, var_type in zip(self.viewboxes, self.view_types):
            arrays = self.plot_spec.get(var_type, [])
            
            # Add mask regions (orange highlights): union of all arrays
            mask = _union_mask_of(arrays)
            if mask is not None:
                self.mask_regions.append(DynamicMaskRegions(viewbox, time, mask))
            
            for arr, (_, color) in zip(arrays, self._array_traces(var_type, arrays)):
                # Handle masked arrays
                mask = None
                if isinstance(arr, np.ma.MaskedArray):
                    mask = arr.mask.astype(int) if arr.mask is not np.ma.nomask else None
                    arr = arr.data
                
                # Convert to float32 for GPU rendering
                arr = np.asarray(arr, dtype=np.float32)
                
                lod_line = LODLine(
                    viewbox, time, arr, color,
                    mask=mask,
                    lod_factors=lod_factors
                )
                self.lod_lines.append(lod_line)
    
    def _plot_overlays(self) -> None:
        """Plot overlay timeseries on top of existing data."""
        if not self.overlays:
            return
        
        time = self.time_axis
        n_points = len(time)
        
        # Determine LOD factors based on data length
        if n_points > 1000000:
            lod_factors = (1, 10, 100, 1000)
        elif n_points > 100000:
            lod_factors = (1, 10, 100)
        elif n_points > 10000:
            lod_factors = (1, 10)
        else:
            lod_factors = (1,)
        
        for viewbox, var_type in zip(self.viewboxes, self.view_types):
            overlay_dict = self.overlays.get(var_type, {})
            if not overlay_dict:
                continue
            
            color_idx = 0
            for label, data_spec in overlay_dict.items():
                # Get the data
                if isinstance(data_spec, str):
                    # It's a key in eyedata.data
                    try:
                        data = self.eyedata.data[data_spec]
                    except (KeyError, AttributeError):
                        print(f"Warning: overlay '{label}' key '{data_spec}' not found in data")
                        continue
                else:
                    # It's an array
                    data = np.asarray(data_spec)
                
                if len(data) != n_points:
                    print(f"Warning: overlay '{label}' has {len(data)} points, expected {n_points}")
                    continue
                
                color = self._overlay_color(label, color_idx)
                color_idx += 1
                
                # Create overlay line (no mask, slightly thinner than main signal)
                overlay_line = LODLine(
                    viewbox, time, data, color,
                    mask=None,
                    width=1.5,
                    lod_factors=lod_factors,
                    order=self._overlay_order(label)
                )
                self.overlay_lines.append(overlay_line)
                
                band = self._overlay_band(var_type, label, data_spec)
                if band is not None:
                    vis = LODBand(viewbox, time, band[0], band[1], color,
                                  lod_factors=lod_factors)
                    vis.set_visible(self.bands_visible)
                    self.bands.append(vis)

                # Store info for legend
                self.overlay_info.append((label, color, var_type))
    
    def _overlay_order(self, label: str) -> int:
        """Draw order of the overlay `label`: on top of the data (2000 + i),
        or behind it (500 + i, above the bands and the highlights) if it or,
        for an overlay from an EyeData object, its name is in
        `overlay_behind`."""
        base, _, eye = label.rpartition(' ')
        keys = [label] + ([base] if base and self.eyes_filter and eye in self.eyes_filter
                          else [])
        hit = [k for k in keys if k in self.overlay_behind]
        self.used_behind_keys.update(hit)
        return (500 if hit else 2000) + len(self.overlay_lines)

    def _overlay_band(self, var_type, label, data_spec) -> Optional[tuple]:
        """The (lower, upper) limits of the band of an overlay, or None:

        - an array of a dict in `overlay`: the arrays ``<key>_lower`` and
          ``<key>_upper`` of the dict
        - a variable of an EyeData object in `overlay`: its variables
          ``<var>_lower`` and ``<var>_upper`` (overlays with the same label)
        - a key of the data (`overlay_pupil` etc.): ``<key>_lower`` and
          ``<key>_upper`` in the data
        """
        from ..plot._bands import BAND_SUFFIXES, band_keys
        if label in self.overlay_bands:
            return self.overlay_bands[label]
        if isinstance(data_spec, str):
            keys = band_keys(self.eyedata.data, data_spec)
            return None if keys is None else tuple(self.eyedata.data[k] for k in keys)
        band = tuple(self.overlays.get(var_type + s, {}).get(label) for s in BAND_SUFFIXES)
        return band if all(b is not None for b in band) else None

    def _create_legend(self) -> None:
        """Create a fixed legend bar below the plots with eye colors and overlays."""
        # Get the row after x-axis
        legend_row = getattr(self, '_x_axis_row', len(self.view_types)) + 1
        
        # Create a viewbox for the legend (no camera interaction)
        legend_view = self.grid.add_view(row=legend_row, col=0, col_span=2, border_color=None)
        legend_view.camera = scene.PanZoomCamera(aspect=None)
        legend_view.camera.interactive = False
        legend_view.height_min = 30  # Fixed height in pixels
        legend_view.height_max = 30  # Same as min to prevent stretching
        legend_view.stretch = (1, 0.0001)  # Near-zero vertical stretch
        self._legend_view = legend_view
        
        # Build legend items based on mode
        legend_items = []
        
        if self.mode == 'eyedata':
            # one entry per eye, or per channel if its channels differ in color
            shown = [m for mods in self.available_modalities.values() for m in mods]
            for eye in self.eyes_filter:
                channel_colors = {m: self._channel_color(m) for m in shown
                                  if m.split('_', 1)[0] == eye}
                if len(set(channel_colors.values())) == 1:
                    legend_items.append((f"{eye.capitalize()} eye",
                                         next(iter(channel_colors.values())), None))
                else:
                    legend_items.extend((m, c, None) for m, c in channel_colors.items())
            
            # Add overlay entries
            for label, color, var_type in self.overlay_info:
                plot_label = {'pupil': 'P', 'x': 'X', 'y': 'Y'}.get(var_type, var_type)
                legend_items.append((f"{label} [{plot_label}]", color, var_type))
            
            # Add extra_plots entries (a single array: the label of the plot)
            for plot_label, arrays in self.extra_plots.items():
                traces = self._array_traces(plot_label, arrays,
                                            self.extra_labels.get(plot_label))
                legend_items.extend((name, color, f'extra_{plot_label}')
                                    for name, color in traces)

            # lanes of the layer panel (with one color per channel)
            if self.layers_visible and len(self.layer_keys) > 1 and \
                    len({k.split('_', 1)[1] for k in self.layer_keys}) > 1:
                for key in self.layer_keys:
                    legend_items.append((f"{key} [M]", self.layer_colors[key], 'layers'))
        else:
            # Array mode: show colors for each array in plots with several
            for plot_label, arrays in self.plot_spec.items():
                if len(arrays) > 1:
                    legend_items.extend((name, color, plot_label) for name, color
                                        in self._array_traces(plot_label, arrays))
        
        legend_items.extend((name, color, None) for name, color in
                            ((m[0], m[2]) for m in self.marks))

        if not legend_items:
            return
        
        # Calculate positions for horizontal layout
        n_items = len(legend_items)
        spacing = 1.0 / (n_items + 1)
        
        for i, (label, color, var_type) in enumerate(legend_items):
            x_pos = spacing * (i + 1)
            
            # Add colored line segment
            line_pos = np.array([
                [x_pos - 0.015, 0.5],
                [x_pos + 0.015, 0.5]
            ], dtype=np.float32)
            line = scene.Line(pos=line_pos, color=color, width=4, parent=legend_view.scene)
            
            # Add label text
            text = scene.Text(
                text=label,
                pos=(x_pos + 0.02, 0.5),
                color='black',
                font_size=8,
                anchor_x='left',
                anchor_y='center',
                parent=legend_view.scene
            )
    
    def _set_initial_view(self) -> None:
        total_duration = self.data_max - self.data_min
        
        if self.mode == 'arrays':
            # For array mode, show the full data initially
            # (arrays are typically shorter than eye-tracking recordings)
            x_min = self.data_min
            x_max = self.data_max
        else:
            # For EyeData mode, show a reasonable window for long recordings
            # 10-30 s, in the units of the axis
            short, long = _ms_to([10000., 30000.], self.units)
            initial_window = min(long, total_duration * 0.05)
            if total_duration > short:
                initial_window = max(initial_window, short)
            x_min = self.data_min
            x_max = x_min + initial_window
        
        self.navigation.set_view(x_min, x_max)
        self._set_view_range(x_min, x_max)
    
    def _set_view_range(self, x_min: float, x_max: float) -> None:
        for viewbox, var_type in zip(self.viewboxes, self.view_types):
            y_min, y_max = self._get_y_range(var_type, x_min, x_max)
            self._safe_set_camera_range(viewbox.camera, x_min, x_max, y_min, y_max)
        
        self._update_lod_visuals(x_min, x_max)
        self._last_x_range = (x_min, x_max)
    
    def _safe_set_camera_range(self, camera, x_min: float, x_max: float, 
                                y_min: float, y_max: float) -> None:
        """Set camera range with validation to avoid singular matrix errors.
        
        VisPy's PanZoomCamera can fail with singular matrix errors when:
        - Range is zero or near-zero
        - Viewbox has zero dimensions (during layout)
        """
        # Ensure minimum x range
        x_range = x_max - x_min
        if x_range < 1e-6:
            x_center = (x_min + x_max) / 2
            x_min = x_center - 0.5
            x_max = x_center + 0.5
        
        # Ensure minimum y range  
        y_range = y_max - y_min
        if y_range < 1e-6:
            y_center = (y_min + y_max) / 2
            y_min = y_center - 0.5
            y_max = y_center + 0.5
        
        # Check if viewbox has valid dimensions - if not, skip
        # (VisPy will call resize events later when dimensions are valid)
        try:
            rect = camera._viewbox.rect
            if rect is None or rect.width <= 0 or rect.height <= 0:
                return  # Skip - viewbox not ready yet
        except (AttributeError, TypeError):
            pass  # No viewbox rect available, try anyway
        
        try:
            camera.set_range(x=(x_min, x_max), y=(y_min, y_max))
        except (np.linalg.LinAlgError, Exception):
            # Camera in bad state, just skip this update
            pass
    
    def _get_y_range(self, var_type: str, x_min: float,
                     x_max: float) -> tuple[float, float]:
        if var_type == 'layers':
            return (-0.6, len(self.layer_rows) - 0.4)
        time = self.time_axis
        start_idx = np.searchsorted(time, x_min, side='left')
        end_idx = np.searchsorted(time, x_max, side='right')
        if self.ylim_robust:
            robust = self._robust_y_range(var_type, int(start_idx), int(end_idx))
            if robust is not None:
                return robust
        
        y_min, y_max = float('inf'), float('-inf')
        
        if self.mode == 'eyedata':
            # Check if this is an extra_plots subplot
            if var_type.startswith('extra_'):
                label = var_type[6:]  # Remove 'extra_' prefix
                arrays = self.extra_plots.get(label, [])
                y_min, y_max = self._get_y_range_from_arrays(arrays, start_idx, end_idx, y_min, y_max)
            else:
                y_min, y_max = self._get_y_range_eyedata(var_type, start_idx, end_idx, y_min, y_max)
        else:
            y_min, y_max = self._get_y_range_arrays(var_type, start_idx, end_idx, y_min, y_max)
        
        if y_min == float('inf'):
            return (0, 1)
        
        # Ensure non-zero range to avoid singular matrix in camera transform
        data_range = y_max - y_min
        if data_range < 1e-10:
            # For constant or near-constant data, use a small fixed range
            center = (y_min + y_max) / 2
            return (center - 0.5, center + 0.5)
        
        padding = data_range * 0.1
        return (y_min - padding, y_max + padding)
    
    #: robust y-limits: number of robust SDs around the local level
    ROBUST_K = 4.
    #: robust y-limits: window lengths of the local level, as fractions of
    #: the view
    ROBUST_SCALES = (1 / 64, 1 / 32, 1 / 16, 1 / 8)
    #: robust y-limits: at most this many samples of the view are used
    #: (every k-th)
    ROBUST_MAX_SAMPLES = 5000
    #: robust y-limits: minimum number of usable samples in the view
    ROBUST_MIN_SAMPLES = 50

    def _panel_arrays(self, var_type: str) -> List[tuple]:
        """The arrays of the plot `var_type` (data and overlays) as
        ``[(key, values, usable)]``: values as floats, usable the finite
        samples that are not masked (under the default mask policy for
        the channels of an EyeData object)."""
        def entry(key, arr, masked=None):
            if isinstance(arr, np.ma.MaskedArray):
                if arr.mask is not np.ma.nomask:
                    masked = np.asarray(arr.mask, dtype=bool)
                arr = arr.data
            x = np.asarray(arr, dtype=float)
            usable = np.isfinite(x)
            if masked is not None:
                usable &= ~masked
            return (key, x, usable)

        n = len(self.time_axis)
        if self.mode != 'eyedata':
            return [entry((var_type, i), a) for i, a in enumerate(self.plot_spec.get(var_type, []))]
        if var_type.startswith('extra_'):
            arrays = self.extra_plots.get(var_type[len('extra_'):], [])
            return [entry((var_type, i), a) for i, a in enumerate(arrays)]
        dd = self.eyedata.data
        out = [entry(k, dd[k], np.asarray(dd.get_policy_mask(k, "default"), dtype=bool))
               for k in self.available_modalities.get(var_type, [])]
        for label, spec in self.overlays.get(var_type, {}).items():
            if isinstance(spec, str):
                if spec not in dd:
                    continue
                arr = dd[spec]
            else:
                arr = spec
            if len(arr) == n:
                out.append(entry((var_type, 'overlay', label), arr))
        return out

    def _robust_stats(self, key, x, usable, start_idx: int, end_idx: int) -> tuple:
        """(level, residuals) of an array in the view (samples `start_idx`
        to `end_idx`, at most `ROBUST_MAX_SAMPLES` of them: every k-th):
        the local level (:func:`~pypillometry.signal.preproc.local_level`,
        windows of `ROBUST_SCALES` of the view) and the residuals of the
        usable samples (else NaN); cached for the last view of each array."""
        cached = self._robust_cache.get(key)
        if cached is not None and cached[0] == (start_idx, end_idx):
            return cached[1]
        from ..signal.preproc import local_level
        k = max(1, (end_idx - start_idx) // self.ROBUST_MAX_SAMPLES)
        xs = x[start_idx:end_idx:k]
        ok = usable[start_idx:end_idx:k]
        n = len(xs)
        level, _ = local_level(xs, [max(3, int(n * f)) for f in self.ROBUST_SCALES], ok)
        out = (level, np.where(ok, xs - level, np.nan))
        self._robust_cache[key] = ((start_idx, end_idx), out)
        return out

    @staticmethod
    def _robust_sds(resid) -> tuple[float, float]:
        """Robust SDs of the finite values below and above their median:
        1.4826 times the median distance to the median of the values on
        that side (artifacts are often one-sided); NaN if there are none."""
        v = resid[np.isfinite(resid)]
        if not len(v):
            return (np.nan, np.nan)
        m = np.median(v)
        below, above = m - v[v <= m], v[v >= m] - m
        return (float(1.4826 * np.median(below)), float(1.4826 * np.median(above)))

    #: robust y-limits: padding (share of the range) on either side
    ROBUST_PADDING = 0.05

    def _robust_y_range(self, var_type: str, start_idx: int,
                        end_idx: int) -> Optional[tuple[float, float]]:
        """Robust y-limits of the plot `var_type` for the samples
        `start_idx` to `end_idx`: over its arrays (data and overlays), the
        lowest local level minus `ROBUST_K` downward robust SDs to the
        highest plus `ROBUST_K` upward SDs, but not beyond the minimum and
        maximum of the array in the view; then `ROBUST_PADDING` on either
        side. Level and SDs are those of the view (`_robust_stats`); arrays
        with fewer than `ROBUST_MIN_SAMPLES` usable samples there are left
        out. None if no array is left."""
        y_min, y_max = np.inf, -np.inf
        for key, x, usable in self._panel_arrays(var_type):
            if usable[start_idx:end_idx].sum() < self.ROBUST_MIN_SAMPLES:
                continue
            lev, r = self._robust_stats(key, x, usable, start_idx, end_idx)
            lev = lev[np.isfinite(lev)]
            if not len(lev):
                continue
            down, up = (sd if np.isfinite(sd) else 0. for sd in self._robust_sds(r))
            k = self.robust_k.get(var_type, self.ROBUST_K)
            lo = float(lev.min()) - k * down
            hi = float(lev.max()) + k * up
            data = x[start_idx:end_idx]
            data = data[np.isfinite(data)]
            if len(data):
                lo, hi = max(lo, float(data.min())), min(hi, float(data.max()))
            y_min, y_max = min(y_min, lo), max(y_max, hi)
        if not np.isfinite(y_min):
            return None
        if y_max - y_min < 1e-10:
            center = (y_min + y_max) / 2
            return (center - 0.5, center + 0.5)
        pad = self.ROBUST_PADDING * (y_max - y_min)
        return (y_min - pad, y_max + pad)

    #: robust y-limits: limits of k (Shift+Up/Down)
    ROBUST_K_RANGE = (1., 20.)

    def _scale_robust_k(self, vb_idx: Optional[int], factor: float) -> None:
        """Multiply k of the robust y-limits of the plot `vb_idx` by
        `factor` (within `ROBUST_K_RANGE`) and show it with the new limits
        (a y-range set by hand is dropped)."""
        if vb_idx is None or vb_idx >= len(self.viewboxes):
            return
        var_type = self.view_types[vb_idx]
        if var_type == 'layers':
            return
        lo, hi = self.ROBUST_K_RANGE
        k = self.robust_k.get(var_type, self.ROBUST_K) * factor
        self.robust_k[var_type] = min(max(k, lo), hi)
        self.manual_y_ranges.pop(vb_idx, None)
        x_min, x_max = self._last_x_range
        y_min, y_max = self._get_y_range(var_type, x_min, x_max)
        self._safe_set_camera_range(self.viewboxes[vb_idx].camera, x_min, x_max, y_min, y_max)
        self.update()

    def _toggle_ylim(self) -> None:
        """Switch between y-limits from the minimum and maximum of the
        data in the view and robust ones (`_robust_y_range`); plots with a
        y-range set by hand keep it."""
        self.ylim_robust = not self.ylim_robust
        self._apply_x_range(*self._last_x_range)

    def _get_y_range_eyedata(self, var_type: str, start_idx: int, end_idx: int, 
                              y_min: float, y_max: float) -> tuple[float, float]:
        """Get y-range for EyeData mode."""
        time = self.time_axis
        modalities = self.available_modalities.get(var_type, [])
        
        for modality in modalities:
            data = self.eyedata[modality]
            if hasattr(data, 'data'):
                visible_data = data.data[start_idx:end_idx]
            else:
                visible_data = data[start_idx:end_idx]
            
            valid = np.isfinite(visible_data)
            if np.any(valid):
                y_min = min(y_min, np.nanmin(visible_data[valid]))
                y_max = max(y_max, np.nanmax(visible_data[valid]))
        
        # Include overlay data in y-range
        overlay_dict = self.overlays.get(var_type, {})
        for label, data_spec in overlay_dict.items():
            if isinstance(data_spec, str):
                try:
                    data = self.eyedata.data[data_spec]
                except (KeyError, AttributeError):
                    continue
            else:
                data = data_spec
            
            # Convert to numpy array, handling masked arrays
            if hasattr(data, 'data'):
                data = np.asarray(data.data)
            else:
                data = np.asarray(data)
            
            if len(data) == len(time):
                visible_data = data[start_idx:end_idx]
                valid = np.isfinite(visible_data)
                if np.any(valid):
                    valid_data = visible_data[valid]
                    y_min = min(y_min, float(np.nanmin(valid_data)))
                    y_max = max(y_max, float(np.nanmax(valid_data)))
        
        return y_min, y_max
    
    def _get_y_range_arrays(self, var_type: str, start_idx: int, end_idx: int,
                            y_min: float, y_max: float) -> tuple[float, float]:
        """Get y-range for array mode."""
        arrays = self.plot_spec.get(var_type, [])
        return self._get_y_range_from_arrays(arrays, start_idx, end_idx, y_min, y_max)
    
    def _get_y_range_from_arrays(self, arrays: list, start_idx: int, end_idx: int,
                                  y_min: float, y_max: float) -> tuple[float, float]:
        """Get y-range from a list of arrays."""
        for arr in arrays:
            if hasattr(arr, 'data'):
                visible_data = arr.data[start_idx:end_idx]
            else:
                visible_data = arr[start_idx:end_idx]
            
            # Convert to float for proper handling
            visible_data = np.asarray(visible_data, dtype=np.float64)
            
            if len(visible_data) == 0:
                continue
                
            valid_mask = np.isfinite(visible_data)
            if np.any(valid_mask):
                valid_data = visible_data[valid_mask]
                y_min = min(y_min, float(np.min(valid_data)))
                y_max = max(y_max, float(np.max(valid_data)))
        
        return y_min, y_max
    
    def _update_lod_visuals(self, x_min: float, x_max: float) -> None:
        for lod_line in self.lod_lines:
            lod_line.update_for_view(x_min, x_max)
        
        for overlay_line in self.overlay_lines:
            overlay_line.update_for_view(x_min, x_max)

        for band in self.bands:
            band.update_for_view(x_min, x_max)
        
        for mask_vis in self.mask_regions:
            mask_vis.update_for_view(x_min, x_max)
        
        # Get y_bottom from first viewbox for label positioning
        y_bottom = None
        if self.viewboxes:
            try:
                rect = self.viewboxes[0].camera.rect
                y_bottom = rect.bottom
            except:
                pass
        
        for event_vis in self.event_markers:
            event_vis.update_for_view(x_min, x_max, y_bottom=y_bottom)

        if self.overview is not None:
            self.overview.set_view(x_min, x_max)

        if self._marks_view is not None:
            # as the plots: set_range adds 5% on either side
            view, height = self._marks_view
            span = max(x_max - x_min, 1e-6)
            view.camera.rect = (x_min - 0.05 * span, 0., 1.1 * span, height)
    
    def _toggle_events(self) -> None:
        """Toggle event markers visibility."""
        self.events_visible = not self.events_visible
        for event_vis in self.event_markers:
            event_vis.set_visible(self.events_visible)
        
        # Force update to refresh labels if events turned back on
        if self.events_visible:
            x_min, x_max = self._last_x_range
            self._update_lod_visuals(x_min, x_max)
        
        self.update()
    
    def _toggle_masks(self) -> None:
        """Toggle mask regions and masked signal visibility."""
        self.masks_visible = not self.masks_visible
        for mask_vis in self.mask_regions:
            mask_vis.set_visible(self.masks_visible)
        for lod_line in self.lod_lines:
            lod_line.set_mask_visible(self.masks_visible)
        self.update()
    
    def _toggle_bands(self) -> None:
        """Show or hide the uncertainty bands."""
        self.bands_visible = not self.bands_visible
        for band in self.bands:
            band.set_visible(self.bands_visible)
        self.update()

    def _toggle_layers(self) -> None:
        """Show or hide the layer panel (built when it is first shown); the
        other panels take its space while it is hidden."""
        if self.mode != 'eyedata' or not self.layer_keys:
            return
        if self.layers_visible:
            self._hide_layer_panel()
        else:
            self._show_layer_panel()
        self.update()

    def _build_layer_panel(self) -> bool:
        """Compute the rows of the layer panel and create its axis, view
        and visuals (not yet in the grid); False if there are no rows."""
        from ..plot._layers import layer_rows
        kw = dict(self._layers_kw)
        colors = kw.pop("colors", None)
        self.layer_rows = layer_rows(self.eyedata, self.layer_keys, **kw)
        if not self.layer_rows:
            print("Layer panel: nothing to show (no layers, policies or missing values)")
            return False
        self.layer_colors = layer_lane_colors(self.layer_keys, EYE_COLOR_PALETTE)
        self.layer_colors.update(colors or {})
        n = len(self.layer_rows)
        y_axis, viewbox = self._add_subplot(self._layer_row, '', 'layers')
        y_axis.axis.tick_font_size = 8      # the rows are thin
        y_axis.axis.ticker = _RowTicker(y_axis.axis, np.arange(n - 1, -1, -1),
                                        [_short_label(r) for r in self.layer_rows])
        # fixed height in pixels: thin rows (a bit taller with more lanes),
        # just enough for the labels; the data panels take the rest
        row_px = max(14, 6 + 3 * len(self.layer_keys))
        height = int(row_px * (n + 0.2)) + 4
        for widget in (y_axis, viewbox):
            widget.height_min = widget.height_max = height
        viewbox.stretch = (1, 0.0001)
        y_axis.stretch = (0.08, 0.0001)
        self.layer_panel = (y_axis, viewbox)
        self.layer_lanes = LayerLanes(viewbox, self.time_axis, self.layer_rows,
                                      self.layer_keys, self.layer_colors)
        if self.has_events:
            markers = DynamicEventMarkers(
                viewbox, _ms_to(self.eyedata.events.onsets, self.units).astype(np.float32),
                list(self.eyedata.events.labels), show_labels=False)
            markers.set_visible(self.events_visible)
            self.event_markers.append(markers)
        self._add_selection_region('layers', viewbox)
        if self.highlight is not None:
            from . import _highlight_by_panel, _intervals_to_axis
            iv = _highlight_by_panel(self.highlight, ['layers']).get('layers')
            if iv is not None:
                spans = _intervals_to_axis(iv, self.time_axis, self.sample_index,
                                           self.units)
                if spans:
                    self.highlight_regions['layers'] = HighlightRegion(
                        viewbox, spans, color=self.highlight_color)
        _share_fonts(self)
        return True

    def _move_x_axis(self, row: int) -> None:
        """Put the x-axis into `row` of the grid."""
        self.grid.remove_widget(self._x_axis)
        self.grid.add_widget(self._x_axis, row=row, col=1)
        self._x_axis_row = row

    def _show_layer_panel(self) -> None:
        """Put the layer panel (built on first use) into the grid."""
        self._move_x_axis(self._layer_row + 1)
        if self.layer_panel is None:
            if not self._build_layer_panel():
                self._move_x_axis(self._layer_row)
                return
        else:
            y_axis, viewbox = self.layer_panel
            self.grid.add_widget(y_axis, row=self._layer_row, col=0)
            self.grid.add_widget(viewbox, row=self._layer_row, col=1)
            self.viewboxes.append(viewbox)
            self.view_types.append('layers')
        self.layers_visible = True
        self._rebuild_legend()
        x_min, x_max = self._last_x_range
        self._set_view_range(x_min, x_max)

    def _hide_layer_panel(self) -> None:
        """Take the layer panel out of the grid (it is kept for later)."""
        y_axis, viewbox = self.layer_panel
        idx = self.viewboxes.index(viewbox)
        self.manual_y_ranges.pop(idx, None)
        del self.viewboxes[idx]
        del self.view_types[idx]
        for widget in (y_axis, viewbox):
            self.grid.remove_widget(widget)
            widget.parent = None
        self._move_x_axis(self._layer_row)
        self.layers_visible = False
        self._rebuild_legend()

    def _rebuild_legend(self) -> None:
        """Create the legend again (its entries depend on the layer panel)."""
        old = getattr(self, '_legend_view', None)
        if old is not None:
            self.grid.remove_widget(old)
            old.parent = None
            self._legend_view = None
        self._create_legend()
        self._place_overview()
        _share_fonts(self)

    def _overview_traces(self) -> tuple[list, Optional[np.ndarray]]:
        """The arrays of the first plot as ``[(data, color)]`` and its
        unusable samples (None if there are none): the samples that are
        unusable under the default mask policy in any of the channels (they
        are masked in the arrays), else (arrays) the union of the masks."""
        var_type = self.view_types[0]
        if self.mode == 'eyedata' and not var_type.startswith('extra_'):
            keys = self.available_modalities.get(var_type, [])
            dd = self.eyedata.data
            traces, bad = [], None
            for k in keys:
                m = np.asarray(dd.get_policy_mask(k, "default"), dtype=bool)
                traces.append((np.ma.masked_array(np.asarray(dd[k]), mask=m),
                               self._channel_color(k)))
                bad = m.copy() if bad is None else bad | m
            return traces, bad
        if self.mode == 'eyedata':
            label = var_type[len('extra_'):]
            arrays = self.extra_plots.get(label, [])
            names = self.extra_labels.get(label)
        else:
            label, arrays, names = var_type, self.plot_spec.get(var_type, []), None
        traces = [(arr, color) for arr, (_, color)
                  in zip(arrays, self._array_traces(label, arrays, names))]
        return traces, _union_mask_of(arrays)

    def _build_overview(self) -> None:
        """Create the view and the visuals of the overview band (not yet
        in the grid): the whole recording, with the signal of the first
        plot, its unusable samples, the events, the highlighted regions
        and the current view (see `OverviewBand`)."""
        view = scene.ViewBox()
        view.camera = scene.PanZoomCamera(aspect=None)
        view.camera.interactive = False
        frame = OverviewFrame(view, margin=6)
        frame.stretch = (1, 0.0001)
        traces, bad = self._overview_traces()
        events = None
        if self.has_events:
            events = _ms_to(self.eyedata.events.onsets, self.units).astype(np.float32)
        hl = self.highlight_regions.get(self.view_types[0])
        self.overview = OverviewBand(
            view, self.time_axis, traces, bad=bad, event_times=events,
            highlight=hl.intervals if hl is not None else None,
            highlight_color=self.highlight_color, marks=self.marks)
        frame.set_labels([(name, color, (y0 + y1) / 2) for (name, _, color), (y0, y1)
                          in zip(self.marks, self.overview.lanes)])
        frame.set_active(self.active_mark)
        # band, padding and margin
        frame.height_min = frame.height_max = self.overview.height + 24
        self._overview_view = view
        self._overview_frame = frame
        self.overview.set_view(*self._last_x_range)

    def _place_overview(self) -> None:
        """Put the overview band below the legend (or the x-axis), over
        the full width, or take it out of the grid if it is hidden."""
        if not self.viewboxes:
            return
        frame = self._overview_frame
        if frame is not None and frame.parent is not None:
            self.grid.remove_widget(frame)
            frame.parent = None
        if not self.overview_visible:
            return
        if self.overview is None:
            self._build_overview()
            frame = self._overview_frame
        view = self._overview_view
        row = self._x_axis_row + (2 if self._legend_view is not None else 1)
        self.grid.add_widget(frame, row=row, col=1)
        x0, x1 = self.overview.x_range
        if x1 <= x0:
            x1 = x0 + 1.
        # set_range has a margin of at least 0.1
        view.camera.rect = (x0, 0., x1 - x0, self.overview.height)

    def _toggle_overview(self) -> None:
        """Show or hide the overview band."""
        self.overview_visible = not self.overview_visible
        self._place_overview()
        self.update()

    def _overview_x_at(self, canvas_pos) -> Optional[float]:
        """The x-value at `canvas_pos` if it is in the overview band."""
        view = self._overview_view
        if not self.overview_visible or view is None or \
                self._overview_frame.parent is None:
            return None
        x, y = self._local_pos(view, canvas_pos)
        w, h = view.size
        if not (0 <= x < w and 0 <= y < h):
            return None
        rect = view.camera.rect
        return float(rect.left + x / w * rect.width)

    def _center_view_on(self, x: float) -> None:
        """Move the view (same width) so that it is centered on `x`,
        within the data."""
        x_min, x_max = self._last_x_range
        span = x_max - x_min
        new_min = min(max(x - span / 2, self.data_min), self.data_max - span)
        new_min = max(new_min, self.data_min)
        self._apply_x_range(new_min, new_min + span)

    def _apply_x_range(self, x_min: float, x_max: float) -> None:
        """Show `x_min` to `x_max` in all plots (the manual y-ranges are
        kept, the others fit the data)."""
        self.navigation.set_view(x_min, x_max)
        for idx, (viewbox, var_type) in enumerate(zip(self.viewboxes, self.view_types)):
            if idx in self.manual_y_ranges:
                y_min, y_max = self.manual_y_ranges[idx]
            else:
                y_min, y_max = self._get_y_range(var_type, x_min, x_max)
            self._safe_set_camera_range(viewbox.camera, x_min, x_max, y_min, y_max)
        self._update_lod_visuals(x_min, x_max)
        self._last_x_range = (x_min, x_max)
        self.update()

    def _create_selection_regions(self) -> None:
        """Create SelectionRegion visual for each viewbox."""
        for viewbox, var_type in zip(self.viewboxes, self.view_types):
            self._add_selection_region(var_type, viewbox)

    def _add_selection_region(self, var_type: str, viewbox) -> None:
        """Create the SelectionRegion of a plot, with the regions shown in it."""
        shown = self.selection_regions[var_type] = SelectionRegion(viewbox)
        plots = [v for v in self.view_types if v != 'layers']
        for region in self.regions:
            if region.shown_in(var_type, plots):
                shown.add(region)
    
    def _create_highlight_regions(self) -> None:
        """Create highlight regions from the highlight parameter."""
        if self.highlight is None:
            return
        
        from . import _highlight_by_panel
        highlight_dict = _highlight_by_panel(self.highlight, self.view_types)
        
        # Create highlight regions for each viewbox
        for viewbox, var_type in zip(self.viewboxes, self.view_types):
            intervals = highlight_dict.get(var_type)
            if intervals is None:
                continue
            
            # Get the intervals list and convert to x-axis units if needed
            if hasattr(intervals, 'intervals') and hasattr(intervals, 'to_units'):
                from . import _intervals_to_axis
                interval_list = _intervals_to_axis(
                    intervals, self.time_axis, self.sample_index, self.units)
            elif hasattr(intervals, 'intervals'):
                interval_list = intervals.intervals
            else:
                # Assume it's already a list of tuples in x-axis units
                interval_list = list(intervals)
            
            if interval_list:
                highlight_region = HighlightRegion(
                    viewbox, interval_list, color=self.highlight_color
                )
                self.highlight_regions[var_type] = highlight_region
    
    def _local_pos(self, viewbox, canvas_pos) -> np.ndarray:
        """`canvas_pos` in the coordinates of `viewbox` (pixels from its
        top left corner)."""
        return self.scene.node_transform(viewbox).map(canvas_pos)[:2]

    def _get_viewbox_at_pos(
            self, canvas_pos
    ) -> tuple[int, scene.ViewBox, float] | tuple[None, None, None]:
        """Find which viewbox contains the given canvas position and return x in data coords.

        Uses the positions of the views in the layout (the panels can
        have different heights); a position outside all views gives the
        nearest one.
        """
        if not self.viewboxes:
            return None, None, None
        try:
            best, best_dist = None, np.inf
            for idx, viewbox in enumerate(self.viewboxes):
                _, y = self._local_pos(viewbox, canvas_pos)
                h = viewbox.size[1]
                dist = 0. if 0 <= y < h else min(abs(y), abs(y - h))
                if dist < best_dist:
                    best, best_dist = idx, dist
            viewbox = self.viewboxes[best]
            x, _ = self._local_pos(viewbox, canvas_pos)
            rel_x = max(0.0, min(1.0, x / viewbox.size[0]))
            camera_rect = viewbox.camera.rect
            x_data = camera_rect.left + rel_x * camera_rect.width
            return best, viewbox, float(x_data)
        except Exception:
            return None, None, None
    
    def _get_viewbox_idx_at_mouse(self) -> Optional[int]:
        """Get index of viewbox under current mouse position."""
        if self._mouse_pos is None:
            return None
        
        vb_idx, _, _ = self._get_viewbox_at_pos(self._mouse_pos)
        return vb_idx
    
    def _get_mouse_y_in_data_coords(self, vb_idx: int) -> Optional[float]:
        """Get the Y coordinate of mouse in data coordinates for a viewbox."""
        if self._mouse_pos is None or vb_idx is None:
            return None
        
        if vb_idx >= len(self.viewboxes):
            return None
        viewbox = self.viewboxes[vb_idx]
        try:
            _, y = self._local_pos(viewbox, self._mouse_pos)
            # relative Y position within this viewbox (0=top, 1=bottom)
            rel_y = max(0.0, min(1.0, y / viewbox.size[1]))
            # map to data coordinates (invert because canvas Y grows down)
            camera_rect = viewbox.camera.rect
            return float(camera_rect.top - rel_y * camera_rect.height)
        except Exception:
            return None
    
    def _get_mouse_x_in_data_coords(self) -> Optional[float]:
        """Get the X coordinate of mouse in data coordinates."""
        if self._mouse_pos is None:
            return None
        
        if len(self.viewboxes) == 0:
            return None
        
        viewbox = self.viewboxes[0]  # All viewboxes share same X range
        
        try:
            # Relative X position within plot area (0=left, 1=right)
            x, _ = self._local_pos(viewbox, self._mouse_pos)
            rel_x = max(0.0, min(1.0, x / viewbox.size[0]))
            
            # Map to data coordinates
            camera_rect = viewbox.camera.rect
            x_data = camera_rect.left + rel_x * camera_rect.width
            return float(x_data)
        except Exception:
            return None
    
    def _zoom_y_axis(self, vb_idx: int, factor: float, center_y: Optional[float] = None) -> None:
        """Zoom Y-axis of specific viewbox by factor, centered on center_y.
        
        Parameters
        ----------
        vb_idx : int
            Index of the viewbox to zoom.
        factor : float
            Zoom factor. <1 zooms in, >1 zooms out.
        center_y : float, optional
            Y coordinate to center zoom on. If None, uses current center.
        """
        if vb_idx is None or vb_idx >= len(self.viewboxes):
            return
        
        viewbox = self.viewboxes[vb_idx]
        
        try:
            camera_rect = viewbox.camera.rect
            y_min = camera_rect.bottom
            y_max = camera_rect.top
            y_span = y_max - y_min
            
            if center_y is None:
                center_y = (y_min + y_max) / 2
            
            # Calculate new span
            new_span = y_span * factor
            
            # Calculate new range centered on center_y
            # Preserve the relative position of center_y
            rel_pos = (center_y - y_min) / y_span if y_span > 0 else 0.5
            new_y_min = center_y - rel_pos * new_span
            new_y_max = center_y + (1 - rel_pos) * new_span
            
            # Get current x range - MUST preserve exactly
            x_min = camera_rect.left
            x_max = camera_rect.right
            x_span = x_max - x_min
            
            # Directly set camera.rect to avoid set_range() aspect ratio adjustments
            # Rect is (x, y, width, height) where y is bottom
            from vispy.geometry import Rect
            viewbox.camera.rect = Rect(x_min, new_y_min, x_span, new_y_max - new_y_min)
            
            # Store as manual Y range
            self.manual_y_ranges[vb_idx] = (new_y_min, new_y_max)
            
            self.update()
        except Exception as e:
            print(f"_zoom_y_axis error: {e}")
    
    def _zoom_x_axis(self, factor: float, center_x: Optional[float] = None) -> None:
        """Zoom X-axis by factor, centered on center_x.
        
        Parameters
        ----------
        factor : float
            Zoom factor. <1 zooms in, >1 zooms out.
        center_x : float, optional
            X coordinate to center zoom on. If None, uses current center.
        """
        if len(self.viewboxes) == 0:
            return
        
        try:
            # Get current X range from navigation
            x_min, x_max = self.navigation.current_x_min, self.navigation.current_x_max
            x_span = x_max - x_min
            
            if center_x is None:
                center_x = (x_min + x_max) / 2
            
            # Calculate new span
            new_span = x_span * factor
            
            # Clamp to data range
            if new_span >= (self.data_max - self.data_min) * 0.99:
                # Snap to full view
                new_x_min = self.data_min
                new_x_max = self.data_max
            else:
                # Calculate new range preserving relative position of center_x
                rel_pos = (center_x - x_min) / x_span if x_span > 0 else 0.5
                new_x_min = center_x - rel_pos * new_span
                new_x_max = center_x + (1 - rel_pos) * new_span
                
                # Clamp to data bounds
                if new_x_min < self.data_min:
                    new_x_min = self.data_min
                    new_x_max = new_x_min + new_span
                if new_x_max > self.data_max:
                    new_x_max = self.data_max
                    new_x_min = new_x_max - new_span
                    if new_x_min < self.data_min:
                        new_x_min = self.data_min
            
            # Update navigation state
            self.navigation.set_view(new_x_min, new_x_max)
            
            # Apply the new range
            self._set_view_range(new_x_min, new_x_max)
            self.update()
        except Exception:
            pass
    
    def _reset_y_axis(self, vb_idx: int) -> None:
        """Reset Y-axis of specific viewbox to auto-fit."""
        if vb_idx is None or vb_idx >= len(self.viewboxes):
            return
        
        # Remove from manual ranges
        if vb_idx in self.manual_y_ranges:
            del self.manual_y_ranges[vb_idx]
        
        viewbox = self.viewboxes[vb_idx]
        var_type = self.view_types[vb_idx]
        
        try:
            # Get current x range - MUST preserve exactly
            camera_rect = viewbox.camera.rect
            x_min = camera_rect.left
            x_max = camera_rect.right
            x_span = x_max - x_min
            
            # Calculate auto-fit y range
            y_min, y_max = self._get_y_range(var_type, x_min, x_max)
            
            # Directly set camera.rect to avoid set_range() aspect ratio adjustments
            from vispy.geometry import Rect
            viewbox.camera.rect = Rect(x_min, y_min, x_span, y_max - y_min)
            
            self.update()
        except Exception:
            pass
    
    #: shortest drag (pixels) that selects a region
    MIN_DRAG = 3

    def _start_selection_mode(self) -> None:
        """Enter selection mode - cursor becomes crosshair."""
        self.selection_mode = True
        self.selection_drag_start = None
        # Change cursor to crosshair
        Qt = _qt.qt("QtCore").Qt
        self.native.setCursor(Qt.CursorShape.CrossCursor)
        name = getattr(self.eyedata, "name", "Arrays") if self.eyedata else "Arrays"
        self.title = f'Viewer - {name} [SELECTION MODE - drag to select region]'
    
    def _exit_selection_mode(self) -> None:
        """Exit selection mode - restore normal cursor."""
        self.selection_mode = False
        self.selection_drag_start = None
        self._clear_preview()
        # Restore normal cursor
        Qt = _qt.qt("QtCore").Qt
        self.native.setCursor(Qt.CursorShape.ArrowCursor)
        name = getattr(self.eyedata, "name", "Arrays") if self.eyedata else "Arrays"
        self.title = f'Viewer - {name}'
    
    def _clear_preview(self) -> None:
        """Remove the selection preview rectangle."""
        if self.selection_preview is not None:
            self.selection_preview.parent = None
            self.selection_preview = None
    
    def _region_at(self, canvas_pos) -> Optional[Region]:
        """The selected region at `canvas_pos` (or at most 3 pixels from it)."""
        if canvas_pos is None:
            return None
        for viewbox, var_type in zip(self.viewboxes, self.view_types):
            x, y = self._local_pos(viewbox, canvas_pos)
            w, h = viewbox.size
            if 0 <= x < w and 0 <= y < h and var_type in self.selection_regions:
                rect = viewbox.camera.rect
                return self.selection_regions[var_type].region_at(
                    rect.left + x / w * rect.width, 3 * rect.width / w)
        return None

    def _remove_selection(self) -> None:
        """Remove the region under the mouse (a stored one after asking), or
        the last one selected if there is none (D key)."""
        region = self._region_at(self._mouse_pos)
        if region is None:
            region = next((r for r in reversed(self.regions) if not r.stored), None)
        if region is None or region.locked:
            return
        if region.stored and not self._confirm_delete(region):
            return
        region.deleted = True
        self.regions.remove(region)
        for shown in self.selection_regions.values():
            shown.remove(region)
        self.update()

    def _confirm_delete(self, region, what: str = "annotation") -> bool:
        """Ask whether to delete the stored `region` (or reference line)."""
        QMessageBox = _qt.qt("QtWidgets").QMessageBox
        note = f"\n\n{region.note}" if region.note else ""
        button = QMessageBox.question(
            self.native, f"Delete {what}", f"Delete this stored {what}?{note}")
        return button == QMessageBox.StandardButton.Yes

    def _ask_note(self, note: str) -> Optional[str]:
        """Let the user edit a note; None if cancelled."""
        widgets = _qt.qt("QtWidgets")
        text, ok = widgets.QInputDialog.getText(
            self.native, "Note", "Note (empty: none):",
            widgets.QLineEdit.EchoMode.Normal, note)
        return text.strip() if ok else None

    def _edit_note(self, region: Region) -> None:
        """Edit the note of a region."""
        if region.locked:
            return
        note = self._ask_note(region.note)
        if note is None:
            return
        region.note = note
        for shown in self.selection_regions.values():
            if region in shown.regions:
                shown.update()
        self.update()
    
    def get_selections(self) -> dict[str, List[Region]]:
        """The regions selected in the viewer (not those stored before) by
        plot, in the units of the axis."""
        result = {}
        for region in self.regions:
            if not region.stored:
                result.setdefault(region.plots[0], []).append(region)
        return result
    
    def on_mouse_press(self, event) -> None:
        """Handle mouse press events: a click into the overview band
        centers the view there, one on the x-axis shows its next unit; in
        selection mode, start a drag."""
        if event.button == 1:
            if self._x_axis is not None and self._x_axis.contains(self, event.pos):
                self._x_axis.cycle_units()
                return
            x = self._overview_x_at(event.pos)
            if x is not None:
                self._center_view_on(x)
                return
            if self.line_editor.active:
                self.line_editor.press(event.pos, 'Shift' in (event.modifiers or []))
                return
        if not self.selection_mode:
            return
        
        if event.button != 1:  # Only left click
            return
        
        # Get canvas position
        canvas_pos = event.pos
        
        # Find which viewbox was clicked and get x coordinate in data space
        vb_idx, viewbox, x_time = self._get_viewbox_at_pos(canvas_pos)
        
        if vb_idx is None:
            return
        
        # Start drag
        self.selection_drag_start = (vb_idx, x_time, viewbox, canvas_pos)
        name = getattr(self.eyedata, "name", "Arrays") if self.eyedata else "Arrays"
        self.title = f'Viewer - {name} [Drag to select...]'
    
    def on_mouse_double_click(self, event) -> None:
        """Handle double clicks: on a selected region or a reference line,
        edit its note; on
        the x-axis, as a click (the second one of two fast clicks)."""
        if event.button != 1:
            return
        if self._x_axis is not None and self._x_axis.contains(self, event.pos):
            self._x_axis.cycle_units()
            return
        if self.line_editor.active:     # the second of two fast clicks
            self.on_mouse_press(event)
            return
        if self.line_editor.edit_note(event.pos):
            return
        region = self._region_at(event.pos)
        if region is not None:
            self._edit_note(region)

    def on_mouse_move(self, event) -> None:
        """Handle mouse move events for selection preview and position tracking."""
        # Always track mouse position for Y-axis zoom
        self._mouse_pos = event.pos
        self.line_editor.move(event.pos)
        
        if not self.selection_mode or self.selection_drag_start is None:
            return
        
        # Get current position
        canvas_pos = event.pos
        start_vb_idx, start_x, start_viewbox, start_pos = self.selection_drag_start
        
        # Get current x in data space (use the same viewbox as start)
        vb_idx, viewbox, current_x = self._get_viewbox_at_pos(canvas_pos)
        
        if current_x is None:
            return
        
        # Update preview rectangle
        self._update_preview(start_viewbox, start_x, current_x)
        self.update()
    
    def on_mouse_release(self, event) -> None:
        """Handle mouse release events for selection mode - complete drag."""
        if event.button == 1 and self.line_editor.active:
            self.line_editor.release()
            return
        if not self.selection_mode or self.selection_drag_start is None:
            return
        
        if event.button != 1:  # Only left click
            return
        
        # Get end position
        canvas_pos = event.pos
        start_vb_idx, start_x, start_viewbox, start_pos = self.selection_drag_start
        vb_idx, viewbox, end_x = self._get_viewbox_at_pos(canvas_pos)
        
        # Clear preview
        self._clear_preview()
        
        name = getattr(self.eyedata, "name", "Arrays") if self.eyedata else "Arrays"
        
        if end_x is None:
            self.selection_drag_start = None
            self.title = f'Viewer - {name} [SELECTION MODE - drag to select region]'
            return
        
        # Add selection (a click, e.g. of a double click, is not a drag)
        var_type = self.view_types[start_vb_idx]
        shown = self.selection_regions.get(var_type)
        if shown and start_x != end_x and abs(canvas_pos[0] - start_pos[0]) >= self.MIN_DRAG:
            region = Region([(min(start_x, end_x), max(start_x, end_x))], plots=(var_type,))
            self.regions.append(region)
            shown.add(region)
        
        # Reset for next selection
        self.selection_drag_start = None
        self.title = f'Viewer - {name} [SELECTION MODE - drag to select region]'
        self.update()
    
    def on_mouse_wheel(self, event) -> None:
        """Handle mouse wheel events for axis zooming.
        
        - Scroll wheel (no modifier): X-axis zoom centered on mouse X position
        - Shift + scroll wheel: Y-axis zoom centered on mouse Y position
        
        We block all mouse wheel events to prevent default camera zoom behavior.
        """
        # Always block the event first to prevent default camera behavior
        event.handled = True
        
        # Get wheel delta
        try:
            if hasattr(event.delta, '__len__') and len(event.delta) >= 2:
                delta = event.delta[1]  # Vertical scroll
            else:
                delta = float(event.delta)
        except (TypeError, IndexError):
            delta = 0
        
        if delta == 0:
            return
        
        # Determine zoom factor based on scroll direction
        # Positive delta typically means scroll up/away from user = zoom in
        if delta > 0:
            factor = 0.8  # Zoom in 20%
        else:
            factor = 1.25  # Zoom out 25%
        
        # Check for Shift modifier
        modifiers = event.modifiers
        shift_held = 'Shift' in modifiers if modifiers else False
        
        if shift_held:
            # Y-axis zoom
            vb_idx = self._get_viewbox_idx_at_mouse()
            if vb_idx is None:
                return
            center_y = self._get_mouse_y_in_data_coords(vb_idx)
            self._zoom_y_axis(vb_idx, factor, center_y)
        else:
            # X-axis zoom
            center_x = self._get_mouse_x_in_data_coords()
            self._zoom_x_axis(factor, center_x)
    
    def _update_preview(self, viewbox, x_start, x_end) -> None:
        """Update the selection preview rectangle."""
        from vispy import scene
        from vispy.color import Color
        
        if x_start > x_end:
            x_start, x_end = x_end, x_start
        
        y_min, y_max = -1e9, 1e9
        
        # Create vertices for rectangle
        vertices = np.array([
            [x_start, y_min],
            [x_end, y_min],
            [x_end, y_max],
            [x_start, y_max]
        ], dtype=np.float32)
        
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
        
        c = Color('#00CC00')
        rgba = list(c.rgba)
        rgba[3] = 0.2  # More transparent for preview
        
        if self.selection_preview is None:
            self.selection_preview = scene.Mesh(
                vertices=vertices, faces=faces, color=rgba,
                parent=viewbox.scene
            )
            self.selection_preview.order = 400
            self.selection_preview.set_gl_state('translucent', depth_test=False)
        else:
            self.selection_preview.set_data(vertices=vertices, faces=faces, color=rgba)
            self.selection_preview.parent = viewbox.scene
    
    def _show_help(self) -> None:
        """Show help dialog with keybindings."""
        try:
            QMessageBox = _qt.qt("QtWidgets").QMessageBox
            Qt = _qt.qt("QtCore").Qt
        except ImportError:
            print("Help: arrows=navigate, +/-=zoom, m=masks, l=layers, o=events, "
                  "v=overview, k/n/p=marks, q=quit")
            return
        
        help_text = """
<h2>Viewer - Keyboard Controls</h2>

<h3>Navigation (X-axis)</h3>
<table>
<tr><td><b>←  →</b></td><td>Pan left / right (10%)</td></tr>
<tr><td><b>PgUp  PgDn</b></td><td>Pan left / right (50%)</td></tr>
<tr><td><b>Home  End</b></td><td>Jump to start / end</td></tr>
<tr><td><b>Space</b></td><td>Show full signal</td></tr>
</table>

<h3>Zoom (X-axis)</h3>
<table>
<tr><td><b>↑  or  +</b></td><td>Zoom in</td></tr>
<tr><td><b>↓  or  -</b></td><td>Zoom out</td></tr>
</table>

<h3>Y-Axis Zoom (plot under cursor)</h3>
<table>
<tr><td><b>Shift + ↑/↓</b></td><td>Zoom Y-axis in/out (robust y-limits: fewer/more SDs)</td></tr>
<tr><td><b>Shift + Wheel</b></td><td>Zoom Y-axis (centered on mouse)</td></tr>
<tr><td><b>Shift + Space</b></td><td>Reset Y-axis to auto-fit</td></tr>
<tr><td><b>Y</b></td><td>Y-limits: min/max of the data or robust (local level ± 4 robust SDs down/up, within min/max)</td></tr>
</table>

<h3>Display</h3>
<table>
<tr><td><b>M</b></td><td>Toggle mask regions</td></tr>
<tr><td><b>L</b></td><td>Show/hide the mask layers panel</td></tr>
<tr><td><b>B</b></td><td>Show/hide the uncertainty bands</td></tr>
<tr><td><b>O</b></td><td>Toggle event markers</td></tr>
<tr><td><b>V</b></td><td>Show/hide the overview band (click into it to go there)</td></tr>
<tr><td><b>U  or  click on the X-axis</b></td><td>Time in ms, s or min</td></tr>
</table>

<h3>Marks</h3>
<table>
<tr><td><b>K</b></td><td>Next set of marks (framed name)</td></tr>
<tr><td><b>N  P</b></td><td>Center the next / previous mark of the set</td></tr>
</table>

<h3>Selection</h3>
<table>
<tr><td><b>S</b></td><td>Enter/exit selection mode (drag to select)</td></tr>
<tr><td><b>Double click</b></td><td>Add or edit the note of the region</td></tr>
<tr><td><b>D  or  Backspace</b></td><td>Remove the region under the mouse, else the last one selected</td></tr>
</table>

<h3>Reference lines: what the pupil should look like (datasets only)</h3>
<table>
<tr><td><b>I</b></td><td>Enter/exit drawing mode: drag to draw freehand</td></tr>
<tr><td><b>Shift + click</b></td><td>Straight lines instead (release Shift to finish)</td></tr>
<tr><td><b>E</b></td><td>The line is for the other eye</td></tr>
<tr><td><b>D</b></td><td>Remove the line under the mouse, else the last one drawn</td></tr>
<tr><td><b>Double click</b></td><td>Add or edit the note of the line (not in drawing mode)</td></tr>
</table>

<h3>Other</h3>
<table>
<tr><td><b>H  or  ?</b></td><td>Show this help</td></tr>
<tr><td><b>Q  or  Esc</b></td><td>Close viewer</td></tr>
</table>
"""
        
        msg = QMessageBox(self.native)
        msg.setWindowTitle("Viewer Help")
        msg.setTextFormat(Qt.TextFormat.RichText)
        msg.setText(help_text)
        msg.setStandardButtons(QMessageBox.StandardButton.Ok)
        msg.exec()
    
    def on_key_press(self, event) -> None:
        """Handle keyboard events."""
        key = event.key
        
        # Help with 'h' or '?'
        if key in ['h', 'H', '?']:
            self._show_help()
            return
        
        # Toggle events with 'o'
        if key in ['o', 'O']:
            self._toggle_events()
            return
        
        # Toggle masks with 'm'
        if key in ['m', 'M']:
            self._toggle_masks()
            return

        # Toggle the mask layers with 'l'
        if key in ['l', 'L']:
            self._toggle_layers()
            return

        # Toggle the uncertainty bands with 'b'
        if key in ['b', 'B']:
            self._toggle_bands()
            return

        # Toggle the overview band with 'v'
        if key in ['v', 'V']:
            self._toggle_overview()
            return

        # unit of the x-axis: ms, s, min (u)
        if key in ['u', 'U']:
            if self._x_axis is not None:
                self._x_axis.cycle_units()
            return

        # y-limits: min/max or robust (y)
        if key in ['y', 'Y']:
            self._toggle_ylim()
            return

        # marks: the active set (k), next and previous mark (n, p)
        if key in ['k', 'K']:
            self._cycle_marks()
            return
        if key in ['n', 'N']:
            self._step_mark(1)
            return
        if key in ['p', 'P']:
            self._step_mark(-1)
            return
        
        # Reference lines: drawing mode with 'i', the other eye with 'e'
        if key in ['i', 'I']:
            if self.selection_mode:
                self._exit_selection_mode()
            self.line_editor.toggle()
            return
        if key in ['e', 'E']:
            self.line_editor.switch_eye()
            return

        # Selection mode with 's'
        if key in ['s', 'S']:
            if self.line_editor.active:
                self.line_editor.toggle()
            if self.selection_mode:
                self._exit_selection_mode()
            else:
                self._start_selection_mode()
            return
        
        # Remove a selection with 'd' or Backspace
        if key in ['d', 'D', 'Backspace']:
            if self.line_editor.remove():
                return
            self._remove_selection()
            return
        
        # Escape exits selection mode (or closes if not in selection mode)
        if key == 'Escape':
            if self.line_editor.stroke is not None:
                self.line_editor.cancel()
                return
            if self.line_editor.active:
                self.line_editor.toggle()
                return
            if self.selection_mode:
                self._exit_selection_mode()
                return
        
        # Check for Shift modifier for Y-axis zoom
        from vispy.util import keys
        modifiers = event.modifiers
        shift_held = 'Shift' in modifiers if modifiers else False
        
        if shift_held:
            vb_idx = self._get_viewbox_idx_at_mouse()
            
            # Shift + Up: Zoom Y in (robust y-limits: smaller k)
            if key == keys.UP:
                if self.ylim_robust:
                    self._scale_robust_k(vb_idx, 0.8)
                elif vb_idx is not None:
                    self._zoom_y_axis(vb_idx, 0.8)  # Zoom in 20%
                return
            
            # Shift + Down: Zoom Y out (robust y-limits: larger k)
            if key == keys.DOWN:
                if self.ylim_robust:
                    self._scale_robust_k(vb_idx, 1.25)
                elif vb_idx is not None:
                    self._zoom_y_axis(vb_idx, 1.25)  # Zoom out 25%
                return
            
            # Shift + Space: Reset Y to auto-fit
            if key == keys.SPACE:
                if vb_idx is not None:
                    self._reset_y_axis(vb_idx)
                return
        
        # Navigation keys (X-axis)
        result = self.navigation.handle_key_press(event)
        
        if result is not None:
            self._apply_x_range(*result)

    def on_key_release(self, event) -> None:
        """Releasing Shift ends a reference line with straight lines."""
        if event.key == 'Shift':
            self.line_editor.shift_released()
