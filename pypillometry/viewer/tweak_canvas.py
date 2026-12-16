"""Interactive parameter tweaking viewer using VisPy and Qt.

This module provides a viewer for interactively tweaking function parameters
while seeing the result overlaid on the original data.
"""

import numpy as np
from vispy import scene
from vispy.scene import SceneCanvas
from vispy.color import Color
from typing import Dict, Callable, Any, Optional, List, Tuple

from .visuals import _AxisWidget, _TimeAxisWidget, LODLine, DynamicMaskRegions, HighlightRegion, _share_fonts
from ._lines import shaded
from ._tweak_plots import Highlight, Trace, TweakPlots
from .canvas import EYE_COLOR_PALETTE, _union_mask
from .navigation import MouseInPanels, NavigationHandler
from . import _qt

# Colors of lines that belong to no channel: results and fixed overlays
OVERLAY_COLORS = [
    '#00DD00',  # Green
    '#DD00DD',  # Magenta
    '#00DDDD',  # Cyan
    '#DDDD00',  # Yellow
    '#FF6600',  # Orange
    '#6600FF',  # Violet
]
FIXED_COLORS = ['#8B4513', '#555555', '#B8860B']    # brown, gray, ochre

# Colors for interval highlights
INTERVAL_COLORS = [
    '#87CEEB',  # Light blue
    '#90EE90',  # Light green
    '#FFB6C1',  # Light pink
    '#FFFACD',  # Lemon chiffon
    '#E6E6FA',  # Lavender
    '#FFDAB9',  # Peach puff
]
# of the marks, which do not depend on the parameters
MARK_COLORS = ['#999999', '#C49C94', '#9EDAE5']

#: the data in the color of their eye, mixed with white (share of the color)
FAINT = 0.4
#: entries of the legend for the three versions of a channel
STYLES = (("original", "#CCCCCC"), ("tweaked", "#888888"), ("overlay", "#222222"))


def _remove(visuals) -> None:
    """Take regions and lines off their plot."""
    for vis in visuals:
        for node in (getattr(vis, name, None) for name in ("mesh", "line_normal", "line_masked")):
            if node is not None:
                node.parent = None


class TweakCanvas(MouseInPanels, SceneCanvas):
    """GPU-accelerated canvas for parameter tweaking: the data, with the
    result of the function on top."""

    def __init__(self, plots: TweakPlots, traces: List[Trace] = (),
                 highlights: List[Highlight] = (), fixed: List[Trace] = (),
                 marks: List[Highlight] = ()) -> None:
        """Initialize the tweak canvas.

        Parameters
        ----------
        plots : TweakPlots
            the data and their plots
        traces, highlights : list of Trace, list of Highlight
            the result of the function with the initial parameters (see
            :meth:`update_result`)
        fixed, marks : list of Trace, list of Highlight
            lines and highlights that do not depend on the parameters
        """
        super().__init__(
            keys='interactive',
            size=(1200, 600),
            bgcolor='white',
            title=plots.title
        )

        self.unfreeze()

        self.plots = plots
        self.time_axis = plots.time
        self.data_min = float(self.time_axis[0])
        self.data_max = float(self.time_axis[-1])
        self._traces = list(traces)
        self._highlights = list(highlights)
        self._fixed = list(fixed)
        self._marks = [mark for mark in marks if mark.spans]
        # the data are faint if there is another version of them
        self._data_shade = self._faint if any(t.channel for t in self._traces) else None

        # LOD factors based on data length
        n_points = len(self.time_axis)
        self.lod_factors = tuple(f for f in (1, 10, 100, 1000)
                                 if f == 1 or n_points > 1000 * f)

        # Visibility state
        self.masks_visible = True
        self.intervals_visible = True

        # Reference to parent viewer for closing
        self._viewer = None

        # Y-axis zoom state: panel -> range set by the user
        self.manual_y_range: Dict[str, tuple] = {}
        self._mouse_pos = None

        # Create layout
        self.grid = self.central_widget.add_grid(spacing=0)
        self.views: Dict[str, scene.ViewBox] = {}
        self._create_subplots()
        self.viewboxes = list(self.views.values())

        # Navigation handler
        self.navigation = NavigationHandler(
            self.viewboxes,
            data_min=self.data_min,
            data_max=self.data_max
        )

        # Visuals: those of the data stay, those of the result are replaced
        self.mark_regions = self._highlight(self._marks, MARK_COLORS, 0.3)
        original, _, fixed = self._trace_colors()
        self.original_lines = self._lines(plots.original, original, 2., 1000)
        self.fixed_lines = self._lines(self._fixed, fixed, 3.5, 3000)
        self.result_lines: List[LODLine] = []
        self.result_regions: List[HighlightRegion] = []
        self.mask_regions: List[DynamicMaskRegions] = []
        self._draw_result()

        self._create_legend()
        _share_fonts(self)
        self._set_initial_view()

        self.freeze()

    def _create_subplots(self) -> None:
        """A plot with y-axis per variable, and the x-axis below them."""
        for row, panel in enumerate(self.plots.panels):
            y_axis = _AxisWidget(
                orientation='left',
                axis_label=panel,
                axis_label_margin=55,
                tick_label_margin=5,
            )
            y_axis.stretch = (0.08, 1)
            self.grid.add_widget(y_axis, row=row, col=0)

            viewbox = self.grid.add_view(row=row, col=1, border_color='#cccccc')
            viewbox.stretch = (1, 1)
            viewbox.height_min = 50

            camera = scene.PanZoomCamera(aspect=None)
            camera.interactive = False
            viewbox.camera = camera
            y_axis.link_view(viewbox)
            self.views[panel] = viewbox

        # X-axis
        is_sample_index = (
            len(self.time_axis) > 1 and
            np.allclose(self.time_axis, np.arange(len(self.time_axis)))
        )
        x_axis = self._x_axis = _TimeAxisWidget(None if is_sample_index else "sec")
        self.grid.add_widget(x_axis, row=len(self.views), col=1)
        x_axis.link_view(viewbox)

    # ------------------------------------------------------------------
    # colors

    def _channel_color(self, channel: str) -> str:
        """The color of the eye of a channel, as in the viewer (channels
        without an eye: by their position in the plot)."""
        eye = channel.split('_', 1)[0]
        if eye in self.plots.eyes:
            idx = self.plots.eyes.index(eye)
        else:
            idx = next(channels.index(channel) for channels in self.plots.panels.values()
                       if channel in channels)
        return EYE_COLOR_PALETTE[idx % len(EYE_COLOR_PALETTE)]

    def _faint(self, color) -> tuple:
        r, g, b, _ = Color(color).rgba
        return tuple(FAINT * c + 1 - FAINT for c in (r, g, b)) + (1.,)

    def _colors(self, items, palette, of_channel=None) -> list:
        """The colors of traces or highlights: `of_channel` of the color of
        their channel, for the others one of the `palette` in turn (the same
        for the same name)."""
        others = list(dict.fromkeys(item.name for item in items if item.channel is None))
        return [palette[others.index(item.name) % len(palette)] if item.channel is None
                else (of_channel or str)(self._channel_color(item.channel)) for item in items]

    def _trace_colors(self) -> Tuple[list, list, list]:
        """The colors of the data, the result and the fixed overlays."""
        return (self._colors(self.plots.original, ['#0066CC'], self._data_shade),
                self._colors(self._traces, OVERLAY_COLORS),
                self._colors(self._fixed, FIXED_COLORS, shaded))

    # ------------------------------------------------------------------
    # visuals

    def _lines(self, traces: List[Trace], colors, width: float, order: int) -> List[LODLine]:
        """Draw traces, each on its plot, the later ones on top."""
        return [LODLine(self.views[t.panel], self.time_axis,
                        np.asarray(t.values, dtype=np.float32), color=color, mask=t.mask,
                        width=width, lod_factors=self.lod_factors, order=order + i)
                for i, (t, color) in enumerate(zip(traces, colors))]

    def _highlight(self, highlights: List[Highlight], palette, alpha: float,
                   of_channel=None) -> List[HighlightRegion]:
        """Draw highlights, each on its plot or on all."""
        return [HighlightRegion(view, item.spans, color=color, alpha=alpha)
                for item, color in zip(highlights, self._colors(highlights, palette, of_channel))
                for panel, view in self.views.items()
                if item.spans and item.panel in (None, panel)]

    def _draw_result(self) -> None:
        """Draw the result of the function: lines, highlights and the masked
        periods (of the data, and of the result if they differ)."""
        _remove(self.mask_regions + self.result_regions + self.result_lines)
        self.mask_regions = []
        for panel, view in self.views.items():
            before, after = (_union_mask(t.mask for t in traces if t.panel == panel)
                             for traces in (self.plots.original, self._traces))
            if before is not None:
                self.mask_regions.append(DynamicMaskRegions(
                    view, self.time_axis, before, color='#FFA500', alpha=0.25))
            if after is not None and not np.array_equal(before, after):
                self.mask_regions.append(DynamicMaskRegions(
                    view, self.time_axis, after, color='#FF6600', alpha=0.2))
        self.result_regions = self._highlight(self._highlights, INTERVAL_COLORS, 0.35,
                                              self._faint)
        self.result_lines = self._lines(self._traces, self._trace_colors()[1], 2.5, 2000)
        for region in self.mask_regions:
            region.set_visible(self.masks_visible)
        for region in self.result_regions:
            region.set_visible(self.intervals_visible)

    def update_result(self, traces: List[Trace], highlights: List[Highlight]) -> None:
        """Show another result of the function.

        Parameters
        ----------
        traces, highlights : list of Trace, list of Highlight
            from :meth:`TweakPlots.result`
        """
        self.unfreeze()
        self._traces, self._highlights = list(traces), list(highlights)
        self._draw_result()
        self._update_legend()
        self._set_view_range(*self._last_x_range)
        self.update()
        self.freeze()

    def _create_legend(self) -> None:
        """Create a legend showing original vs tweaked."""
        self.legend_view = self.grid.add_view(row=len(self.views) + 1, col=0, col_span=2,
                                              border_color=None)
        self.legend_view.camera = scene.PanZoomCamera(aspect=None)
        self.legend_view.camera.interactive = False
        self.legend_view.height_min = 30
        self.legend_view.height_max = 30
        self.legend_view.stretch = (1, 0.0001)

        self._update_legend()

    def _legend_items(self) -> List[tuple]:
        """The legend: (label, color, whether it is a highlight). The eyes
        with their colors and what the shades mean; then what belongs to no
        channel, by name."""
        items = []
        groups = (self.plots.original, self._traces, self._fixed)
        for trace in self.plots.original:
            if trace.channel is not None:
                eye = trace.channel.split('_', 1)[0]
                items.append((eye if eye in self.plots.eyes else trace.channel,
                              self._channel_color(trace.channel), False))
        versions = [style for style, traces in zip(STYLES, groups)
                    if any(t.channel is not None for t in traces)]
        items += [(label, color, False) for label, color in versions if len(versions) > 1]
        items += [(t.name, color, False)
                  for traces, colors in zip(groups, self._trace_colors())
                  for t, color in zip(traces, colors) if t.channel is None]
        for highlights, colors in (
                (self._marks, self._colors(self._marks, MARK_COLORS)),
                (self._highlights, self._colors(self._highlights, INTERVAL_COLORS, self._faint))):
            items += [(h.name, color, True) for h, color in zip(highlights, colors)]
        return list({(label, is_interval): (label, color, is_interval)
                     for label, color, is_interval in items}.values())

    def _update_legend(self) -> None:
        """Update legend to reflect the current result."""
        # Clear existing legend items
        for child in list(self.legend_view.scene.children):
            child.parent = None

        legend_items = self._legend_items()

        total_width = sum(len(label) * 0.012 + 0.06 for label, _, _ in legend_items)
        x_start = 0.5 - total_width / 2
        x_pos = x_start
        
        for label, color, is_interval in legend_items:
            if is_interval:
                # Draw a filled rectangle for intervals
                rect_verts = np.array([
                    [x_pos - 0.012, 0.3],
                    [x_pos + 0.012, 0.3],
                    [x_pos + 0.012, 0.7],
                    [x_pos - 0.012, 0.7],
                ], dtype=np.float32)
                c = Color(color)
                rgba = list(c.rgba)
                rgba[3] = 0.5
                scene.Mesh(
                    vertices=rect_verts,
                    faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
                    color=rgba,
                    parent=self.legend_view.scene
                )
            else:
                # Draw a line for arrays
                line_pos = np.array([
                    [x_pos - 0.015, 0.5],
                    [x_pos + 0.015, 0.5]
                ], dtype=np.float32)
                scene.Line(pos=line_pos, color=color, width=4, parent=self.legend_view.scene)
            
            scene.Text(
                text=label,
                pos=(x_pos + 0.02, 0.5),
                color='black',
                font_size=8,
                anchor_x='left',
                anchor_y='center',
                parent=self.legend_view.scene
            )
            
            x_pos += len(label) * 0.012 + 0.06
    
    def _set_initial_view(self) -> None:
        """Set initial view range."""
        self.navigation.set_view(self.data_min, self.data_max)
        self._set_view_range(self.data_min, self.data_max)

    def _set_view_range(self, x_min: float, x_max: float) -> None:
        """Set the view range of the plots."""
        self._last_x_range = (x_min, x_max)
        self._update_y_range()
        self._update_lod_visuals(x_min, x_max)

    def _update_y_range(self) -> None:
        """Update the y-ranges based on the current x-range."""
        x_min, x_max = self._last_x_range
        for panel, view in self.views.items():
            y_min, y_max = self.manual_y_range.get(panel) or \
                self._get_y_range(panel, x_min, x_max)
            self._safe_set_camera_range(view.camera, x_min, x_max, y_min, y_max)

    def _safe_set_camera_range(self, camera, x_min: float, x_max: float,
                                y_min: float, y_max: float) -> None:
        """Set camera range with validation."""
        x_range = x_max - x_min
        if x_range < 1e-6:
            x_center = (x_min + x_max) / 2
            x_min = x_center - 0.5
            x_max = x_center + 0.5
        
        y_range = y_max - y_min
        if y_range < 1e-6:
            y_center = (y_min + y_max) / 2
            y_min = y_center - 0.5
            y_max = y_center + 0.5
        
        try:
            rect = camera._viewbox.rect
            if rect is None or rect.width <= 0 or rect.height <= 0:
                return
        except (AttributeError, TypeError):
            pass
        
        try:
            camera.set_range(x=(x_min, x_max), y=(y_min, y_max))
        except (np.linalg.LinAlgError, Exception):
            pass
    
    def _get_y_range(self, panel: str, x_min: float, x_max: float) -> tuple[float, float]:
        """The range of the visible values on a plot."""
        visible = slice(np.searchsorted(self.time_axis, x_min, side='left'),
                        np.searchsorted(self.time_axis, x_max, side='right'))
        values = np.concatenate([np.asarray(t.values[visible], dtype=float) for t in
                                 self.plots.original + self._traces + self._fixed
                                 if t.panel == panel])
        values = values[np.isfinite(values)]
        if not len(values):
            return (0, 1)
        y_min, y_max = float(values.min()), float(values.max())
        data_range = y_max - y_min
        if data_range < 1e-10:
            return (y_min - 0.5, y_max + 0.5)
        padding = data_range * 0.1
        return (y_min - padding, y_max + padding)

    def _update_lod_visuals(self, x_min: float, x_max: float) -> None:
        """Update LOD for all lines and mask regions."""
        for vis in (self.original_lines + self.result_lines + self.fixed_lines
                    + self.mask_regions):
            vis.update_for_view(x_min, x_max)

    def _toggle_masks(self) -> None:
        """Toggle visibility of mask regions."""
        self.masks_visible = not self.masks_visible
        for mask_vis in self.mask_regions:
            mask_vis.set_visible(self.masks_visible)
        self.update()

    def _toggle_intervals(self) -> None:
        """Toggle visibility of the highlights and marks."""
        self.intervals_visible = not self.intervals_visible
        for region in self.result_regions + self.mark_regions:
            region.set_visible(self.intervals_visible)
        self.update()

    def _zoom_y_axis(self, factor: float) -> None:
        """Zoom the y-axis of the plot under the mouse by factor, centered
        on the mouse (all plots on their center if it was not moved yet)."""
        idx = self._get_viewbox_idx_at_mouse()
        center = self._get_mouse_y_in_data_coords(idx)
        panels = list(self.views)
        for panel in panels if idx is None else [panels[idx]]:
            rect = self.views[panel].camera.rect
            y = (rect.bottom + rect.top) / 2 if center is None else center
            self.manual_y_range[panel] = (y - factor * (y - rect.bottom),
                                          y + factor * (rect.top - y))
        self._update_y_range()
        self.update()

    def _reset_y_axis(self) -> None:
        """Reset Y-axis to auto-fit mode."""
        self.manual_y_range = {}
        self._update_y_range()
        self.update()

    def on_mouse_press(self, event) -> None:
        """A click on the x-axis shows its next unit."""
        if event.button == 1 and self._x_axis.contains(self, event.pos):
            self._x_axis.cycle_units()

    on_mouse_double_click = on_mouse_press      # the second of two fast clicks

    def on_mouse_move(self, event) -> None:
        """Track mouse position for axis zoom."""
        self._mouse_pos = event.pos
    
    def _zoom_x_axis(self, factor: float, center_x: Optional[float] = None) -> None:
        """Zoom X-axis by factor, centered on center_x.
        
        Parameters
        ----------
        factor : float
            Zoom factor. <1 zooms in, >1 zooms out.
        center_x : float, optional
            X coordinate to center zoom on. If None, uses current center.
        """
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
    
    def on_mouse_wheel(self, event) -> None:
        """Handle mouse wheel for axis zooming.
        
        - Scroll wheel (no modifier): X-axis zoom centered on mouse X position
        - Shift + scroll wheel: Y-axis zoom centered on mouse Y position
        """
        event.handled = True
        
        # Get wheel delta
        try:
            if hasattr(event.delta, '__len__') and len(event.delta) >= 2:
                delta = event.delta[1]
            else:
                delta = float(event.delta)
        except (TypeError, IndexError):
            delta = 0
        
        if delta == 0:
            return
        
        # Determine zoom factor based on scroll direction
        if delta > 0:
            factor = 0.8  # Zoom in
        else:
            factor = 1.25  # Zoom out
        
        # Check for Shift modifier
        modifiers = event.modifiers
        shift_held = 'Shift' in modifiers if modifiers else False
        
        if shift_held:
            # Y-axis zoom
            self._zoom_y_axis(factor)
        else:
            # X-axis zoom
            center_x = self._get_mouse_x_in_data_coords()
            self._zoom_x_axis(factor, center_x)
    
    def _show_help(self) -> None:
        """Show help dialog with keybindings."""
        try:
            QMessageBox = _qt.qt("QtWidgets").QMessageBox
            Qt = _qt.qt("QtCore").Qt
        except ImportError:
            print("Help: scroll=X-zoom, shift+scroll=Y-zoom, arrows=navigate, m=masks, i=intervals, q=quit")
            return
        
        help_text = """
<h2>Tweak Viewer - Controls</h2>

<h3>Mouse Wheel</h3>
<table>
<tr><td><b>Scroll</b></td><td>Zoom X-axis (centered on mouse)</td></tr>
<tr><td><b>Shift + Scroll</b></td><td>Zoom Y-axis (centered on mouse)</td></tr>
</table>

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

<h3>Y-Axis Zoom</h3>
<table>
<tr><td><b>Shift + ↑/↓</b></td><td>Zoom Y-axis in/out</td></tr>
<tr><td><b>Shift + Space</b></td><td>Reset Y-axis to auto-fit</td></tr>
</table>

<h3>Display</h3>
<table>
<tr><td><b>M</b></td><td>Toggle mask regions (orange)</td></tr>
<tr><td><b>I</b></td><td>Toggle interval highlights</td></tr>
<tr><td><b>U  or  click on the X-axis</b></td><td>Time in ms, s or min</td></tr>
</table>

<h3>Other</h3>
<table>
<tr><td><b>H  or  ?</b></td><td>Show this help</td></tr>
<tr><td><b>Q  or  Esc</b></td><td>Close viewer</td></tr>
</table>

<h3>Parameter Panel</h3>
<table>
<tr><td><b>Auto Update</b></td><td>Update plot on every parameter change</td></tr>
<tr><td><b>Update  or  Enter</b></td><td>Manually trigger update (when Auto off)</td></tr>
<tr><td><b>Reset to Initial</b></td><td>Reset parameters to initial values</td></tr>
</table>
"""
        
        # Get parent window for the dialog
        parent = None
        if self._viewer is not None:
            parent = self._viewer.main_window
        elif self.native is not None:
            parent = self.native
        
        msg = QMessageBox(parent)
        msg.setWindowTitle("Tweak Viewer Help")
        msg.setTextFormat(Qt.TextFormat.RichText)
        msg.setText(help_text)
        msg.setStandardButtons(QMessageBox.StandardButton.Ok)
        msg.exec()
    
    def on_key_press(self, event) -> None:
        """Handle keyboard events."""
        key = event.key.name if hasattr(event.key, 'name') else str(event.key)
        modifiers = event.modifiers if hasattr(event, 'modifiers') else []
        shift_held = 'Shift' in modifiers if modifiers else False
        
        # Help with 'H' or '?' (not with a plain '/')
        if key in ('H', '?') or getattr(event, 'text', None) == '?':
            self._show_help()
            return
        
        # Close window with Q or Escape
        if key in ('Q', 'Escape'):
            if self._viewer is not None:
                self._viewer.close()
            else:
                self.close()
            return
        
        # Toggle masks with 'M'
        if key == 'M':
            self._toggle_masks()
            return
        
        # Unit of the x-axis with 'U'
        if key == 'U':
            self._x_axis.cycle_units()
            return
        
        # Toggle intervals with 'I'
        if key == 'I':
            self._toggle_intervals()
            return
        
        # Y-axis zoom with Shift
        if shift_held:
            if key == 'Up':
                self._zoom_y_axis(0.8)  # Zoom in
                return
            elif key == 'Down':
                self._zoom_y_axis(1.25)  # Zoom out
                return
            elif key == 'Space':
                self._reset_y_axis()
                return
        
        # Use NavigationHandler for X-axis navigation
        new_range = self.navigation.handle_key_press(event)
        
        if new_range:
            self._set_view_range(*new_range)
            self.update()


def _create_enter_key_filter(callback):
    """Create an event filter that triggers callback on Enter key press.
    
    Parameters
    ----------
    callback : callable
        Function to call when Enter is pressed.
    
    Returns
    -------
    QObject
        Event filter object to install on widgets.
    """
    QtCore = _qt.qt("QtCore")
    QObject, QEvent, Qt = QtCore.QObject, QtCore.QEvent, QtCore.Qt
    
    class EnterKeyFilter(QObject):
        def eventFilter(self, obj, event) -> bool:
            if event.type() == QEvent.Type.KeyPress:
                key = event.key()
                if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                    callback()
                    return True  # Event handled
            return False  # Let event propagate
    
    return EnterKeyFilter()


class TweakViewer:
    """Main window combining plot canvas with embedded parameter controls."""
    
    def __init__(self, canvas: TweakCanvas, params: Dict[str, Any], 
                 on_change: Callable[[Dict[str, Any]], None],
                 title: str = 'Tweak Viewer', auto_update: bool = True) -> None:
        """Initialize the tweak viewer with embedded parameter panel.
        
        Parameters
        ----------
        canvas : TweakCanvas
            The VisPy canvas for plotting.
        params : dict
            Initial parameter values (int or float).
        on_change : callable
            Callback function called with updated params dict when values change.
        title : str
            Window title.
        auto_update : bool
            whether "Auto Update" is checked at the start
        """
        self.canvas = canvas
        self.canvas._viewer = self  # Link canvas to viewer for closing
        self.params = dict(params)
        self.initial_params = dict(params)
        self.on_change = on_change
        self.spinboxes: Dict[str, Any] = {}
        self.auto_update = bool(auto_update)
        self._pending_update = False
        self._computing = False
        
        # Import Qt
        W, C = _qt.qt("QtWidgets"), _qt.qt("QtCore")
        (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter, QLabel, QDoubleSpinBox,
         QSpinBox, QPushButton, QCheckBox, QFrame, QApplication) = (
            W.QMainWindow, W.QWidget, W.QVBoxLayout, W.QHBoxLayout, W.QSplitter, W.QLabel,
            W.QDoubleSpinBox, W.QSpinBox, W.QPushButton, W.QCheckBox, W.QFrame, W.QApplication)
        self.Qt = C.Qt
        self.QEvent = C.QEvent
        self.QDoubleSpinBox = QDoubleSpinBox
        self.QSpinBox = QSpinBox
        self.QApplication = QApplication
        
        # Create event filter for Enter key detection in spinboxes
        self._event_filter = _create_enter_key_filter(self._on_enter_pressed)
        
        # Create main window
        self.main_window = QMainWindow()
        self.main_window.setWindowTitle(title)
        self.main_window.resize(1400, 600)
        
        # Create central widget with horizontal layout
        central_widget = QWidget()
        self.main_window.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Create splitter for resizable panels
        splitter = QSplitter(self.Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)
        
        # Add canvas to splitter (left side)
        canvas_widget = self.canvas.native
        splitter.addWidget(canvas_widget)
        
        # Create parameter panel (right side)
        param_panel = self._create_param_panel(params, QPushButton, QCheckBox, 
                                                QLabel, QVBoxLayout, QHBoxLayout, 
                                                QFrame, QWidget)
        splitter.addWidget(param_panel)
        
        # Set initial splitter sizes (85% canvas, 15% params)
        splitter.setSizes([1200, 200])
        
        # Set minimum width for param panel
        param_panel.setMinimumWidth(180)
        param_panel.setMaximumWidth(300)
    
    def _create_param_panel(self, params, QPushButton, QCheckBox, QLabel, 
                            QVBoxLayout, QHBoxLayout, QFrame, QWidget):
        """Create the parameter control panel."""
        panel = QFrame()
        panel.setFrameStyle(QFrame.Shape.StyledPanel | QFrame.Shadow.Raised)
        
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        
        # Title
        title_label = QLabel("<b>Parameters</b>")
        layout.addWidget(title_label)
        
        # Separator
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(line)
        
        # Create spinbox for each parameter
        for name, value in params.items():
            row = QHBoxLayout()
            
            label = QLabel(f"{name}:")
            label.setMinimumWidth(80)
            row.addWidget(label)
            
            if isinstance(value, int):
                spinbox = self.QSpinBox()
                spinbox.setRange(-999999999, 999999999)
                spinbox.setValue(value)
                spinbox.valueChanged.connect(lambda v, n=name: self._on_value_changed(n, v))
            else:
                spinbox = self.QDoubleSpinBox()
                spinbox.setRange(-1e9, 1e9)
                spinbox.setDecimals(4)
                spinbox.setSingleStep(0.1)
                spinbox.setValue(float(value))
                spinbox.valueChanged.connect(lambda v, n=name: self._on_value_changed(n, v))
            
            spinbox.setMinimumWidth(80)
            # Install event filter to detect Enter key
            spinbox.installEventFilter(self._event_filter)
            row.addWidget(spinbox)
            row.addStretch()
            
            self.spinboxes[name] = spinbox
            layout.addLayout(row)
        
        # Separator
        layout.addSpacing(10)
        line2 = QFrame()
        line2.setFrameShape(QFrame.Shape.HLine)
        line2.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(line2)
        
        # Auto-update checkbox
        self.auto_update_checkbox = QCheckBox("Auto Update")
        self.auto_update_checkbox.setChecked(self.auto_update)
        self.auto_update_checkbox.stateChanged.connect(self._on_auto_update_changed)
        layout.addWidget(self.auto_update_checkbox)
        
        # Update button (disabled when auto-update is on)
        self.update_btn = QPushButton("Update")
        self.update_btn.clicked.connect(self._on_update_clicked)
        self.update_btn.setEnabled(not self.auto_update)
        layout.addWidget(self.update_btn)
        
        # Reset button
        reset_btn = QPushButton("Reset to Initial")
        reset_btn.clicked.connect(self._reset_params)
        layout.addWidget(reset_btn)
        
        # Stretch at bottom
        layout.addStretch()
        
        return panel
    
    def _on_auto_update_changed(self, state) -> None:
        """Handle auto-update checkbox state change."""
        self.auto_update = bool(state)
        self.update_btn.setEnabled(not self.auto_update)
        
        if self.auto_update and self._pending_update:
            self._trigger_update()
    
    def _on_enter_pressed(self) -> None:
        """Handle Enter key press in spinbox - trigger update."""
        if not self.auto_update and not self._computing:
            self._trigger_update()
    
    def _on_update_clicked(self) -> None:
        """Handle update button click."""
        self._trigger_update()
    
    def _trigger_update(self) -> None:
        """Trigger the update callback."""
        self._pending_update = False
        self._computing = True
        self.update_btn.setEnabled(False)
        self.update_btn.setText("Computing...")
        
        self.QApplication.processEvents()
        
        try:
            self.on_change(self.params)
        finally:
            self._computing = False
            self.update_btn.setText("Update")
            if not self.auto_update:
                self.update_btn.setEnabled(True)
    
    def _on_value_changed(self, name: str, value: Any) -> None:
        """Handle spinbox value change."""
        self.params[name] = value
        
        if self.auto_update:
            self._trigger_update()
        else:
            self._pending_update = True
    
    def _reset_params(self) -> None:
        """Reset all parameters to initial values."""
        for name, value in self.initial_params.items():
            self.params[name] = value
            spinbox = self.spinboxes[name]
            spinbox.blockSignals(True)
            spinbox.setValue(value)
            spinbox.blockSignals(False)
        
        if self.auto_update:
            self._trigger_update()
        else:
            self._pending_update = True
    
    def show(self) -> None:
        """Show the main window."""
        self.main_window.show()
    
    def close(self) -> None:
        """Close the main window."""
        self.main_window.close()
    
    def get_params(self) -> dict[str, float]:
        """Get current parameter values."""
        return dict(self.params)
