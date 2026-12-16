"""Keyboard navigation and mouse positions for the GPU viewers."""

import numpy as np
from vispy import scene
from vispy.util import keys
from typing import List, Optional, Tuple


class MouseInPanels:
    """Where the mouse is in the plots of a canvas, for canvases with
    `viewboxes` (the plots, with the same x-range) and `_mouse_pos`."""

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


class NavigationHandler:
    """Handles keyboard navigation for the GPU viewer.
    
    Returns new x-range values; does NOT set them directly.
    """
    
    def __init__(
        self, 
        viewboxes: List,
        data_min: float,
        data_max: float
    ) -> None:
        self.viewboxes = viewboxes
        self.data_min = data_min
        self.data_max = data_max
        self.data_span = data_max - data_min
        
        # Current view state (managed by this class)
        self.current_x_min = data_min
        self.current_x_max = data_max
    
    def set_view(self, x_min: float, x_max: float) -> None:
        """Set current view state."""
        self.current_x_min = x_min
        self.current_x_max = x_max
    
    def handle_key_press(self, event) -> Optional[Tuple[float, float]]:
        """Handle keyboard events.
        
        Returns
        -------
        tuple or None
            (new_x_min, new_x_max) if view should change, None otherwise
        """
        key = event.key
        
        x_min = self.current_x_min
        x_max = self.current_x_max
        x_span = x_max - x_min
        x_center = (x_min + x_max) / 2
        
        new_x_min, new_x_max = None, None
        
        # LEFT: Pan left 10%
        if key == keys.LEFT:
            if x_min > self.data_min + 0.001:  # Not at start
                shift = x_span * 0.1
                new_x_min = x_min - shift
                if new_x_min < self.data_min:
                    new_x_min = self.data_min
                new_x_max = new_x_min + x_span
        
        # RIGHT: Pan right 10%
        elif key == keys.RIGHT:
            if x_max < self.data_max - 0.001:  # Not at end
                shift = x_span * 0.1
                new_x_max = x_max + shift
                if new_x_max > self.data_max:
                    new_x_max = self.data_max
                new_x_min = new_x_max - x_span
        
        # PAGE UP: Pan left 50%
        elif key == keys.PAGEUP:
            if x_min > self.data_min + 0.001:
                shift = x_span * 0.5
                new_x_min = x_min - shift
                if new_x_min < self.data_min:
                    new_x_min = self.data_min
                new_x_max = new_x_min + x_span
        
        # PAGE DOWN: Pan right 50%
        elif key == keys.PAGEDOWN:
            if x_max < self.data_max - 0.001:
                shift = x_span * 0.5
                new_x_max = x_max + shift
                if new_x_max > self.data_max:
                    new_x_max = self.data_max
                new_x_min = new_x_max - x_span
        
        # UP: Zoom in 20%
        elif key == keys.UP:
            new_span = x_span * 0.8
            new_x_min = x_center - new_span / 2
            new_x_max = x_center + new_span / 2
            # Clamp
            if new_x_min < self.data_min:
                new_x_min = self.data_min
                new_x_max = self.data_min + new_span
            if new_x_max > self.data_max:
                new_x_max = self.data_max
                new_x_min = self.data_max - new_span
        
        # DOWN: Zoom out 25%
        elif key == keys.DOWN:
            new_span = x_span * 1.25
            if new_span >= self.data_span * 0.95:
                # Snap to full
                new_x_min = self.data_min
                new_x_max = self.data_max
            else:
                new_x_min = x_center - new_span / 2
                new_x_max = x_center + new_span / 2
                if new_x_min < self.data_min:
                    new_x_min = self.data_min
                    new_x_max = self.data_min + new_span
                if new_x_max > self.data_max:
                    new_x_max = self.data_max
                    new_x_min = self.data_max - new_span
        
        # HOME: Jump to start
        elif key == keys.HOME:
            new_x_min = self.data_min
            new_x_max = min(self.data_min + x_span, self.data_max)
        
        # END: Jump to end
        elif key == keys.END:
            new_x_max = self.data_max
            new_x_min = max(self.data_max - x_span, self.data_min)
        
        # PLUS: Zoom in
        elif key in ['+', '=']:
            new_span = x_span * 0.8
            new_x_min = x_center - new_span / 2
            new_x_max = x_center + new_span / 2
            if new_x_min < self.data_min:
                new_x_min = self.data_min
                new_x_max = self.data_min + new_span
            if new_x_max > self.data_max:
                new_x_max = self.data_max
                new_x_min = self.data_max - new_span
        
        # MINUS: Zoom out
        elif key == '-':
            new_span = x_span * 1.25
            if new_span >= self.data_span * 0.95:
                new_x_min = self.data_min
                new_x_max = self.data_max
            else:
                new_x_min = x_center - new_span / 2
                new_x_max = x_center + new_span / 2
                if new_x_min < self.data_min:
                    new_x_min = self.data_min
                    new_x_max = self.data_min + new_span
                if new_x_max > self.data_max:
                    new_x_max = self.data_max
                    new_x_min = self.data_max - new_span
        
        # SPACE: Full view
        elif key == keys.SPACE:
            new_x_min = self.data_min
            new_x_max = self.data_max
        
        # Q/ESC: Close
        elif key in ['Q', 'q', keys.ESCAPE]:
            if self.viewboxes:
                canvas = self.viewboxes[0].canvas
                if canvas:
                    canvas.close()
            return None
        
        # Update internal state and return
        if new_x_min is not None and new_x_max is not None:
            self.current_x_min = new_x_min
            self.current_x_max = new_x_max
            return (new_x_min, new_x_max)
        
        return None
