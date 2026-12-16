"""
What :func:`~pypillometry.tweak` shows: the channels with a plot per variable,
and on which of the plots the results of the function and the overlays
belong (the drawing is in :mod:`.tweak_canvas`).
"""
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from . import _check_marks, _intervals_to_axis, _overlay_panel, _spans_of_marks, _split_overlay

if TYPE_CHECKING:
    from ..eyedata import EyeData

#: the plot of raw arrays
ARRAYS = "Value"


@dataclass
class Trace:
    """A line on the plot `panel`; `channel` is the channel of the data it
    belongs to (None: to none), `mask` its masked samples."""
    name: str
    panel: str
    values: np.ndarray
    mask: Optional[np.ndarray] = None
    channel: Optional[str] = None


@dataclass
class Highlight:
    """Periods (start, end) on the x-axis, highlighted on the plot `panel`
    (None: on all); `channel` as for :class:`Trace`."""
    name: str
    spans: list[tuple[float, float]]
    panel: Optional[str] = None
    channel: Optional[str] = None


class TweakPlots:
    """
    The plots of :func:`~pypillometry.tweak` (see there for the arguments).

    Attributes
    ----------
    panels : dict
        variable -> its channels that are shown, e.g. ``{"pupil":
        ["left_pupil", "right_pupil"]}``; ``{"Value": []}`` for arrays
    eyes : list of str
        the eyes that are shown
    time : ndarray
        the x-axis (EyeData: in seconds)
    original : list of Trace
        the data
    """

    def __init__(self, data, eyes=None, variables=None, time=None):
        self.data = data
        self.is_eyedata = hasattr(data, "tx") and hasattr(data, "data")
        if self.is_eyedata:
            self.eyes, self.panels = self._find_channels(data, eyes, variables)
            self.time = (data.tx * 0.001).astype(np.float32)
            self.sample_index = False
            self.original = [self._trace_of(data, channel, panel)
                             for panel, channel in self._shown()]
            self.title = f"Tweak - {getattr(data, 'name', 'Unknown')}"
            return
        if eyes or variables:
            raise TypeError("eyes= and variables= can only be used with an EyeData object")
        values = np.asarray(data[0] if isinstance(data, list) else data, dtype=np.float32)
        self.eyes, self.panels = [], {ARRAYS: []}
        self.sample_index = time is None
        self.time = np.arange(len(values), dtype=np.float32) if time is None \
            else np.asarray(time, dtype=np.float32)
        self.original = [Trace("Original", ARRAYS, values)]
        self.title = "Tweak Viewer"

    @staticmethod
    def _find_channels(data: "EyeData", eyes, variables
                       ) -> tuple[list[str], dict[str, list[str]]]:
        """The eyes and the channels of each plot."""
        eyes = [eyes] if isinstance(eyes, str) else list(eyes or data.eyes)
        unknown = [eye for eye in eyes if eye not in data.eyes]
        if unknown:
            raise ValueError(f"no data for eye(s) {', '.join(map(repr, unknown))}; "
                             f"available: {', '.join(data.eyes)}")

        def channels(var):
            return [f"{eye}_{var}" for eye in eyes if f"{eye}_{var}" in data.data]

        if not variables:
            available = data.data.get_available_variables()
            variables = next((some for some in (["pupil"], ["x", "y"], available[:1])
                              if any(channels(var) for var in some)), [])
            variables = [var for var in variables if channels(var)]
            if not variables:
                raise ValueError("No valid data channel found in EyeData object")
        found, unknown = data._resolve_variables(variables, eyes)
        if unknown:
            raise ValueError(data._unknown_variables_message(unknown))
        panels = {var: channels(var) if aux is None else aux for var, aux in found}
        empty = [var for var, shown in panels.items() if not shown]
        if empty:
            raise ValueError(f"no {', '.join(empty)} for the eye(s) {', '.join(eyes)}")
        return eyes, panels

    def _shown(self) -> list[tuple[str, str]]:
        """(panel, channel) of all channels that are shown."""
        return [(panel, channel) for panel, channels in self.panels.items()
                for channel in channels]

    @staticmethod
    def _has(d: "EyeData", channel: str) -> bool:
        return channel in d.data or channel in d.aux

    @staticmethod
    def _trace_of(d: "EyeData", channel: str, panel: str) -> Trace:
        """A channel of `d` (of the eyes, or in ``aux``)."""
        if channel not in d.data:
            return Trace(channel, panel, np.asarray(d.aux[channel], dtype=np.float32),
                         channel=channel)
        mask = d.data.mask.get(channel)
        return Trace(channel, panel, np.asarray(d[channel], dtype=np.float32),
                     None if mask is None else np.asarray(mask, dtype=bool), channel)

    def _place(self, name: str) -> Optional[tuple[str, Optional[str]]]:
        """(panel, channel) for something called `name`: that of the channel
        with this name (None if it is not shown), otherwise as for the
        `overlay` of :func:`~pypillometry.view`."""
        if not self.is_eyedata:
            return ARRAYS, None
        for panel, channel in self._shown():
            if channel == name:
                return panel, channel
        if self._has(self.data, name):
            return None
        panel = _overlay_panel(name, list(self.panels), self.data.eyes)
        if panel is None:
            raise ValueError(f"{name!r}: no plot to draw it on (plots: "
                             f"{', '.join(self.panels)}); name it after a channel, e.g. "
                             f"{self._shown()[0][1]!r}")
        return panel, None

    def _check_length(self, trace: Trace, what: str) -> Trace:
        if len(trace.values) != len(self.time):
            raise ValueError(f"{what} '{trace.name}' has length {len(trace.values)}, "
                             f"but the data have {len(self.time)} samples")
        return trace

    # ------------------------------------------------------------------

    def result(self, result) -> tuple[list[Trace], list[Highlight]]:
        """The lines and highlights for what the function returned."""
        from ..intervals import Intervals
        if hasattr(result, "data") and hasattr(result, "tx"):
            if not self.is_eyedata:
                raise TypeError("the function returned EyeData, but the data are arrays")
            traces = [self._trace_of(result, channel, panel)
                      for panel, channel in self._shown() if self._has(result, channel)]
            if not traces:
                raise ValueError("the result of the function has none of the channels "
                                 + ", ".join(channel for _, channel in self._shown()))
            return [self._check_length(t, "the result") for t in traces], []
        if isinstance(result, Intervals):
            return [], [Highlight("result", self._spans(result))]
        if isinstance(result, dict):
            items = result
        else:
            if len(self.panels) > 1:
                raise ValueError("the function returned one array, but there are several "
                                 f"plots ({', '.join(self.panels)}); return EyeData or a "
                                 "dict channel -> array")
            items = {"tweaked": result}
        traces, highlights = [], []
        for name, value in items.items():
            if isinstance(value, Intervals):
                # those of a channel on its plot, others on all
                if self.is_eyedata and self._has(self.data, name):
                    place = self._place(name)
                    if place is not None:
                        highlights.append(Highlight(name, self._spans(value), *place))
                else:
                    highlights.append(Highlight(name, self._spans(value)))
                continue
            values = np.asarray(value, dtype=np.float32)
            if values.ndim != 1:
                hint = " (does the function return its result?)" if result is None else ""
                raise TypeError(f"Function returned {type(result).__name__}{hint}; expected "
                                "EyeData, a 1-d array, Intervals or a dict of these")
            place = self._place(name) if items is result else (next(iter(self.panels)), None)
            if place is not None:
                traces.append(self._check_length(
                    Trace(name, place[0], values, channel=place[1]), "the result"))
        return traces, highlights

    def _spans(self, intervals) -> list[tuple[float, float]]:
        try:
            return _intervals_to_axis(intervals, self.time, self.sample_index)
        except ValueError:
            return list(intervals.intervals)    # no time vector: as they are

    def overlay(self, overlay) -> list[Trace]:
        """The lines for the argument `overlay`: each on the plot of its
        channel, without those of channels that are not shown."""
        if overlay is None:
            return []
        if not self.is_eyedata:
            raise TypeError("overlay= can only be used with an EyeData object")
        objs, arrays = _split_overlay(overlay, self.data.tx, self.eyes)
        out, left_out = [], []
        for var, lines in objs.items():
            for label, values in lines.items():
                channel = f"{label.rsplit(' ', 1)[1]}_{var}"
                if channel in self.panels.get(var, ()):
                    out.append(Trace(label, var, values, channel=channel))
                else:
                    left_out.append(channel)
        for name, values in arrays.items():
            place = self._place(name)
            if place is None:
                left_out.append(name)
            else:
                out.append(Trace(name, place[0], values, channel=place[1]))
        if left_out and not out:
            raise ValueError(f"overlay has only {', '.join(dict.fromkeys(left_out))}; shown: "
                             + ", ".join(channel for _, channel in self._shown()))
        return out

    def marks(self, marks: Any) -> list[Highlight]:
        """The highlights for the argument `marks`, on all plots."""
        channels = [channel for _, channel in self._shown()
                    if channel in self.data.data] if self.is_eyedata else []
        checked = _check_marks(marks, "eyedata" if self.is_eyedata else "arrays", self.data,
                               self.time, self.sample_index)
        return [Highlight(name, _spans_of_marks(spec, self.time, self.data, channels,
                                                self.sample_index))
                for name, spec in checked]
