"""
Reference lines: what the pupil should look like in a stretch of a
recording, as drawn by the user (e.g., over a bad interpolation), and the
comparison of the data with them (``check_lines()`` of the datasets).
"""
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

    from ..eyedata import EyeData

#: default of `threshold` (%) and `n_sd` of :func:`_check_lines`
THRESHOLD = 5.
N_SD = 2.

#: values of the column ``status`` of :func:`_check_lines`
OK, OFF, NOT_INTERPOLATED = "ok", "off", "not interpolated"


@dataclass(eq=False)
class ReferenceLine:
    """
    What a channel should look like in a stretch of the recording.

    The points are joined by straight lines; a curve drawn by hand has many
    of them.

    Parameters
    ----------
    x : array-like
        times of the points (ms, on the clock of the recording; at least 2,
        not decreasing)
    y : array-like
        their values (in the units of the data)
    eye : str
        the eye it is for
    variable : str
        the variable it is for (default ``"pupil"``)
    label : str
        e.g., who drew it
    note : str
        text of the user
    stored : bool
        stored in a dataset before
    locked : bool
        the viewer does not change or delete it
    """
    x: np.ndarray
    y: np.ndarray
    eye: str
    variable: str = "pupil"
    label: str = ""
    note: str = ""
    stored: bool = False
    locked: bool = False

    def __post_init__(self):
        self.x = np.asarray(self.x, dtype=float)
        self.y = np.asarray(self.y, dtype=float)
        if self.x.ndim != 1 or self.x.shape != self.y.shape or len(self.x) < 2:
            raise ValueError("a reference line needs x and y of at least 2 points, got "
                             f"shapes {self.x.shape} and {self.y.shape}")
        if not (np.isfinite(self.x).all() and np.isfinite(self.y).all()):
            raise ValueError("the points of a reference line must be finite")
        if (np.diff(self.x) < 0).any() or self.x[0] == self.x[-1]:
            raise ValueError("the times of a reference line must increase")

    @property
    def channel(self) -> str:
        """Key of its channel, e.g. ``"left_pupil"``."""
        return f"{self.eye}_{self.variable}"

    @property
    def start(self) -> float:
        """Time of the first point (ms)."""
        return float(self.x[0])

    @property
    def end(self) -> float:
        """Time of the last point (ms)."""
        return float(self.x[-1])

    def values(self, t) -> np.ndarray:
        """The line at the times `t` (ms); NaN outside of it."""
        return np.interp(t, self.x, self.y, left=np.nan, right=np.nan)


def _moving_mean(x, w: int) -> np.ndarray:
    """Centered mean of `w` samples (odd) over the values that are not NaN;
    NaN stays NaN."""
    ok = np.isfinite(x)
    kernel = np.ones(w)
    n = np.convolve(ok, kernel, mode="full")[w // 2:][:len(x)]
    total = np.convolve(np.where(ok, x, 0.), kernel, mode="full")[w // 2:][:len(x)]
    return np.where(ok, total / np.maximum(n, 1), np.nan)


def _check_line(d: "EyeData", line: ReferenceLine, threshold: float = THRESHOLD,
               n_sd: float = N_SD, smooth=50) -> dict[str, Any] | None:
    """Comparison of `d` with one line (see
    :func:`_check_lines`): the values of its row, or
    None if there are no samples at the line."""
    first, last = np.searchsorted(d.tx, line.start), np.searchsorted(d.tx, line.end, "right")
    if first >= last:
        return None
    w = d._samples(smooth)
    w += w % 2 == 0
    # with the samples next to the line, for the smoothing
    lo, hi = max(0, first - w), min(len(d.tx), last + w)
    part = slice(first - lo, last - lo)
    values = np.asarray(d.data[line.channel], dtype=float)[lo:hi].copy()
    values[d.data.get_policy_mask(line.channel, "default")[lo:hi]] = np.nan
    values = _moving_mean(values, w)[part]
    target = line.values(d.tx[first:last])
    level = abs(float(np.median(target)))

    excess = np.abs(values - target)
    sd_key = f"{line.channel}_sd"
    if sd_key in d.data:    # what the model is uncertain about does not count
        sd = np.asarray(d.data[sd_key], dtype=float)[first:last]
        excess = np.maximum(0., excess - n_sd * np.where(np.isfinite(sd), sd, 0.))
    usable = np.isfinite(excess)
    rms = peak = np.nan
    if usable.any():
        with np.errstate(divide="ignore", invalid="ignore"):
            rms = float(100 * np.sqrt(np.mean(excess[usable] ** 2)) / level)
            peak = float(100 * excess[usable].max() / level)
    status = OFF if rms > threshold else OK if usable.all() else NOT_INTERPOLATED
    return dict(eye=line.eye, variable=line.variable, start=line.start, end=line.end,
                deviation=rms, max_deviation=peak, missing=float(100 * np.mean(~usable)),
                status=status, label=line.label, note=line.note)


COLUMNS = ["eye", "variable", "start", "end", "deviation", "max_deviation", "missing",
           "status", "label", "note"]


def _check_lines(d: "EyeData", lines: Iterable[ReferenceLine], threshold: float = THRESHOLD,
                n_sd: float = N_SD, smooth=50) -> "pd.DataFrame":
    """Compare `d` with the lines (on its clock): one row per line (index:
    position in `lines`; without those that have no samples or channel), see
    :meth:`Dataset.check_lines <pypillometry.datasets.Dataset.check_lines>`."""
    import pandas as pd
    from loguru import logger
    rows, index, unknown = [], [], set()
    for i, line in enumerate(lines):
        if line.channel not in d.data:
            unknown.add(line.channel)
            continue
        row = _check_line(d, line, threshold, n_sd, smooth)
        if row is not None:
            rows.append(row)
            index.append(i)
    if unknown:
        logger.warning(f"{d.name}: no channel {', '.join(sorted(unknown))}; its reference "
                       "lines are left out")
    return pd.DataFrame(rows, columns=COLUMNS, index=pd.Index(index, dtype=int))
