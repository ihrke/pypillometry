"""
Uncertainty bands of variables: a variable ``V`` of an eye has a band if
the variables ``V_lower`` and ``V_upper`` exist (e.g., ``pupilsmooth``
with ``pupilsmooth_lower`` and ``pupilsmooth_upper`` from
:meth:`~pypillometry.TimescaleModel.store` with `interval`). Used by
``plot_timeseries()``, ``plot_pupil()`` and the viewer (``pp.view()``).
"""
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: suffixes of the variables with the lower and upper limit of a band
BAND_SUFFIXES = ("_lower", "_upper")

#: opacity of a band (in the color of its line)
BAND_ALPHA = 0.15


def band_keys(data, key) -> Optional[tuple[str, str]]:
    """The keys of the lower and upper limit of the band of channel `key`
    (e.g. ``"left_pupilsmooth"``) in `data` (an EyeDataDict), or None if
    it has no band."""
    keys = tuple(key + s for s in BAND_SUFFIXES)
    return keys if all(k in data for k in keys) else None


def without_band_variables(variables) -> list:
    """`variables` without the limits of the bands of variables that are in
    it too (``V_lower`` and ``V_upper`` if ``V`` is in `variables`): they
    are drawn as the band of ``V``, not on their own."""
    shown = set(variables)
    return [v for v in variables
            if not any(v.endswith(s) and v[:-len(s)] in shown for s in BAND_SUFFIXES)]


def fill_band(ax: "Axes", t, lower, upper, color) -> None:
    """Draw a band from `lower` to `upper` at times `t` on `ax`, in `color`
    (light, behind the lines, no legend entry). It does not change the
    limits of the axes: in long gaps, a band can be much wider than the
    data."""
    lim = ax.dataLim.frozen()
    ignore = ax.ignore_existing_data_limits
    ax.fill_between(t, lower, upper, color=color, alpha=BAND_ALPHA, lw=0, zorder=1,
                    where=np.isfinite(lower) & np.isfinite(upper), interpolate=False,
                    label="_nolegend_")
    ax.dataLim.set(lim)
    ax.ignore_existing_data_limits = ignore
    ax.autoscale_view()
