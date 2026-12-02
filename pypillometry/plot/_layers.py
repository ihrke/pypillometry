"""
Rows of the mask-layer plots: :meth:`~pypillometry.plot.PlotNamespace.plot_masked`,
the layer panel of ``plot_timeseries(show_layers=True)`` and
``plot_pupil(show_layers=True)``, and the layer panel of the viewer
(``pp.view(d, show_layers=True)``).

Each row is a mask layer (e.g., ``"blink"``), the missing values (NaN) or
a mask policy (the samples that are unusable under the policy); each
channel has a lane in each row.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..eyedata.eyedatadict import STANDARD_LAYERS, REC_LAYERS, MaskPolicy, _as_policy

#: colors of the layer rows (when only one channel is shown)
LAYER_COLORS = {
    "blink": "#d62728",
    "partial_blink": "#ff9896",
    "transient": "#393b79",
    "island": "#9c9ede",
    "interpolated": "#2ca02c",
    "offscreen": "#ff7f0e",
    "divergence": "#8c564b",
    "user": "#9467bd",
    "excluded": "#666666",
    "nan": "#7f7f7f",
}
#: colors of other (user-defined) layers, in turn
OTHER_COLORS = ["#e377c2", "#17becf", "#bcbd22", "#1f77b4", "#aec7e8", "#ffbb78"]
#: color of the policy rows (when only one channel is shown)
POLICY_COLOR = "#000000"
#: default policies shown below the layers
DEFAULT_POLICIES = ("default",)


@dataclass
class LayerRow:
    """
    One row of a layer plot.

    `runs` maps each channel (e.g., ``"left_pupil"``) to the runs of
    samples where the row is set: ``(starts, ends)``, two arrays of sample
    indices (`ends` exclusive). Recording-wide layers (`shared`) have one
    entry for all channels (key None).
    """
    label: str
    kind: str  # "layer", "nan" or "policy"
    color: str
    runs: Dict[Optional[str], Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    shared: bool = False


def runs_of(mask: np.ndarray, offset: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Runs of True in `mask`: (starts, ends) with exclusive ends, shifted by `offset`."""
    mask = np.asarray(mask, dtype=bool)
    d = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    return np.flatnonzero(d == 1) + offset, np.flatnonzero(d == -1) + offset


def _policy_list(policies) -> List[MaskPolicy]:
    """Policies from None, one policy or a list of policies."""
    if policies is None:
        return []
    if isinstance(policies, (str, MaskPolicy)):
        policies = [policies]
    return [_as_policy(p) for p in policies]


def _policy_label(policy: MaskPolicy) -> str:
    name = policy.name or "custom"
    return f'unusable, "{name}"'


def layer_rows(d, keys, layers=None, policies=DEFAULT_POLICIES, show_nan: bool = True,
               start: int = 0, end: Optional[int] = None) -> List[LayerRow]:
    """
    Rows of a layer plot of the channels `keys` of `d` (an EyeData object)
    for the samples `start` to `end` (exclusive).

    Parameters
    ----------
    d : EyeData
        the data
    keys : list of str
        channels (e.g., ``["left_pupil", "right_pupil"]``)
    layers : str or list of str, optional
        layers to show, in this order; default: all layers (standard layers
        first, recording-wide ones last) that are set for one of the
        channels anywhere in the recording
    policies : str, MaskPolicy or list of them, optional
        policies whose unusable samples are shown below the layers;
        default ``("default",)``; None or ``[]``: none
    show_nan : bool
        show a row with the missing values (NaN) if there are any

    Raises
    ------
    ValueError
        if `layers` names a layer that is neither a standard layer nor
        registered
    """
    dd = d.data
    end = len(d.tx) if end is None else end
    sl = slice(start, end)
    keys = list(keys)
    if layers is None:
        registered = [n for n in dd.layer_names if not n.startswith("_")]
        order = ([n for n in STANDARD_LAYERS if n not in REC_LAYERS]
                 + [n for n in registered if n not in STANDARD_LAYERS]
                 + list(REC_LAYERS))
        names = [n for n in order if n in registered and (
            dd.get_rec_layer(n).any() if n in REC_LAYERS
            else any(dd.get_layer(k, n).any() for k in keys))]
    else:
        names = [layers] if isinstance(layers, str) else list(layers)
        unknown = [n for n in names if n not in STANDARD_LAYERS and n not in dd.layer_names]
        if unknown:
            raise ValueError(f"unknown layer(s) {', '.join(map(repr, unknown))}; registered "
                             f"layers: {', '.join(dd.layer_names) or 'none'}")
    policies = _policy_list(policies)

    rows = []
    others = iter(OTHER_COLORS * (len(names) // len(OTHER_COLORS) + 1))
    for name in names:
        color = LAYER_COLORS.get(name) or next(others)
        if name in REC_LAYERS:
            rows.append(LayerRow(name, "layer", color, shared=True,
                                 runs={None: runs_of(dd.get_rec_layer(name)[sl], start)}))
        else:
            rows.append(LayerRow(name, "layer", color,
                                 runs={k: runs_of(dd.get_layer(k, name)[sl], start)
                                       for k in keys}))
    if show_nan:
        nan = {k: np.isnan(dd[k][sl]) for k in keys}
        if any(m.any() for m in nan.values()):
            rows.append(LayerRow("NaN", "nan", LAYER_COLORS["nan"],
                                 runs={k: runs_of(m, start) for k, m in nan.items()}))
    for policy in policies:
        rows.append(LayerRow(_policy_label(policy), "policy", POLICY_COLOR,
                             runs={k: runs_of(dd.get_policy_mask(k, policy)[sl], start)
                                   for k in keys}))
    return rows


def lanes(row: LayerRow, keys, y: float,
          height: float = 0.8) -> list[tuple[str | None, float, float]]:
    """
    Lanes of `row` (drawn around `y`): a list of ``(key, ymin, lane_height)``,
    one per channel from top to bottom, or one ``(None, ...)`` lane over the
    full height for a recording-wide layer or a single channel.
    """
    keys = list(keys)
    if row.shared:
        return [(None, y - height / 2, height)]
    h = height / len(keys)
    top = y + height / 2
    return [(k, top - (i + 1) * h, h) for i, k in enumerate(keys)]


def channel_colors(keys, colors=None) -> Dict[str, str]:
    """
    Color of each channel's lane: `colors` (dict channel -> color) where
    given; otherwise matplotlib's color cycle by eye (as the lines of the
    other plots) if all channels are of one variable, else by channel.
    """
    keys = list(keys)
    eyes = list(dict.fromkeys(k.split("_", 1)[0] for k in keys))
    one_var = len({k.split("_", 1)[1] for k in keys}) == 1
    out = {}
    for i, k in enumerate(keys):
        idx = eyes.index(k.split("_", 1)[0]) if one_var else i
        out[k] = f"C{idx % 10}"
    out.update(colors or {})
    return out


def draw_rows(ax, rows: List[LayerRow], keys, xvals: np.ndarray, colors=None,
              legend: bool = True) -> None:
    """
    Draw `rows` (from :func:`layer_rows`) on `ax`; `xvals` are the x
    values of all samples (e.g., times in the units of the time axis).

    With one channel, the rows are colored by layer (policies in black);
    with several, each channel has a lane in each row in its own color
    (see :func:`channel_colors`) and a legend lists the channels from top
    to bottom.
    """
    from matplotlib.patches import Patch
    keys = list(keys)
    single = len(keys) == 1
    ccolors = channel_colors(keys, colors)
    xvals = np.asarray(xvals, dtype=float)
    # the right edge of the last sample
    step = xvals[-1] - xvals[-2] if len(xvals) > 1 else 1.
    edges = np.append(xvals, xvals[-1] + step)
    n = len(rows)
    for i, row in enumerate(rows):
        y = n - 1 - i
        for key, ymin, h in lanes(row, [None] if single else keys, y):
            if row.shared:
                color = row.color
            elif single:
                color = row.color
                key = keys[0]
            else:
                color = ccolors[key]
            starts, ends = row.runs[None if row.shared else key]
            if len(starts):
                x0 = edges[starts]
                ax.broken_barh(np.column_stack([x0, edges[ends] - x0]), (ymin, h),
                               facecolors=color, linewidth=0)
    ax.set_yticks(np.arange(n - 1, -1, -1), [row.label for row in rows])
    ax.set_ylim(-0.6, n - 0.4)
    npol = sum(row.kind == "policy" for row in rows)
    if 0 < npol < n:
        ax.axhline(npol - 0.5, color="#bbbbbb", linewidth=0.8)
    ax.tick_params(axis="y", length=0)
    if legend and not single:
        ax.legend([Patch(color=ccolors[k]) for k in keys], keys, loc="upper left",
                  bbox_to_anchor=(1.0, 1.0), fontsize="small", frameon=False)
