"""
Axes and figures of the plotting functions.

All plotting functions of the package follow one of three conventions:

- single-panel plots take ``ax=None``, draw on `ax` (or on the current
  axes) and return the axes (:func:`get_ax`)
- multi-panel plots take ``axes=None`` and ``figsize=None``, draw on the
  given axes (one per panel; or the figure returned by an earlier call) or
  on a new figure and return the figure (:func:`get_axes`)
- plots with several figures take ``pdf_file`` and ``figsize`` and return
  the list of figures (:func:`write_pdf`)

Several datasets go into one plot by calling the plotting functions one
after the other with the axes (or figure) of the first call: for example
``fig = d.plot.plot_timeseries(label="raw")`` and then
``d2.plot.plot_timeseries(label="filtered", axes=fig)``. The plots that
draw lines take `label` (in the legend, before the eye) and `style` or
keyword arguments of :meth:`matplotlib.axes.Axes.plot` (e.g. ``color``);
the legend then lists the lines of all calls (:func:`line_kwargs`).
"""
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def get_ax(ax=None) -> "Axes":
    """`ax`, or the current axes if `ax` is None."""
    import matplotlib.pyplot as plt
    return plt.gca() if ax is None else ax


def get_axes(axes, n: int, what: str = "panel", figsize=None,
             nrows: int = None, ncols: int = None, subplot_kw=None,
             height_ratios=None) -> tuple["Figure", list["Axes"]]:
    """
    The axes of a multi-panel plot: the given `axes` or a new figure.

    Parameters
    ----------
    axes : Axes, sequence of Axes, Figure or None
        axes given by the user (one per panel), a figure (its axes, e.g.
        returned by an earlier call of the plot), or None for a new figure
    n : int
        number of panels
    what : str
        what one panel shows (for the error message), e.g. "variable"
    figsize : tuple, optional
        size of the new figure (default: matplotlib's default)
    nrows, ncols : int, optional
        layout of the new figure; default: `n` rows, one column
    subplot_kw : dict, optional
        passed to :meth:`matplotlib.figure.Figure.subplots` (e.g.,
        ``{"projection": "3d"}``)
    height_ratios : list of float, optional
        relative heights of the rows of the new figure

    Returns
    -------
    fig : Figure
        the figure of the axes
    axes : list of Axes
        `n` axes

    Raises
    ------
    ValueError
        if `axes` does not contain `n` axes
    """
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    if isinstance(axes, Figure):
        if len(axes.axes) != n:
            raise ValueError(f"axes: {n} axes needed (one per {what}), the figure "
                             f"has {len(axes.axes)}")
        return axes, list(axes.axes)
    if axes is not None:
        axes = list(np.ravel(np.array(axes, dtype=object)))
        if len(axes) != n:
            raise ValueError(f"axes: {n} axes needed (one per {what}), got {len(axes)}")
        return axes[0].figure, axes
    fig = plt.figure(figsize=figsize)
    axs = fig.subplots(nrows or n, ncols or 1, squeeze=False, subplot_kw=subplot_kw,
                       height_ratios=height_ratios)
    return fig, list(axs.ravel())


def write_pdf(figs, pdf_file) -> None:
    """Write `figs` into the multi-page PDF file `pdf_file` and close them
    (missing directories are created)."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    pdf_path = Path(pdf_file)
    if not pdf_path.parent.exists():
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Created directory: {}", pdf_path.parent)
    logger.info("Writing PDF file '{}'", pdf_file)
    with PdfPages(pdf_file) as pdf:
        for fig in figs:
            pdf.savefig(fig)
    for fig in figs:
        plt.close(fig)


def pop_renamed(kwargs: dict, old: str, new: str, value, where: str, convert=None):
    """`value`, or the value of the deprecated argument `old` in `kwargs`
    (removed from `kwargs`, with a FutureWarning that `new` replaces it;
    converted with `convert` if given)."""
    if old not in kwargs:
        return value
    warnings.warn(f"{where}(): `{old}` is deprecated, use `{new}`", FutureWarning,
                  stacklevel=3)
    old_value = kwargs.pop(old)
    return convert(old_value) if convert is not None else old_value


#: line styles that tell the eyes apart in a plot with several eyes
EYE_LINESTYLES = ("-", "--", "-.", ":")


def line_label(eye: str, label: str = None, var: str = None) -> str:
    """The legend entry of a line: ``"left"``, ``"left_pupil"`` (with the
    variable), ``"raw (left)"`` (with a label)."""
    name = eye if var is None else f"{eye}_{var}"
    return name if not label else f"{label} ({name})"


def line_kwargs(eye: str, idx: int, n_eyes: int, label: str = None, style=None,
                kwargs: dict = None, var: str = None) -> dict:
    """
    Keyword arguments for :meth:`matplotlib.axes.Axes.plot` of the line of
    one eye.

    Parameters
    ----------
    eye : str
        the eye of the line
    idx, n_eyes : int
        its number among the plotted eyes, and their number: with several
        eyes, the line styles differ (unless `style` sets them)
    label : str, optional
        label of the plot (in the legend, before the eye)
    style : dict or dict of dicts, optional
        line properties for all eyes, or per eye (``{"left": {...}}``)
    kwargs : dict, optional
        more line properties for all eyes (e.g. ``color``); they override
        `style`
    var : str, optional
        the variable, if it is part of the legend entry
    """
    out = {"label": line_label(eye, label, var)}
    per_eye = isinstance(style, dict) and any(isinstance(v, dict) for v in style.values())
    if per_eye:
        out.update(style.get(eye, {}))
    elif style is not None:
        out.update(style)
    if n_eyes > 1 and not per_eye and not {"linestyle", "ls"} & set(out) \
            and not {"linestyle", "ls"} & set(kwargs or {}):
        out["linestyle"] = EYE_LINESTYLES[idx % len(EYE_LINESTYLES)]
    out.update(kwargs or {})
    return out


def mask_policy(shade_masked):
    """The mask policy of `shade_masked` (False: none; True: the default
    policy; or a policy, e.g. ``"strict"``) as ``(shade, policy)``."""
    if shade_masked is None or shade_masked is False:
        return False, None
    if shade_masked is True:
        return True, "default"
    return True, shade_masked


def shade_runs(ax, x, mask, color="red", alpha=0.1) -> None:
    """Shade the runs of True in `mask` (one value per point of `x`) on `ax`."""
    from ._layers import runs_of
    if len(x) == 0:
        return
    for start, end in zip(*runs_of(mask)):
        ax.axvspan(x[start], x[min(end, len(x)) - 1], color=color, alpha=alpha, lw=0,
                   zorder=0)
