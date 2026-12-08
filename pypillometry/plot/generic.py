from typing import TYPE_CHECKING, Iterable, Optional, Tuple, cast

if TYPE_CHECKING:     # imported where used (slow)
    import matplotlib
    import matplotlib.axes
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from ._layers import LayerRow
from ..eyedata.namespace import Namespace
from ..intervals import Intervals, _as_intervals
from ..epochs import Epochs
from ..units import parse_time, normalize_unit, parse_angle, u, _ms_to
import numpy as np
from loguru import logger
from ._axes import (get_ax, get_axes, write_pdf, line_kwargs,
                    mask_policy, shade_runs)


class GenericPlots(Namespace):
    """
    Plots for any channels (time series, intervals, masks) and for the
    experimental setup; part of the plotting namespace ``d.plot``
    (:class:`~pypillometry.plot.PlotNamespace`).
    """

    #: a ``*_segments`` plot with more figures than this warns
    WARN_SEGMENTS = 500

    @classmethod
    def _check_nsegments(cls, duration, interv) -> None:
        """Warn if `duration` / `interv` (same units) gives very many figures."""
        if not interv > 0:
            raise ValueError(f"interv must be positive, got {interv}")
        n = int(np.ceil(duration / interv))
        if n > cls.WARN_SEGMENTS:
            logger.warning(f"interv gives {n} figures; plain numbers are in `units`")

    def _draw_highlight(self, axes, highlight, highlight_color, units, xrange,
                        keys=(), offset: float = 0.) -> None:
        """
        Shade the periods in `highlight` on all `axes`, whose time axis is in
        `units`, limited to `xrange` = (start, end) of the plotted data.

        `highlight` is an Intervals or Epochs object, the name of a mask
        layer (shaded where it is set in any of the channels `keys`, e.g.
        ``"left_pupil"``), or a list or tuple of them. For a time axis
        relative to a point, `offset` (in `units`) is subtracted from the
        times of the periods; `xrange` is on the axis.
        """
        from matplotlib.colors import is_color_like
        if highlight is None:
            return
        items = list(highlight) if isinstance(highlight, (list, tuple)) else [highlight]
        for item in items:
            if not isinstance(item, (Intervals, Epochs, str)):
                raise TypeError(f"highlight must be Intervals, Epochs or the name of a "
                                f"mask layer (or a list or tuple of them), got "
                                f"{type(item).__name__}")
        if is_color_like(highlight_color):
            colors = [highlight_color] * len(items)
        else:
            colors = list(highlight_color)
            if len(colors) != len(items):
                raise ValueError(f"{len(colors)} highlight colors for {len(items)} "
                                 "highlight objects; give one color or one per object")
        lo, hi = xrange
        for item, color in zip(items, colors):
            periods = (self._layer_periods(item, keys, units) if isinstance(item, str)
                       else _as_intervals(item).to_units(units, self._d).intervals)
            for start, end in periods:
                start, end = max(start - offset, lo), min(end - offset, hi)
                if start < end:
                    for ax in axes:
                        ax.axvspan(start, end, color=color, alpha=0.3, zorder=0,
                                   linewidth=0)

    def _layer_periods(self, layer: str, keys, units) -> list[tuple[float, float]]:
        """Periods (in `units`) where the mask layer `layer` is set in any of
        the channels `keys` (recording-wide layers such as ``"excluded"``:
        everywhere)."""
        from ..eyedata.eyedatadict import REC_LAYERS
        from ._layers import runs_of
        data = self._d.data
        if layer in REC_LAYERS:
            mask = np.asarray(data.get_rec_layer(layer), dtype=bool)
        else:
            if layer not in data.layer_names:
                raise ValueError(f"highlight: no mask layer {layer!r} (layers: "
                                 f"{', '.join(data.layer_names) or 'none'})")
            mask = np.zeros(len(self._d.tx), dtype=bool)
            for key in keys:
                if key in data:
                    mask |= data.get_layer(key, layer)
        tx = _ms_to(self._d.tx, units)
        return [(tx[a], tx[b - 1]) for a, b in zip(*runs_of(mask))]

    @staticmethod
    def _plot_range_in(plot_range, units: str = "ms") -> tuple[float, float]:
        """`plot_range` in `units` (the units of the time axis); plain numbers are in `units`."""
        start, end = parse_time(plot_range, to=units, default=units)
        return float(start), float(end)

    def _validate_plot_range(self, plot_range: tuple, units: str = "ms") -> None:
        """
        Validate that plot_range overlaps with the data time range.
        
        Parameters
        ----------
        plot_range : tuple
            The (start, end) range to validate
        units : str
            Time units for plot_range.
            
        Raises
        ------
        ValueError
            If plot_range does not overlap with data time range or if its
            start is not before its end
        """
        start, end = plot_range
        if not start < end:
            raise ValueError(f"plot_range ({start}, {end}): start must be before end")
        
        # Handle infinite bounds (always valid)
        if start == -np.inf and end == np.inf:
            return
        
        # Get data time range in the specified units
        data_start = float(_ms_to(np.min(self._d.tx), units))
        data_end = float(_ms_to(np.max(self._d.tx), units))
        
        # Replace infinite bounds with data bounds for comparison
        eff_start = data_start if start == -np.inf else start
        eff_end = data_end if end == np.inf else end
        
        # Check for any overlap
        if eff_end <= data_start or eff_start >= data_end:
            units_str = units if units else "time units"
            raise ValueError(
                f"plot_range ({start}, {end}) does not overlap with data range "
                f"({data_start:.4f}, {data_end:.4f}) in {units_str}"
            )
        
        # Warn if only partial overlap
        if eff_start < data_start or eff_end > data_end:
            units_str = units if units else "time units"
            logger.warning(
                f"plot_range ({start}, {end}) extends beyond data range "
                f"({data_start:.4f}, {data_end:.4f}) in {units_str}"
            )

    def plot_intervals(self, intervals: Intervals,
                       eyes: str|list=[], variables: str|list=[],
                       pad=0, units: str="ms", time: str = "relative",
                       highlight=None, highlight_color="lightblue",
                       show_masked: bool=True, shade_masked=False,
                       label: str | None = None, style: dict | None = None,
                       ncols: int | None = None, sharey: bool=False,
                       show_index: bool=False, title: str | None = None,
                       axes=None, figsize: Tuple[float,float] | None = None,
                       pdf_file: Optional[str]=None, per_page: int=15,
                       **kwargs) -> "Figure | list[Figure]":
        """
        Plot the data around intervals, one panel per interval.

        Intervals come from, e.g., :meth:`~pypillometry.EyeData.get_epochs`,
        :meth:`~pypillometry.EyeData.get_intervals` or
        :meth:`~pypillometry.EyeData.get_blinks`. In each panel, the time
        is relative to the event of the interval (Epochs, e.g. the
        stimulus; marked by a dashed line) or to the start of the interval
        (or the time of the recording, with ``time="absolute"``).
        All eyes and variables are plotted into each panel.

        To compare two versions of the data (e.g., before and after a
        correction), plot the second one onto the figure of the first
        (`axes`, see the examples).

        Parameters
        ----------
        intervals : Intervals or Epochs
            the intervals to plot
        eyes : str or list
            eyes to plot; if empty, all available eyes are plotted
        variables : str or list
            variables to plot; if empty, all available variables of the
            eyes are plotted. Channels in ``d.aux`` can be given as well
            (by name or the first or last part of the names of several
            channels, as in :meth:`plot_timeseries
            <pypillometry.plot.PlotNamespace.plot_timeseries>`); they have
            no masks, so `show_masked`, `shade_masked` and mask layers in
            `highlight` apply only to the variables of the eyes
        pad : float, str or tuple, optional
            time before and after each interval that is plotted too: one
            value for both or ``(before, after)``; plain numbers in ms
            (e.g. ``"300 ms"``, ``(200, 500)``)
        units : str
            units of the time axis ("ms", "sec", "min", "h"); default "ms"
        time : str
            time axis of the panels: ``"relative"`` (default) to the event
            or the start of the interval, or ``"absolute"``: the time of
            the recording (``d.tx``, as in :meth:`plot_timeseries`), e.g.
            to compare windows at the start and the end of a recording
        highlight : True, Intervals, Epochs, str or list of them, optional
            periods to shade: True for the intervals themselves (useful with
            `pad`), other intervals, or the name of a mask layer (e.g.
            ``"blink"``: where it is set in the plotted channels)
        highlight_color : color or list of colors, optional
            color of the shading: one for all or one per element of
            `highlight`; default "lightblue"
        show_masked : bool
            plot the values of the masked samples (default True), or leave
            gaps
        shade_masked : bool or str
            shade the samples that are masked in any of the plotted channels
            with a light red background: False (default), True (default
            mask policy) or a mask policy (e.g. ``"strict"``)
        label : str, optional
            label of the lines in the legend (before the eye, e.g. "raw
            (left)")
        style : dict or dict of dicts, optional
            line properties for all eyes, or one dict per eye
        ncols : int, optional
            number of panels per row; default: up to 4
        sharey : bool
            same y-axis limits in all panels (default False)
        show_index : bool
            number the panels (the index of the interval, from 1), e.g. to
            find abnormal blinks; default False
        title : str, optional
            title of the figure
        axes : Figure or list of matplotlib.axes.Axes, optional
            the figure returned by an earlier call with the same intervals
            (to plot another dataset into it) or one axes per interval;
            default: a new figure
        figsize : tuple, optional
            size of the figure (of each page with `pdf_file`); default: by
            the number of panels
        pdf_file : str, optional
            write the plots into this multi-page PDF file instead, with
            `per_page` intervals per page (missing directories are created)
        per_page : int
            intervals per page of the PDF file (default 15)
        **kwargs
            passed to :meth:`matplotlib.axes.Axes.plot` for all lines (e.g.
            ``color``)

        Returns
        -------
        matplotlib.figure.Figure or list of Figure
            the figure; with `pdf_file`, the list of pages (closed)

        Raises
        ------
        TypeError
            if `intervals` is not an :class:`~pypillometry.Intervals` or
            :class:`~pypillometry.Epochs` object
        ValueError
            if there are no intervals, if a name in `variables` is neither
            a variable of the eyes nor a channel in ``d.aux``, if `axes`
            does not have one axes per interval, or if `axes` and
            `pdf_file` are both given

        Examples
        --------
        The pupil around each stimulus:

        .. plot::

           >>> import pypillometry as pp
           >>> from pypillometry import u
           >>> d = pp.get_example_data("rlmw_002_short")
           >>> epochs = d.get_epochs("S_", (-500, 2500) * u.ms)
           >>> fig = d.plot.plot_intervals(epochs, variables="pupil", eyes="left")

        The blinks before and after the interpolation: the second call draws
        onto the figure of the first; the blinks are shaded.

        .. plot::

           >>> import pypillometry as pp
           >>> d = pp.get_example_data("rlmw_002_short").pupil.blinks_detect()
           >>> d2 = d.pupil.blinks_interpolate(inplace=False)
           >>> blinks = d.get_blinks(eyes="left", variables="pupil")["left_pupil"]
           >>> fig = d.plot.plot_intervals(blinks, eyes="left", variables="pupil",
           ...                             pad="300 ms", label="raw", color="0.6")
           >>> fig = d2.plot.plot_intervals(blinks, eyes="left", variables="pupil",
           ...                              pad="300 ms", label="interpolated",
           ...                              highlight=True, axes=fig)
        """
        import matplotlib.pyplot as plt
        from ._axes import line_kwargs as _line_kwargs, line_label as _line_label
        if axes is not None and pdf_file is not None:
            raise ValueError("give either axes or pdf_file")
        obj = self._d
        ivs = _as_intervals(intervals).to_units("ms", obj)
        names = [variables] if isinstance(variables, str) else list(variables)
        aux_keys: list[str] = []
        if names:       # variables of the eyes and channels in d.aux
            panels, unknown = obj._resolve_variables(names, eyes)
            if unknown:
                raise ValueError(obj._unknown_variables_message(unknown))
            eye_vars = [v for v, ch in panels if ch is None]
            aux_keys = [k for _, ch in panels if ch is not None for k in ch]
            pairs = obj.data.select(eyes, eye_vars) if eye_vars else []
        else:
            pairs = obj.data.select(eyes, variables)
        eyes_ = list(dict.fromkeys(e for e, _ in pairs))
        vars_ = list(dict.fromkeys(v for _, v in pairs))
        keys = ["_".join(p) for p in pairs]
        ylabel = ", ".join(vars_ + [v for v in names if v not in vars_])
        before, after = cast(tuple, (pad, pad) if np.ndim(pad) == 0
                             and not isinstance(pad, tuple) else pad)
        before, after = float(parse_time(before)), float(parse_time(after))
        onsets = ivs.event_onsets
        shade, policy = mask_policy(shade_masked)
        units = normalize_unit(units)
        scale = float(_ms_to(1., units))
        if time not in ("relative", "absolute"):
            raise ValueError(f"time must be 'relative' or 'absolute', not {time!r}")
        n = len(ivs)
        if n == 0:
            raise ValueError("no intervals to plot")

        def new_figure(m):
            nc = max(1, min(ncols or 4, m))
            nr = int(np.ceil(m / nc))
            fig = plt.figure(figsize=figsize or (3.2 * nc, 2.4 * nr + 0.4),
                             layout="constrained")
            axs = list(fig.subplots(nr, nc, squeeze=False).ravel())
            for ax in axs[m:]:
                fig.delaxes(ax)
            return fig, axs[:m]

        if pdf_file is not None:
            pages = [range(i, min(i + per_page, n)) for i in range(0, n, per_page)]
        else:
            pages = [range(n)]
        figs = []
        for page in pages:
            if axes is not None:
                fig, axs = get_axes(axes, len(page), "interval")
            else:
                fig, axs = new_figure(len(page))
            for ax, i in zip(axs, page):
                start, end = ivs.intervals[i]
                if time == "absolute":
                    zero = 0.
                else:
                    zero = float(onsets[i]) if onsets is not None else float(start)
                sel = (obj.tx >= start - before) & (obj.tx <= end + after)
                x = (obj.tx[sel] - zero) * scale
                for eye, var in pairs:
                    y = obj.data[eye, var] if show_masked else obj[eye, var]
                    ax.plot(x, y[sel], **_line_kwargs(
                        eye, eyes_.index(eye), len(eyes_), label, style, kwargs,
                        var if len(vars_) > 1 else None))
                for key in aux_keys:
                    ax.plot(x, obj.aux[key][sel], **{"label": _line_label(key, label),
                                                     **kwargs})
                if len(x):
                    xr = (x[0], x[-1])
                    if highlight is True:
                        lo, hi = max((start - zero) * scale, xr[0]), min((end - zero) * scale, xr[1])
                        if lo < hi:
                            ax.axvspan(lo, hi, color=highlight_color, alpha=0.3, zorder=0,
                                       linewidth=0)
                    elif highlight is not None:
                        self._draw_highlight([ax], highlight, highlight_color, units, xr,
                                             keys, offset=zero * scale)
                    if shade:
                        mask = np.zeros(sel.sum(), dtype=bool)
                        for key in keys:
                            mask |= obj.data.get_policy_mask(key, policy)[sel]
                        shade_runs(ax, x, mask)
                if onsets is not None:
                    ax.axvline((float(onsets[i]) - zero) * scale, color="grey",
                               linestyle="--", linewidth=1, alpha=0.7, zorder=1)
                if show_index:
                    ax.text(0.02, 0.97, f"{i + 1}", transform=ax.transAxes, fontsize=8,
                            va="top", ha="left", color="0.4")
            nc = max(1, min(ncols or 4, len(page)))
            for j, ax in enumerate(axs):
                if j + nc >= len(axs):          # no panel below
                    ax.set_xlabel(f"time ({units})")
                if j % nc == 0:
                    ax.set_ylabel(ylabel)
            if sharey and axs:
                lims = np.array([ax.get_ylim() for ax in axs])
                for ax in axs:
                    ax.set_ylim(lims[:, 0].min(), lims[:, 1].max())
            if axs:
                axs[0].legend(fontsize="small", frameon=False)
            if title is not None:
                fig.suptitle(title)
            figs.append(fig)
        if pdf_file is not None:
            write_pdf(figs, pdf_file)
            return figs
        return figs[0]

    def plot_timeseries(self, 
            plot_range: tuple=(-np.inf, +np.inf),
            variables: str | list=[],
            eyes: list=[],
            units: str="sec",
            show_onsets: str="line",
            show_masked: bool=True,
            shade_masked=True,
            show_layers: bool=False,
            layers_kw: dict=None,
            show_bands: bool=True,
            label: str | None = None,
            style: dict=None,
            highlight=None,
            highlight_color="lightblue",
            title: str=None,
            axes=None,
            figsize: tuple=None,
            **kwargs) -> "Figure":
        """
        Plot a part of the EyeData. Each variable is plotted in a separate
        subplot (one below the other), all eyes in the same subplot.

        Parameters
        ----------
        plot_range : tuple
            The time range to plot; plain numbers are in `units`, values with
            units are converted (e.g. ``(0, 20) * u.sec``). Default is
            (-np.inf, +np.inf), i.e. all data.
        variables : list
            The data to plot. Default is [], which means all available data will be plotted.
            Available data are ["x","y","pupil"] but can be extended by the user.
        eyes : list
            The eyes to plot. Default is [], which means all available data ("left", "right",
            "average", "regression", ...)
        units : str
            The units of the time axis and of plain numbers in `plot_range`
            ("ms", "sec", "min", "h"). Default "sec".
        show_onsets : str
            Whether to plot markers for the event onsets. One of "line" (vertical lines),
            "label" (text label), "both" (both lines and labels), or "none" (no markers).
            Default is "line".
        show_masked : bool
            Whether to plot the data in masked regions. If True (default), plots all data including
            masked regions. If False, masked data points are not plotted (gaps in the line).
        shade_masked : bool or str
            shade the masked samples with a light red background: True
            (default) under the default mask policy (interpolated samples
            are not masked), a mask policy (e.g. ``"strict"``: also the
            interpolated samples), or False
        show_layers : bool
            add a panel below the variables that shows the mask layers of
            the plotted channels and the samples that are unusable under
            the default mask policy (see :meth:`plot_masked`).
            Default is False.
        layers_kw : dict, optional
            options of the layer panel: `layers`, `policies`, `show_nan`
            and `colors` (see :meth:`plot_masked`)
        show_bands : bool
            draw the uncertainty band of a variable ``V`` if the variables
            ``V_lower`` and ``V_upper`` exist (e.g., from
            :meth:`TimescaleModel.store(interval=...) <pypillometry.TimescaleModel.store>`):
            a light area in the color of its line, which does not change
            the limits of the axes; the limits are then not plotted on
            their own. Default True.
        label : str, optional
            label of the lines in the legend (before the eye, e.g. "raw
            (left)"); for several datasets in one plot (see `axes`)
        style : dict or dict of dicts
            Styling for plotted lines. Can be:

            - Single dict: Applied to all eyes with automatic differentiation (e.g., {'color': 'red'})
            - Dict of dicts: Per-eye styling (e.g., {'left': {'linestyle': '-'}, 'right': {'linestyle': '--'}})

            Default is None (uses matplotlib defaults with automatic per-eye colors and linestyles).
        highlight : Intervals, Epochs, str or list of them, optional
            periods to shade in the background: intervals (e.g., trials
            from :meth:`~pypillometry.EyeData.get_intervals`), converted to
            the units of the time axis, or the name of a mask layer (e.g.
            ``"blink"``: where it is set in the plotted channels)
        highlight_color : color or list of colors, optional
            color of the shading: one for all or one per element of
            `highlight`; default "lightblue"
        title : str, optional
            title of the figure
        axes : Figure or list of matplotlib.axes.Axes, optional
            axes to plot on, one per variable and one for the layer panel
            (`show_layers`), or the figure returned by an earlier call (to
            plot several datasets in one figure, see the examples); default:
            a new figure
        figsize : tuple, optional
            size of the new figure
        **kwargs
            passed to :meth:`matplotlib.axes.Axes.plot` for all lines
            (after `style`)

        Returns
        -------
        matplotlib.figure.Figure
            the figure of the plot

        Raises
        ------
        ValueError
            if `show_onsets` is not one of the allowed values, if
            `plot_range` does not overlap with the data or if `axes` does not
            contain one axes per variable

        Examples
        --------
        .. plot::

           >>> import pypillometry as pp
           >>> from pypillometry import u
           >>> import matplotlib.pyplot as plt
           >>> d = pp.get_example_data("rlmw_002_short")
           >>> fig = d.plot.plot_timeseries(plot_range=(0, 20) * u.sec, units="sec",
           ...                              figsize=(10, 6))

        The first second after each stimulus, shaded in all subplots:

        .. plot::

           >>> import pypillometry as pp
           >>> from pypillometry import u
           >>> import matplotlib.pyplot as plt
           >>> d = pp.get_example_data("rlmw_002_short")
           >>> fig = d.plot.plot_timeseries(plot_range=(0, 20) * u.sec, figsize=(10, 6),
           ...                              highlight=d.get_epochs("S_", (0, 1000) * u.ms),
           ...                              highlight_color="green")

        With the mask layers in a panel below (here: detected and
        interpolated blinks):

        .. plot::

           >>> import pypillometry as pp
           >>> from pypillometry import u
           >>> import matplotlib.pyplot as plt
           >>> d = pp.get_example_data("rlmw_002_short")
           >>> d = d.pupil.blinks_detect().pupil.blinks_interpolate()
           >>> fig = d.plot.plot_timeseries(plot_range=(0, 20) * u.sec, variables="pupil",
           ...                              show_layers=True, figsize=(10, 5))
        """
        from ._bands import band_keys, fill_band, without_band_variables
        obj = self._d
        pairs = obj.data.select(eyes, variables)
        eyes = list(dict.fromkeys(eye for eye, _ in pairs))
        variables = list(dict.fromkeys(var for _, var in pairs))
        if show_bands:
            variables = without_band_variables(variables)
            pairs = [(e, v) for e, v in pairs if v in variables]
        
        # Validate plot_range
        plot_range = self._plot_range_in(plot_range, units)
        self._validate_plot_range(plot_range, units)
        
        tx = _ms_to(obj.tx, units)
        evon = _ms_to(obj.events.onsets, units)
        xlab=units

        # plot_range
        start,end=plot_range
        if start==-np.inf:
            startix=0
        else:
            startix=np.argmin(np.abs(tx-start))
            
        if end==np.inf:
            endix=tx.size
        else:
            endix=np.argmin(np.abs(tx-end)) + 1  # the end sample is plotted too
        
        # which data to plot

        # how to plot onsets
        if show_onsets=="line":
            ev_line=True
            ev_label=False
        elif show_onsets=="label":
            ev_line=False
            ev_label=True
        elif show_onsets=="both":
            ev_line=True
            ev_label=True
        elif show_onsets=="none":
            ev_line=False
            ev_label=False
        else:
            raise ValueError("show_onsets must be one of 'line', 'label', 'both', or 'none'")
        
        tx=tx[startix:endix]
        ixx=np.logical_and(evon>=start, evon<end)
        evlab=obj.events.labels[ixx]
        evon=evon[ixx]

        if show_layers:
            keys = ["_".join(pair) for pair in pairs]
            rows, layer_colors = self._layer_rows(keys, startix, endix, layers_kw)
            ratios = [1.] * len(variables) + [self._layer_panel_ratio(len(rows), len(keys))]
            fig, axs = get_axes(axes, len(variables) + 1, "variable and the layer panel",
                                figsize, height_ratios=ratios)
            axs, layer_ax = axs[:-1], axs[-1]
        else:
            fig, axs = get_axes(axes, len(variables), "variable", figsize)

        shade, policy = mask_policy(shade_masked)
        keys = ["_".join(pair) for pair in pairs]
        for var,ax in zip(variables, axs):
            for idx, eye in enumerate(eyes):
                vname = "_".join([eye,var])
                if vname in obj.data.keys():
                    plot_kwargs = line_kwargs(eye, idx, len(eyes), label, style, kwargs,
                                              var if len(variables) > 1 else None)

                    # Plot the data - use masked array if show_masked is False
                    if show_masked:
                        # Plot all data including masked regions
                        data_to_plot = obj.data[vname][startix:endix]
                    else:
                        # Use masked array - gaps will appear where data is masked
                        data_to_plot = obj[eye, var][startix:endix]
                    
                    line, = ax.plot(tx, data_to_plot, **plot_kwargs)
                    band = band_keys(obj.data, vname) if show_bands else None
                    if band is not None:
                        fill_band(ax, tx, obj.data[band[0]][startix:endix],
                                  obj.data[band[1]][startix:endix], line.get_color())
                    
                    if shade:
                        shade_runs(ax, tx, obj.data.get_policy_mask(vname, policy)
                                   [startix:endix])

            if len(tx):
                self._draw_highlight([ax], highlight, highlight_color, units,
                                     (tx[0], tx[-1]), keys)
            if ev_line:
                ax.vlines(evon, *ax.get_ylim(), color="grey", alpha=0.5)
            if ev_label:
                ll,ul=ax.get_ylim()
                for ev,lab in zip(evon,evlab):
                    ax.text(ev, ll+(ul-ll)/2., "%s"%lab, fontsize=8, rotation=90)
            ax.set_title(var)
            ax.legend()

        if show_layers:
            self._layer_panel(layer_ax, axs[0], rows, keys, layer_colors, units,
                              evon if ev_line else None, highlight, highlight_color,
                              (startix, endix))
            layer_ax.set_xlabel(xlab)
        else:
            axs[-1].set_xlabel(xlab)
        if title is not None:
            fig.suptitle(title)
        return fig

    def _layer_panel(self, layer_ax, data_ax, rows, keys, colors, units, evon,
                     highlight, highlight_color, ixrange) -> None:
        """Draw the layer panel of a time-series plot on `layer_ax` (x-axis
        shared with `data_ax`; time axis in `units`, samples `ixrange`), with
        lines at the events `evon` (None: no lines) and the `highlight`."""
        tx = _ms_to(self._d.tx, units)
        self._draw_layer_panel(layer_ax, rows, keys, tx, colors)
        try:
            layer_ax.sharex(data_ax)
        except ValueError:  # already shared (e.g., axes given by the user)
            pass
        startix, endix = ixrange
        if endix > startix:
            self._draw_highlight([layer_ax], highlight, highlight_color, units,
                                 (tx[startix], tx[endix - 1]))
        if evon is not None:
            layer_ax.vlines(evon, *layer_ax.get_ylim(), color="grey", alpha=0.5, zorder=0)

    def plot_timeseries_segments(self, pdf_file: str=None, interv: float="1 min", figsize=(15,5), 
                                  ylim=None, eyes: list=[], variables: list=[], 
                                  units: str="sec", **kwargs) -> list["Figure"]:
        """
        Plot the whole dataset chunked up into segments (usually to a PDF file).

        Parameters
        ----------
        pdf_file : str or None
            file name to store the PDF; if None, no PDF is written
        interv : float, str or Quantity
            duration of each of the segments to be plotted (plain numbers
            are in `units`, or with units, e.g. ``10 * u.sec``); default 1 min
        figsize : Tuple[int,int]
            dimensions of the figures
        ylim : Tuple[float,float], dict or None
            y-axis limits: a tuple for the subplots of the variables of the
            eyes (not those of channels in ``d.aux``, which have other
            units), or a dict with limits per subplot (e.g.,
            ``{"pupil": (2, 6), "distance": (500, 700)}``); default None:
            automatic limits
        eyes : list
            list of eyes to plot; if empty, all available eyes are plotted
        variables : list
            list of variables to plot; if empty, all available variables of
            the eyes are plotted. Channels in ``d.aux`` can be given as well
            (see :meth:`plot_timeseries`).
        units : str
            units for the time axis (and plain numbers in `interv`); default
            "sec"
        **kwargs
            additional arguments passed to :meth:`plot_timeseries` (e.g.,
            `highlight` and `highlight_color`)

        Returns
        -------
        list of matplotlib.figure.Figure
            one figure per segment (also returned when `pdf_file` is given;
            the figures are then closed)

        Raises
        ------
        ValueError
            if `ylim` is a dict with keys that are not plotted

        Examples
        --------
        Split the 40-second recording into 10-second pieces (one figure each, here
        only the first is shown):

        .. plot::

           >>> import pypillometry as pp
           >>> from pypillometry import u
           >>> import matplotlib.pyplot as plt
           >>> d = pp.get_example_data("rlmw_002_short")
           >>> figs = d.plot.plot_timeseries_segments(interv=10 * u.sec, units="sec",
           ...                                        variables="pupil", figsize=(10, 3))
           >>> for f in figs[1:]:
           ...     plt.close(f)

        With ``pdf_file="segments.pdf"``, the figures are written to a PDF file
        instead.
        """
        import matplotlib.pyplot as plt
        # Calculate start and end times in the specified units
        obj=self._d
        interv = parse_time(interv, to=units, default=units)
        stime = float(_ms_to(obj.tx.min(), units))
        etime = float(_ms_to(obj.tx.max(), units))
        self._check_nsegments(etime - stime, interv)
        eyevars = set(obj.data.get_available_variables())
        if isinstance(ylim, dict):
            if variables:
                shown = [name for name, _ in obj._resolve_variables(variables, eyes)[0]]
            else:
                shown = list(dict.fromkeys(var for _, var in obj.data.select(eyes, variables)))
            unknown = [k for k in ylim if k not in shown]
            if unknown:
                raise ValueError(f"ylim: no subplot {', '.join(map(repr, unknown))}; "
                                 f"plotted: {', '.join(shown)}")
        
        # Create segments
        segments=[]
        cstart=stime
        cend=stime
        while cend<etime:
            cend=min(etime, cstart+interv)
            segments.append( (cstart,cend) )
            cstart=cend

        figs=[]

        for start,end in segments:
            fig = self.plot_timeseries(plot_range=(start, end), units=units, figsize=figsize,
                                       eyes=eyes, variables=variables, **kwargs)
            if ylim is not None:
                # the subplots are titled with the variable or aux name
                for ax in fig.axes:
                    name = ax.get_title()
                    if isinstance(ylim, dict):
                        if name in ylim:
                            ax.set_ylim(*ylim[name])
                    elif name in eyevars:
                        ax.set_ylim(*ylim)
            figs.append(fig)
            
            # Close figure immediately after creation if saving to PDF to prevent display and memory issues
            if pdf_file is not None:
                plt.close(fig)

        if pdf_file is not None:
            write_pdf(figs, pdf_file)
        return figs

    #: arguments of the layer panel (`layers_kw` of the time-series plots)
    _LAYERS_KW = ("layers", "policies", "show_nan", "colors")

    def _layer_rows(self, keys, startix, endix,
                    layers_kw=None) -> tuple[list["LayerRow"], dict | None]:
        """Rows of the layer panel of the channels `keys` for the samples
        `startix` to `endix` (see :func:`._layers.layer_rows`); `layers_kw`:
        options of :meth:`plot_masked` (`layers`, `policies`, `show_nan`,
        `colors`). Returns the rows and the colors."""
        from ._layers import layer_rows
        kw = dict(layers_kw or {})
        unknown = [k for k in kw if k not in self._LAYERS_KW]
        if unknown:
            raise TypeError(f"layers_kw: unknown option(s) {', '.join(map(repr, unknown))}; "
                            f"possible: {', '.join(self._LAYERS_KW)}")
        colors = kw.pop("colors", None)
        return layer_rows(self._d, keys, start=startix, end=endix, **kw), colors

    @staticmethod
    def _layer_panel_ratio(nrows: int, nchannels: int = 1) -> float:
        """Height of a layer panel with `nrows` rows of `nchannels` lanes
        relative to a data panel."""
        return float(np.clip(nrows * (0.1 + 0.025 * (nchannels - 1)), 0.3, 1.2))

    def _draw_layer_panel(self, ax, rows, keys, xvals, colors=None) -> None:
        """Draw the layer `rows` of the channels `keys` on `ax` (x values
        `xvals` of all samples)."""
        from ._layers import draw_rows
        draw_rows(ax, rows, keys, xvals, colors=colors)
        ax.set_title("")

    def plot_masked(self, plot_range: tuple = (-np.inf, +np.inf),
                    eyes: str|list = [], variables: str|list = [],
                    units: str = "sec", layers=None,
                    policies=("default",), show_nan: bool = True,
                    colors: dict = None, show_events: bool = False,
                    highlight=None, highlight_color="lightblue",
                    title: str = None, ax=None) -> "Axes":
        """
        Plot the mask layers: when samples are masked, and why.

        Each mask layer (e.g., detected blinks, interpolated samples, user
        masks, excluded periods) is shown as a row with a bar where it is
        set. Below these, a row for each mask policy shows the samples that
        are unusable under the policy (all layers of the policy together,
        and missing values; see :class:`~pypillometry.MaskPolicy`). A row
        with the missing values (NaN) is shown if there are any.

        With several channels (eyes and variables), each channel has a
        lane in each row, in its own color (listed in a legend from top to
        bottom); the recording-wide layers (``"excluded"``) have one bar
        for all channels. With one channel, the rows are colored by layer.

        The same panel can be added to :meth:`plot_timeseries` and
        :meth:`plot_pupil` (``show_layers=True``) and to the viewer
        (``pp.view(d, show_layers=True)``).

        Parameters
        ----------
        plot_range : tuple
            The time range to show; plain numbers are in `units`, values
            with units are converted (e.g. ``(0, 20) * u.sec``). Default:
            all data.
        eyes : str or list, optional
            Eye(s) to show. If empty, all available eyes.
        variables : str or list, optional
            Variable(s) to show. If empty, all available variables.
        units : str, optional
            Time units for x-axis: "ms", "sec", "min", "h", or "samples" for
            sample indices. Default is "sec".
        layers : str or list of str, optional
            layers to show, in this order; default: all layers that are set
            for one of the channels (standard layers first, recording-wide
            ones last)
        policies : str, MaskPolicy or list of them, optional
            mask policies whose unusable samples are shown below the
            layers; default ``("default",)``; e.g.
            ``("default", "strict")`` shows the samples that are unusable
            without and with the interpolated ones; a list
            of layers as a policy must be in a list (e.g.,
            ``[["blink", "user"]]``); None or ``[]``: none
        show_nan : bool
            show a row with the missing values (NaN) if there are any;
            default True
        colors : dict, optional
            colors of the channels' lanes (e.g., ``{"left_pupil": "blue"}``);
            default: as the lines of :meth:`plot_timeseries` (by eye if
            only one variable is shown)
        show_events : bool, optional
            Whether to show vertical grey lines at the events. Default False.
        highlight : Intervals, Epochs, str or list of them, optional
            periods to shade in the background: intervals (e.g., trials
            from :meth:`~pypillometry.EyeData.get_intervals`), converted to
            the units of the time axis, or the name of a mask layer (where
            it is set in the plotted channels)
        highlight_color : color or list of colors, optional
            color of the shading: one for all or one per element of
            `highlight`; default "lightblue"
        title : str, optional
            title of the plot
        ax : matplotlib.axes.Axes, optional
            axes to plot on; default: the current axes

        Returns
        -------
        matplotlib.axes.Axes
            the axes of the plot

        Raises
        ------
        ValueError
            if `layers` names an unknown layer or if `plot_range` does not
            overlap with the data

        See Also
        --------
        ~pypillometry.EyeData.layer_stats : statistics of the layers
        ~pypillometry.EyeData.get_layer_intervals : the stretches of a layer

        Examples
        --------
        Blinks are detected and interpolated, a period is masked by hand
        (``"user"``) and one is excluded from the analysis; the default
        policy masks the user mask and the excluded period, the strict
        policy (shown with ``policies=``) the interpolated samples too:

        .. plot::

           >>> import pypillometry as pp
           >>> from pypillometry import u
           >>> import matplotlib.pyplot as plt
           >>> d = pp.get_example_data("rlmw_002_short")
           >>> d = d.pupil.blinks_detect().pupil.blinks_interpolate()
           >>> d = d.mask_intervals([(23000, 23400)], eyes="left", variables="pupil")
           >>> d = d.exclude_intervals([(19500, 20300)])
           >>> fig, ax = plt.subplots(figsize=(8, 3))
           >>> ax = d.plot.plot_masked((15, 30) * u.sec, "left", "pupil", ax=ax,
           ...                         policies=("default", "strict"))

        Both eyes, one lane per eye in each row:

        .. plot::

           >>> import pypillometry as pp
           >>> from pypillometry import u
           >>> import matplotlib.pyplot as plt
           >>> d = pp.get_example_data("rlmw_002_short")
           >>> d = d.pupil.blinks_detect().pupil.blinks_interpolate()
           >>> fig, ax = plt.subplots(figsize=(8, 3))
           >>> ax = d.plot.plot_masked((15, 30) * u.sec, variables="pupil", ax=ax)
        """
        obj = self._d
        ax = get_ax(ax)
        keys = [f"{e}_{v}" for e, v in obj.data.select(eyes, variables)]
        samples = normalize_unit(units) == "samples"
        xvals = np.arange(len(obj.tx), dtype=float) if samples else _ms_to(obj.tx, units)

        start, end = self._plot_range_in(plot_range, units)
        if samples:
            if not start < end:
                raise ValueError(f"plot_range ({start}, {end}): start must be before end")
        else:
            self._validate_plot_range((start, end), units)
        startix = 0 if start == -np.inf else int(np.searchsorted(xvals, start, side="left"))
        endix = len(xvals) if end == np.inf else int(np.searchsorted(xvals, end, side="right"))
        if startix >= endix:
            raise ValueError(f"plot_range ({start}, {end}) does not overlap with the data")

        rows, _ = self._layer_rows(keys, startix, endix, dict(
            layers=layers, policies=policies, show_nan=show_nan))
        self._draw_layer_panel(ax, rows, keys, xvals, colors)
        step = xvals[1] - xvals[0] if len(xvals) > 1 else 1.
        ax.set_xlim(xvals[startix], xvals[endix - 1] + step)
        self._draw_highlight([ax], highlight, highlight_color, units,
                             (xvals[startix], xvals[endix - 1]), keys)

        if show_events:
            if samples:
                onsets = np.interp(obj.events.onsets, obj.tx, np.arange(len(obj.tx)))
            else:
                onsets = _ms_to(obj.events.onsets, units)
            onsets = onsets[(onsets >= xvals[startix]) & (onsets <= xvals[endix - 1])]
            for ev in onsets:
                ax.axvline(ev, color="grey", alpha=0.5, zorder=0)

        ax.set_xlabel("samples" if samples else units)
        if title is not None:
            ax.set_title(title)
        return ax

    def plot_experimental_setup(
        self,
        theta: Optional[float] = None,
        phi: Optional[float] = None,
        calibration = None,
        show_gaze_samples: bool = True,
        n_gaze_samples: int = 9,
        viewing_angle: tuple = None,
        projection: str = '2d',
        title: str = None,
        axes=None,
        figsize: tuple = None,
    ) -> "Figure":
        """
        Plot visualization of eye-tracking experimental setup geometry.
        
        Shows the spatial relationship between eye, camera, and screen using
        the experimental parameters stored in the EyeData object. Delegates
        to ExperimentalSetup.plot().
        
        Parameters
        ----------
        theta : float or str, optional
            Camera polar angle; a float is interpreted as radians, a string
            can carry units (e.g., "20 deg"). If None, uses calibration's theta
            (if `calibration` is given), else setup's theta.
        phi : float or str, optional
            Camera azimuthal angle; a float is interpreted as radians, a string
            can carry units (e.g., "-90 deg"). If None, uses calibration's phi
            (if `calibration` is given), else setup's phi.
        calibration : ForeshorteningCalibration, optional
            Fitted calibration object containing theta and phi.
        show_gaze_samples : bool, default True
            Show sample gaze vectors to screen positions
        n_gaze_samples : int, default 9
            Number of sample gaze positions
        viewing_angle : tuple, optional
            Viewing angle for 3D projection (elev, azim) or (elev, azim, roll).
            Plain numbers are in degrees (as in matplotlib's ``view_init``);
            strings with units (e.g., ``("30 deg", "-60 deg")``) are parsed.
        projection : str, default '2d'
            '2d' for three orthogonal views, '3d' for interactive 3D view
        title : str, optional
            title of the figure; default: the camera angles
        axes : matplotlib Axes or list of Axes, optional
            axes to plot on: three axes (front, top, side view) for '2d',
            one 3D axes for '3d'; default: a new figure
        figsize : tuple, optional
            size of the new figure

        Returns
        -------
        matplotlib.figure.Figure
            the figure (``fig.axes`` are the axes of the views)

        Raises
        ------
        ValueError
            if the data object has no `experimental_setup`

        Examples
        --------
        Camera geometry from the experimental setup:

        .. plot::

           >>> import pypillometry as pp
           >>> from pypillometry import u
           >>> import matplotlib.pyplot as plt
           >>> d = pp.get_example_data("rlmw_002_short")
           >>> d = d.set_experimental_setup(camera_spherical=("20 deg", "-90 deg", "70 cm"))
           >>> fig = d.plot.plot_experimental_setup()

        To show fitted angles, pass the result of
        :meth:`d.pupil.fit_foreshortening() <pypillometry.eyedata.pupil.PupilNamespace.fit_foreshortening>` as ``calibration=``, or
        set ``theta``/``phi`` directly.
        """
        obj = self._d
        setup = obj.experimental_setup
        
        if setup is None:
            raise ValueError("experimental_setup is not set on this EyeData object")
        
        # Get theta and phi from calibration if provided
        if calibration is not None:
            if theta is None:
                theta = calibration.theta * u.rad  # fitted angles are in radians
                logger.info(f"Using theta={np.degrees(calibration.theta):.1f}° from calibration")
            if phi is None:
                phi = calibration.phi * u.rad
                logger.info(f"Using phi={np.degrees(calibration.phi):.1f}° from calibration")
        
        # Parse angles if provided as strings
        if theta is not None:
            theta = parse_angle(theta)
        if phi is not None:
            phi = parse_angle(phi)
        
        return setup.plot(
            theta=theta,
            phi=phi,
            projection=projection,
            show_gaze_samples=show_gaze_samples,
            n_gaze_samples=n_gaze_samples,
            viewing_angle=viewing_angle,
            title=title,
            axes=axes,
            figsize=figsize,
        )
