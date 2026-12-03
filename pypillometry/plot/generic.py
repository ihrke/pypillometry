from typing import TYPE_CHECKING, Iterable, Optional, Tuple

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
from ._axes import get_ax, get_axes, write_pdf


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

    def _draw_highlight(self, axes, highlight, highlight_color, units, xrange) -> None:
        """
        Shade the intervals in `highlight` (Intervals, Epochs or a list or tuple
        of them) on all `axes`, whose time axis is in `units`, limited to
        `xrange` = (start, end) of the plotted data.
        """
        from matplotlib.colors import is_color_like
        if highlight is None:
            return
        items = list(highlight) if isinstance(highlight, (list, tuple)) else [highlight]
        for item in items:
            if not isinstance(item, (Intervals, Epochs)):
                raise TypeError(f"highlight must be Intervals or Epochs (or a list or "
                                f"tuple of them), got {type(item).__name__}")
        if is_color_like(highlight_color):
            colors = [highlight_color] * len(items)
        else:
            colors = list(highlight_color)
            if len(colors) != len(items):
                raise ValueError(f"{len(colors)} highlight colors for {len(items)} "
                                 "highlight objects; give one color or one per object")
        lo, hi = xrange
        for item, color in zip(items, colors):
            for start, end in _as_intervals(item).to_units(units, self._d).intervals:
                start, end = max(start, lo), min(end, hi)
                if start < end:
                    for ax in axes:
                        ax.axvspan(start, end, color=color, alpha=0.3, zorder=0,
                                   linewidth=0)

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
                       pdf_file: Optional[str]=None, nrow: int=5, ncol: int=3, 
                       figsize: Tuple[int,int]=(10,10), 
                       show_mask: bool=False,
                       show_index: bool=True) -> list["Figure"]:
        """
        Plotting data around intervals.

        Intervals can be extracted with
        :meth:`~pypillometry.EyeData.get_epochs` or
        :meth:`~pypillometry.EyeData.get_intervals`.
        Each interval gets a separate subplot.
        The data is plotted for each eye and variable in different colors.
        The x-axis is plotted in the units of the Intervals object.
        If the intervals contain event onsets, these are marked by a
        dashed red line.

        Parameters
        ----------
        intervals : Intervals or Epochs
            the intervals to plot (e.g., from
            :meth:`~pypillometry.EyeData.get_epochs`); Epochs are
            plotted in ms, with a line at each event onset
        eyes : str or list
            eyes to plot; if empty, all available eyes are plotted
        variables : str or list
            variables to plot; if empty, all available variables are plotted
        pdf_file : str or None
            if the name of a file is given, the figures are saved into a
            multi-page PDF file (missing directories are created)
        nrow : int
            number of rows for the subplots for the intervals
        ncol : int
            number of columns for the subplots for the intervals
        figsize : Tuple[int,int]
            size (width, height) of each figure in inches
        show_mask : bool
            shade samples masked (default mask policy) in any of the plotted
            eyes/variables
        show_index : bool
            plot a number with the interval's index (e.g., for identifying abnormal blinks)

        Returns
        -------
        list of matplotlib.figure.Figure
            one figure per `nrow` x `ncol` intervals (also returned when
            `pdf_file` is given; the figures are then closed)

        Raises
        ------
        TypeError
            if `intervals` is not an :class:`~pypillometry.Intervals` or
            :class:`~pypillometry.Epochs` object

        Examples
        --------
        The pupil around each stimulus, one panel per interval:

        .. plot::

           >>> import pypillometry as pp
           >>> from pypillometry import u
           >>> import matplotlib.pyplot as plt
           >>> d = pp.get_example_data("rlmw_002_short")
           >>> epochs = d.get_epochs("S_", (-500, 2500) * u.ms)
           >>> figs = d.plot.plot_intervals(epochs, variables="pupil", nrow=2, ncol=5,
           ...                              figsize=(12, 4))
        """
        import matplotlib.pyplot as plt
        intervals = _as_intervals(intervals)
        
        obj = self._d  # EyeData object
        nsubplots = nrow * ncol  # number of subplots per figure
        
        # x-axis in the units of the Intervals (sample numbers for indices)
        if intervals.units == "samples":
            xvals = np.arange(len(obj.tx), dtype=float)
        else:
            xvals = _ms_to(obj.tx, intervals.units)
        
        pairs = obj.data.select(eyes, variables)
        
        # Convert Intervals to indices for data slicing
        intervals_idx = intervals.to_units("samples", obj).intervals
            
        nfig = int(np.ceil(len(intervals_idx) / nsubplots))

        figs = []
        
        iinterv = 0
        for i in range(nfig):
            fig = plt.figure(figsize=figsize)
            axs = fig.subplots(nrow, ncol)
            # Ensure axs is always iterable (flatten if array, wrap if single Axes)
            if isinstance(axs, np.ndarray):
                axs = axs.flatten()
            elif not isinstance(axs, Iterable):
                axs = [axs]

            for ix, (start, end) in enumerate(intervals_idx[(i*nsubplots):(i+1)*nsubplots]):
                iinterv += 1
                slic = slice(max(int(start), 0), max(int(end), 0))
                ax = axs[ix]
                for eye, var in pairs:
                    ax.plot(xvals[slic], obj.data[eye, var][slic], label="%s_%s" % (eye, var))

                # Plot vertical line at event onset
                if intervals.event_onsets is not None and len(intervals.event_onsets) > (iinterv - 1):
                    event_onset = intervals.event_onsets[iinterv - 1]
                    ax.axvline(event_onset, color='red', linestyle='--', 
                              linewidth=1, alpha=0.7, zorder=1)

                if show_mask:
                    # union of the masks of all plotted eyes/variables
                    # (the slice may run past the end of the data)
                    mask = np.zeros(len(xvals[slic]), dtype=bool)
                    for eye, var in pairs:
                        mask |= obj.data.get_policy_mask(eye + "_" + var)[slic]
                    txm = xvals[slic]
                    mint = obj._mask_to_intervals_list(mask)
                    for sm, em in mint:
                        # em is exclusive (Python convention), so use em-1 for the actual last index
                        ax.axvspan(txm[sm], txm[em-1], color="grey", alpha=0.3)
                if show_index: 
                    ax.text(0.5, 0.5, '%i' % (iinterv), fontsize=12, horizontalalignment='center',     
                            verticalalignment='center', transform=ax.transAxes)
            figs.append(fig)
            
            # Close figure immediately after creation if saving to PDF to prevent display and memory issues
            if pdf_file is not None:
                plt.close(fig)

        if pdf_file is not None:
            write_pdf(figs, pdf_file)
        return figs

    def plot_timeseries(self, 
            plot_range: tuple=(-np.inf, +np.inf),
            variables: list=[], 
            eyes: list=[],
            units: str="sec",
            show_onsets: str="line",
            show_masked: bool=True,
            show_mask_highlight: bool=True,
            show_layers: bool=False,
            layers_kw: dict=None,
            show_bands: bool=True,
            label_prefix: str="",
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
        show_mask_highlight : bool
            Whether to highlight masked regions (default mask policy:
            interpolated samples are not masked) with a light red background.
            Default is True.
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
        label_prefix : str
            Prefix to add to labels in the legend. Useful for overlaying multiple datasets.
            Default is "" (no prefix).
        style : dict or dict of dicts
            Styling for plotted lines. Can be:

            - Single dict: Applied to all eyes with automatic differentiation (e.g., {'color': 'red'})
            - Dict of dicts: Per-eye styling (e.g., {'left': {'linestyle': '-'}, 'right': {'linestyle': '--'}})

            Default is None (uses matplotlib defaults with automatic per-eye colors and linestyles).
        highlight : Intervals, Epochs or list of them, optional
            periods to shade in the background (e.g., trials from
            :meth:`~pypillometry.EyeData.get_intervals`), converted to the
            units of the time axis
        highlight_color : color or list of colors, optional
            color of the shading: one for all or one per element of
            `highlight`; default "lightblue"
        title : str, optional
            title of the figure
        axes : list of matplotlib.axes.Axes, optional
            axes to plot on, one per variable (e.g., ``fig.axes`` of an
            earlier call, to overlay several datasets) and one for the
            layer panel (`show_layers`); default: a new figure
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

        # Determine if style is per-eye or global
        per_eye_style = (style is not None and 
                         isinstance(style, dict) and 
                         any(isinstance(v, dict) for v in style.values()))
        
        # Define differentiation properties for multiple eyes
        # These cycle through different linestyles to keep eyes distinguishable
        linestyles = ['-', '--', '-.', ':']
        
        for var,ax in zip(variables, axs):
            for idx, eye in enumerate(eyes):
                vname = "_".join([eye,var])
                if vname in obj.data.keys():
                    # Build label with optional prefix
                    label_parts = []
                    if label_prefix:
                        label_parts.append(label_prefix)
                    label_parts.append(eye)
                    # Add variable name only if multiple variables plotted
                    if len(variables) > 1:
                        label_parts.append(var)
                    label = "_".join(label_parts)
                    
                    # Prepare plot kwargs with style
                    plot_kwargs = {'label': label}
                    
                    if style is not None:
                        if per_eye_style:
                            # Per-eye styling: use eye-specific style if available
                            if eye in style:
                                plot_kwargs.update(style[eye])
                        else:
                            # Global style: apply to all, but add differentiation for multiple eyes
                            plot_kwargs.update(style)
                            
                            # If multiple eyes and no explicit differentiation, vary linestyle
                            if len(eyes) > 1:
                                # Only add differentiation if not explicitly set in style
                                if 'linestyle' not in style and 'ls' not in style:
                                    plot_kwargs['linestyle'] = linestyles[idx % len(linestyles)]
                    elif len(eyes) > 1:
                        # No style provided but multiple eyes: use default colors with varied linestyles
                        plot_kwargs['linestyle'] = linestyles[idx % len(linestyles)]
                    plot_kwargs.update(kwargs)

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
                    
                    # Highlight masked regions with axvspan (automatically extends full height)
                    if show_mask_highlight and vname in obj.data:
                        mask = obj.data.get_policy_mask(vname)[startix:endix]
                        mask_intervals = obj._mask_to_intervals_list(mask)
                        for start_ix, end_ix in mask_intervals:
                            # Convert indices to time values, clamp end_ix to valid range
                            end_ix = min(end_ix, len(tx) - 1)
                            ax.axvspan(tx[start_ix], tx[end_ix], color='red', alpha=0.1, lw=0, zorder=0)
            
            if len(tx):
                self._draw_highlight([ax], highlight, highlight_color, units,
                                     (tx[0], tx[-1]))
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
        highlight : Intervals, Epochs or list of them, optional
            periods to shade in the background (e.g., trials from
            :meth:`~pypillometry.EyeData.get_intervals`), converted to the
            units of the time axis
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
                             (xvals[startix], xvals[endix - 1]))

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
