"""
Plots that use the additional channels of a data object (``d.aux``, see
:attr:`EyeData.aux <pypillometry.EyeData.aux>`).
"""
from typing import TYPE_CHECKING

import numpy as np

from ..units import _ms_to
from ._axes import get_ax, get_axes, line_label, pop_renamed
from .generic import GenericPlots

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class AuxPlots(GenericPlots):
    """
    Plots with the additional channels in ``d.aux``: they can be plotted
    with :meth:`plot_timeseries` and against the pupil size with
    :meth:`plot_pupil_covariate`.
    """

    def plot_timeseries(self,
            plot_range: tuple=(-np.inf, +np.inf),
            variables: list=[],
            eyes: list=[],
            units: str="sec",
            show_onsets: str="line",
            show_masked: bool=True,
            shade_masked=True,
            show_layers: bool=False,
            layers_kw: dict=None,
            show_bands: bool=True,
            label: str=None,
            style: dict=None,
            highlight=None,
            highlight_color="lightblue",
            title: str=None,
            axes=None,
            figsize: tuple=None,
            **kwargs) -> "Figure":
        """
        Plot a part of the data. Each variable is plotted in a separate
        subplot (one below the other), all eyes in the same subplot.

        `variables` can name the variables of the eyes (e.g., ``"pupil"``)
        and channels in ``d.aux``:

        - the name of a channel (e.g., ``"gaze_luminance"``)
        - the first or the last part of the names of several channels,
          which are plotted in one subplot (e.g., ``"gyro"`` for
          ``gyro_x``, ``gyro_y`` and ``gyro_z``; ``"luminance"`` for
          ``scene_luminance`` and ``gaze_luminance``)

        Parameters
        ----------
        plot_range : tuple
            The time range to plot; plain numbers are in `units`, values with
            units are converted (e.g. ``(0, 20) * u.sec``). Default is
            (-np.inf, +np.inf), i.e. all data.
        variables : list
            The data to plot, one subplot each in this order: variables of
            the eyes ("x", "y", "pupil") and channels in ``d.aux`` (see
            above). Default is [], which means all variables of the eyes
            (and no channels of ``d.aux``).
        eyes : list
            The eyes to plot. Default is [], which means all available data
            ("left", "right", "both", ...). Channels in ``d.aux`` of the
            other eyes (e.g., ``right_distance`` for ``eyes="left"``) are
            left out.
        units : str
            The units of the time axis and of plain numbers in `plot_range`
            ("ms", "sec", "min", "h"). Default "sec".
        show_onsets : str
            Whether to plot markers for the event onsets. One of "line" (vertical lines),
            "label" (text label), "both" (both lines and labels), or "none" (no markers).
            Default is "line".
        show_masked : bool
            Whether to plot the data of the eyes in masked regions (default True).
        shade_masked : bool or str
            shade the masked samples of the data of the eyes with a light
            red background: True (default) under the default mask policy,
            a mask policy (e.g. ``"strict"``), or False
        show_layers : bool
            add a panel at the bottom with the mask layers of the plotted
            variables of the eyes (see :meth:`plot_masked`). Default False.
        layers_kw : dict, optional
            options of the layer panel: `layers`, `policies`, `show_nan`
            and `colors` (see :meth:`plot_masked`)
        show_bands : bool
            draw the uncertainty band of a variable ``V`` of the eyes if
            ``V_lower`` and ``V_upper`` exist: a light area in the color of
            its line, which does not change the limits of the axes; the
            limits are then not plotted on their own. Default True.
        label : str, optional
            label of the lines in the legend (before the eye or channel);
            for several datasets in one plot (see `axes`)
        style : dict or dict of dicts
            Styling for the lines of the eyes: one dict for all eyes or one
            dict per eye (e.g., ``{'left': {'linestyle': '-'}}``).
        highlight : Intervals, Epochs, str or list of them, optional
            periods to shade in the background: intervals, converted to the
            units of the time axis, or the name of a mask layer (e.g.
            ``"blink"``: where it is set in the plotted variables of the
            eyes, or in any of them if only channels of ``d.aux`` are
            plotted)
        highlight_color : color or list of colors, optional
            color of the shading: one for all or one per element of
            `highlight`; default "lightblue"
        title : str, optional
            title of the figure
        axes : Figure or list of matplotlib.axes.Axes, optional
            axes to plot on, one per variable and one for the layer panel
            (`show_layers`), or the figure returned by an earlier call (for
            several datasets in one figure); default: a new figure
        figsize : tuple, optional
            size of the new figure
        **kwargs
            passed to :meth:`matplotlib.axes.Axes.plot` for all lines

        Returns
        -------
        matplotlib.figure.Figure
            the figure of the plot

        Raises
        ------
        ValueError
            if a name in `variables` is neither a variable of the eyes nor
            a channel in ``d.aux``, if `show_onsets` is not one of the
            allowed values, if `plot_range` does not overlap with the data
            or if `axes` does not contain one axes per variable

        Examples
        --------
        >>> import pypillometry as pp
        >>> d = pp.HeadMountedEyeData.from_tobii_prolab("rec.xlsx")  # doctest: +SKIP
        >>> d = d.scene.luminance().scene.head_movement()  # doctest: +SKIP
        >>> fig = d.plot.plot_timeseries((60, 90), variables=["pupil", "luminance",
        ...                                                   "head_speed", "gyro"])  # doctest: +SKIP
        """
        label = pop_renamed(kwargs, "label_prefix", "label", label, "plot_timeseries")
        shade_masked = pop_renamed(kwargs, "show_mask_highlight", "shade_masked",
                                   shade_masked, "plot_timeseries")
        obj = self._d
        variables = [variables] if isinstance(variables, str) else list(variables)
        common = dict(eyes=eyes, units=units, show_onsets=show_onsets, show_masked=show_masked,
                      shade_masked=shade_masked, label=label,
                      show_bands=show_bands,
                      style=style, highlight=highlight, highlight_color=highlight_color)
        # one panel per variable: its channels in aux, or None for a variable of the eyes
        panels, unknown = obj._resolve_variables(variables, eyes)
        if unknown:
            raise ValueError(obj._unknown_variables_message(unknown))
        if show_bands:      # the limits of a band are not plotted on their own
            from ._bands import without_band_variables
            keep = set(without_band_variables([v for v, ch in panels if ch is None]))
            panels = [(v, ch) for v, ch in panels if ch is not None or v in keep]
        if all(channels is None for _, channels in panels):
            return super().plot_timeseries(plot_range, variables=variables, title=title,
                                           axes=axes, figsize=figsize, show_layers=show_layers,
                                           layers_kw=layers_kw, **common, **kwargs)

        start, end = self._plot_range_in(plot_range, units)
        self._validate_plot_range((start, end), units)
        if show_onsets not in ("line", "label", "both", "none"):
            raise ValueError("show_onsets must be one of 'line', 'label', 'both', or 'none'")
        tx = _ms_to(obj.tx, units)
        eye_vars = [var for var, channels in panels if channels is None]
        if show_layers:
            startix = int(np.searchsorted(tx, start, side="left"))
            endix = int(np.searchsorted(tx, end, side="right"))
            keys = ["_".join(p) for p in obj.data.select(eyes, eye_vars)] if eye_vars else []
            if not keys:
                raise ValueError("show_layers: no variables of the eyes are plotted "
                                 "(the channels in d.aux have no mask layers)")
            rows, layer_colors = self._layer_rows(keys, startix, endix, layers_kw)
            ratios = [1.] * len(panels) + [self._layer_panel_ratio(len(rows), len(keys))]
            fig, axs = get_axes(axes, len(panels) + 1, "variable and the layer panel",
                                figsize, height_ratios=ratios)
            axs, layer_ax = axs[:-1], axs[-1]
        else:
            fig, axs = get_axes(axes, len(panels), "variable", figsize)
        eye_axs = [ax for ax, (_, channels) in zip(axs, panels) if channels is None]
        if eye_axs:
            super().plot_timeseries((start, end), axes=eye_axs, **common, **kwargs,
                                    variables=eye_vars)
            eye_axs[-1].set_xlabel("")

        sel = (tx >= start) & (tx <= end)
        evon = _ms_to(obj.events.onsets, units)
        shown = (evon >= start) & (evon < end)
        for ax, (name, channels) in zip(axs, panels):
            if channels is None:
                continue
            for key in channels:
                ax.plot(tx[sel], obj.aux[key][sel], **{"label": line_label(key, label),
                                                       **kwargs})
            if sel.any():
                eye_keys = ["_".join(p) for p in obj.data.select(eyes, eye_vars)]
                self._draw_highlight([ax], highlight, highlight_color, units,
                                     (tx[sel][0], tx[sel][-1]), eye_keys)
            if show_onsets in ("line", "both"):
                ax.vlines(evon[shown], *ax.get_ylim(), color="grey", alpha=0.5)
            if show_onsets in ("label", "both"):
                ll, ul = ax.get_ylim()
                for ev, lab in zip(evon[shown], obj.events.labels[shown]):
                    ax.text(ev, ll + (ul - ll) / 2., "%s" % lab, fontsize=8, rotation=90)
            ax.set_title(name)
            ax.legend()
        if show_layers:
            self._layer_panel(layer_ax, axs[0], rows, keys, layer_colors, units,
                              evon[shown] if show_onsets in ("line", "both") else None,
                              highlight, highlight_color, (startix, endix))
            layer_ax.set_xlabel(units)
        else:
            axs[-1].set_xlabel(units)
        if title is not None:
            fig.suptitle(title)
        return fig

    def plot_pupil_covariate(self,
            channel: str,
            plot_range: tuple=(-np.inf, +np.inf),
            eyes: list=[],
            log: bool=False,
            title: str=None,
            units: str="sec",
            ax=None,
            **kwargs) -> "Axes":
        """
        Plot the pupil size against a channel in ``d.aux`` (e.g., the
        luminance of the scene video or the viewing distance).

        One dot per sample with a usable pupil size and a value in the
        channel, in one color per eye. The legend gives the correlation
        (Pearson's r) of the pupil size of each eye with the channel. The
        samples are taken as they are: the pupil follows changes of the
        light with a delay, which the plot does not account for.

        Parameters
        ----------
        channel : str
            name of the channel in ``d.aux`` (e.g., ``"gaze_luminance"``)
        plot_range : tuple
            The time range to plot (plain numbers are in `units`, or with
            units, e.g. ``(3, 5) * u.min``). Default is (-np.inf, +np.inf), i.e. all data.
        eyes : list
            The eyes to plot. Default is [], which means all eyes with
            pupil data.
        log : bool
            if True, the axis of the channel is logarithmic and the
            correlation is that with the logarithm of the channel (only
            positive values are used); e.g. for the viewing distance.
            Default False.
        title : str, optional
            The title of the plot.
        units : str
            The units of plain numbers in `plot_range` ("ms", "sec",
            "min", "h"). Default "sec".
        ax : matplotlib.axes.Axes, optional
            axes to plot on; default: the current axes
        **kwargs
            passed to :meth:`matplotlib.axes.Axes.scatter` (e.g., `s`, `alpha`)

        Returns
        -------
        matplotlib.axes.Axes
            the axes of the plot

        Raises
        ------
        ValueError
            if the object has no pupil data or no channel `channel` in
            ``d.aux``, or `plot_range` does not overlap with the data

        Examples
        --------
        >>> import pypillometry as pp
        >>> d = pp.HeadMountedEyeData.from_tobii_prolab("rec.xlsx")  # doctest: +SKIP
        >>> d = d.scene.luminance().scene.distance()  # doctest: +SKIP
        >>> ax = d.plot.plot_pupil_covariate("gaze_luminance")  # doctest: +SKIP
        >>> ax = d.plot.plot_pupil_covariate("gaze_distance", log=True)  # doctest: +SKIP
        """
        obj = self._d
        obj._require("pupil")
        obj._require_aux(channel)
        start, end = self._plot_range_in(plot_range, units)
        self._validate_plot_range((start, end), units)
        tx = _ms_to(obj.tx, units)
        values = obj.aux[channel]
        sel = (tx >= start) & (tx <= end) & ~np.isnan(values)
        if log:
            sel[sel] = values[sel] > 0

        ax = get_ax(ax)
        scatter_kwargs = dict(s=2, alpha=0.2, linewidths=0)
        scatter_kwargs.update(kwargs)
        for eye, _ in obj.data.select(eyes, "pupil"):
            pupil = obj.get_values(eye, "pupil")
            ok = sel & ~np.isnan(pupil)
            x = values[ok]
            r = np.corrcoef(np.log(x) if log else x, pupil[ok])[0, 1] if ok.sum() > 2 else np.nan
            points = ax.scatter(x, pupil[ok], **scatter_kwargs)
            # legend entry without the transparency of the dots
            ax.scatter([], [], color=points.get_facecolor()[0][:3] if ok.any() else None,
                       s=20, label=f"{eye} (r = {r:.2f})")
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(channel)
        ax.set_ylabel("pupil")
        ax.legend()
        if title is not None:
            ax.set_title(title)
        return ax
