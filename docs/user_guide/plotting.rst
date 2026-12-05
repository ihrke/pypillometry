.. currentmodule:: pypillometry

Plotting
========

Every data object has a ``plot`` namespace with the plotting functions
(:class:`~pypillometry.plot.PlotNamespace`), e.g. ``d.plot.plot_pupil()``;
``dir(d.plot)`` lists them. Pupil plots need pupil data and gaze plots need
gaze data; they raise an error if the data are missing. Gaze plots draw the
screen as it is seen: pixel y increases downward. All plots use
:mod:`matplotlib`, so they can be adjusted and saved as usual. Most
functions take ``eyes=``, ``variables=``, ``plot_range=`` and ``units=``
arguments. ``units=`` is the unit of the time axis and of plain numbers
in ``plot_range`` (and ``interv`` of the ``*_segments`` plots):
``plot_range=(0, 20), units="sec"`` plots the first 20 seconds. Values
with units are converted, e.g., ``plot_range=(0, 20) * u.sec``. In all
plots that have it, ``plot_range`` is the first argument, so it can be
given without its name: ``d.plot.plot_pupil((0, 20) * u.sec)``.

The examples on this page use the short example dataset with detected
blinks:

.. plot::
   :context: reset
   :nofigs:

   import pypillometry as pp
   from pypillometry import u
   import matplotlib.pyplot as plt

   d = pp.get_example_data("rlmw_002_short")
   d.pupil.blinks_detect()

Each function's API documentation has another example.


Figures and axes
----------------

All plotting functions follow one of three conventions, depending on how
many panels and figures they draw:

- **One panel** (e.g., :meth:`~EyeData.plot.plot_pupil`,
  :meth:`~EyeData.plot.plot_masked`, :meth:`~EyeData.plot.plot_scanpath`,
  :meth:`Events.plot`, :meth:`Intervals.plot`, the plots of the segments
  and of ROIs): the plot is drawn on ``ax=`` (default: the current axes),
  and the axes are returned. Several plots can be combined in one figure
  this way::

      fig, axs = plt.subplots(2, 1, figsize=(10, 6))
      d.plot.plot_pupil(plot_range=(0, 20) * u.sec, ax=axs[0])
      d.plot.plot_pupil(plot_range=(20, 40) * u.sec, ax=axs[1])

- **Several panels** in one figure (:meth:`~EyeData.plot.plot_timeseries`,
  :meth:`~EyeData.plot.plot_intervals`, :meth:`~EyeData.plot.plot_blinks`,
  :meth:`~EyeData.plot.plot_heatmap`, ...): the function makes a new
  figure of size ``figsize=`` and returns it. ``axes=`` draws on existing
  axes instead (one per panel), or on the figure of an earlier call to
  plot two datasets together (see below).
- **Several figures** (the ``*_segments`` plots): a list of figures of
  size ``figsize=`` is returned; with ``pdf_file=``, they are also written
  to a multi-page PDF file (and closed). :meth:`~EyeData.plot.plot_intervals`
  and :meth:`~EyeData.plot.plot_blinks` also write pages with
  ``pdf_file=``.

All of them take ``title=``, and the one-panel plots pass further
arguments to matplotlib (e.g., ``color="red"``; see the API documentation
of each function). In a notebook, end a line with a plotting function with
``;`` (or assign the result) to hide the returned object.


Time series
-----------

.. autosummary::
   :nosignatures:

   EyeData.plot.plot_pupil
   EyeData.plot.plot_timeseries
   EyeData.plot.plot_masked

:meth:`~EyeData.plot.plot_pupil` shows the pupil size of all eyes in one
plot, with blinks (red) and events (grey lines):

.. plot::
   :context: close-figs

   fig, ax = plt.subplots(figsize=(10, 3))
   d.plot.plot_pupil(plot_range=(0, 20) * u.sec, ax=ax)

:meth:`~EyeData.plot.plot_timeseries` plots each variable (here: gaze and
pupil) in its own panel:

.. plot::
   :context: close-figs

   fig = d.plot.plot_timeseries(plot_range=(0, 20) * u.sec, units="sec",
                                figsize=(10, 6))

To save a plot, use matplotlib as usual, e.g.
``fig.savefig("pupil.pdf")``.


Long recordings
---------------

Plotting a whole recording at once hides the details. These functions split
it into many small plots (one figure each), optionally written to a
multi-page PDF file with ``pdf_file=``. For interactive browsing, the
:doc:`viewer <viewer>` is usually faster.

.. autosummary::
   :nosignatures:

   EyeData.plot.plot_timeseries_segments
   EyeData.plot.plot_pupil_segments


Blinks and intervals
--------------------

.. autosummary::
   :nosignatures:

   EyeData.plot.plot_blinks
   EyeData.plot.plot_intervals
   Intervals.plot
   Events.plot

:meth:`~EyeData.plot.plot_blinks` draws one small plot per blink, e.g., to
check blink detection and interpolation:

.. plot::
   :context: close-figs

   fig = d.plot.plot_blinks(eyes="left")

:meth:`~EyeData.plot.plot_intervals` does the same for any
:class:`Intervals`, here the three seconds around each stimulus:

.. plot::
   :context: close-figs

   epochs = d.get_epochs("S_", (-500, 2500) * u.ms)
   fig = d.plot.plot_intervals(epochs, variables="pupil", eyes="left")

The plots with a time axis (:meth:`~EyeData.plot.plot_pupil`,
:meth:`~EyeData.plot.plot_timeseries`, :meth:`~EyeData.plot.plot_masked`
and the ``*_segments`` plots) shade :class:`Intervals` or :class:`Epochs`
with ``highlight=``. They are converted to the units of the time axis. A
list of them gets one color each from ``highlight_color=``:

.. plot::
   :context: close-figs

   trials = d.get_intervals(start="F_", end="R_")
   stim = d.get_epochs("S_", (0, 1000) * u.ms)
   fig, ax = plt.subplots(figsize=(10, 3))
   d.plot.plot_pupil(eyes="left", plot_range=(0, 20) * u.sec, ax=ax,
                     show_events=False, highlight=[trials, stim],
                     highlight_color=["lightgrey", "green"])


Event-related pupil dilation
----------------------------

The segments returned by :meth:`~EyeData.get_segments` have their
own plots that show the mean (with its standard error) and the
percentage of missing data: ``seg.pupil.plot()`` for the pupil (the
event-related pupil dilation), ``seg.gaze.plot_roi()`` for the share of
trials in which the gaze is in a region of interest, and ``seg.plot()``
for any channel (see :doc:`events_intervals`):

.. plot::
   :context: close-figs

   d.pupil.blinks_interpolate()
   epochs = d.get_epochs("S_", (-500, 2500) * u.ms)
   erpd = d.get_segments(epochs, "left_pupil").pupil.baseline_correct((-500, 0))
   erpd.pupil.plot()

:meth:`~SegmentedEyeData.plot_carpet` shows all segments of a channel
instead of their mean: one row per trial, the value as color (a "carpet
plot"). It shows how the response varies between trials, e.g., trials with
artifacts or a change over the session; ``sort_by=`` orders the rows by
a property of the trials (e.g., a metadata column such as the reaction
time), and ``show_mean=True`` adds the mean below the image:

.. plot::
   :context: close-figs

   erpd.plot_carpet(show_mean=True)

.. autosummary::
   :nosignatures:

   segmented.SegmentedPupilNamespace.plot
   segmented.SegmentedGazeNamespace.plot_roi
   SegmentedEyeData.plot
   SegmentedEyeData.plot_carpet


Gaze
----

.. autosummary::
   :nosignatures:

   EyeData.plot.plot_heatmap
   EyeData.plot.plot_scanpath
   EyeData.plot.plot_calibration

.. plot::
   :context: close-figs

   fig = d.plot.plot_heatmap(eyes="left")

   fig, ax = plt.subplots(figsize=(6, 5))
   d.plot.plot_scanpath(plot_range=(10, 12) * u.sec, eyes="left", ax=ax)

:meth:`~EyeData.plot.plot_calibration` shows the calibration and validation
results of the eye tracker (see :doc:`/experimental/spatial_calibration`).
Regions of interest can be drawn on top of heatmaps and scan paths (see
:doc:`/experimental/gaze_rois`).


Comparing versions of the data
------------------------------

To compare, e.g., raw and filtered data, plot one after the other into
the same plot (``ax=`` for one-panel plots, the returned figure as
``axes=`` for plots with several panels) and give each a ``label`` and a
``style`` (or ``color=``):

.. plot::
   :context: close-figs

   filtered = d | pp.pupil.lowpass_filter(cutoff=4)

   fig, ax = plt.subplots(figsize=(10, 3))
   d.plot.plot_pupil(eyes="left", plot_range=(5, 15) * u.sec, ax=ax,
                     label="raw", style={"color": "grey"})
   filtered.plot.plot_pupil(eyes="left", plot_range=(5, 15) * u.sec, ax=ax,
                            label="filtered")

The same works for the plots with several panels, e.g. the blinks before
and after the interpolation:

.. plot::
   :context: close-figs

   raw = pp.get_example_data("rlmw_002_short") | pp.pupil.blinks_detect()
   interpolated = raw | pp.pupil.blinks_interpolate()

   fig = raw.plot.plot_blinks(eyes="left", label="raw", color="0.6")
   interpolated.plot.plot_blinks(eyes="left", label="interpolated", axes=fig)

See the tutorial :doc:`/notebooks/plotting` for more examples.
