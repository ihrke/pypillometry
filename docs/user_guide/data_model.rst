.. currentmodule:: pypillometry

Data objects
============

Data classes
------------

All data are held in one class, :class:`EyeData`. It holds whatever your
eye tracker recorded, for one or both eyes: pupil size, gaze position
(x, y), or both. The experimental setup (screen geometry, see
:class:`ExperimentalSetup`) and the calibration results can be stored with
any of them.

The generic methods (events, intervals, masks, downsampling, slicing, ...)
work for any data. The methods that need pupil data are in the namespace
``d.pupil`` (e.g., ``d.pupil.blinks_detect()``); they raise an error if
the object has no pupil data ("no pupil data; available channels: left_x,
left_y"). The same holds for the methods that need gaze data, in ``d.gaze``
(e.g., :meth:`EyeData.gaze.mask_offscreen`), or both (e.g.,
:doc:`foreshortening correction </experimental/foreshortening>`). The plots
are in ``d.plot`` (e.g., ``d.plot.plot_pupil()``, see :doc:`plotting`).

An object is usually created by reading a file (see
:doc:`loading_data`):

.. code-block:: python

    import pypillometry as pp
    d = pp.EyeData.from_eyelink("recording.edf")

Printing the object, or showing it in a notebook, gives an overview of
its contents. :meth:`~EyeData.summary` returns the same information
as a dictionary.


Eyes and variables
------------------

The time series (*channels*) are stored in the attribute ``data``, an
:class:`EyeDataDict`. Their keys have the form ``<eye>_<variable>``, e.g.
``left_pupil``, ``right_x`` or ``left_y`` (eye names cannot contain
``_``). Each channel holds its values and its mask layers (see below). All
channels have the same length as the time vector ``d.tx`` (in ms), so
they stay aligned: cropping, downsampling or removing samples changes
values and layers together.

.. code-block:: python

    d.eyes                 # ['left', 'right']
    d.variables            # ['x', 'y', 'pupil']
    d["left_pupil"]        # a numpy masked array
    d["left", "pupil"]     # the same
    d.data["left_pupil"]   # the stored values (numpy array)
    d.tx                   # time in ms
    d.fs                   # sampling rate in Hz

The channels of the short example dataset over 10 seconds, all on the
same time axis:

.. plot::
   :include-source: False

   d = pp.get_example_data("rlmw_002_short")
   sel = (d.tx >= 5000) & (d.tx < 15000)
   keys = ["left_pupil", "right_pupil", "left_x", "right_x", "left_y", "right_y"]
   fig, axes = plt.subplots(len(keys), 1, figsize=(8, 5.5), sharex=True)
   for ax, key in zip(axes, keys):
       ax.plot(d.tx[sel] / 1000, d[key][sel], lw=0.8, color="C0" if key.startswith("left") else "C1")
       ax.set_ylabel(key, rotation=0, ha="right", va="center", fontsize=9)
       ax.tick_params(labelsize=8)
       ax.spines[["top", "right"]].set_visible(False)
   axes[-1].set_xlabel("time (s): d.tx, shared by all channels")
   fig.tight_layout(h_pad=0.3)

Further channels with one value per sample that are not data of the eyes
(e.g., other signals recorded by the eye tracker, or covariates such as
the luminance of the screen) are stored in ``d.aux``, another
:class:`EyeDataDict` with names of the form ``<group>_<name>`` (e.g.,
``gyro_x``). They stay aligned with the data like the channels in
``d.data``, but the methods for the data of the eyes do not touch them.
They can be plotted with ``d.plot.plot_timeseries(variables=["pupil",
"gyro"])`` (``"gyro"`` stands for all channels ``gyro_*``) and against
the pupil size with :meth:`d.plot.plot_pupil_covariate()
<plot.PlotNamespace.plot_pupil_covariate>`:

.. code-block:: python

    d = pp.EyeData(time=tx, left_pupil=lp, aux={"screen_luminance": lum})
    d.aux["screen_luminance"]

Assigning to a channel (``d["left_pupil"] = ...``) replaces its mask
layers as well; to change only the values, see
:ref:`missing-data-changing-values`.

Most methods take ``eyes=`` and ``variables=`` arguments (a name or a
list). When they are left empty, all existing channels are processed;
unknown names raise an error that lists the available channels:

.. code-block:: python

    d.pupil.lowpass_filter(cutoff=4)                 # both eyes
    d.pupil.lowpass_filter(cutoff=4, eyes="left")    # only the left eye
    d.plot.plot_timeseries(variables=["x", "y"])     # only gaze

Methods that return one result per channel return a dict with the same
keys, e.g. ``d.get_blinks()["left_pupil"]`` or
``d.stat_per_event(epochs)["right_pupil"]``.

New eyes and variables can be added. For example,
:meth:`~EyeData.pupil.merge_eyes` combines the pupils of both eyes into
``mean_pupil`` (eye ``mean``, variable ``pupil``), and you can store
your own arrays with ``d["left", "myvar"] = array``.

See the tutorial :doc:`/notebooks/eyes_and_variables` for examples.


.. _data-model-masks:

Masks, layers and policies
--------------------------

Samples can be *masked*, i.e. marked as unusable without removing them.
Missing samples (NaN), blinks and samples where the gaze is off the
screen are typical examples. Masked samples are left out of averages,
segments, statistics and filters. This section gives an overview; see
:doc:`missing_data` for how each method treats masked samples and for
common tasks.

Mask layers
~~~~~~~~~~~

Each channel (e.g., ``left_pupil``) keeps a set of named *mask layers*
that record why a sample is masked. Each method sets only its own layer:

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - layer
     - set by
     - meaning
   * - ``"blink"``
     - :meth:`~EyeData.pupil.blinks_detect`,
       :meth:`~EyeData.pupil.blinks_merge_close`,
       :meth:`~EyeData.set_blinks`
     - missing
   * - ``"interpolated"``
     - :meth:`~EyeData.pupil.blinks_interpolate`,
       :meth:`~EyeData.interpolate_intervals`
     - reconstructed
   * - ``"offscreen"``
     - :meth:`~EyeData.gaze.mask_offscreen`
     - missing
   * - ``"divergence"``
     - :meth:`~EyeData.gaze.mask_divergences`
     - missing
   * - ``"user"``
     - :meth:`~EyeData.mask_intervals`, assigning a masked array
       (``d["left_pupil"] = np.ma.masked_array(...)``)
     - missing
   * - ``"excluded"``
     - :meth:`~EyeData.exclude_intervals`,
       :meth:`~EyeData.keep_intervals` (one layer for the whole
       recording, see below)
     - not part of the analysis

NaN is not a layer: it is read from the values. Detection methods store
what they find in their layer and return the object, so they can be
chained. Running a detector again *replaces* its layer, and
:meth:`~EyeData.clear_layer` removes a layer. The results are read
with getters that return a dict of :class:`Intervals` keyed by channel
(e.g., ``"left_pupil"``), in ms:

.. code-block:: python

    d.pupil.blinks_detect()                     # sets the "blink" layer
    d.get_blinks()["left_pupil"]                # the blinks (runs of the layer)
    d.get_layer_intervals("offscreen")          # runs of any layer
    d.mask_as_intervals("left", "pupil")        # all masked stretches
    d.clear_layer("blink")                      # undo blink detection
    d.plot.plot_masked()                        # where is data masked?

Interpolation keeps the ``"blink"`` layer and adds ``"interpolated"``, so
you can always tell recorded from reconstructed samples (e.g.,
:meth:`~EyeData.get_interpolated`). The quality report
splits the masked time by layer.

Mask policies
~~~~~~~~~~~~~

A *mask policy* (:class:`MaskPolicy`) decides which layers make a sample
unusable. There are three predefined policies:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - policy
     - masked samples
   * - ``"default"``
     - NaN and all layers (blinks, off-screen gaze, eye divergences, user
       masks, excluded periods and layers of your own);
       **interpolated samples are used**
   * - ``"strict"``
     - as ``"default"``, and interpolated samples
   * - ``"raw"``
     - nothing (not even NaN)

All processing and analysis methods read the data under one policy: the
default one unless you pass ``policy=``. Filters
(:meth:`~EyeData.pupil.lowpass_filter`,
:meth:`~EyeData.pupil.smooth_window`) and the baseline model bridge the
unusable samples linearly instead of using their values, and only change
the usable samples; masked samples keep their values. Segments,
:meth:`~EyeData.stat_per_event`, :meth:`~EyeData.scale`,
:meth:`~EyeData.merge_eyes`, :meth:`~EyeData.downsample` and
the quality report leave out the unusable samples.
:meth:`~EyeData.mask` and :meth:`~EyeData.get_values` give the
mask (or the values with NaN) of a channel under a policy; ``d["left_pupil"]``
(a masked array) and ``d.data.mask`` use the default policy:

.. code-block:: python

    d.mask("left", "pupil")                     # True where unusable (default policy)
    d.mask("left", "pupil", policy="strict")    # interpolated samples too
    d.get_values("left", "pupil")               # values, NaN where masked
    seg = d.get_segments(epochs, "left_pupil", policy="strict")  # without interpolated samples
    d.stat_per_event(epochs, policy="strict")


Excluded periods
----------------

Some parts of a recording are not part of the analysis at all, e.g., the
calibration at the start or breaks between blocks. The data there may be
perfectly valid, so they should not count as missing data or blinks.
:meth:`~EyeData.exclude_intervals` stores such periods with the
object (the recording-wide ``"excluded"`` layer) and masks all variables
during them, also variables added later:

.. code-block:: python

    breaks = d.get_intervals(start="break_start", end="break_end", units="ms")
    d = d.exclude_intervals(breaks)
    d = d.exclude_intervals([(0, 2 * u.min)])   # calibration at the start
    d = d.exclude_intervals([(58 * u.min, "<end>")])  # until the end
    d = d.exclude_intervals(d.get_intervals(start="<start>", end="Start Block 1", units="ms"))
    d.get_excluded()                            # the excluded periods
    d.excluded_duration("min")                  # their total duration

For example, with the first 5 seconds and a "break" excluded,
:meth:`~EyeData.get_excluded` and :meth:`~EyeData.get_included` give
the excluded periods and the parts in between:

.. plot::
   :include-source: False

   d = pp.get_example_data("rlmw_002_short")
   d.exclude_intervals([(0, 5000), (19500, 23000)])      # e.g. before the task, a break

   fig, ax = plt.subplots(figsize=(8, 2.8))
   ax.plot(d.tx / 1000, d["left_pupil"], lw=0.7, color="C0")
   for a, b in d.get_excluded().intervals:
       ax.axvspan(a / 1000, b / 1000, color="0.4", alpha=0.25, lw=0)
   y = ax.get_ylim()[0]
   for a, b in d.get_included().intervals:
       ax.annotate("", xy=(b / 1000, y), xytext=(a / 1000, y),
                   arrowprops=dict(arrowstyle="<->", color="C2", lw=1.5))
   ax.plot([], [], color="0.4", alpha=0.25, lw=8, label="get_excluded()")
   ax.plot([], [], color="C2", lw=1.5, label="get_included()")
   ax.legend(frameon=False, fontsize=8, loc="upper right")
   ax.set(xlabel="time (s)", ylabel="left pupil")
   fig.tight_layout()

:meth:`~EyeData.keep_intervals` does the opposite: it excludes
everything outside the given periods, e.g., to keep only the fMRI run:

.. code-block:: python

    run = d.get_intervals(start="rsfMRI_ONSET", end="rsfMRI_END", units="ms")
    d = d.keep_intervals(run)

Because the samples are masked, everything that ignores masked data
(averages, :meth:`~EyeData.scale`, segments, ...) also ignores the
excluded periods (also where the data were interpolated). Unlike other
masks, excluded periods are not blinks: blink detection cuts blinks at
them, and a blink that ends in an excluded period is not interpolated. The layer moves with the samples when the data are
sliced or downsampled, and it is saved with the object;
``d.clear_layer("excluded")`` removes the excluded periods.

:meth:`~EyeData.get_included` returns the periods between them. To
get rid of the excluded data altogether, :meth:`~EyeData.split_excluded`
returns one object per included period, and
:meth:`~EyeData.remove_intervals` deletes the excluded samples and
joins the rest (the time vector and the events are shifted so that there
are no gaps):

.. code-block:: python

    d.get_included("sec")          # the periods that are not excluded
    parts = d.split_excluded()     # list of objects, original time
    joined = d.remove_intervals(d.get_excluded())   # one object, time re-aligned


.. _data-model-pipelines:

Pipelines and history
---------------------

Processing steps can be combined into a pipeline with ``|``:

.. code-block:: python

    d = pp.EyeData.from_eyelink("recording.edf")
    d = d | (pp.pupil.blinks_detect()
             | pp.pupil.blinks_interpolate()
             | pp.pupil.lowpass_filter(cutoff=4)
             | pp.downsample(50))

``pp.pupil.<method>`` and ``pp.gaze.<method>`` are the methods of
``d.pupil`` and ``d.gaze``, and the generic methods are available at the
top level (``pp.crop``, ``pp.downsample``, ``pp.scale``, ...), with the
same arguments. ``d | step`` does not change ``d``: it returns a processed
copy. A pipeline is a value that can be stored and applied to several
datasets; applied as a whole, it copies the data only once. (Without the
parentheses, Python reads ``d | a | b`` as ``(d | a) | b``, which makes a
copy at each ``|``: the result is the same, but it needs more memory for
long recordings.)

.. code-block:: python

    preproc = pp.pupil.blinks_detect() | pp.pupil.blinks_interpolate() \
              | pp.pupil.lowpass_filter(cutoff=4)
    print(preproc)
    data = {subj: d | preproc for subj, d in datasets.items()}

Each call like ``pp.pupil.lowpass_filter(cutoff=4)`` makes a :class:`Step`
(its arguments are checked right away), and ``|`` combines steps into a
:class:`Pipeline`. If a step fails, the error message says which step of
the pipeline it was.

The same methods can be called directly, e.g. ``d.pupil.lowpass_filter(4)``
or ``d.downsample(50)``; they return the object, so calls can be chained.

Every step is stored with its parameters in the object's history, shown at
the bottom of the object's summary and by
:meth:`~EyeData.print_history`. This keeps a record of exactly how
the data were processed. See :doc:`/notebooks/pipes`.


In place or copy?
-----------------

By default, methods change the object they are called on (*in place*)
and return it. To keep the original, pass ``inplace=False`` (the method
then returns a changed copy) or copy the object first:

.. code-block:: python

    d2 = d.downsample(50, inplace=False)    # d is unchanged
    d2 = d.copy().downsample(50)            # the same

In notebooks, re-running a cell with an in-place operation applies it
again to the already processed data. If you prefer copies by default, set
``inplace=False`` when creating an object or for the whole package with
:func:`set_default_inplace` (see :doc:`settings`).


Simulated data
--------------

:class:`~pypillometry.sim.SimEyeData` holds simulated data together with
the true values used to generate them, which is useful for testing
preprocessing methods. Simulations are built from steps with
:class:`pp.sim.Simulation <pypillometry.sim.Simulation>` (see
:doc:`simulation`).
