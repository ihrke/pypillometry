.. currentmodule:: pypillometry

Missing data
============

Eye-tracking data have gaps and bad samples: the eye tracker loses the
pupil during a blink, the gaze leaves the screen, or a part of the
recording (e.g., a break) is not part of the analysis. In short:

- **Bad samples are marked, not deleted.** Each method that finds bad
  samples marks them with its own *layer* (e.g., ``"blink"``,
  ``"offscreen"``). The values stay as they are, so you can always see
  why a sample is bad, and undo a step.
- **Analyses skip marked samples automatically.** Segments, statistics,
  filters, downsampling etc. use only the usable samples.
- **Interpolated samples are used.** After
  :meth:`~EyeData.pupil.blinks_interpolate`, the reconstructed blinks count
  as usable. Pass ``policy="strict"`` to leave them out.

The tutorial :doc:`/notebooks/missing_data` goes through these steps with
a real recording.


A typical example
-----------------

.. code-block:: python

    import pypillometry as pp
    from pypillometry import u

    d = pp.get_example_data("rlmw_002_short")
    d.pupil.blinks_detect()        # marks blinks ("blink" layer)
    d.gaze.mask_offscreen()        # marks gaze outside the screen ("offscreen")
    d.pupil.blinks_interpolate()   # reconstructs the blinks ("interpolated")

    d.plot.plot_masked()           # where are samples unusable?
    d.quality_report()             # how much is missing, and why?

    # the analyses use the usable samples only
    epochs = d.get_epochs("S_", (-200, 1000) * u.ms)
    seg = d.get_segments(epochs, "left_pupil")                     # with interpolated blinks
    seg_rec = d.get_segments(epochs, "left_pupil", policy="strict") # recorded samples only

    d.clear_layer("offscreen")     # undo: the off-screen samples are usable again

Missing samples that the eye tracker did not record are NaN in the data
(Eyelink codes them as 0; they are converted to NaN when an EDF file is
read, see :doc:`loading_data`). NaN samples are always unusable.


Why a sample is marked: layers
------------------------------

Each channel (e.g., ``left_pupil``) has its own layers; a layer only
exists on the channels the method checks.

.. list-table::
   :header-rows: 1
   :widths: 16 40 44

   * - layer
     - meaning
     - set by
   * - ``"blink"``
     - the pupil was lost during a blink
     - :meth:`~EyeData.pupil.blinks_detect`,
       :meth:`~EyeData.pupil.blinks_merge_close`,
       :meth:`~EyeData.set_blinks`
   * - ``"partial_blink"``
     - a fast fall and rise of the pupil without missing samples
     - :meth:`~EyeData.pupil.blinks_detect_partial`
   * - ``"transient"``
     - a fast change of the pupil that is an artifact (e.g., next to a
       dropout)
     - :meth:`~EyeData.pupil.mask_transients`
   * - ``"comb"``
     - short drops of the pupil that come back up within a few ms, often
       many in a row (a comb)
     - :meth:`~EyeData.pupil.mask_comb`
   * - ``"island"``
     - a short stretch of data between unusable ones
     - :meth:`~EyeData.mask_islands`
   * - ``"offscreen"``
     - the gaze (x, y) is outside the screen
     - :meth:`~EyeData.gaze.mask_offscreen`
   * - ``"divergence"``
     - the two eyes point to different places (x, y)
     - :meth:`~EyeData.gaze.mask_divergences`
   * - your own (e.g. ``"distance"``)
     - a quality signal (e.g., a channel in ``d.aux``) is out of range
     - :meth:`~EyeData.mask_signal`
   * - ``"user"``
     - marked by hand
     - :meth:`~EyeData.mask_intervals`, :meth:`~EyeData.merge_masks`
       (and assigning masked arrays, see `Details`_)
   * - ``"interpolated"``
     - the value was reconstructed (makes a sample *usable*)
     - :meth:`~EyeData.pupil.blinks_interpolate`,
       :meth:`~EyeData.interpolate_intervals`
   * - ``"excluded"``
     - not part of the analysis (e.g., breaks), for all channels at once
     - :meth:`~EyeData.exclude_intervals`,
       :meth:`~EyeData.keep_intervals`

Running a detector again replaces its layer, so trying other parameters
does not add up masks. ``d.clear_layer(name)`` removes a layer, e.g.,
``d.clear_layer("blink")`` undoes blink detection. Blinks are only
detected on the pupil: the gaze is usually NaN during blinks anyway.
Off-screen gaze does not mark the pupil, because whether the pupil size is
still valid then depends on the setup (see `Common tasks`_ to mark it).

You can add layers of your own, e.g.,
``d.data.set_layer("left_pupil", "saccade", mask)``, or with
:meth:`~EyeData.mask_signal`; like the standard layers, they make samples
unusable under the ``"default"`` and ``"strict"`` policies. To leave a
layer out, use a policy of your own, e.g.,
``MaskPolicy("*", unless="interpolated", exclude="saccade")``.


Which samples are used: policies
--------------------------------

All methods that read the data take a ``policy=`` argument that decides
which samples are *unusable*:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - policy
     - unusable samples
   * - ``"default"``
     - NaN and all layers (blinks, off-screen, divergence, user,
       excluded and your own), **but interpolated samples are used**
   * - ``"strict"``
     - the same, and the interpolated samples
   * - ``"raw"``
     - nothing (values can be NaN)

A policy can also be a list of layers (only these and NaN make a sample
unusable), e.g. ``policy=["blink"]``, or a :class:`MaskPolicy` of your
own.

The figure shows the layers of the left pupil during a few seconds of a
recording after blink detection and interpolation, with a period excluded
and a period masked by hand, and which samples each policy leaves out:

.. plot::
   :include-source: False

   from pypillometry import u

   d = pp.get_example_data("rlmw_002_short")
   d.pupil.blinks_detect()
   d.pupil.blinks_interpolate()
   d.exclude_intervals([(19500, 20300)])                        # e.g. a break
   d.mask_intervals({"left_pupil": pp.Intervals([(23000, 23400)], "ms")})  # by hand

   t0, t1 = 17000, 24500
   sel = (d.tx >= t0) & (d.tx < t1)
   t = d.tx[sel] / 1000
   key = "left_pupil"

   def runs(mask):
       """(start, width) in s of the runs of True in `mask`."""
       m = np.concatenate([[False], mask, [False]]).astype(int)
       starts, ends = np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)
       return [(t[a], t[b - 1] - t[a] + 0.002) for a, b in zip(starts, ends)]

   rows = [("blink", d.data.get_layer(key, "blink")[sel], "C3"),
           ("interpolated", d.data.get_layer(key, "interpolated")[sel], "C2"),
           ("user", d.data.get_layer(key, "user")[sel], "C4"),
           ("excluded", d.data.get_rec_layer("excluded")[sel], "0.4"),
           ('unusable, "default"', d.mask(key)[sel], "k"),
           ('unusable, "strict"', d.mask(key, policy="strict")[sel], "k")]

   fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True,
                                  gridspec_kw={"height_ratios": [1.3, 1.6]})
   v = d.data[key][sel]
   interp = d.data.get_layer(key, "interpolated")[sel]
   ax1.plot(t, np.where(interp, np.nan, v), color="C0", lw=1, label="recorded")
   ax1.plot(t, np.where(interp, v, np.nan), color="C2", lw=1.5, label="interpolated")
   ax1.set_ylabel("left pupil")
   ax1.axvspan(19.5, 20.3, color="0.4", alpha=0.15, lw=0)
   ax1.axvspan(23.0, 23.4, color="C4", alpha=0.15, lw=0)
   ax1.legend(loc="upper right", fontsize=8, ncol=2, frameon=False)
   for i, (name, mask, color) in enumerate(rows):
       y = len(rows) - 1 - i
       ax2.broken_barh(runs(mask), (y - 0.35, 0.7), color=color)
       if i == 4:
           ax2.axhline(y + 0.6, color="0.7", lw=0.8)
   ax2.set_yticks(range(len(rows)))
   ax2.set_yticklabels([r[0] for r in rows][::-1])
   ax2.set_ylim(-0.6, len(rows) - 0.4)
   ax2.set_xlabel("time (s)")
   ax2.set_xlim(t[0], t[-1])
   fig.tight_layout()

.. note::

   Under the default policy, an interpolated sample is usable even if
   another layer (e.g., ``"blink"``) is set for it: its value was
   reconstructed, so the reason for masking the recorded value no longer
   applies. Excluded periods stay unusable, also where data were
   interpolated.


Common tasks
------------

**Leave out interpolated samples.** Pass ``policy="strict"``, e.g. to
:meth:`~EyeData.get_segments` or :meth:`~EyeData.stat_per_event`. To drop
trials that are mostly reconstructed, compute the share of interpolated
samples per trial and keep the others:

.. code-block:: python

    stim = d.get_epochs("S_", window=(-500, 2500) * u.ms)
    seg = d.get_segments(stim, "left_pupil", policy="strict")
    recon = np.ma.getmaskarray(seg["left_pupil"]).mean(axis=0)   # one value per trial
    seg = seg.keep(recon < 0.25)

**Mask the pupil where the gaze is off the screen.** Copy the off-screen
periods of each eye to its pupil:

.. code-block:: python

    off = d.get_layer_intervals("offscreen", variables="x")
    d.mask_intervals({"left_pupil": off["left_x"], "right_pupil": off["right_x"]})

(Where these periods overlap an interpolated blink, the samples stay
usable under the default policy; use ``policy="strict"`` to leave them
out as well.)

**Mask the data where a quality signal is out of range.** Many eye
trackers record more than pupil and gaze, e.g. the distance of the eye
from the camera or the position of the pupil in the camera image
(GazePoint, in ``d.aux``). :meth:`~EyeData.mask_signal` masks the data
where such a signal (or a signal you compute) is out of range, in a layer
of its own (by default named after the signal):

.. code-block:: python

    d = pp.get_example_data("robison_pvt")
    # eye too close or too far (left_distance for the left eye, ...)
    d.mask_signal("distance", lower=450, upper=750, margin=50)
    # implausible jumps of the distance: the 0.1 % largest changes per second
    d.mask_signal("distance", method="jump", upper=0.999, percentile=True,
                  layer="distance_jump")
    # outliers of the pupil position in the camera image (robust z-score)
    d.mask_signal("camx", method="mad", lower=-5, upper=5)
    # a computed signal: the mm/pixel ratio of the pupil size
    d.mask_signal(lambda d, eye: d.data[f"{eye}_pupil"] / d.aux[f"{eye}_pupilpx"],
                  method="mad", lower=-5, upper=5, layer="mmpx")
    d.print_history()        # the thresholds that were used

Samples where the signal is NaN are not masked. Running it again with the
same layer replaces the layer; :meth:`~EyeData.gaze.mask_divergences` works
the same way with the distance between the gaze of the two eyes.

**Exclude the parts that are not part of the experiment**, e.g. breaks or
the calibration (see :ref:`data-model-masks`). Do this before detecting
blinks, so that blinks are cut at these periods:

.. code-block:: python

    d.exclude_intervals(d.get_intervals(start="break_start", end="break_end"))
    d.keep_intervals([(first_onset - 1000, last_onset + 3000)])   # in ms

**Look at one reason only.** ``d.get_layer_intervals("offscreen")`` gives
the stretches of one layer; ``d.mask("left_x", policy=["offscreen"])``
the mask of only this layer (and NaN).

To edit a layer, adjust its intervals (e.g., with :meth:`~Intervals.pad`)
and write them back with :meth:`~EyeData.set_layer_intervals`.

**Undo a step**: ``d.clear_layer("blink")``, ``d.clear_layer("offscreen")``,
``d.clear_layer("excluded")``. Interpolated values cannot be restored
from the object; keep a copy (``d | step`` returns a processed copy, see
:ref:`data-model-pipelines`).


Looking at masks
----------------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - call
     - result
   * - ``d["left_pupil"]``
     - masked array (masked: unusable under the default policy)
   * - ``d.mask(eye, var, policy=)``
     - boolean array, True where unusable
   * - ``d.get_values(eye, var, policy=)``
     - copy of the values, NaN where unusable
   * - ``d.data["left_pupil"]``
     - the stored values (masked samples keep their values)
   * - :meth:`~EyeData.get_blinks`,
       :meth:`~EyeData.get_interpolated`,
       :meth:`~EyeData.get_layer_intervals`
     - the stretches of a layer as :class:`Intervals` (per channel, ms)
   * - :meth:`~EyeData.mask_as_intervals`
     - the stretches of unusable samples under a policy
   * - :meth:`~EyeData.get_excluded`, :meth:`~EyeData.get_included`
     - the excluded periods and the periods between them
   * - :meth:`~EyeData.plot.plot_masked`
     - plot of the unusable stretches (with ``policy=``)
   * - :meth:`~EyeData.quality_report`
     - missing data and masked time per layer (see :doc:`quality`)

``d.data.layer_names`` lists the layers that have been set, and
``d.data.get_layer("left_pupil", "blink")`` gives one layer as a boolean
array (``d.data.get_rec_layer("excluded")`` for the excluded periods).


Details
-------

This section describes exactly how each operation treats unusable
samples. You rarely need it for a standard analysis.

Detecting and interpolating
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- :meth:`~EyeData.pupil.blinks_detect` looks for runs of NaN (or 0) in
  the stored values with a closing or reopening of the lid next to them.
  Blinks are cut at excluded periods (a break without data is not a
  blink).
- :meth:`~EyeData.pupil.blinks_interpolate` replaces the pupil values in
  each blink (extended by a margin) and sets the ``"interpolated"`` layer
  there; the ``"blink"`` layer stays, so recorded and reconstructed
  samples can always be told apart. :meth:`~EyeData.interpolate_intervals`
  does the same for any intervals. Interpolations add up in the
  ``"interpolated"`` layer, so different artifacts can be interpolated one
  after the other. ``d.clear_layer("interpolated")`` keeps the
  interpolated values but makes these samples unusable again where
  another layer masks them.

Processing and analysing
~~~~~~~~~~~~~~~~~~~~~~~~

All processing and analysis methods read the samples that are usable
under their ``policy`` argument (by default, the default policy):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - method
     - unusable samples
   * - :meth:`~EyeData.pupil.lowpass_filter`,
       :meth:`~EyeData.pupil.smooth_window`
     - bridged linearly for the filter; only the usable samples are
       changed, unusable samples keep their stored values
   * - :meth:`~EyeData.pupil.estimate_baseline`,
       :meth:`~EyeData.pupil.estimate_response`
     - left out of the fit
   * - :meth:`~EyeData.downsample`
     - left out of the window means; a layer is set for a new sample if it
       covers more than half of its window (counted for each layer
       separately); a window without usable samples stays unusable
   * - :meth:`~EyeData.scale`
     - left out of the center and scale (e.g., mean and SD)
   * - :meth:`~EyeData.pupil.merge_eyes`,
       :meth:`~EyeData.merge_eyes`
     - each eye contributes its usable samples, recorded ones first (an
       interpolated sample only where no eye has a recorded one); the
       merged channel is masked only where no eye is usable and gets the
       layers common to the eyes used (otherwise ``"user"``)
   * - :meth:`~EyeData.crop`,
       :meth:`~EyeData.remove_intervals`
     - values and layers are cut together
   * - :meth:`~EyeData.fill_time_discontinuities`
     - inserted samples are NaN
   * - :meth:`~EyeData.get_segments`
     - masked in the segments (also parts of a window outside the
       recording)
   * - :meth:`~EyeData.stat_per_event`
     - left out of each statistic
   * - :meth:`~EyeData.quality_report`
     - missing data are counted from NaN, masked time per layer; excluded
       periods are left out of all measures

The layers are saved with the object and restored when it is read.

Changing masks by hand
~~~~~~~~~~~~~~~~~~~~~~

- :meth:`~EyeData.mask_intervals` adds intervals to the ``"user"`` layer;
  ``d.data.add_mask(key, where)`` masks samples by index.
- ``d.data.set_mask(key, mask)`` makes the default mask of a channel equal
  to ``mask``: it removes the layers from samples that should be usable
  and puts the newly masked samples into ``"user"`` (NaN samples and
  excluded periods stay masked).
- :meth:`~EyeData.merge_masks` masks every channel where any channel is
  masked (``"user"`` layer).

.. _missing-data-changing-values:

Changing values
~~~~~~~~~~~~~~~

Writing new values into an existing channel can change its layers:

- ``d["left_pupil"] = array`` (a plain numpy array) **removes all layers
  of the channel**; only NaN samples and excluded periods stay masked.
- ``d["left_pupil"] = masked_array`` makes the default mask of the
  channel equal to the mask of the array (like ``d.data.set_mask``). This
  can drop layers: ``d["left_pupil"] = d["left_pupil"] * 2`` after
  interpolation drops the ``"blink"`` layer, because interpolated blinks
  are usable and so not masked in ``d["left_pupil"]``.
- To process the values of a channel yourself and keep all its layers,
  use ``set_with_mask``:

.. code-block:: python

    v = d.data["left_pupil"]                    # the stored values (numpy array)
    d.data.set_with_mask("left_pupil", my_filter(v), preserve_mask=True)

A new channel (``d["left", "baseline"] = array``) starts without layers;
excluded periods mask it as well.

Things to watch for
~~~~~~~~~~~~~~~~~~~

- **Masked samples keep their values.** ``d.data["left_pupil"]`` holds the
  stored values, also in blinks (e.g., unfiltered after
  :meth:`~EyeData.pupil.lowpass_filter`). Use ``d["left_pupil"]`` or
  ``d.get_values(...)`` for the usable samples only.
- **Detect and interpolate blinks once, on the raw data.** Detecting
  blinks again after interpolating is skipped (with a warning) for eyes
  with interpolated samples, and interpolating twice makes the
  interpolated stretches longer by the margins.
- **Exclude periods before detecting blinks**, so that blinks are cut at
  them. A blink that ends in an excluded period is not interpolated (there
  is no usable data after it).
- **Merged eyes keep only the layers common to both eyes**: where one eye
  was interpolated and the other recorded, ``mean_pupil`` holds the
  recorded value and has no ``"interpolated"`` layer.
- **Downsampling counts each layer separately**: a window that is 40%
  off-screen, 40% divergent and 20% usable is usable after downsampling
  (the mean of the usable 20%).
