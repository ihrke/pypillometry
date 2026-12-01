API reference
=============

.. module:: pypillometry


This is the complete list of classes and functions. Everything listed here
is available directly from the package, e.g. ``pp.EyeData`` after
``import pypillometry as pp``. For an introduction to how they fit
together, see the :doc:`/user_guide/index`.

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Data classes
      :link: data
      :link-type: doc

      ``EyeData`` and its generic methods, channels, mask layers and
      policies.

   .. grid-item-card:: Pupil methods
      :link: pupil
      :link-type: doc

      ``d.pupil``: blinks, filters, merging the eyes, baseline and
      response models.

   .. grid-item-card:: Gaze methods
      :link: gaze
      :link-type: doc

      ``d.gaze``: off-screen samples and eye divergences.

   .. grid-item-card:: Pipelines
      :link: pipelines
      :link-type: doc

      Processing steps for ``d | pp.pupil.blinks_detect() | ...``.

   .. grid-item-card:: Events and intervals
      :link: events_intervals
      :link-type: doc

      ``Events``, ``Intervals`` and functions to combine them.

   .. grid-item-card:: Segmented data
      :link: segments
      :link-type: doc

      Event-related segments for single participants and groups, with
      their pupil (``seg.pupil``) and gaze (``seg.gaze``) methods.

   .. grid-item-card:: Plotting
      :link: plotting
      :link-type: doc

      ``d.plot``: the plotting functions.

   .. grid-item-card:: Reading and writing data
      :link: io
      :link-type: doc

      Files, URLs, OSF, figshare, datasets and example data.

   .. grid-item-card:: Signal processing
      :link: signal
      :link-type: doc

      Low-level functions on numpy arrays: filtering, blinks, baseline and
      response models.

   .. grid-item-card:: Geometry and gaze (experimental)
      :link: geometry
      :link-type: doc

      Experimental setup, calibration, foreshortening and regions of
      interest.

   .. grid-item-card:: Timescale model (experimental)
      :link: timescale
      :link-type: doc

      State-space model of the slow and fast fluctuations of the pupil
      size.

   .. grid-item-card:: Simulated data
      :link: sim
      :link-type: doc

      ``pp.sim``: simulated recordings with their ground truth.

   .. grid-item-card:: Units
      :link: units
      :link-type: doc

      Times, distances and angles with units.

   .. grid-item-card:: Viewer, settings and logging
      :link: misc
      :link-type: doc

      Interactive tools, package-wide settings and logging.

.. toctree::
   :hidden:

   data
   pupil
   gaze
   pipelines
   events_intervals
   segments
   plotting
   io
   signal
   geometry
   timescale
   sim
   units
   misc
