User guide
==========

The user guide explains the main ideas behind :mod:`pypillometry`. Each
page gives an overview of a topic and links to the
:doc:`tutorials </tutorials/index>` for worked examples and to the
:doc:`API reference </api/index>` for all parameters.

If you have not used the package before, start with the
:doc:`/getting_started/quickstart`.

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: :fas:`cubes` Data objects
      :link: data_model
      :link-type: doc

      ``EyeData``; channels; mask layers and policies; pipelines,
      in-place operations and history.

   .. grid-item-card:: :fas:`file-import` Loading and saving data
      :link: loading_data
      :link-type: doc

      Eyelink EDF and ASC files, your own arrays, example datasets and
      saved objects.

   .. grid-item-card:: :fas:`ruler` Units
      :link: units
      :link-type: doc

      Give times, distances and angles with units: ``3 * u.min``,
      ``"200 ms"``, ``60 * u.cm``.

   .. grid-item-card:: :fas:`broom` Preprocessing
      :link: preprocessing
      :link-type: doc

      Blinks, gaze artifacts, filtering, downsampling, scaling and
      combining the eyes.

   .. grid-item-card:: :fas:`eye-slash` Missing data
      :link: missing_data
      :link-type: doc

      Blinks, off-screen gaze, excluded periods and interpolation: where
      the reason for each bad sample is stored and what each method does
      with it.

   .. grid-item-card:: :fas:`crosshairs` Gaze data and the setup
      :link: gaze
      :link-type: doc

      Gaze coordinates, the screen and camera geometry, conversion to
      degrees, off-screen and divergent samples, gaze plots and regions.

   .. grid-item-card:: :fas:`bullseye` Regions of interest
      :link: rois
      :link-type: doc

      Regions of the screen; where the gaze is around events, fixation
      curves, dwell time and first entry per trial.

   .. grid-item-card:: :fas:`clipboard-check` Data quality
      :link: quality
      :link-type: doc

      A quality report with labeled measures (missing data, noise,
      blinks, calibration) and how the thresholds were chosen.

   .. grid-item-card:: :fas:`stopwatch` Events, intervals and segments
      :link: events_intervals
      :link-type: doc

      Select events, build time windows around them, cut the data into
      segments and compute event-related pupil dilations.

   .. grid-item-card:: :fas:`chart-line` Plotting
      :link: plotting
      :link-type: doc

      Time series, blinks, intervals, heatmaps and scanpaths.

   .. grid-item-card:: :fas:`display` Interactive tools
      :link: interactive
      :link-type: doc

      A fast viewer for long recordings and a tool for tuning parameters
      while you watch the result.

   .. grid-item-card:: :fas:`wave-square` Modeling the pupil signal
      :link: modeling
      :link-type: doc

      Separate the signal into a slow baseline and event-related
      responses.

   .. grid-item-card:: :fas:`flask` Simulated data
      :link: simulation
      :link-type: doc

      Simulate recordings step by step and keep the ground truth with
      the data.

   .. grid-item-card:: :fas:`folder-tree` Studies with many participants
      :link: studies
      :link-type: doc

      Load a whole study from a local folder or from OSF with a
      configuration file.

   .. grid-item-card:: :fas:`database` Open datasets
      :link: open_datasets
      :link-type: doc

      Whole studies with openly available data: download, load and
      convert them with the same functions for each study.

   .. grid-item-card:: :fas:`sliders` Settings and logging
      :link: settings
      :link-type: doc

      Package-wide defaults and how much the package tells you about what
      it does.

.. toctree::
   :hidden:
   :maxdepth: 2

   data_model
   loading_data
   units
   preprocessing
   missing_data
   gaze
   rois
   quality
   events_intervals
   plotting
   interactive
   modeling
   simulation
   studies
   open_datasets
   settings
