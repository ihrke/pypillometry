.. currentmodule:: pypillometry.signal

Signal processing
=================

These functions work on plain :mod:`numpy` arrays and do not keep any
state. They are in the submodule ``pp.signal`` (e.g.,
``pp.signal.smooth_window``). The methods of the data classes call them with the right arguments,
so you usually do not need them directly, but they are useful for your
own processing steps or for data that are not in a data object.

Filtering and baseline
----------------------

.. autosummary::
   :toctree: generated
   :template: function.rst
   :nosignatures:

   butter_lowpass
   butter_lowpass_filter
   lowpass_filter_iterative
   smooth_window
   downsample
   zscale
   bspline
   baseline_envelope
   baseline_envelope_iter_bspline
   baseline_pupil_model

Blinks
------

.. autosummary::
   :toctree: generated
   :template: function.rst
   :nosignatures:

   velocity_savgol
   detect_blinks
   detect_partial_blinks
   detect_transients
   detect_transients_excess
   excess_flank
   find_islands
   detect_comb
   local_level
   flank_run
   blink_onsets_mahot
   interpolate_blinks_mahot
   interpolate_blinks_kalman
   blink_stretches

.. _api-transplant:

Transplantation of blinks
-------------------------

Real blinks are cut out and added to clean stretches of a signal, where
the signal without the blink is known, e.g. to evaluate or tune the
interpolation of blinks or in simulations.

.. autosummary::
   :toctree: generated
   :template: function.rst
   :nosignatures:

   transplant_blinks
   transplant_error
   blink_cores
   blink_donors
   extract_blink_artifacts
   blink_artifact_profile
   shrink_blink_artifacts
   clean_stretches
   place_blink_artifacts
   insert_blink_artifacts

.. autosummary::
   :toctree: generated
   :template: class.rst
   :nosignatures:

   BlinkTransplant

The parameters of the interpolation of blinks can be tuned on
transplanted blinks (see
:meth:`d.pupil.blinks_optimize_parameters() <pypillometry.eyedata.pupil.PupilNamespace.blinks_optimize_parameters>`).

.. autosummary::
   :toctree: generated
   :template: function.rst
   :nosignatures:

   tune_blinks_mahot
   transplant_error_mahot
   tune_blinks_kalman
   transplant_error_kalman
   tune_post_margins

.. autosummary::
   :toctree: generated
   :template: class.rst
   :nosignatures:

   BlinkTuneResult
   PostMarginResult

The margins after blinks of
:meth:`d.pupil.blinks_extend_kink() <pypillometry.eyedata.pupil.PupilNamespace.blinks_extend_kink>`
come from the kink of a straight line over each blink where it meets the
data, compared with the kinks in clean stretches.

.. autosummary::
   :toctree: generated
   :template: function.rst
   :nosignatures:

   kink_curves
   clean_kink_curves
   kink_thresholds
   kink_margins

.. autosummary::
   :toctree: generated
   :template: class.rst
   :nosignatures:

   KinkCheck
   KinkEye

Pupil response
--------------

.. autosummary::
   :toctree: generated
   :template: function.rst
   :nosignatures:

   pupil_kernel
   pupil_kernel_t
   pupil_get_max_duration
   plot_prf
   pupil_build_design_matrix
   pupil_response
   pupil_response_coverage
   pupilresponse_nnls
   pupil_signal_quality
   pupil_eye_offset

