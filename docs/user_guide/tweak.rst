.. currentmodule:: pypillometry

Interactive Parameter Tweaking (pp.tweak)
=========================================

The :func:`tweak` function provides an interactive way to tune function parameters while seeing the result in real-time. The original data is displayed with the function result overlaid, and a parameter panel allows you to adjust values and immediately see the effect.

**Keyboard shortcuts:** Press ``H`` or ``?`` in the viewer to see all available keyboard shortcuts for navigation and toggling display options.


Basic Usage with Arrays
-----------------------

The simplest use case is tweaking a function applied to numpy arrays:

.. code-block:: python

    import numpy as np
    import pypillometry as pp

    # Create noisy signal
    t = np.linspace(0, 10, 1000)
    signal = np.sin(2 * np.pi * 0.5 * t) + np.random.randn(1000) * 0.3

    # Define a smoothing function
    def smooth(data, window_size=20):
        kernel = np.ones(int(window_size)) / int(window_size)
        return np.convolve(data, kernel, mode='same')

    # Tweak the window_size parameter interactively
    final_params = pp.tweak(signal, smooth, {'window_size': 20}, time=t)
    
    print(f"Final window_size: {final_params['window_size']}")

.. image:: ../images/tweak_basic.png
   :alt: Tweak viewer with smoothing function and parameter panel
   :width: 100%

The blue line shows the original data, and the green line shows the result of the function with the current parameters. Adjust parameters in the panel on the right.


Tweaking EyeData Processing
---------------------------

For pupillometry analysis, you often need to tune filter parameters. The :func:`tweak` function works with :class:`EyeData` objects - the function receives the full EyeData and should return an EyeData:

.. code-block:: python

    import pypillometry as pp

    eyedata = pp.get_example_data("rlmw_002_short")

    # Define a function that applies lowpass filtering
    def lowpass(data, cutoff=4.0):
        return data | pp.pupil.lowpass_filter(cutoff=cutoff)

    # Tweak the cutoff frequency
    final_params = pp.tweak(
        eyedata, 
        lowpass, 
        {'cutoff': 4.0}, 
        variable='left_pupil'
    )
    
    print(f"Final cutoff: {final_params['cutoff']} Hz")

.. image:: ../images/tweak_eyedata.png
   :alt: Tweak viewer with lowpass filter on EyeData
   :width: 100%

The ``variable`` parameter specifies which channel to display (e.g., ``'left_pupil'``, ``'right_pupil'``).


Tweaking Blink Detection
------------------------

Another common use case is tuning blink detection parameters. Functions can return :class:`Intervals` objects, which are displayed as highlighted regions:

.. code-block:: python

    import pypillometry as pp

    eyedata = pp.get_example_data("rlmw_002_short")

    # Define a function that detects blinks and returns intervals
    def detect_blinks(data, flank_rate=5.0, flank_rate_min=2.0):
        d = data.pupil.blinks_detect(
            flank_rate=flank_rate,
            flank_rate_min=flank_rate_min,
            inplace=False,
        )
        return d.get_blinks("left", "pupil")["left_pupil"]  # Returns Intervals

    # Tweak the velocity thresholds of the flanks
    final_params = pp.tweak(
        eyedata, 
        detect_blinks, 
        {'flank_rate': 5.0, 'flank_rate_min': 2.0}, 
        variable='left_pupil'
    )

.. image:: ../images/tweak_intervals.png
   :alt: Tweak viewer showing detected blink intervals
   :width: 100%

Detected intervals are shown as highlighted regions. Press ``I`` to toggle interval visibility.


GUI Controls
------------

The parameter panel on the right side of the window provides:

- **Spinboxes** for each parameter - adjust values by typing or using the arrows
- **Auto Update** checkbox - when enabled, the plot updates immediately when you change a parameter
- **Update** button - when auto-update is disabled, click to apply changes
  (or press ``Enter`` in a parameter field)
- **Reset to Initial** button - restore all parameters to their initial values

For computationally expensive functions, disable auto-update and use the Update button (or ``Enter``) to avoid lag.


Return Values
-------------

Functions passed to :func:`tweak` can return different types:

- **numpy array**: Displayed as an overlay line
- **dict of arrays**: Multiple overlay lines with different colors
- **Intervals object**: Displayed as highlighted regions
- **dict with arrays and Intervals**: Both overlay lines and highlighted regions

Example returning multiple outputs:

.. code-block:: python

    import numpy as np
    import pypillometry as pp

    eyedata = pp.get_example_data("rlmw_002_short")

    def process(data, cutoff=4.0, flank_rate=5.0):
        # Apply filter
        filtered = data | pp.pupil.lowpass_filter(cutoff=cutoff)
        filtered_signal = np.array(filtered['left_pupil'])
        
        # Detect blinks
        blinks = (data | pp.pupil.blinks_detect(flank_rate=flank_rate)).get_blinks()
        
        # Return both
        return {
            'filtered': filtered_signal,
            'blinks': blinks.get('left_pupil')
        }

    final_params = pp.tweak(
        eyedata, 
        process, 
        {'cutoff': 4.0, 'flank_rate': 5.0}, 
        variable='left_pupil'
    )


Interpolation of blinks
-----------------------

:func:`tweak_blink_interpolation` opens the tweak window for the
interpolation of blinks: the pupil of one eye with its interpolation, and
the parameters of the method (e.g. the result of
:meth:`~EyeData.pupil.blinks_optimize_parameters` as a start). Only a short
part of the recording is shown (30 s around a random blink, or a given
`interval`), and "Auto Update" is off, so press "Update" after a change:

.. code-block:: python

    d = d.pupil.blinks_detect()
    res = d.pupil.blinks_optimize_parameters()
    pars = pp.tweak_blink_interpolation(d, pars=res)        # another part: seed=...
    d = d.pupil.blinks_interpolate(**pars)

``auto_update=False`` does the same for :func:`tweak` itself.


API reference
-------------

All parameters are documented in the API reference: :func:`tweak`,
:func:`tweak_blink_interpolation`.

