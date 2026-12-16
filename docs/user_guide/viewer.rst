.. currentmodule:: pypillometry

GPU-Accelerated Viewer (pp.view)
================================

The :func:`view` function provides a GPU-accelerated interactive viewer for exploring eye-tracking data. It is designed for smooth navigation of long recordings (60+ minutes at 1000 Hz) using VisPy for OpenGL rendering.

**Keyboard shortcuts:** Press ``H`` or ``?`` in the viewer to see all available keyboard shortcuts for navigation, zooming, and toggling display options.


Viewing EyeData Objects
-----------------------

The simplest use case is viewing an :class:`EyeData` object directly:

.. code-block:: python

    import pypillometry as pp

    eyedata = pp.get_example_data("rlmw_002_short")
    eyedata.pupil.blinks_detect()
    pp.view(eyedata)

.. image:: ../images/viewer_eyedata.png
   :class: pp-window
   :alt: Viewer showing EyeData with pupil, x, and y subplots
   :width: 100%

The viewer automatically creates subplots for each modality (pupil, x, y) and shows both left (blue) and right (red) eye data. Masked regions (here, the detected blinks) are highlighted in orange. Event labels are shown when you zoom in far enough that at most ten events are visible. The time axis is in seconds; ``units="min"`` (or ``"ms"``, ``"h"``) changes that, and a click on the axis shows it in other units. An overview band at the bottom shows the whole recording (``V``), and ``marks=`` (mask layers or :class:`Intervals`) adds lanes above the plots; ``N``/``P`` jump to the next/previous mark (see :func:`view`).


Viewing Numpy Arrays
--------------------

You can also view raw numpy arrays. Use a dictionary to create multiple subplots:

.. code-block:: python

    import numpy as np
    import pypillometry as pp

    # Create synthetic signals
    t = np.linspace(0, 10, 1000)
    signal_a = np.sin(2 * np.pi * 0.5 * t) + np.random.randn(1000) * 0.1
    signal_b = np.cos(2 * np.pi * 0.3 * t) + np.random.randn(1000) * 0.1

    pp.view({"Signal A": signal_a, "Signal B": signal_b}, time=t)

.. image:: ../images/screenshot_viewer_arrays.png
   :alt: Viewer showing two numpy arrays as separate subplots
   :width: 100%


Filtering Variables
-------------------

For EyeData objects, you can filter which modalities to display using the ``variables`` parameter:

.. code-block:: python

    import pypillometry as pp

    eyedata = pp.get_example_data("rlmw_002_short")
    pp.view(eyedata, variables=["pupil"])

.. image:: ../images/screenshot_viewer_pupil_only.png
   :alt: Viewer showing only pupil data
   :width: 100%

Valid values are ``'pupil'``, ``'x'``, and ``'y'``. Similarly, ``eyes`` selects the eyes to display (default: all available eyes):

.. code-block:: python

    pp.view(eyedata, variables=['pupil'], eyes=['left'])

Channels in ``eyedata.aux`` (see :attr:`EyeData.aux <pypillometry.EyeData.aux>`) can be given in ``variables`` as well; they are shown in subplots below the eyes. A name stands for the channel with this name, or for all channels whose name starts with ``<name>_`` or ends with ``_<name>``, e.g. both ``left_distance`` and ``right_distance`` for a GazePoint recording read with ``camera=True``:

.. code-block:: python

    d = pp.EyeData.from_gazepoint("recording.tsv", camera=True)
    pp.view(d, variables=["pupil", "distance"])

Names that are neither a variable of the eyes nor in ``aux`` are skipped with a warning.

A variable with an uncertainty band (``V_lower`` and ``V_upper``, e.g. from
:meth:`TimescaleModel.store(interval=...) <pypillometry.TimescaleModel.store>`)
is drawn with the band; ``B`` shows or hides it. ``plot_timeseries()`` and
``plot_pupil()`` draw the bands as well.


Adding Overlays
---------------

You can overlay additional data on top of the main plots for comparison. This is useful for visualizing the effect of processing steps:

.. code-block:: python

    import numpy as np
    import pypillometry as pp

    eyedata = pp.get_example_data("rlmw_002_short")
    smoothed = eyedata | pp.pupil.lowpass_filter(cutoff=2)

    pp.view(eyedata, variables=["pupil"],
            overlay_pupil={"smoothed": smoothed["left_pupil"]})

.. image:: ../images/screenshot_viewer_overlay.png
   :alt: Viewer showing pupil data with smoothed overlay
   :width: 100%

Use ``overlay_pupil``, ``overlay_x``, or ``overlay_y`` to add overlays to the respective subplots.

To compare whole versions of the data, pass them as ``overlay`` (an EyeData
object or a list of them, with the same number of samples): their pupil and
gaze are drawn on the plots of the same variable, one line per eye, labelled
with their name and the eye:

.. code-block:: python

    mahot = eyedata.pupil.blinks_detect().pupil.blinks_interpolate(inplace=False)
    kalman = eyedata.pupil.blinks_detect().pupil.blinks_interpolate(method="kalman",
                                                                     inplace=False)
    kalman.name = "kalman"
    pp.view(mahot, overlay=kalman, variables=["pupil"])

``colors`` sets the colors of single traces by their name (see
:func:`view`), e.g. the raw signal in light gray below a smoothed
one:

.. code-block:: python

    pp.view(eyedata, variables=["pupil"], overlay={"smoothed": smoothed["left_pupil"]},
            colors={"left_pupil": "lightgray", "smoothed": "black"})


Extra Subplots
--------------

You can add additional subplots below the main EyeData variables using ``extra_plots``:

.. code-block:: python

    import numpy as np
    import pypillometry as pp

    eyedata = pp.get_example_data("rlmw_002_short")

    # Compute velocity (derivative of pupil size)
    pupil = np.array(eyedata["left_pupil"])
    velocity = np.gradient(pupil)

    pp.view(eyedata, variables=["pupil"], extra_plots={"velocity": velocity})

.. image:: ../images/screenshot_viewer_extra_plots.png
   :alt: Viewer showing pupil data with velocity subplot
   :width: 100%


Highlighting Intervals
----------------------

Use ``highlight`` to shade :class:`Intervals` (e.g., detected blinks) in the plots, and ``highlight_color`` to change their color (default ``'lightblue'``):

.. code-block:: python

    import pypillometry as pp

    eyedata = pp.get_example_data("rlmw_002_short")
    blinks = eyedata.pupil.blinks_detect(eyes="left").get_blinks("left", "pupil")["left_pupil"]

    pp.view(eyedata, variables=["pupil"], highlight=blinks)

.. image:: ../images/screenshot_viewer_highlight.png
   :alt: Viewer showing pupil data with blinks highlighted in light blue
   :width: 100%

To use another color or to highlight different intervals in each subplot:

.. code-block:: python

    # same intervals in all subplots, in orange
    pp.view(eyedata, highlight=blinks, highlight_color="orange")

    # or per subplot
    pp.view(eyedata, highlight={"pupil": blinks})

    # the blinks of all eyes and variables, as returned by get_blinks()
    d = eyedata.pupil.blinks_detect()
    pp.view(d, highlight=d.get_blinks())

``highlight`` is either a single :class:`Intervals` object (shown in all subplots) or a dict mapping subplot keys to :class:`Intervals`. The keys are ``'pupil'``, ``'x'``, ``'y'`` and ``'extra_<label>'`` for ``extra_plots`` (EyeData), or the plot labels (arrays); keys like ``'left_pupil'`` (as from :meth:`~EyeData.get_blinks`) go to the subplot of the variable, with the intervals of both eyes together. Keys that match no subplot are ignored with a warning. Intervals in time units are converted to the unit of the time axis, sample-index Intervals are placed using the time vector.


Interactive Selection
---------------------

The viewer supports interactive region selection:

1. Press ``S`` to enter selection mode
2. Click and drag to select a region
3. Double-click a region to add a note
4. Press ``D`` or ``Backspace`` to remove the region under the mouse (or else the last selection)
5. When you close the viewer, selected regions are returned as :class:`Intervals` objects

.. code-block:: python

    import pypillometry as pp

    eyedata = pp.get_example_data("rlmw_002_short")
    
    # View data and select regions
    selections = pp.view(eyedata, variables=['pupil'])
    
    # selections is a dict of Intervals if any regions were selected
    if selections:
        print(selections)

The returned dict has the same keys as ``highlight`` (``'pupil'``, ``'x'``, ``'y'``, ``'extra_<label>'`` or the plot labels for arrays). The Intervals are in the unit of the time axis (seconds by default); for raw arrays without ``time`` they are sample indices (``units="samples"``). If no region was selected, :func:`view` returns ``None``.


API reference
-------------

All parameters are documented in the API reference: :func:`view`.

