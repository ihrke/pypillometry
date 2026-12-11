from loguru import logger
from .history import keephistory
from .namespace import Namespace
from .pipes import step
from .eyedatadict import _without_layer
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .eyedata import EyeData


class GazeNamespace(Namespace["EyeData"]):
    """
    Methods for gaze data, accessed as ``d.gaze`` (e.g.,
    ``d.gaze.mask_offscreen()``).

    The methods need gaze data (x and y) and raise a ValueError if there is
    none. The transforming methods return the data object (see
    :class:`~pypillometry.eyedata.namespace.Namespace`).
    """

    _name = "gaze"

    # =========================================================================
    # Methods
    # =========================================================================

    @step
    @keephistory
    def mask_divergences(self, threshold: float = .99, thr_type: str = "percentile",
                           variables: str|list = ["x", "y"], margin=0,
                           store_as: str|None = None,
                           ignore_existing_mask: bool = True, inplace=None) -> "EyeData":
        """
        Calculate Euclidean distance between left and right eye coordinates and detect divergences.
        
        This method computes the distance between corresponding (x,y) coordinates in the left
        and right eyes. Points where the distance exceeds a threshold are detected as divergences
        and masked: they replace the
        ``"divergence"`` layer of `variables` (default x and y) of both eyes
        (so running the method
        again with another threshold gives the same result as running it
        once; ``clear_layer("divergence")`` removes them). Read the
        divergences with ``get_layer_intervals("divergence")``. Samples
        where the distance is unknown (NaN) are not masked. It is a special
        case of :meth:`~pypillometry.EyeData.mask_signal`, which notes the
        threshold that was used in the history.
        
        Parameters
        ----------
        threshold : float, default=.99
            If thr_type is "percentile": percentile value (0-1) for threshold calculation.
            If thr_type is "pixel": maximum allowed distance in pixels.
        thr_type : str, default="percentile"
            Type of threshold to apply:

            - "percentile": threshold is calculated as the given percentile of the distance distribution
            - "pixel": threshold is the maximum allowed distance in pixels
        variables : str or list, default=["x", "y"]
            variables of both eyes to mask; e.g. ``["x", "y", "pupil"]`` to
            mask the pupil as well (divergent gaze often comes with a
            distorted pupil image)
        margin : float, str, Quantity or tuple, default=0
            time added before and after each divergence (plain numbers in
            ms; a tuple ``(before, after)`` for different margins)
        store_as : str or None, default=None
            Name of the channel in ``d.aux`` to store the distance in; if
            None, it is not stored. A name without ``_`` gets the prefix
            ``gaze_`` (e.g., ``"divergence"``: ``gaze_divergence``). The
            distance is NaN where one of the coordinates is NaN, or, with
            ``ignore_existing_mask=False``, unusable.
        ignore_existing_mask : bool, default=True
            If True (default), check all data points including those already masked (e.g., from blinks).
            If False, only check the data points that are usable under the
            default mask policy for divergences (the divergence layer itself
            does not count).
        inplace : bool or None
            If True, make change in-place and return the object.
            If False, make and return copy before making changes.
            If None, use the object-level setting.
        
        Returns
        -------
        :class:`~pypillometry.EyeData`
            the object with the divergences masked (`self` or a copy,
            depending on `inplace`)
        
        Raises
        ------
        ValueError
            If both left and right eye data are not available.
            If thr_type is not "percentile" or "pixel".
            If thr_type is "pixel" and the gaze is not in pixels
            (``info["gaze_units"]``).
        
        Examples
        --------
        >>> import pypillometry as pp
        >>> d = pp.get_example_data("rlmw_002_short")
        >>> # Mask divergences at 99th percentile
        >>> d = d.gaze.mask_divergences(threshold=0.99, thr_type="percentile")

        >>> # The detected divergences (in ms)
        >>> divergences = d.get_layer_intervals("divergence", "left", "x", units="ms")
        >>> list(divergences)
        ['left_x']

        >>> # Mask divergences beyond 100 pixels, store the distance
        >>> d = d.gaze.mask_divergences(threshold=100, thr_type="pixel", store_as="divergence")
        >>> "gaze_divergence" in d.aux
        True

        >>> # Only check non-masked data points
        >>> d = d.gaze.mask_divergences(ignore_existing_mask=False)

        >>> # Mask the pupil as well, 50 ms before and after each divergence
        >>> d = d.gaze.mask_divergences(variables=["x", "y", "pupil"], margin=50)
        """
        self._d._require("x", "y")
        obj = self._d._get_inplace(inplace)
        
        # Check that both eyes are available
        if 'left' not in obj.eyes or 'right' not in obj.eyes:
            raise ValueError(
                "Both left and right eye data are required for gaze.mask_divergences. "
                f"Available eyes: {obj.eyes}"
            )
        
        # Validate thr_type
        if thr_type not in ["percentile", "pixel"]:
            raise ValueError(
                f"thr_type must be 'percentile' or 'pixel', got '{thr_type}'"
            )
        if thr_type == "pixel":
            obj._require_gaze_pixels("thr_type='pixel'")
        if thr_type == "percentile" and not 0 <= threshold <= 1:
            raise ValueError(
                f"For thr_type='percentile', threshold must be between 0 and 1, got {threshold}"
            )
        
        # Euclidean distance between the eyes; with ignore_existing_mask=False
        # NaN where one of the coordinates is unusable (without the divergence
        # layer, which is replaced), so that both eyes get the same mask
        keys = ("left_x", "left_y", "right_x", "right_y")
        lx, ly, rx, ry = (np.asarray(obj.data[k], dtype=float) for k in keys)
        dist = np.sqrt((lx - rx)**2 + (ly - ry)**2)
        if not ignore_existing_mask:
            policy = _without_layer("default", "divergence")
            unusable = np.logical_or.reduce([obj.data.get_policy_mask(k, policy) for k in keys])
            dist[unusable] = np.nan
        if store_as is not None and "_" not in store_as:
            store_as = f"gaze_{store_as}"
        return obj.mask_signal(dist, upper=threshold, percentile=(thr_type == "percentile"),
                               eyes=["left", "right"], variables=variables, margin=margin,
                               layer="divergence", store_as=store_as, inplace=True)
    
    @step
    @keephistory
    def mask_offscreen(self, eyes: str|list = [], variables: str|list = ["x", "y"],
                             margin=0, ignore_existing_mask: bool = False,
                             inplace=None) -> "EyeData":
        """
        Detect and mask gaze coordinates that fall outside the screen boundaries.
        
        This method identifies points where the (x,y) coordinates fall outside the 
        defined screen limits. These points are masked:
        they replace the ``"offscreen"`` layer of `variables` (default x and
        y) of the checked eyes (so running the method again with other screen limits gives the same
        result as running it once; ``clear_layer("offscreen")`` removes
        them). Read the off-screen periods with
        ``get_layer_intervals("offscreen")``.
        
        Parameters
        ----------
        eyes : str or list, default=[]
            Eye(s) to check for offscreen coordinates. If empty, checks all available eyes
            that have x and y data.
            Can be a single eye name (e.g., "left") or a list (e.g., ["left", "right"]).
        variables : str or list, default=["x", "y"]
            variables of the checked eyes to mask. Off-screen is a statement
            about the gaze, and the pupil can still be fine (e.g., with
            :meth:`~pypillometry.eyedata.pupil.PupilNamespace.correct_foreshortening`);
            ``["x", "y", "pupil"]`` masks the pupil as well (e.g., against
            eyelids or tracking glitches at the edge of the screen).
        margin : float, str, Quantity or tuple, default=0
            time added before and after each off-screen period (plain
            numbers in ms; a tuple ``(before, after)`` for different margins)
        ignore_existing_mask : bool, default=False
            If False (default), only check the data points that are usable
            under the default mask policy for offscreen coordinates (the
            offscreen layer itself does not count).
            If True, check all data points including those already masked (e.g., from blinks).
        inplace : bool or None
            If True, make change in-place and return the object.
            If False, make and return copy before making changes.
            If None, use the object-level setting.
        
        Returns
        -------
        :class:`~pypillometry.EyeData`
            the object with the off-screen samples masked (`self` or a copy,
            depending on `inplace`)
        
        Examples
        --------
        >>> import pypillometry as pp
        >>> d = pp.get_example_data("rlmw_002_short")  # has a setup
        >>> # Mask offscreen coordinates for all eyes
        >>> d = d.gaze.mask_offscreen()

        >>> # The detected off-screen periods (in ms)
        >>> offscreen = d.get_layer_intervals("offscreen", variables="x", units="ms")
        >>> list(offscreen)
        ['left_x', 'right_x']

        >>> # Mask offscreen coordinates for left eye only
        >>> d = d.gaze.mask_offscreen(eyes="left")

        >>> # Check all data including already masked points (e.g., during blinks)
        >>> d = d.gaze.mask_offscreen(ignore_existing_mask=True)

        >>> # Mask the pupil as well, 100 ms before and after
        >>> d = d.gaze.mask_offscreen(variables=["x", "y", "pupil"], margin=100)
        """
        self._d._require("x", "y")
        obj = self._d._get_inplace(inplace)
        
        # Require experimental_setup for screen limits
        if obj.experimental_setup is None:
            raise ValueError(
                "Cannot mask offscreen coords: experimental_setup not set. "
                "Use set_experimental_setup() to configure it."
            )
        obj._require_gaze_pixels("mask_offscreen() (screen limits in pixels)")
        
        # Get eyes to check, and the variables to mask
        eyes_list = obj._eyes_with(eyes, ["x", "y"])
        targets = obj.data.select(eyes_list, variables)
        from .eyedata import _dilate_mask
        before, after = obj._margin_samples(margin)
        
        # Get screen limits from experimental_setup
        xlim = obj.experimental_setup.screen_xlim
        ylim = obj.experimental_setup.screen_ylim
        
        # Check each eye
        for eye in eyes_list:
            vx = f"{eye}_x"
            vy = f"{eye}_y"
            
            # Get coordinates
            if ignore_existing_mask:
                # Use raw data, ignoring existing masks
                x = obj.data[vx]
                y = obj.data[vy]
            else:
                # unusable samples (default mask policy), without the
                # offscreen layer (it is replaced)
                policy = _without_layer("default", "offscreen")
                x = np.ma.masked_array(obj.data[vx], obj.data.get_policy_mask(vx, policy))
                y = np.ma.masked_array(obj.data[vy], obj.data.get_policy_mask(vy, policy))

            # Check all points including already masked ones
            offscreen_mask = (
                (x < xlim[0]) | 
                (x > xlim[1]) | 
                (y < ylim[0]) | 
                (y > ylim[1])
            )
            
            # Convert masked array to regular boolean array if needed
            if isinstance(offscreen_mask, np.ma.MaskedArray):
                offscreen_mask = offscreen_mask.filled(False)
            logger.debug(f"Detected {offscreen_mask.sum()} offscreen samples for {eye} eye")
            offscreen_mask = _dilate_mask(np.asarray(offscreen_mask, dtype=bool),
                                          before, after)

            # replace the offscreen layer of the variables
            for e, var in targets:
                if e == eye:
                    obj.data.set_layer(f"{eye}_{var}", "offscreen", offscreen_mask,
                                       replace=True)
        return obj
