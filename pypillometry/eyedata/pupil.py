"""
pupil.py
========

Methods of :class:`~pypillometry.EyeData` for pupil data.
"""

import warnings
from collections import Counter
from typing import TYPE_CHECKING, Optional, Tuple, Union
from dataclasses import replace
from .history import keephistory
from .namespace import Namespace
from .eyedatadict import ALL_LAYERS, MaskPolicy, _without_layer
from .pipes import step
#from .. import convenience
from ..signal import baseline
from ..signal import preproc
from ..signal import pupil
from ..signal import transplant
from ..signal import autotune
from ..signal.pupil import _bridge_gaps
#from .. import io
from ..intervals import Intervals
from ..units import parse_distance, parse_angle
from .foreshortening_calibration import (
    ForeshorteningCalibration,
    _determine_knots,
    _create_bspline_basis,
    _objective_function,
    _objective_gradient,
    _split_params
)
from ..signal.baseline import butter_lowpass_filter, downsample

from loguru import logger
import numpy as np

if TYPE_CHECKING:
    from .eyedata import EyeData
    from ..signal.spectral import Spectrum
    from ..signal.blinkkink import KinkCheck


#: default mask policy of ``blinks_detect_partial()``: all layers but its own and
#: the transients (the fall and the rise of a partial blink are transients, too)
_PARTIAL_POLICY = MaskPolicy(ALL_LAYERS, exclude=("partial_blink", "transient"))

#: parameters of the methods of ``blinks_interpolate()`` and their defaults
_INTERP_DEFAULTS = {
    "mahot": dict(winsize=30, rate_onset="2sd", rate_offset="2sd", margin=(10, 30),
                  interp_type="cubic", max_duration=2000, level=None),
    "kalman": dict(optimize=False, margin=None),
}
#: start of the margin of the Kalman method in blinks_optimize_parameters() (ms)
_KALMAN_MARGIN_START = (50, 150)


#: minimal size (samples) of the Savitzky-Golay window of the velocity
_MIN_VELOCITY_WINDOW = 5


def _velocity_window(d, winsize) -> int:
    """
    Size in samples of the Savitzky-Golay window of the velocity (blink
    detection and interpolation): `winsize` (ms, or with units) rounded to
    the nearest odd number of samples, at least 5 (at low sampling rates, a
    window of a few ms would be one or two samples and give a raw,
    noisy derivative).
    """
    from ..units import parse_time
    x = float(parse_time(winsize, to="samples", default="ms", fs=d.fs))
    return max(_MIN_VELOCITY_WINDOW, int(2 * np.floor((x - 1) / 2 + 0.5) + 1))


def _confirmed_by(blinks, candidates, tolerance, min_overlap=0.5) -> list:
    """
    The `candidates` of one eye (n x 4 from
    :func:`~pypillometry.signal.preproc.detect_blinks`: first/last missing
    sample, first/last sample with the flanks) that the `blinks` of the
    other eye make blinks: at least `min_overlap` of a candidate (from its
    first to its last missing sample) lies in a blink of the other eye,
    extended by `tolerance` samples on both sides. Returns their extents
    ``(first, last)`` (with their own flanks).
    """
    out = set()
    cands = np.asarray(candidates, dtype=int).reshape(-1, 4).tolist()
    for on, off in np.asarray(blinks, dtype=int).reshape(-1, 2).tolist():
        lo, hi = on - tolerance, off + tolerance
        for s, e, first, last in cands:
            overlap = min(e, hi) - max(s, lo) + 1
            if overlap >= min_overlap * (e - s + 1):
                out.add((first, last))
    return sorted(out)


def _blink_pairs(a, b, tolerance) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Blinks of two eyes that belong together: `a` and `b` (n x 2,
    end-exclusive, sorted, not overlapping within an eye) are linked if they
    overlap or are at most `tolerance` samples apart; linked blinks form a
    group (e.g. one blink of `a` with two of `b`). Returns one tuple
    ``(indices in a, indices in b)`` per group, including the blinks of
    only one eye (the other array empty), in the order of time.
    """
    a = np.asarray(a, dtype=int).reshape(-1, 2)
    b = np.asarray(b, dtype=int).reshape(-1, 2)
    na = len(a)
    parent = list(range(na + len(b)))

    def find(i) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (s, e) in enumerate(a):
        # blinks of b that end after s - tolerance and start before e + tolerance
        lo = np.searchsorted(b[:, 1], s - tolerance, side="left")
        hi = np.searchsorted(b[:, 0], e + tolerance, side="right")
        for j in range(lo, hi):
            parent[find(na + j)] = find(i)
    groups = {}
    for i in range(len(parent)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        m = np.array(members)
        out.append((m[m < na], m[m >= na] - na))
    start = [min([a[i, 0] for i in ia] + [b[j, 0] for j in ib]) for ia, ib in out]
    return [out[k] for k in np.argsort(start, kind="stable")]


def _sample_noise(raw) -> float:
    """Standard deviation of the noise of a sample of `raw` (NaN: missing):
    the robust standard deviation (1.4826 MAD) of the differences of
    successive samples, divided by sqrt(2)."""
    d = np.diff(raw)
    d = d[np.isfinite(d)]
    return 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2) \
        if d.size else 0.0


def _excess_settings(d, smooth, scales) -> tuple[int, int, int]:
    """`smooth` and the two `scales` of the excess test in samples (at
    least 1)."""
    lo, hi = scales
    smooth, lo, hi = (max(1, d._samples(v, rounding="nearest")) for v in (smooth, lo, hi))
    return smooth, lo, hi


def _interp_params(method, kwargs) -> dict:
    """Parameters of `method` (defaults updated by `kwargs`) for
    ``blinks_interpolate()``. Parameters of other methods are ignored with a
    warning; unknown parameters raise a TypeError."""
    if method not in _INTERP_DEFAULTS:
        raise ValueError(f"unknown method {method!r} for blinks_interpolate(); "
                         f"use one of {', '.join(map(repr, _INTERP_DEFAULTS))}")
    pars = dict(_INTERP_DEFAULTS[method])
    for name, value in kwargs.items():
        if name in pars:
            pars[name] = value
            continue
        users = [m for m, d in _INTERP_DEFAULTS.items() if name in d]
        if not users:
            raise TypeError(f"blinks_interpolate() got an unexpected keyword argument {name!r}")
        logger.warning(f"{name!r} is only used by method={users[0]!r} of "
                       f"blinks_interpolate(), not by {method!r}; ignored")
    return pars

def _spread_pick(items, m, rng) -> tuple[list, list]:
    """`m` of the `items` (in the order of time), spread over them: one at a
    random place in each of `m` equal parts; returns them and the others"""
    m = min(m, len(items))
    if m == 0:
        return [], list(items)
    pick = ((np.arange(m) + rng.random(m)) * len(items) / m).astype(int)
    chosen = set(pick.tolist())
    return ([items[i] for i in pick],
            [x for i, x in enumerate(items) if i not in chosen])


class PupilNamespace(Namespace["EyeData"]):
    """
    Methods for pupil data, accessed as ``d.pupil`` (e.g.,
    ``d.pupil.blinks_detect()``).

    The methods need pupil data and raise a ValueError if there is none.
    The transforming methods return the data object (see
    :class:`~pypillometry.eyedata.namespace.Namespace`).
    """

    _name = "pupil"

    @step
    @keephistory
    def lowpass_filter(self,  cutoff: float, order: int=2, eyes=[], policy="default",
                             inplace=None) -> "EyeData":
        """
        Lowpass-filter pupil signal using a Butterworth-filter.
        
        Only the usable samples under the mask `policy` are filtered
        (by default, interpolated samples are used; see
        :meth:`~pypillometry.EyeData.mask`). The unusable samples
        (masked or NaN) are bridged linearly for the filter
        (see :func:`~pypillometry.signal.pupil.lowpass_filter_iterative`),
        so their stored values (e.g., zeros in blinks) do not enter the
        filter; they keep their values. The filtered samples replace the
        pupil data; the mask layers are kept.
    
        Parameters
        ----------
        cutoff : float
            lowpass-filter cutoff frequency in Hz
        order : int
            filter order
        eyes : list
            list of eyes to filter; if empty, all available eyes are filtered
        policy : str, MaskPolicy or list of str
            mask policy that decides which samples are usable (see
            :meth:`~pypillometry.EyeData.mask`); default ``"default"``
        inplace : bool or None
            if `True`, make change in-place and return the object
            if `False`, make and return copy before making changes           
            if `None`, use the object-level setting         

        Returns
        -------
        EyeData
            the object with the filtered pupil data
        """
        from ..signal.pupil import lowpass_filter_iterative
        
        self._d._require("pupil")
        obj = self._d._get_inplace(inplace)
        eyes=self._d._eyes_with(eyes, "pupil")

        for eye in eyes:
            x = obj.get_values(eye, "pupil", policy)  # NaN: unusable
            usable = ~np.isnan(x)
            out = obj.data[eye, "pupil"].copy()
            out[usable] = lowpass_filter_iterative(x, cutoff, obj.fs, order)[usable]
            obj.data.set_with_mask(f"{eye}_pupil", out, preserve_mask=True)
        return obj

    @step
    @keephistory
    def smooth_window(self, eyes=[], window: str="hanning", winsize: float=11,
                            policy="default", inplace=None) -> "EyeData":
        """
        Apply smoothing of the signal using a moving window.
        See :func:`~pypillometry.signal.preproc.smooth_window`.

        Only the usable samples under the mask `policy` are smoothed; the
        unusable samples (masked or NaN) are bridged linearly for the
        smoothing and keep their stored values (as in
        :meth:`lowpass_filter`). The mask layers are kept.
        
        Parameters
        ----------
        eyes : list
            list of eyes to smooth; if empty, all available eyes are smoothed
        window : str
            (the type of window from 'flat', 'hanning', 'hamming', 'bartlett', 'blackman'); 
            flat window will produce a moving average smoothing.
        winsize : float, str or Quantity
            the length of the window in ms (or with units, e.g. ``"20 ms"``)
        policy : str, MaskPolicy or list of str
            mask policy that decides which samples are usable (see
            :meth:`~pypillometry.EyeData.mask`); default ``"default"``
        inplace : bool or None
            if `True`, make change in-place and return the object
            if `False`, make and return copy before making changes                            
            if `None`, use the object-level setting

        Returns
        -------
        EyeData
            the object with the smoothed pupil data
        """
        self._d._require("pupil")
        obj = self._d._get_inplace(inplace)
        eyes=self._d._eyes_with(eyes, "pupil")

        # convert winsize to index based on sampling rate
        winsize_ix=self._d._samples(winsize, rounding="up")

        # process requested eyes
        for eye in eyes:
            x = obj.get_values(eye, "pupil", policy)  # NaN: unusable
            usable = ~np.isnan(x)
            if not usable.any():
                continue
            out = obj.data[eye, "pupil"].copy()
            smoothed = preproc.smooth_window(_bridge_gaps(x), winsize_ix, window)
            out[usable] = smoothed[usable]
            obj.data.set_with_mask(f"{eye}_pupil", out, preserve_mask=True)

        return obj

    @step
    @keephistory
    def merge_eyes(self, method: str = "local_offset", 
                         lowpass_cutoff: float = 0.2,
                         max_iter: int = 10,
                         keep_eyes: bool = True, 
                         policy="default",
                         name: str = "mean",
                         inplace: bool | None = None) -> "EyeData":
        """
        Merge pupil data from both eyes into a new eye (default ``"mean"``).
        
        This method combines left and right pupil signals, handling missing data
        (masked values) intelligently. Where both eyes are valid, the signals are
        averaged to reduce noise. Where only one eye is valid, that eye's data is
        used (with offset correction if applicable). Valid samples are the
        usable samples under the mask `policy` (see
        :meth:`~pypillometry.EyeData.mask`), where recorded samples
        come first: an interpolated sample of one eye is used only if the
        other eye has no recorded sample there. The merged pupil gets the
        layers that are set in all eyes that went into a sample (e.g.,
        ``"interpolated"`` where both were interpolated, ``"blink"`` where
        both eyes are masked by a blink); masked samples without such a
        common layer get the ``"user"`` layer.
        
        Parameters
        ----------
        method : str, optional
            Method for merging the two eyes. Options:
            
            - "local_offset" (default): Compute a slowly-varying offset between eyes
              using lowpass filtering. This handles drift over the session. The right
              eye is shifted to match the left eye's level before merging.
            - "offset": Use a single global offset (mean difference) computed over
              the entire signal where both eyes are valid.
            - "both_available": Only use data where both eyes are valid (take mean).
              Timepoints where only one eye is valid remain masked.
            
            # TODO: Implement "signal_quality" method that weights eyes by their
            # local signal quality (SNR), giving more weight to the cleaner eye.
            
        lowpass_cutoff : float, optional
            Cutoff frequency (Hz) for the lowpass filter used in "local_offset" method.
            Lower values produce a more stable offset that only tracks very slow drift.
            Default is 0.2 Hz (~5 second time constant).
        max_iter : int, optional
            Maximum iterations for iterative lowpass filtering in "local_offset" method.
            Default is 10.
        keep_eyes : bool, optional
            If True (default), keep the original left/right pupil data.
            If False, remove the original left/right pupil data after merging
            (gaze data are kept).
        policy : str, MaskPolicy or list of str
            mask policy that decides which samples are valid (see
            :meth:`~pypillometry.EyeData.mask`); default ``"default"``
        name : str, optional
            name of the new eye (default ``"mean"``, as in
            :meth:`~pypillometry.EyeData.merge_eyes`); the merged
            pupil is stored as ``"<name>_pupil"``
        inplace : bool or None, optional
            If True, modify in-place. If False, return a copy.
            If None, use the object's default setting.
            
        Returns
        -------
        EyeData
            The object with merged pupil data stored as "mean_pupil".
            
        Raises
        ------
        ValueError
            If only one eye is available (nothing to merge).
            If an unknown method is specified.
            
        Notes
        -----
        The merged signal is stored as "mean_pupil" (with the default `name`)
        and can be accessed via `data["mean", "pupil"]` or `data["mean_pupil"]`.
        
        The mask for the merged signal reflects which timepoints have valid data:
        - For "local_offset" and "offset": masked only where BOTH eyes are masked
        - For "both_available": masked where EITHER eye is masked
        Masked samples still hold the merged stored values (e.g., interpolated
        blinks), computed as for valid samples (NaN only if both eyes are NaN).
        
        The "local_offset" method is recommended for most use cases as it:
        1. Uses all available data (doesn't discard single-eye timepoints)
        2. Handles session-long drift in the inter-ocular difference
        3. Produces smooth transitions at boundaries between single/both-eye regions
        
        Examples
        --------
        >>> import pypillometry as pp
        >>> d = pp.get_example_data("rlmw_002_short")
        >>> # Default: local offset correction
        >>> d1 = d.pupil.merge_eyes(inplace=False)
        >>> merged = d1["mean", "pupil"]

        >>> # Use global offset (simpler, assumes no drift)
        >>> d2 = d.pupil.merge_eyes(method="offset", inplace=False)

        >>> # Only use timepoints where both eyes are valid
        >>> d3 = d.pupil.merge_eyes(method="both_available", inplace=False)

        >>> # Remove the original pupil data after merging (gaze is kept)
        >>> d4 = d.pupil.merge_eyes(keep_eyes=False, inplace=False)
        >>> list(d4.data.keys())
        ['left_x', 'left_y', 'right_x', 'right_y', 'mean_pupil']
        
        See Also
        --------
        merge_eyes : Generic merge method in EyeData (masks if all eyes invalid)
        pypillometry.signal.pupil.pupil_eye_offset : Compute local offset between eyes
        """
        self._d._require("pupil")
        obj = self._d._get_inplace(inplace)
        
        # Check that we have both eyes
        available_eyes = obj.data.get_available_eyes(variable="pupil")
        if len(available_eyes) < 2:
            raise ValueError(f"Need both eyes to merge, but only have: {available_eyes}")
        
        if "left" not in available_eyes or "right" not in available_eyes:
            raise ValueError(f"Need 'left' and 'right' eyes, but have: {available_eyes}")
        
        valid_methods = ["local_offset", "offset", "both_available"]
        if method not in valid_methods:
            raise ValueError(f"Unknown method '{method}'. Must be one of: {valid_methods}")

        # get data and mask from object
        left_data = obj.data["left_pupil"]
        right_data = obj.data["right_pupil"]
        keys = ["left_pupil", "right_pupil"]
        if method == "both_available":
            # both eyes must be usable (recorded or not)
            used = np.stack([~obj.data.get_policy_mask(k, policy) for k in keys])
        else:
            used = obj.data._merge_usage(keys, policy)
        left_mask, right_mask = ~used[0], ~used[1]
        
        # Determine valid regions
        both_valid = ~left_mask & ~right_mask
        only_left = ~left_mask & right_mask
        only_right = left_mask & ~right_mask
        neither_valid = left_mask & right_mask
        
        n_both = np.sum(both_valid)
        n_left_only = np.sum(only_left)
        n_right_only = np.sum(only_right)
        n_neither = np.sum(neither_valid)
        
        logger.debug(f"Merge regions: both={n_both}, left_only={n_left_only}, "
                    f"right_only={n_right_only}, neither={n_neither}")
        
        # Initialize merged array
        merged = np.full(len(left_data), np.nan)
        merged_mask = np.ones(len(left_data), dtype=int)
        
        if method == "both_available":
            # Only use timepoints where both eyes are valid
            merged[both_valid] = (left_data[both_valid] + right_data[both_valid]) / 2
            merged_mask[both_valid] = 0
            
        elif method == "offset":
            # Compute global offset where both valid
            if n_both == 0:
                logger.warning("No timepoints with both eyes valid. Using zero offset.")
                offset = 0.0
            else:
                offset = np.mean(left_data[both_valid] - right_data[both_valid])
            
            logger.debug(f"Global offset (left - right): {offset:.2f}")
            
            # Merge: use true midpoint where both valid
            # Where only one eye: shift it to midpoint level (half the offset)
            merged[both_valid] = (left_data[both_valid] + right_data[both_valid]) / 2
            merged[only_left] = left_data[only_left] - offset / 2  # shift down to midpoint
            merged[only_right] = right_data[only_right] + offset / 2  # shift up to midpoint
            merged_mask[~neither_valid] = 0
            
        elif method == "local_offset":
            # Compute local (time-varying) offset
            offset = pupil.pupil_eye_offset(
                left_data, right_data, obj.fs,
                left_mask=left_mask, right_mask=right_mask,
                lowpass_cutoff=lowpass_cutoff, max_iter=max_iter
            )
            
            # Merge: use true midpoint where both valid
            # Where only one eye: shift it to midpoint level (half the offset)
            merged[both_valid] = (left_data[both_valid] + right_data[both_valid]) / 2
            merged[only_left] = left_data[only_left] - offset[only_left] / 2  # shift down to midpoint
            merged[only_right] = right_data[only_right] + offset[only_right] / 2  # shift up to midpoint
            merged_mask[~neither_valid] = 0
        
        # Where the result is masked, keep the merged stored values (e.g.,
        # interpolated blinks) instead of NaN
        offset = 0.0 if method == "both_available" else offset
        left_shifted = left_data - np.broadcast_to(offset, left_data.shape) / 2
        right_shifted = right_data + np.broadcast_to(offset, right_data.shape) / 2
        lfin, rfin = np.isfinite(left_data), np.isfinite(right_data)
        fill = np.where(lfin & rfin, (left_data + right_data) / 2,
                        np.where(lfin, left_shifted, right_shifted))
        masked = merged_mask.astype(bool)
        merged[masked] = fill[masked]
        
        # Store merged data with the layers the used eyes have in common
        obj.data._store_merged(f"{name}_pupil", merged, keys, used, masked, policy)
        
        # Optionally remove original eye data
        if not keep_eyes:
            for key in keys:
                if key != f"{name}_pupil":   # not replaced by the merged data
                    del obj.data[key]
            logger.debug("Removed original left/right pupil data")
        
        return obj

    def _rates_ms(self, eye, winsize, rate_onset, rate_offset,
                  level=None) -> tuple[float, float]:
        """
        The rates of the interpolation of `eye` in pupil units per ms
        (positive; relative ones, ``"<k>sd"`` or ``"<p>%/ms"``, converted for
        these data; for ``"%/ms"``, the median of the local values), e.g. as
        the start of a search or of tweaking.
        """
        d = self._d
        x = np.asarray(d.data[eye, "pupil"], dtype=float)
        w, key = _velocity_window(d, winsize), f"{eye}_pupil"
        per_sample = [float(np.median(self._rate_per_sample(key, x, w, r, n, level)))
                      for r, n in ((rate_onset, "rate_onset"), (rate_offset, "rate_offset"))]
        return per_sample[0] * d.fs / 1000.0, per_sample[1] * d.fs / 1000.0

    def _level_settings(self, level) -> dict:
        """The settings of the local level (see
        :meth:`~pypillometry.EyeData.local_level`): the defaults, updated by
        `level` (a dict with ``scales``, ``min_coverage``, ``max_dev``)."""
        out = dict(scales=tuple(self._d.LOCAL_LEVEL_SCALES), min_coverage=0.5, max_dev=0.2)
        if level is None:
            return out
        if not isinstance(level, dict) or set(level) - set(out):
            raise ValueError(f"level={level!r}: give a dict with some of "
                             "'scales', 'min_coverage', 'max_dev' (see EyeData.local_level)")
        out.update(level)
        out["scales"] = tuple(out["scales"])
        return out

    def _pupil_size(self, key, pupil_data, level=None) -> np.ndarray:
        """The local pupil size of `key` at each sample, in the units of the
        data (for rates in %/ms): the local level (see
        :meth:`~pypillometry.EyeData.local_level`; settings `level`) of the
        unscaled data if they were scaled with
        :meth:`~pypillometry.EyeData.scale`. It is kept for the same
        `pupil_data` and settings (the rates of one call)."""
        settings = self._level_settings(level)
        cached = getattr(self, "_size_cache", None)
        if cached is not None and cached[0] == (key, settings) and cached[1] is pupil_data:
            return cached[2]
        from ..signal.preproc import local_level
        x = np.asarray(pupil_data, dtype=float)
        usable = np.isfinite(x) & (x != 0)
        d = self._d
        scale, center = d._unscale_params(key)
        raw = x * scale + center                       # the level is relative: unscaled
        med = float(np.median(raw[usable])) if usable.any() else np.nan
        lev, _ = local_level(raw, [int(d._samples(w)) for w in settings["scales"]], usable,
                             settings["min_coverage"], settings["max_dev"])
        size = lev / scale                             # in the units of the data
        if not np.isfinite(med) or med <= 0 or not (np.isfinite(size) & (size > 0)).all():
            raise ValueError(f"{key}: a rate in %/ms needs the pupil size, but the median "
                             f"is {med:.3g} (e.g., baseline-corrected data); give the rate "
                             "in sd or in units of the data per ms")
        self._size_cache = ((key, settings), pupil_data, size)
        return size

    def _rate_per_sample(self, key, pupil_data, winsize_ix, value, name, level=None,
                         level_data=None) -> float | np.ndarray:
        """A rate (speed of a change of the pupil) per sample (positive):

        - ``"<k>sd"``: k times the robust standard deviation (1.4826 MAD) of
          the velocity of the recording
        - ``"<p>%/ms"``: p percent of the local pupil size per millisecond
          (of the unscaled pupil if the data were scaled); one value per
          sample
        - a number: units of the data per millisecond

        `level` are the settings of the local level (see
        :meth:`_level_settings`), `level_data` the data it is computed from
        (default `pupil_data`; NaN: not used).
        """
        per_ms = 1000.0 / self._d.fs
        if isinstance(value, str):
            text = value.strip().lower().replace(" ", "")
            try:
                if text.endswith("%/ms"):
                    if key is None:
                        raise ValueError(f"{name}={value!r}: %/ms is not possible here")
                    pct = abs(float(text[:-4]))
                    src = pupil_data if level_data is None else level_data
                    rate = pct / 100 * self._pupil_size(key, src, level) * per_ms
                    logger.debug(f"{name} {pct:g}%/ms -> {np.median(rate):.4g}/sample "
                                 "(median of the local values)")
                    return rate
                if text.endswith("sd"):
                    k = abs(float(text[:-2]))
                    invalid = np.isnan(pupil_data) | (pupil_data == 0)
                    valid = np.flatnonzero(~invalid)
                    filled = np.interp(np.arange(len(pupil_data)), valid, pupil_data[valid]) \
                        if valid.size else np.asarray(pupil_data, dtype=float)
                    vel = preproc.velocity_savgol(filled, winsize_ix, polyorder=2,
                                                  direction="center")[~invalid]
                    rsd = 1.4826 * np.median(np.abs(vel - np.median(vel))) if vel.size else np.nan
                    logger.debug(f"{name} {k:g} robust SD ({rsd:.4g}/sample) -> "
                                 f"{k * rsd:.4g}/sample")
                    return float(k * rsd)
            except ValueError as e:
                if "%/ms" in str(e) or "pupil size" in str(e) or "level=" in str(e):
                    raise
            raise ValueError(f"{name}={value!r}: give a number (units of the data per ms), "
                             "a percentage of the pupil size per ms (e.g. '0.3%/ms') or a "
                             "multiple of the robust SD of the velocity (e.g. '8sd')")
        return abs(float(value)) * per_ms

    def _convert_velocity_thresholds(self, pupil_data, winsize_ix, rate_onset, rate_offset,
                                     names=("rate_onset", "rate_offset"), key=None,
                                     level=None) -> tuple[float, float]:
        """
        The two rates `rate_onset` (as a negative number: a fall) and
        `rate_offset` (positive: a rise) per sample; see
        :meth:`_rate_per_sample` for the forms (``"%/ms"`` needs the channel
        `key`).
        """
        return (-self._rate_per_sample(key, pupil_data, winsize_ix, rate_onset, names[0],
                                       level),
                self._rate_per_sample(key, pupil_data, winsize_ix, rate_offset, names[1],
                                      level))

    @step
    @keephistory
    def blinks_detect(self, eyes=[], min_duration:float=20, max_duration: float=2000,
                      require: str="either", flank_rate=None, method: str="excess",
                      z: float=4, scales=(10, 300), smooth: float=5,
                      flank_rate_min="2sd", flank_min_duration: float=10.0,
                      max_gap: float=5, winsize: float=45, margin=0, level=None,
                      policy="strict", max_fragment: float=100, max_fragment_dev: float=0.4,
                      binocular=True, binocular_tolerance: float=50,
                      inplace=None) -> "EyeData":
        """
        Detect blinks in the pupillary signal.

        A blink is a run of missing samples (NaN or 0) with the
        marks of the lid next to it: the lid covering the pupil makes the
        signal fall fast before the dropout (the closing), and the
        reopening makes it rise after it. The length of these flanks comes
        from the data (it differs between people, between closing and
        reopening, and with tiredness). They are found with one of two
        tests (`method`, as in :meth:`mask_transients`):

        - ``"excess"`` (default; see
          :func:`~pypillometry.signal.preproc.excess_flank`): the change
          from the edge of the dropout over many intervals (`scales`, 10 to
          300 ms) is compared with the largest change the pupil can manage
          in that interval (`flank_rate` times its length). It also finds a
          slow reopening, which is too slow to stand out in a short window.
          A flank counts if the excess is larger than `z` times the noise
          of a difference; it ends where the excess is largest, where the
          change has slowed to a pace the pupil could manage.
        - ``"velocity"``: the velocity (window `winsize`), with hysteresis:
          a flank is the run of samples next to the dropout where the
          signal changes faster than `flank_rate_min`, and it counts if it
          reaches `flank_rate` for at least `flank_min_duration`.

        Runs of missing samples without these marks (e.g.,
        loss of tracking, looking away) are not blinks: they stay missing,
        but are not interpolated by :meth:`blinks_interpolate`. A fast
        fall followed by a fast rise without missing samples (a partial
        blink) is found by :meth:`blinks_detect_partial`. Samples masked
        under `policy` right next to the missing ones (e.g., the margin of
        another mask) belong to the dropout: the flanks are looked for
        beyond them, and on a side without a flank the blink ends with the
        missing samples. A masked stretch without missing samples is not a
        blink.

        During a long closure, the tracker often finds a "pupil" for a few ms
        at a time between the missing samples (e.g., the part the lid leaves
        free), far from the size of the pupil. Such fragments (up to
        `max_fragment` long, with a median off from the local pupil size by
        more than `max_fragment_dev`; see
        :meth:`~pypillometry.EyeData.local_level`) join the dropouts on both
        sides into one, which is then a blink if it has the flanks of one;
        the blink includes the fragments. Fragments of a plausible size end
        the dropout, so blinks with a short opening between them stay
        apart.

        Blinks happen in both eyes at the same time. With `binocular`, the
        blinks of one eye are a second sign for the dropouts of the other:
        a dropout that is not a blink only for lack of a flank becomes a
        blink if at least half of it (from its first to its last missing
        sample) lies in a blink of the other eye, extended by
        `binocular_tolerance` on both sides. Its extent comes from its
        own data (the missing samples and the flanks that were found), not
        from the other eye. Only the blinks that each eye shows on its own
        count as a sign (no chains), so the result does not depend on the
        order of the eyes. Dropouts that are too long stay no blinks.
        
        Detected blinks are stored in the object, as the ``"blink"``
        layer of the pupil (retrieve them with
        :meth:`~pypillometry.EyeData.get_blinks`), and are masked
        under the mask policies (see
        :meth:`~pypillometry.EyeData.mask`). They replace the
        blinks detected before (and their mask), and the blinks detected
        before are not treated as masked during detection, so re-running the
        detection with other parameters gives the same result as running it
        once (``clear_layer("blink")`` removes them). Eyes whose pupil has
        interpolated samples (after :meth:`blinks_interpolate`) are skipped
        with a warning and keep their blinks: the values there are
        reconstructed, so detect blinks before interpolating them.

        Blinks have to be at least `min_duration` and at most
        `max_duration` long; longer runs of missing samples (e.g., loss of
        the pupil or breaks) stay missing, but are not blinks.
        They can be extended by a `margin` on each side, e.g. to include
        the slow parts of the transient around the blink.
        
        Parameters
        ----------
        eyes : list
            list of eyes to process; if empty, all available eyes are processed
        min_duration : float, str or Quantity
            minimum duration (in ms, or with units) for a sequence of missing
            numbers to be treated as blink (rounded to the nearest number of
            samples, at least 2 samples)
        max_duration : float, str, Quantity or None
            maximum duration (in ms, or with units) of a blink (default 2 s,
            generous: the flanks decide what is a blink, and blinks that
            are close are merged later, see :meth:`blinks_merge_close`).
            `None` means no limit.
        require : str
            which flanks a dropout needs to be a blink:

            - ``"either"`` (default): a closing before or a reopening after it
            - ``"both"``: a closing before and a reopening after it
            - ``"none"``: none; every dropout between `min_duration` and
              `max_duration` is a blink (e.g., for data where the tracker
              does not show the transients, or for synthetic data)
        flank_rate : float, str or None
            the rate of the flanks (falling before, rising after the
            dropout): with ``method="excess"``, the largest plausible rate
            of the pupil (default ``"0.1%/ms"``); with ``method="velocity"``,
            how fast a flank has to be (default ``"5sd"``). ``"<p>%/ms"``: p
            percent of the local pupil size per millisecond (also on data
            scaled with :meth:`~pypillometry.EyeData.scale`); ``"<k>sd"``: k
            times the robust standard deviation of the velocity of the
            recording, which adapts to the units and the noise of the data;
            a number: units of the data per millisecond
        method : str
            test of the flanks: ``"excess"`` (default) or ``"velocity"``
            (see above)
        z : float
            excess test: threshold of the excess change, in standard
            deviations of the noise of a difference of two samples (default
            4)
        scales : tuple
            excess test: shortest and longest interval of the test (in ms,
            or with units; default 10 and 300 ms); the longest also bounds
            the length of a flank
        smooth : float, str or Quantity
            excess test: width of the running median of the signal and of
            the start value at the edge (in ms, or with units; default 5 ms)
        flank_rate_min : float or str
            velocity: rate down to which a flank extends (hysteresis;
            default ``"2sd"``, same forms); ``"0sd"`` extends it up to where
            the signal turns (which can include slow trends of the pupil).
            The first 10 ms next to the dropout may be slower.
        flank_min_duration : float, str or Quantity
            velocity: how long (in ms, or with units) a flank has to be
            beyond `flank_rate` (default 10 ms; against noise)
        max_gap : float, str or Quantity
            a flank goes on across missing or masked samples up to this long
            (in ms, or with units; default 5 ms), e.g. a short dropout
            during the reopening or a sample removed by another criterion
        winsize : float, str or Quantity
            velocity: size of the Savitzky-Golay window of the velocity (in
            ms, or with units; default 45 ms), rounded to the nearest odd number of
            samples, at least 5 samples
        margin : float, str, Quantity or tuple
            time (in ms, or with units) by which each detected blink is
            extended to the left and right, after the `min_duration` filter;
            a tuple `(before, after)` gives different margins on each side.
            Blinks that overlap after extending are merged. Default 0 (no
            extension). This is independent of the `margin` of
            :meth:`blinks_interpolate`, which is applied on top of it.
        level : dict, optional
            settings of the local pupil size that rates in ``"%/ms"`` refer
            to (``scales``, ``min_coverage``, ``max_dev``; see
            :meth:`~pypillometry.EyeData.local_level` and
            :meth:`~pypillometry.plot.PupilPlots.plot_local_level`); default:
            its defaults
        policy : str or MaskPolicy
            which masked samples the detection leaves out (default
            ``"strict"``; see :meth:`~pypillometry.EyeData.mask`): they are
            no dropouts by themselves (only next to missing samples, see
            above), no flank is found in them, and they do not count for
            the thresholds relative to the velocity. ``"raw"`` uses all
            samples. Masks of other criteria often cover the flanks of
            blinks (e.g., the gaze dives at the closing of the lid, so
            :meth:`~pypillometry.eyedata.gaze.GazeNamespace.mask_offscreen`
            with the pupil masks the closing; :meth:`mask_transients` masks
            the flanks themselves); detect blinks before them, or leave
            their layers out, e.g. ``MaskPolicy("*", exclude=["offscreen",
            "transient"])``.
        max_fragment : float, str, Quantity or None
            longest stretch of data between two dropouts (in ms, or with
            units; default 100 ms) that joins them if it is far from the
            pupil size (see above); 0 or `None`: dropouts are not joined
        max_fragment_dev : float
            how far the median of such a fragment has to be from the local
            pupil size, as a fraction of it (default 0.4: below 60 % or
            above 140 %); the local pupil size has the settings `level`
        binocular : bool or tuple
            use the blinks of one eye as a sign for the dropouts of the
            other (see above): `True` (default) for ``"left"`` and
            ``"right"`` if both are processed, a pair of eyes, e.g.
            ``("left", "mean")``, or `False`. Other eyes in `eyes` are
            processed on their own (with a warning).
        binocular_tolerance : float, str or Quantity
            time (in ms, or with units; default 50 ms) by which the blinks of
            the other eye are extended on both sides for `binocular`
        inplace : bool or None
            if `True`, make change in-place and return the object
            if `False`, make and return copy before making changes                                                    
            if `None`, use the object-level setting
            
        Returns
        -------
        :class:`~pypillometry.EyeData`
            the object with the blinks (`self` or a copy, depending on
            `inplace`)

        Examples
        --------
        >>> d = d.pupil.blinks_detect()  # doctest: +SKIP
        >>> d.get_blinks(variables="pupil", units="ms")  # doctest: +SKIP
        """
        self._d._require("pupil")
        obj = self._d._get_inplace(inplace)
        eyes=self._d._eyes_with(eyes, "pupil")

        # Convert ms to samples
        winsize_ix = _velocity_window(self._d, winsize)
        min_duration_ix = max(2, self._d._samples(min_duration, rounding="nearest"))
        flank_min_samples = max(1, self._d._samples(flank_min_duration, rounding="nearest"))
        max_gap_ix = self._d._samples(max_gap, rounding="nearest")
        max_duration_ix = (None if max_duration is None
                           else self._d._samples(max_duration))
        margin_ix = self._d._samples(margin, rounding="up")
        if np.ndim(margin_ix) == 0:
            margin_ix = (margin_ix, margin_ix)
        if len(margin_ix) != 2:
            raise ValueError(f"margin must be a number or a (before, after) tuple, got {margin!r}")
        if min(margin_ix) < 0:
            raise ValueError(f"margin must not be negative, got {margin!r}")

        if require not in ("either", "both", "none"):
            raise ValueError(f"require must be 'either', 'both' or 'none', got {require!r}")
        if method not in ("velocity", "excess"):
            raise ValueError(f"method={method!r}: use 'velocity' or 'excess'")
        if flank_rate is None:
            flank_rate = "5sd" if method == "velocity" else "0.1%/ms"
        smooth_ix, min_scale_ix, max_scale_ix = _excess_settings(self._d, smooth, scales)
        tolerance_ix = self._d._samples(10, rounding="nearest")
        max_fragment_ix = (0 if max_fragment is None
                           else self._d._samples(max_fragment, rounding="nearest"))
        binocular_ix = self._d._samples(binocular_tolerance, rounding="nearest")
        pair = self._binocular_pair(binocular, eyes)

        # pass 1: each eye on its own data
        found = {}
        # the new blinks replace the old ones, which must not mask the data;
        # they are restored if an error occurs (e.g., an invalid flank_rate)
        old = obj.get_blinks(eyes, "pupil")
        try:
            for eye in eyes:
                if obj.data.get_layer(f"{eye}_pupil", "interpolated").any():
                    logger.warning(f"{eye}_pupil has interpolated samples; blink detection "
                                   "skipped (detect blinks before interpolating them)")
                    continue
                logger.debug(f"Detecting blinks for eye {eye}")
            
                obj.set_blinks(None, eyes=[eye], variables=["pupil"])

                # pupil data: samples masked under `policy` are NaN (for the
                # thresholds relative to the velocity)
                pupil_data = obj.get_values(eye, "pupil", policy)
                flank_low, flank_high = (abs(v) for v in self._convert_velocity_thresholds(
                    pupil_data, winsize_ix, flank_rate_min, flank_rate,
                    names=("flank_rate_min", "flank_rate"), key=f"{eye}_pupil", level=level))

                # dropouts in the raw data (NaN or 0, a pupil cannot be 0):
                # other masks (e.g., offscreen gaze) must not be turned into
                # blinks, but no flanks are found in them
                raw = np.asarray(obj.data[eye, "pupil"], dtype=float)
                raw = np.where(raw == 0, np.nan, raw)
                unusable = np.isnan(pupil_data)
                ratio = (self._size_ratio(f"{eye}_pupil", raw, pupil_data, level)
                         if max_fragment_ix > 0 else None)
                blinks, other, cands = preproc.detect_blinks(
                    raw, winsize_ix, flank_low, flank_high, min_duration_ix, max_duration_ix,
                    flank_min_samples, require=require,
                    tolerance=tolerance_ix, unusable=unusable, max_gap=max_gap_ix,
                    method=method, noise=_sample_noise(raw), smooth=smooth_ix,
                    min_scale=min_scale_ix, max_scale=max_scale_ix, z=z,
                    ratio=ratio, max_fragment=max_fragment_ix,
                    max_fragment_dev=max_fragment_dev, candidates=True)
                logger.debug(f"{eye}_pupil: {len(blinks)} blinks, {len(other)} dropouts "
                             "that are not blinks")
                found[eye] = (blinks, other, cands)
        except BaseException:
            obj.set_blinks(old)
            raise

        # pass 2: the blinks of each eye (pass 1) are a sign for the
        # dropouts of the other; both directions from pass 1, then applied
        added = {eye: [] for eye in found}
        if pair is not None and all(e in found for e in pair):
            a, b = pair
            for this, that in ((a, b), (b, a)):
                added[that] = _confirmed_by(found[this][0], found[that][2], binocular_ix)
                logger.debug(f"{that}_pupil: {len(added[that])} dropouts are blinks "
                             f"by the blinks of {this}_pupil")

        for eye, (blinks, other, cands) in found.items():
            if added[eye]:
                blinks = preproc._merge_overlapping(
                    np.array(sorted(list(map(tuple, blinks)) + added[eye]), dtype=int))
            n_other = len(other) - len(added[eye])
            if n_other:
                logger.info(f"{eye}_pupil: {n_other} dropouts are not blinks (no "
                            "closing or reopening next to them, or too long); they "
                            "stay missing")

            # Detected offsets are inclusive, Intervals are end-exclusive.
            # Filter by minimum duration and create Intervals object
            filtered_blinks = [(int(on)-margin_ix[0], int(off)+1+margin_ix[1])
                               for (on,off) in blinks
                               if off+1-on>=min_duration_ix
                               and (max_duration_ix is None or off+1-on<=max_duration_ix)]
            # blinks are cut at excluded periods (e.g., breaks without data
            # are not blinks); blinks next to them are kept. Going through
            # the mask also clips extended blinks to the data and merges
            # the ones that overlap.
            excl = obj._excluded_mask()
            if excl.any() or any(margin_ix):
                inblink = Intervals(filtered_blinks, "samples").to_mask(obj).astype(bool)
                filtered_blinks = Intervals.from_mask(inblink & ~excl).intervals
            logger.debug(f"Filtered {len(filtered_blinks)} blinks by duration")
            intervals_obj = Intervals(
                intervals=filtered_blinks,
                units="samples",
                label=f"{eye}_pupil_blinks")
            
            obj.set_blinks(intervals_obj, eyes=[eye], variables=["pupil"])
        return obj

    def _binocular_pair(self, binocular, eyes) -> tuple[str, str] | None:
        """The two eyes of :meth:`blinks_detect` whose blinks are a sign for
        each other (`binocular`), or None; warns about the eyes in `eyes`
        that are processed on their own."""
        if binocular is False or binocular is None:
            return None
        if binocular is True:
            if not {"left", "right"} <= set(eyes):
                return None
            pair = ("left", "right")
        else:
            pair = tuple(binocular)
            if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= set(eyes):
                raise ValueError(f"binocular={binocular!r}: give True, False or two "
                                 f"different eyes of {list(eyes)}")
        rest = [e for e in eyes if e not in pair]
        if rest:
            logger.warning(f"blinks of {', '.join(rest)} are detected without the "
                           f"other eye (binocular uses {pair[0]} and {pair[1]})")
        return pair

    def _size_ratio(self, key, raw, pupil_data, level=None) -> np.ndarray | None:
        """`raw` relative to the local pupil size of `key` (for the fragments
        of :meth:`blinks_detect`), or None if the data have no pupil size
        (e.g., baseline-corrected)."""
        try:
            size = self._pupil_size(key, pupil_data, level)
        except ValueError:
            logger.warning(f"{key}: no pupil size (e.g., baseline-corrected data); "
                           "fragments between dropouts are not joined")
            return None
        scale, center = self._d._unscale_params(key)
        return (raw * scale + center) / (size * scale)

    @step
    @keephistory
    def blinks_detect_partial(self, eyes=[], rate=None, method: str="excess",
                              z: float=4, scales=(10, 300), smooth: float=5,
                              rate_min="2sd", min_duration: float=10.0,
                              max_duration: float=1000, max_bottom: float=20,
                              winsize: float=45, level=None, policy=_PARTIAL_POLICY,
                              inplace=None) -> "EyeData":
        """
        Detect partial blinks: a fast fall followed by a fast rise of the pupil
        without missing samples between them (the lid covers part of the
        pupil, but the tracker does not lose it).

        The fall and the rise are found with one of two tests (`method`, as
        in :meth:`blinks_detect`):

        - ``"excess"`` (default; see
          :func:`~pypillometry.signal.preproc.excess_flank`): the tip of the
          dip takes the place of the dropout of a blink. From each minimum
          of the signal, the change over many intervals (`scales`) is
          compared with the largest change the pupil can manage in that
          interval (`rate` times its length); the signal has to grow faster
          on both sides, by more than `z` times the noise of a difference.
          Each side ends where the excess is largest.
        - ``"velocity"``: the velocity (window `winsize`) of the fall and
          of the rise has to reach `rate` for at least `min_duration`; each
          partial blink extends from them with hysteresis down to
          `rate_min`. Without a dropout as evidence, the threshold is much
          stricter than for the flanks of blinks.

        Dips with missing samples, or whose flanks run up to missing or
        masked samples, are not partial blinks (see :meth:`blinks_detect`). A partial blink is V-shaped (the lid
        goes down and straight back up): a dip with a bottom longer than
        `max_bottom` is not one (e.g., a step down and a later step up from
        two saccades).

        The partial blinks are stored as the ``"partial_blink"`` layer of
        the pupil (it masks them, like any layer; read them with
        ``get_layer_intervals("partial_blink")``, remove them with
        ``clear_layer("partial_blink")``). They replace the ones detected
        before, and they are kept apart from the blinks (:meth:`get_blinks`,
        blink statistics); :meth:`blinks_interpolate` interpolates them with
        ``partial=True``. Eyes whose pupil has interpolated samples are
        skipped with a warning.

        Parameters
        ----------
        eyes : str or list
            eyes to process; if empty, all eyes with pupil data
        rate : float, str or None
            with ``method="excess"``, the largest plausible rate of the
            pupil (default ``"0.1%/ms"``); with ``method="velocity"``, how
            fast the fall and the rise have to be (default ``"25sd"``).
            ``"<k>sd"``: k times the robust standard deviation of the
            velocity of the recording; ``"<p>%/ms"``: p percent of the local
            pupil size per millisecond; a number: units of the data per
            millisecond (see :meth:`blinks_detect`)
        method : str
            test of the fall and the rise: ``"excess"`` (default) or
            ``"velocity"`` (see above)
        z : float
            excess test: threshold of the excess change, in standard
            deviations of the noise of a difference of two samples (default
            4)
        scales : tuple
            excess test: shortest and longest interval of the test (in ms,
            or with units; default 10 and 300 ms); the longest also bounds
            the length of each side of a partial blink
        smooth : float, str or Quantity
            excess test: width of the running median of the signal and of
            the start value at the tip (in ms, or with units; default 5 ms)
        rate_min : float or str
            velocity: rate down to which a partial blink extends
            (hysteresis; default ``"2sd"``, same forms; ``"0sd"``: up to
            where the signal turns)
        min_duration : float, str or Quantity
            velocity: how long (in ms, or with units) the fall and the rise
            have to be beyond `rate` (default 10 ms)
        max_duration : float, str, Quantity or None
            maximum duration of a partial blink (default 1 s); None: no limit
        max_bottom : float, str, Quantity or None
            maximum duration of the bottom of a partial blink (default
            20 ms), measured on the signal: the stretch within 20% of the
            depth of the dip above its minimum (the depth from the lower of
            its two edges), less the 20% of the width of the dip that a V of
            straight lines has there (0 for a sharp V, about the length of
            the flat part for a dip with a flat bottom); None: no limit
        winsize : float, str or Quantity
            velocity: size of the Savitzky-Golay window of the velocity (in
            ms, or with units; default 45 ms; also for rates in ``"sd"``)
        level : dict, optional
            settings of the local pupil size that rates in ``"%/ms"`` refer
            to (``scales``, ``min_coverage``, ``max_dev``; see
            :meth:`~pypillometry.EyeData.local_level` and
            :meth:`~pypillometry.plot.PupilPlots.plot_local_level`); default:
            its defaults
        policy : str, MaskPolicy or list of str
            masked samples under this policy are not part of a partial
            blink (see :class:`~pypillometry.MaskPolicy`). Default: all
            layers (so also the blinks) except ``"partial_blink"`` and
            ``"transient"``: the fall and the rise of a partial blink are
            transients, too, so it is also found after
            :meth:`mask_transients` (its samples are then in both layers).
            With ``"strict"``, masked transients are not part of a partial
            blink. The partial blinks detected before never count.
        inplace : bool or None
            if `True`, make change in-place and return the object;
            if `False`, make and return copy before making changes;
            if `None`, use the object-level setting

        Returns
        -------
        :class:`~pypillometry.EyeData`
            the object with the partial blinks (`self` or a copy, depending
            on `inplace`)

        Examples
        --------
        >>> d = d.pupil.blinks_detect().pupil.blinks_detect_partial()  # doctest: +SKIP
        >>> d.get_layer_intervals("partial_blink", variables="pupil")  # doctest: +SKIP
        >>> d = d.pupil.blinks_interpolate(partial=True)  # doctest: +SKIP
        """
        self._d._require("pupil")
        obj = self._d._get_inplace(inplace)
        eyes = self._d._eyes_with(eyes, "pupil")
        if method not in ("velocity", "excess"):
            raise ValueError(f"method={method!r}: use 'velocity' or 'excess'")
        if rate is None:
            rate = "25sd" if method == "velocity" else "0.1%/ms"
        winsize_ix = _velocity_window(self._d, winsize)
        min_ix = max(1, self._d._samples(min_duration, rounding="nearest"))
        max_ix = None if max_duration is None else self._d._samples(max_duration)
        bottom_ix = None if max_bottom is None else self._d._samples(max_bottom)
        smooth_ix, min_scale_ix, max_scale_ix = _excess_settings(self._d, smooth, scales)
        n = len(obj)
        for eye in eyes:
            key = f"{eye}_pupil"
            if obj.data.get_layer(key, "interpolated").any():
                logger.warning(f"{key} has interpolated samples; detection of partial "
                               "blinks skipped (detect them before interpolating)")
                continue
            # the new ones replace the old ones, which must not mask the data
            obj.data.set_layer(key, "partial_blink", np.zeros(n, dtype=bool), replace=True)
            pupil_data = obj.get_values(eye, "pupil", policy)
            low, high = (abs(v) for v in self._convert_velocity_thresholds(
                pupil_data, winsize_ix, rate_min, rate, names=("rate_min", "rate"),
                key=key, level=level))
            raw = np.asarray(obj.data[key], dtype=float)
            raw = np.where(raw == 0, np.nan, raw)
            found = preproc.detect_partial_blinks(
                raw, winsize_ix, low, high, min_ix, max_ix,
                unusable=np.isnan(pupil_data) & ~np.isnan(raw), max_bottom=bottom_ix,
                method=method, noise=_sample_noise(raw), smooth=smooth_ix,
                min_scale=min_scale_ix, max_scale=max_scale_ix, z=z)
            mask = np.zeros(n, dtype=bool)
            for a, b in found.tolist():
                mask[a:b + 1] = True
            obj.data.set_layer(key, "partial_blink", mask & ~obj._excluded_mask(),
                               replace=True)
            logger.info(f"{key}: {len(found)} partial blinks")
        return obj

    @step
    @keephistory
    def mask_transients(self, eyes=[], rate=None, free_rate="0.6%/ms", method="excess",
                        z: float=4, scales=(10, 300), smooth: float=5, rate_min="2sd",
                        max_gap: float=5, winsize: float=10, max_flank: float=1000,
                        level=None, policy="strict", inplace=None) -> "EyeData":
        """
        Mask transients: fast changes of the pupil that are artifacts.

        Two kinds:

        - the flanks of all dropouts (runs of missing samples, blinks or
          not, and of samples masked under `policy`): the change next to a
          dropout that is faster than the pupil can manage (in either
          direction: an artifact can also make the signal jump up)
        - free transients: changes faster than `free_rate` anywhere else
          (e.g., partial blinks, jumps, spikes); without a dropout as
          evidence, `free_rate` is stricter

        The rates are speeds of the pupil, by default in percent of the
        pupil size per millisecond (the pupil changes by at most about
        0.1 %/ms in diameter; in area, the percentages are about twice
        those in diameter).

        The flanks of dropouts are found with one of two tests (`method`):

        - ``"excess"`` (default; see
          :func:`~pypillometry.signal.preproc.excess_flank`): the change from
          the edge of the dropout over many intervals (`scales`, 10 to 300
          ms) is compared with the largest change the pupil can manage in
          that interval (`rate` times its length). An artifact that is too
          slow to stand out in a short window (e.g., a slow reopening of the
          lid) clearly exceeds it at some scale. A flank counts if the
          excess is larger than `z` times the noise of a difference; it ends
          where the excess is largest, where the change has slowed to a
          pace the pupil could manage.
        - ``"velocity"`` (see
          :func:`~pypillometry.signal.preproc.detect_transients`): the
          velocity in a short window (`winsize`, 10 ms), so that steps stay
          sharp and in place, also in narrow artifacts. A flank counts if it
          is faster than `rate` for at least 2 samples and changes the
          signal by more than 5 times the noise; it extends with hysteresis
          down to `rate_min`.

        Free transients are always found from the velocity, with hysteresis
        down to `rate_min` (it can go on across 10 ms of noise below it).
        The noise is the standard deviation of a sample, from the
        differences of successive samples.

        It does not need a detection of blinks: it is meant for analyses
        that reconstruct all masked samples (e.g., with a Kalman smoother),
        where it does not matter whether a dropout was a blink, only which
        samples next to it are artifacts.

        The transients are stored as the ``"transient"`` layer of the pupil
        (it masks them; read them with ``get_layer_intervals("transient")``,
        remove them with ``clear_layer("transient")``); they replace the
        ones masked before. Eyes whose pupil has interpolated samples are
        skipped with a warning.

        Parameters
        ----------
        eyes : str or list
            eyes to process; if empty, all eyes with pupil data
        rate : float, str or None
            the rate of the flanks of dropouts: with ``method="excess"``, the
            largest plausible rate of the pupil (default ``"0.1%/ms"``); with
            ``method="velocity"``, how fast a flank has to be (default
            ``"0.3%/ms"``). ``"<p>%/ms"``: p percent of the local pupil size
            per millisecond (of the unscaled pupil if the data were scaled
            with :meth:`~pypillometry.EyeData.scale`); ``"<k>sd"``: k times
            the robust standard deviation of the velocity of the recording;
            a number: units of the data per millisecond
        free_rate : float, str or None
            how fast a free transient has to be (default ``"0.6%/ms"``, same
            forms); None: only the flanks of dropouts
        method : str
            test of the flanks of dropouts: ``"excess"`` (default) or
            ``"velocity"`` (see above)

        z : float
            excess test: threshold of the excess change, in standard deviations of the
            noise of a difference of two samples (default 4)
        scales : tuple
            excess test: shortest and longest interval of the test (in ms, or with units;
            default 10 and 300 ms); the longest also bounds the length of a
            flank
        smooth : float, str or Quantity
            excess test: width of the running median of the signal and of
            the start value at the edge (in ms, or with units; default 5 ms)

        rate_min : float or str
            velocity (the flanks with ``method="velocity"``, and the free
            transients): rate down to which a transient extends (default ``"2sd"``, same
            forms as `rate`; ``"0sd"``: up to where the signal turns, which
            can include slow trends of the pupil)
        max_gap : float, str or Quantity
            a transient goes on across missing or masked samples up to this
            long (in ms, or with units; default 5 ms), e.g. a
            short dropout during the reopening or a sample removed by
            another criterion
        winsize : float, str or Quantity
            velocity: size of the Savitzky-Golay window of the velocity (in
            ms, or with units; default 10 ms)
        max_flank : float, str, Quantity or None
            velocity: maximum length of one side of a transient (in ms, default 1 s;
            a safety bound)
        level : dict, optional
            settings of the local pupil size that rates in ``"%/ms"`` refer
            to (``scales``, ``min_coverage``, ``max_dev``; see
            :meth:`~pypillometry.EyeData.local_level` and
            :meth:`~pypillometry.plot.PupilPlots.plot_local_level`); default:
            its defaults
        policy : str or MaskPolicy
            samples masked under this policy (default ``"strict"``; the
            ``"transient"`` layer itself does not count) are not part of a
            transient, and a transient stops at them (unless they are
            shorter than `max_gap`); they are dropouts like missing
            samples, so the fast change next to them is a transient; see
            :meth:`blinks_detect`
        inplace : bool or None
            if `True`, make change in-place and return the object;
            if `False`, make and return copy before making changes;
            if `None`, use the object-level setting

        Returns
        -------
        :class:`~pypillometry.EyeData`
            the object with the transients masked (`self` or a copy,
            depending on `inplace`)

        Examples
        --------
        >>> import pypillometry as pp
        >>> d = pp.get_example_data("rlmw_002_short")
        >>> d = d.pupil.mask_transients()
        >>> iv = d.get_layer_intervals("transient", "left", "pupil")["left_pupil"]
        """
        if method not in ("velocity", "excess"):
            raise ValueError(f"method={method!r}: use 'velocity' or 'excess'")
        if rate is None:
            rate = "0.3%/ms" if method == "velocity" else "0.1%/ms"
        self._d._require("pupil")
        obj = self._d._get_inplace(inplace)
        eyes = self._d._eyes_with(eyes, "pupil")
        winsize_ix = _velocity_window(self._d, winsize)
        max_ix = None if max_flank is None else self._d._samples(max_flank)
        if method == "excess":
            smooth_ix, min_scale_ix, max_scale_ix = _excess_settings(self._d, smooth, scales)
        tolerance_ix = self._d._samples(10, rounding="nearest")
        max_gap_ix = self._d._samples(max_gap, rounding="nearest")
        policy = _without_layer(policy, "transient")
        n = len(obj)
        for eye in eyes:
            key = f"{eye}_pupil"
            if obj.data.get_layer(key, "interpolated").any():
                logger.warning(f"{key} has interpolated samples; masking of transients "
                               "skipped (mask them before interpolating)")
                continue
            pupil_data = obj.get_values(eye, "pupil", policy)
            low = self._rate_per_sample(key, pupil_data, winsize_ix, rate_min, "rate_min",
                                        level)
            high = self._rate_per_sample(key, pupil_data, winsize_ix, rate, "rate", level)
            free_high = None if free_rate is None else \
                self._rate_per_sample(key, pupil_data, winsize_ix, free_rate, "free_rate",
                                      level)
            raw = np.asarray(obj.data[key], dtype=float)
            raw = np.where(raw == 0, np.nan, raw)
            # not noise: at least 2 samples beyond the rate, and a change of
            # the signal of more than 5 times the noise
            noise = _sample_noise(raw)
            unusable = np.isnan(pupil_data) & ~np.isnan(raw)
            found = preproc.detect_transients(
                raw, winsize_ix, low, high, 2, free_high=free_high, max_len=max_ix,
                tolerance=tolerance_ix, unusable=unusable, max_gap=max_gap_ix,
                min_change=5 * noise, flanks=method == "velocity")
            if method == "excess":
                flanks = preproc.detect_transients_excess(
                    raw, high, noise, smooth_ix, min_scale_ix, max_scale_ix, z,
                    unusable=unusable, max_gap=max_gap_ix)
                found = np.concatenate([found, flanks])
            mask = np.zeros(n, dtype=bool)
            for a, b in found.tolist():
                mask[a:b + 1] = True
            if method == "excess":      # overlapping ones count once
                found = np.column_stack(preproc._threshold_runs(mask, 1))
            obj.data.set_layer(key, "transient", mask & ~obj._excluded_mask(), replace=True)
            logger.info(f"{key}: {len(found)} transients ({100 * mask.mean():.1f}% of the "
                        "samples)")
        return obj

    def _comb_depth(self, key, pupil_data, depth) -> float:
        """The depth of :meth:`mask_comb` in units of the data: ``"<p>%"`` of
        the median pupil size (of the unscaled data if they were scaled), or a
        number."""
        if isinstance(depth, str):
            text = depth.strip().replace(" ", "")
            if not text.endswith("%"):
                raise ValueError(f"depth={depth!r}: give a percentage of the pupil size "
                                 "(e.g. '3%') or a number (units of the data)")
            pct = abs(float(text[:-1]))
            x = np.asarray(pupil_data, dtype=float)
            usable = np.isfinite(x) & (x != 0)
            scale, center = self._d._unscale_params(key)
            med = float(np.median(x[usable] * scale + center)) if usable.any() else np.nan
            if not np.isfinite(med) or med <= 0:
                raise ValueError(f"{key}: depth in % needs the pupil size, but the median "
                                 f"is {med:.3g} (e.g., baseline-corrected data); give the "
                                 "depth in units of the data")
            return pct / 100 * med / scale
        return abs(float(depth))

    @step
    @keephistory
    def mask_comb(self, eyes=[], width: float=15, depth="3%", margin=2, max_gap=50,
                  policy="default", inplace=None) -> "EyeData":
        """
        Mask comb artifacts: short drops of the pupil that come back up within
        a few milliseconds, often many in a row, so that the signal looks like
        a comb.

        The upper envelope of the pupil is its grey closing over `width` (a
        running maximum followed by a running minimum), which fills in the
        teeth of the comb; samples more than `depth` below it are masked (see
        :func:`~pypillometry.signal.preproc.detect_comb`), with `margin`
        before and after each tooth. Short gaps (unusable samples, at most
        `max_gap`; e.g., the dropouts of the comb or masked off-screen gaze)
        do not count for the envelope, so that the low samples at their
        edges are found too; next to longer gaps (blinks), nothing is
        masked.

        The teeth are stored as the ``"comb"`` layer of the pupil (read them
        with ``get_layer_intervals("comb")``, remove them with
        ``clear_layer("comb")``); they replace the ones masked before. Eyes
        whose pupil has interpolated samples are skipped with a warning.

        Parameters
        ----------
        eyes : str or list
            eyes to process; if empty, all eyes with pupil data
        width : float, str or Quantity
            size of the closing (in ms, or with units; default 15 ms); teeth
            narrower than this are found
        depth : float or str
            how far below the envelope a sample has to lie: ``"<p>%"`` of the
            median pupil size (default ``"3%"``; of the unscaled pupil if the
            data were scaled with :meth:`~pypillometry.EyeData.scale`), or a
            number in units of the data
        margin : float, str, Quantity or tuple
            time masked before and after each tooth (plain numbers in ms; a
            tuple ``(before, after)`` for different margins); default 2 ms
        max_gap : float, str or Quantity
            longest gap that does not count for the envelope (in ms, or with
            units; default 50 ms); 0: all gaps count
        policy : str or MaskPolicy
            samples unusable under this policy (default ``"default"``; the
            ``"comb"`` layer itself does not count) are not used, neither for
            the envelope nor for the median pupil size
        inplace : bool or None
            if `True`, make change in-place and return the object;
            if `False`, make and return copy before making changes;
            if `None`, use the object-level setting

        Returns
        -------
        :class:`~pypillometry.EyeData`
            the object with the teeth masked (`self` or a copy, depending on
            `inplace`)

        Examples
        --------
        >>> import pypillometry as pp
        >>> d = pp.get_example_data("rlmw_002_short")
        >>> d = d.pupil.mask_comb()
        >>> iv = d.get_layer_intervals("comb", "left", "pupil")["left_pupil"]
        """
        self._d._require("pupil")
        obj = self._d._get_inplace(inplace)
        eyes = self._d._eyes_with(eyes, "pupil")
        width_ix = max(1, self._d._samples(width, rounding="nearest"))
        max_gap_ix = self._d._samples(max_gap, rounding="nearest") if max_gap else 0
        before, after = self._d._margin_samples(margin)
        policy = _without_layer(policy, "comb")
        from .eyedata import _dilate_mask
        for eye in eyes:
            key = f"{eye}_pupil"
            if obj.data.get_layer(key, "interpolated").any():
                logger.warning(f"{key} has interpolated samples; masking of comb artifacts "
                               "skipped (mask them before interpolating)")
                continue
            pupil_data = obj.get_values(eye, "pupil", policy)
            depth_units = self._comb_depth(key, pupil_data, depth)
            teeth = preproc.detect_comb(pupil_data, width_ix, depth_units, max_gap_ix)
            n_teeth = len(Intervals.from_mask(teeth))
            mask = _dilate_mask(teeth, before, after) & ~obj._excluded_mask()
            obj.data.set_layer(key, "comb", mask, replace=True)
            logger.info(f"{key}: {n_teeth} comb teeth ({100 * mask.mean():.2f}% of the "
                        "samples)")
        return obj

    @step
    @keephistory
    def blinks_merge_close(
        self,
        eyes: list = [],
        distance: float = 100,
        units: str = "ms",
        inplace: bool | None = None,
    ) -> "EyeData":
        """
        Merge blinks that are close together.

        The merged blinks replace the ``"blink"`` layer of the pupil
        (see :meth:`~pypillometry.EyeData.set_blinks`); read them with
        :meth:`~pypillometry.EyeData.get_blinks`.
        
        Parameters
        ----------
        eyes : str or list of str, optional
            eye(s) to process; if empty, all eyes with pupil data
        distance : float, str or Quantity, optional
            Merge blinks closer than this distance, e.g. ``100 * u.ms`` or
            ``"0.1 sec"``; plain numbers are in units given by ``units``.
            Default 100.
        units : str, optional
            Units for ``distance`` if it is a plain number. Can be "ms",
            "sec", "min", or "h". Default "ms".
        inplace : bool or None, optional
            if `True`, make change in-place and return the object;
            if `False`, make and return copy before making changes;
            if `None`, use the object-level setting (specified in the constructor).
            
        Returns
        -------
        :class:`~pypillometry.EyeData`
            the object with the merged blinks (`self` or a copy, depending
            on `inplace`)
        """
        self._d._require("pupil")
        obj = self._d._get_inplace(inplace)
        pairs = obj.data.select(eyes, "pupil")

        distance_ix = obj._samples(distance, units)

        logger.debug(f"Distance '{distance}' in index units: {distance_ix}")

        for eye, var in pairs:
            blinks = obj._layer_runs(f"{eye}_{var}", "blink")
            if len(blinks) == 0:
                continue
            logger.debug(f"Processing blinks for eye {eye} and variable {var}: {len(blinks)} blinks")
            blinks_array = np.array(blinks).astype(int)
            
            newblinks = []
            i = 1
            cblink = blinks_array[0, :].copy()
            while i < blinks_array.shape[0]:
                if (blinks_array[i, 0] - cblink[1]) <= distance_ix:
                    cblink[1] = blinks_array[i, 1]
                else:
                    newblinks.append(cblink)
                    cblink = blinks_array[i, :].copy()
                i += 1
            newblinks.append(cblink)
            
            # Store merged blinks as Intervals
            merged_intervals = Intervals(
                intervals=[(int(s), int(e)) for s, e in newblinks],
                units="samples",
                label=f"{eye}_{var}_blinks")
            obj.set_blinks(merged_intervals, eyes=[eye], variables=[var])
        return obj

    @step
    @keephistory
    def blinks_couple_eyes(self, eyes=("left", "right"), tolerance: float=50,
                           unpaired: str="copy", max_shift=None, layers="blink",
                           inplace=None) -> "EyeData":
        """
        Mask each blink in both eyes.

        The lid covers both eyes at the same time, but the blinks found in
        the two eyes often differ: one eye's blink ends earlier (and keeps
        the end of the reopening), or a blink is found in one eye only
        (the other eye kept enough of the pupil, e.g. a blink that covered
        it only partly). This method makes the ``"blink"`` layers of the
        two eyes agree:

        - blinks of the two eyes that overlap or are at most `tolerance`
          apart are a pair (with chains, e.g. one blink in one eye and two
          in the other); both eyes get the whole span of the pair, from the
          first start to the last end
        - a blink of only one eye is copied into the other eye
          (`unpaired="copy"`, default) or left as it is (``"keep"``)

        What is a blink is decided by the blink layers (e.g., by the
        settings of :meth:`blinks_detect`). A blink is never extended or
        copied into missing samples of the other eye that are not a blink
        there (e.g., a loss of tracking of that eye): that eye keeps its
        blinks of the pair (or gets no copy), so that the interpolation
        does not fill a part of a gap that stays missing. With `max_shift`,
        a pair where one eye's blinks would be extended by more than this
        at the start or the end is left as it is. Blinks are cut at
        excluded periods, and blinks that overlap after coupling are
        merged.

        With `layers`, the partial blinks (:meth:`blinks_detect_partial`)
        are coupled in the same way, separately from the blinks: they stay
        in the ``"partial_blink"`` layer, also in the other eye. Blinks
        take precedence: samples that are a blink of an eye (after the
        blinks are coupled, if they are) are not a partial blink of it, so
        next to a blink only the rest of the other eye's partial blink is
        copied.

        Run it after the blinks have their final extent (e.g., after
        :meth:`blinks_extend_adaptive`) and before they are interpolated.
        Both eyes must have pupil data without interpolated samples.

        Parameters
        ----------
        eyes : tuple
            the two eyes (default ``("left", "right")``)
        tolerance : float, str or Quantity
            largest gap between the blinks of the two eyes of a pair (in
            ms, or with units; default 50 ms)
        unpaired : str
            ``"copy"`` (default): a blink of only one eye is copied into the
            other; ``"keep"``: it stays in its eye only
        max_shift : float, str, Quantity or None
            pairs where the start or the end of one eye's blinks would move
            by more than this (in ms, or with units) are left as they are;
            None (default): no limit
        layers : str or list of str
            what to couple: ``"blink"`` (default), ``"partial_blink"`` or
            both (``["blink", "partial_blink"]``; blinks are always coupled
            first)
        inplace : bool or None
            if `True`, make change in-place and return the object
            if `False`, make and return copy before making changes
            if `None`, use the object-level setting

        Returns
        -------
        :class:`~pypillometry.EyeData`
            the object with the coupled blinks

        Examples
        --------
        >>> d = d.pupil.blinks_detect().pupil.blinks_couple_eyes()  # doctest: +SKIP
        >>> d = d.pupil.blinks_detect_partial()  # doctest: +SKIP
        >>> d = d.pupil.blinks_couple_eyes(layers="partial_blink")  # doctest: +SKIP
        """
        self._d._require("pupil")
        if unpaired not in ("copy", "keep"):
            raise ValueError(f"unpaired must be 'copy' or 'keep', got {unpaired!r}")
        layers = [layers] if isinstance(layers, str) else list(layers)
        if not layers or not set(layers) <= {"blink", "partial_blink"}:
            raise ValueError("layers must be 'blink', 'partial_blink' or both, "
                             f"got {layers!r}")
        eyes = tuple(eyes)
        if len(eyes) != 2 or eyes[0] == eyes[1]:
            raise ValueError(f"eyes must be two different eyes, got {eyes!r}")
        obj = self._d._get_inplace(inplace)
        missing_eyes = [e for e in eyes if f"{e}_pupil" not in obj.data]
        if missing_eyes:
            raise ValueError(f"no pupil data for {', '.join(missing_eyes)}")
        for e in eyes:
            if obj.data.get_layer(f"{e}_pupil", "interpolated").any():
                logger.warning(f"{e}_pupil has interpolated samples; coupling the blinks "
                               "skipped (couple them before interpolating)")
                return obj
        tol = obj._samples(tolerance, rounding="nearest")
        shift = None if max_shift is None else obj._samples(max_shift, rounding="nearest")

        for layer in ("blink", "partial_blink"):    # the blinks first
            if layer in layers:
                self._couple_layer(obj, layer, eyes, tol, shift, unpaired)
        return obj

    @staticmethod
    def _couple_layer(obj, layer, eyes, tol, shift, unpaired) -> None:
        """Couple the runs of `layer` (``"blink"`` or ``"partial_blink"``) of the
        two `eyes` of `obj` in place (see :meth:`blinks_couple_eyes`; `tol` and
        `shift` in samples)."""
        name = layer.replace("_", " ") + "s"
        blinks, own_mask, blink_mask, free = {}, {}, {}, {}
        for e in eyes:
            key = f"{e}_pupil"
            iv = obj.get_layer_intervals(layer, e, "pupil", units="samples")[key]
            bl = np.array([(int(s), int(t)) for s, t in iv], dtype=int).reshape(-1, 2)
            blinks[e] = bl[np.argsort(bl[:, 0], kind="stable")]
            own_mask[e] = obj.data.get_layer(key, layer).astype(bool)
            blink_mask[e] = obj.data.get_layer(key, "blink").astype(bool)
            raw = np.asarray(obj.data[key], dtype=float)
            gap = ~np.isfinite(raw) | (raw == 0)
            # cumulative count of missing samples that are not blinks
            free[e] = np.r_[0, np.cumsum(gap & ~own_mask[e] & ~blink_mask[e])]

        def fits(e, s, t) -> bool:
            """True if [s, t) has no missing samples of `e` that are not blinks"""
            return free[e][t] - free[e][s] == 0

        n = len(obj)
        new = {e: [] for e in eyes}
        counts = {e: Counter() for e in eyes}
        for ia, ib in _blink_pairs(blinks[eyes[0]], blinks[eyes[1]], tol):
            own = {eyes[0]: blinks[eyes[0]][ia], eyes[1]: blinks[eyes[1]][ib]}
            both = np.concatenate(list(own.values()))
            s, t = int(max(both[:, 0].min(), 0)), int(min(both[:, 1].max(), n))
            paired = len(ia) > 0 and len(ib) > 0
            if paired and shift is not None and any(
                    own[e][:, 0].min() - s > shift or t - own[e][:, 1].max() > shift
                    for e in eyes):
                for e in eyes:
                    new[e].extend(map(tuple, own[e]))
                    counts[e]["shift"] += 1
                continue
            for e in eyes:
                if not paired and len(own[e]):
                    new[e].extend(map(tuple, own[e]))       # the eye with the blink
                    continue
                if not paired and unpaired == "keep":
                    continue
                if fits(e, s, t):
                    new[e].append((s, t))
                    counts[e]["paired" if paired else "copied"] += 1
                else:
                    new[e].extend(map(tuple, own[e]))
                    counts[e]["gap"] += 1

        excl = obj._excluded_mask()
        for e in eyes:
            key = f"{e}_pupil"
            mask = Intervals(new[e], "samples").to_mask(obj).astype(bool) & ~excl
            if layer != "blink":        # blinks take precedence
                mask &= ~blink_mask[e]
            obj.data.set_layer(key, layer, mask, replace=True)
            c = counts[e]
            added = int((mask & ~own_mask[e]).sum())
            logger.info(f"{key}: {c['paired']} pairs of {name} coupled, {c['copied']} copied "
                        f"from the other eye; {added * 1000 / obj.fs:.0f} ms added"
                        + (f"; {c['gap']} not extended or copied (missing samples of this "
                           "eye that are not blinks)" if c["gap"] else "")
                        + (f"; {c['shift']} pairs left as they were (more than max_shift)"
                           if c["shift"] else ""))

    def _window(self, obj, window) -> tuple:
        """`window` (ms) as `(before, after)` in samples"""
        window_ix = obj._samples(window, rounding="up")
        if np.ndim(window_ix) == 0:
            window_ix = (window_ix, window_ix)
        return tuple(window_ix)

    def _other_unusable(self, obj, eye, partial=False) -> np.ndarray:
        """samples of the pupil of `eye` that are unusable for other reasons
        than missing values or blinks (other masks, excluded periods); with
        `partial`, the partial blinks count as blinks"""
        key = f"{eye}_pupil"
        policy = _without_layer("strict", "blink")
        if partial:
            policy = _without_layer(policy, "partial_blink")
        other = obj.data.get_policy_mask(key, policy)
        return other & ~np.isnan(obj.data[key])

    @staticmethod
    def _blinks_to_interpolate(obj, eye, partial=False) -> Intervals:
        """the blinks of `eye` in `obj` (Intervals in samples); with
        `partial`, together with the partial blinks"""
        key = f"{eye}_pupil"
        bls = obj.get_blinks(eye, "pupil", units="samples")[key]
        if not partial:
            return bls
        inblink = obj.data.get_layer(key, "blink") | obj.data.get_layer(key, "partial_blink")
        return Intervals(Intervals.from_mask(inblink).intervals, "samples",
                         label=bls.label)

    def _obvious_donors(self, obj, eye, window, quantile,
                        max_core) -> tuple[np.ndarray, int]:
        """cores (samples) of the detected blinks of `eye` in `obj` that are
        obvious blinks (see :meth:`blinks_optimize_parameters`), and the
        number of detected blinks"""
        key = f"{eye}_pupil"
        sy = obj.data[key]
        pre, post = self._window(obj, window)
        blinks = np.array([(int(a), int(b)) for a, b in
                           obj.get_blinks(eye, "pupil", units="samples")[key]],
                          dtype=int).reshape(-1, 2)
        blinks = blinks[np.argsort(blinks[:, 0])]
        # the core of each blink as in the interpolation: its first to its
        # last missing sample (blinks without missing samples have none)
        missing = transplant._missing(sy, 0)
        cores, ok = np.zeros_like(blinks), np.zeros(len(blinks), dtype=bool)
        for i, (a, b) in enumerate(blinks):
            ix = np.flatnonzero(missing[a:b])
            if ix.size:
                cores[i], ok[i] = (a + ix[0], a + ix[-1] + 1), True
        # not too long (e.g., loss of the pupil with transients around it)
        if max_core is not None:
            ok &= cores[:, 1] - cores[:, 0] <= obj._samples(max_core)
        # no other detected blink in the window
        before = np.r_[-np.inf, blinks[:-1, 1]] <= cores[:, 0] - pre
        after = np.r_[blinks[1:, 0], np.inf] >= cores[:, 1] + post
        ok &= before & after
        if not ok.any():
            return cores[ok], len(blinks)
        cores = cores[ok]
        obvious = transplant._obvious_blinks(sy, cores, (pre, post), quantile=quantile,
                                             missing=self._other_unusable(obj, eye),
                                             avoid=obj.data.get_layer(key, "blink"),
                                             blink_val=0)
        logger.debug(f"{eye}: {obvious.sum()} obvious of {len(blinks)} detected blinks "
                     f"({ok.sum()} with missing samples and no other blink nearby)")
        return cores[obvious], len(blinks)

    def _transplant(self, obj, eye, window, pad, cores, clearance=0, **kwargs):
        """:func:`~pypillometry.signal.transplant.transplant_blinks` of the
        `cores` (samples) of the pupil of `eye` in `obj` (parameters in ms)"""
        # no blinks from or to samples that are unusable for other reasons
        # (other masks, excluded periods), and none to the detected blinks
        # (they are larger than their cores or have none) or within
        # `clearance` of them or of missing samples
        key = f"{eye}_pupil"
        other = self._other_unusable(obj, eye)
        avoid = obj.data.get_layer(key, "blink")
        c = obj._samples(clearance, rounding="up")
        if c > 0:
            bad = np.r_[0, np.cumsum(avoid | other | np.isnan(obj.data[key]))]
            i = np.arange(len(avoid))
            avoid = bad[np.minimum(i + c + 1, len(avoid))] - bad[np.maximum(i - c, 0)] > 0
        return transplant.transplant_blinks(
            obj.data[key], self._window(obj, window), pad=obj._samples(pad, rounding="up"),
            missing=other, avoid=avoid, cores=cores, **kwargs)

    def blinks_optimize_parameters(self, eyes=[], method: str="mahot", window=(200, 250),
                        n_tune: int=10, repeats: int=3, n_starts: int=3,
                        n_refine: int=30, n_test: int=30,
                        start=None, bounds=None, fixed=None,
                        quantile: float=0.99, max_core: float=500, pad: float=100,
                        clearance: float=1000,
                        mode: str="additive", shrink: bool=True,
                        seed=None, **kwargs) -> autotune.BlinkTuneResult:
        """
        Tune the parameters of :meth:`blinks_interpolate` for this recording.

        The parameters of the ``"mahot"`` method (`winsize`, `rate_onset`,
        `rate_offset`, `margin` and `blinkwindow`) decide how much of the
        signal around the missing samples of a blink is replaced. Instead
        of setting them by eye, they are tuned on transplanted blinks: the
        obvious blinks of the recording are cut out with a `window`
        around their missing samples, a slow baseline is removed, and what remains
        (the artifact) is added to clean stretches of the recording, where
        the signal without the blink is known (see
        :func:`~pypillometry.signal.transplant.transplant_blinks`). The
        parameters that reconstruct it best are searched (see
        :func:`~pypillometry.signal.autotune.tune_blinks_mahot`). The error
        is the difference between the reconstructed and the clean signal in
        the `window` around the transplanted blinks (with `pad`): the root
        mean squared error of each blink, averaged over the blinks.

        The blinks have to be detected first (:meth:`blinks_detect`), so
        the workflow is :meth:`blinks_detect`, this method, and
        :meth:`blinks_interpolate` with the tuned parameters. Of the
        detected blinks, only the obvious ones are transplanted: their
        missing samples (from the first to the last, as in the
        interpolation) last at most `max_core`, have no other blink or
        missing samples in the
        `window` around them, and the drop of the pupil before and the rise
        after them are larger than the `quantile` of the changes over the
        same distance in the clean signal. Other blinks (e.g., loss of the
        pupil by the eye tracker without transients, eye movements that
        make the pupil drop and rise in steps, blinks without missing
        samples) are not used, but no blinks are put on them.

        Not all blinks are needed: the search runs on `n_tune` random
        blinks, each transplanted `repeats` times. All sets of blinks are
        spread over the recording (one random blink from each of equal
        parts), as the blinks can change over time. As the result depends on
        which blinks these are, it runs `n_starts` times, on different
        blinks. Of the other blinks, `n_refine` are used to choose the best
        result (or the starting parameters) and refine it (one more round
        of the search on them and its `n_tune` blinks), and `n_test` only
        to test it; the rest are not used. If there are fewer blinks, there
        are fewer searches, and the others are split in the same proportion. 
        The tuned parameters are only returned if they
        are better for the test blinks than the starting parameters
        (otherwise those are returned, with a warning). With at most
        `n_tune` blinks, there is no refinement, and up to half of them
        (at most `n_test`) are used for testing.

        The blinks of all `eyes` are used together; call the method for
        one eye at a time to get parameters for each. The object is not
        changed. The result depends on the random choice of the blinks and
        their places (see `seed`).

        Parameters
        ----------
        eyes : str or list
            eyes to use; if empty, all eyes with pupil data
        method : str
            method of :meth:`blinks_interpolate` to tune: ``"mahot"``
            (default) or ``"kalman"``. For ``"kalman"``, only the `margin`
            before and after the core of the blinks is tuned (on a grid, see
            :func:`~pypillometry.signal.autotune.tune_blinks_kalman`; `start`
            and `bounds` take ``"margin"`` and ``"margin_before"``/
            ``"margin_after"``, `fixed` the ``"blinkwindow"`` it uses), and
            the arguments for the searches (`n_starts`, ...) only decide
            which blinks are used.
        window : float, str, Quantity or tuple
            time `(before, after)` the missing samples of a blink (in ms,
            or with units) that is transplanted with it. It should include
            the whole artifact, but not much more: everything in it that
            differs from a straight line (e.g., slower changes of the pupil)
            is transplanted as part of the artifact. It also limits the
            search ranges (see `bounds`).
        n_tune : int
            number of different blinks for the search
        repeats : int
            number of times each of the `n_tune` blinks is transplanted
            (at most as many as fit)
        n_starts : int
            number of searches, each on `n_tune` other blinks
        n_refine : int
            number of further blinks for refining the result (0: no
            refinement)
        n_test : int
            number of further blinks that are only used for testing the
            tuned parameters (0: no test)
        start : dict, optional
            starting parameters, as the arguments of
            :meth:`blinks_interpolate` (e.g., ``dict(rate_onset=10)``);
            default: its defaults. `max_duration` is not tuned, but used as
            in :meth:`blinks_interpolate` (stretches that are longer are
            skipped there and count with their whole error here); `level`
            is not tuned either, but used for rates in ``"%/ms"`` in `start`
            and `fixed`.
        bounds : dict, optional
            search range `(lower, upper)` for ``"winsize"``,
            ``"rate_onset"``, ``"rate_offset"``, ``"margin_before"``,
            ``"margin_after"`` or ``"blinkwindow"`` (units as in
            :meth:`blinks_interpolate`); default: from the data (see
            :func:`~pypillometry.signal.autotune.tune_blinks_mahot`)
        fixed : dict, optional
            parameters that are not tuned, with their values, as the
            arguments of :meth:`blinks_interpolate` (e.g.,
            ``dict(blinkwindow=500)``)
        quantile : float
            quantile of the changes in the clean signal that the drop and
            rise around an obvious blink must exceed (higher: fewer, more
            obvious blinks)
        max_core : float, str or Quantity
            maximum duration (in ms, or with units) of the missing samples of
            an obvious blink (longer ones are, e.g., loss of the pupil);
            `None`: no limit
        pad : float, str or Quantity
            clean signal (in ms, or with units) that is kept free on each
            side of the window of a transplanted blink; it counts for the
            error
        clearance : float, str or Quantity
            minimum distance (in ms, or with units) of the transplanted
            blinks (with `pad`) from the blinks and missing samples of the
            recording, so that their interpolation does not depend on
            neighbouring blinks
        mode : str
            ``"additive"`` (default): the difference to the baseline is
            transplanted; ``"multiplicative"``: the ratio to the baseline
        shrink : bool
            remove the fluctuations of the signal around the blinks from
            their artifacts (default; see
            :func:`~pypillometry.signal.transplant.shrink_blink_artifacts`)
        seed : int, optional
            seed of the random numbers (choice of the blinks, their
            places, search)
        **kwargs
            further arguments of
            :func:`~pypillometry.signal.autotune.tune_blinks_mahot`
            (`n_init`, `n_grid`, `sweeps`)

        Returns
        -------
        BlinkTuneResult
            ``result.params`` are the parameters to use, as arguments of
            :meth:`blinks_interpolate` (including the `method`, e.g.
            ``d.pupil.blinks_interpolate(**result.params)``); the result also has the errors of
            the tuned and the starting parameters and all evaluated
            parameters (see
            :class:`~pypillometry.signal.autotune.BlinkTuneResult`)

        Raises
        ------
        ValueError
            if there are no detected blinks, none of them is obvious, no
            blinks can be transplanted, or the pupil has interpolated
            samples (tune before interpolating)

        Examples
        --------
        >>> import pypillometry as pp
        >>> d = pp.get_example_data("rlmw_002_short").pupil.blinks_detect()
        >>> res = d.pupil.blinks_optimize_parameters(seed=1)  # doctest: +SKIP
        >>> d = d.pupil.blinks_interpolate(**res.params)  # doctest: +SKIP
        """
        if method not in ("mahot", "kalman"):
            raise ValueError(f"cannot tune method {method!r}; use 'mahot' or 'kalman'")
        d = self._d
        d._require("pupil")
        eyes = d._eyes_with(eyes, "pupil")
        if n_refine < 0 or n_test < 0:
            raise ValueError("n_refine and n_test must not be negative")
        if n_tune < 1 or repeats < 1 or n_starts < 1:
            raise ValueError("n_tune, repeats and n_starts must be at least 1")
        rng = np.random.default_rng(seed)
        per_ms = 1000 / d.fs    # ms per sample

        level_settings = [None]       # the settings of the local level (from start)

        def in_samples(pars, what):
            """parameters of blinks_interpolate() (ms) in samples"""
            pars = dict(pars)
            rel = [n for n in ("rate_onset", "rate_offset") if isinstance(pars.get(n, 0), str)
                   or (isinstance(pars.get(n), (tuple, list))
                       and any(isinstance(v, str) for v in pars[n]))]
            if rel and what == "bounds":
                raise ValueError(f"bounds: {', '.join(rel)} must be in pupil units per ms "
                                 "(relative rates like '4sd' or '0.3%/ms' only for start and "
                                 "fixed)")
            if rel:
                # relative rates: in units per ms of these data (mean of the eyes)
                conv = [d.pupil._rates_ms(e, pars.get("winsize", 30),
                                          pars.get("rate_onset", "2sd"),
                                          pars.get("rate_offset", "2sd"), level_settings[0])
                        for e in eyes]
                for n, i in (("rate_onset", 0), ("rate_offset", 1)):
                    if n in rel:
                        pars[n] = float(np.mean([c[i] for c in conv]))
            names = {"winsize", "rate_onset", "rate_offset", "margin", "blinkwindow"}
            if what == "bounds":
                names = (names - {"margin"}) | {"margin_before", "margin_after"}
            if set(pars) - names:
                raise ValueError(f"{what}: unknown parameter(s) {', '.join(set(pars) - names)}; "
                                 f"use {', '.join(sorted(names))}")
            out = {}
            for name, value in pars.items():
                if name.startswith("rate_"):
                    out[name] = tuple(np.abs(np.asarray(value, dtype=float)) * per_ms) \
                        if np.ndim(value) else abs(float(value)) * per_ms
                elif name == "winsize" and what != "bounds":
                    w = d._samples(value, rounding="up")
                    out["smooth_winsize"] = w + (w % 2 == 0)
                else:
                    rounding = "down" if name == "blinkwindow" and what != "bounds" else "up"
                    out["smooth_winsize" if name == "winsize" else name] = \
                        d._samples(value, rounding=rounding)
            return out

        def in_ms(pars):
            """parameters in samples as arguments of blinks_interpolate()"""
            if pars is None:
                return None
            out = {}
            for name, value in pars.items():
                factor = 1 / per_ms if name.startswith("rate_") else per_ms
                value = tuple(float(v) for v in np.asarray(value) * factor) \
                    if np.ndim(value) else float(value * factor)
                out["winsize" if name == "smooth_winsize" else name] = value
            return out

        if method == "kalman":
            unknown = set(start or {}) - {"margin"}
            unknown |= set(fixed or {}) - {"blinkwindow"}
            unknown |= set(bounds or {}) - {"margin_before", "margin_after"}
            if unknown:
                raise ValueError(f"method='kalman' only tunes the margin (start, bounds) and "
                                 f"uses blinkwindow (fixed); got {', '.join(sorted(unknown))}")
            kalman_margin = d._samples((start or {}).get("margin", _KALMAN_MARGIN_START),
                                       rounding="up")
            kalman_window = d._samples((fixed or {}).get("blinkwindow", 500))
            start_pars, max_duration = {}, None
        else:
            start_pars = dict(_INTERP_DEFAULTS["mahot"], blinkwindow=500)
            del start_pars["interp_type"]
            start_pars.update(start or {})
            # not tuned, but used as in the interpolation (level: for the
            # relative rates of start and fixed)
            max_duration = start_pars.pop("max_duration")
            max_duration = None if max_duration is None else d._samples(max_duration)
            level_settings[0] = start_pars.pop("level")

        # the blinks of all eyes: some for the searches, the others for
        # refining and testing
        for eye in eyes:
            if d.data.get_layer(f"{eye}_pupil", "interpolated").any():
                raise ValueError(f"{eye}_pupil has interpolated samples; tune the parameters "
                                 "before interpolating the blinks")
        targs = dict(window=window, pad=pad, mode=mode, shrink=shrink, blink_val=0,
                     clearance=clearance)
        donors, n_detected = {}, 0
        for eye in eyes:
            cores, n = self._obvious_donors(d, eye, window, quantile, max_core)
            n_detected += n
            donors[eye] = self._transplant(d, eye, n=0, seed=rng, cores=cores, **targs).donors
        n_donors = sum(len(v) for v in donors.values())
        if n_detected == 0:
            raise ValueError("no detected blinks: detect the blinks first (blinks_detect())")
        if n_donors == 0:
            raise ValueError(f"none of the {n_detected} detected blinks is an obvious blink "
                             "that can be transplanted (missing samples with a large drop "
                             "before and rise after them, and no other blink or missing "
                             "samples in the window)")
        logger.info(f"{n_donors} of {n_detected} detected blinks are obvious blinks")
        if n_donors < 2 * n_tune:
            logger.warning(f"only {n_donors} obvious blinks: the tuning may be unreliable")
        # in the order of time (the blinks can change over the recording)
        pool = sorted(((eye, k) for eye in eyes for k in range(len(donors[eye]))),
                      key=lambda ek: donors[ek[0]][ek[1], 0])
        if len(pool) > n_tune:
            # more searches only if there are enough blinks left for
            # refining and testing
            n_sets = 1
            while (n_sets < n_starts
                   and len(pool) - (n_sets + 1) * n_tune >= n_refine + n_test):
                n_sets += 1
            n_search, rest = n_sets * n_tune, len(pool) - n_sets * n_tune
            if rest < n_refine + n_test:    # fewer: in the same proportion
                n_test = int(round(rest * n_test / max(1, n_refine + n_test)))
                n_refine = rest - n_test
        else:
            n_test, n_refine, n_sets = min(n_test, len(pool) // 2), 0, 1
            n_search = len(pool) - n_test
        # each part spread over the recording (from the remaining blinks)
        sizes = [(i + 1) * n_search // n_sets - i * n_search // n_sets for i in range(n_sets)]
        parts, rest = [], pool
        for size in sizes + [n_test, n_refine]:
            part, rest = _spread_pick(rest, size, rng)
            parts.append(part)
        searches, test_part, refine_part = parts[:n_sets], parts[-2], parts[-1]
        logger.debug(f"{len(pool)} blinks to transplant: {n_search} for {n_sets} searches, "
                     f"{len(refine_part)} for refining, {n_test} for testing")

        def transplants(part, n_each):
            out = []
            for eye in eyes:
                ix = np.sort([k for e, k in part if e == eye])
                if len(ix) == 0:
                    continue
                out.append(self._transplant(d, eye, n=n_each * len(ix), seed=rng,
                                            cores=donors[eye][ix], **targs))
            return out
        train = [transplants(part, repeats) for part in searches]
        test, refine = transplants(test_part, 1), transplants(refine_part, 1)
        train = [trs for trs in train if sum(len(tr) for tr in trs)]
        if not train:
            raise ValueError("no blinks could be transplanted: the recording needs clean "
                             "stretches (longer than the window) to put them")

        if method == "kalman":
            pre, post = self._window(d, window)
            kb = (0, pre), (0, post)
            if bounds:
                kb = tuple(tuple(d._samples(v, rounding="up") for v in bounds[name])
                           if name in bounds else default
                           for name, default in zip(("margin_before", "margin_after"), kb))
            res = autotune.tune_blinks_kalman(train, d.fs, kalman_window, test=test,
                                              refine=refine, start=kalman_margin, bounds=kb,
                                              **kwargs)
        else:
            res = autotune.tune_blinks_mahot(
                train, test, refine, start=in_samples(start_pars, "start"),
                bounds=None if bounds is None else in_samples(bounds, "bounds"),
                fixed=None if fixed is None else in_samples(fixed, "fixed"),
                max_duration=max_duration, seed=rng, **kwargs)

        # in the units of blinks_interpolate()
        hist = {("winsize" if k == "smooth_winsize" else k):
                (v if k in ("loss", "stage", "search") else v / per_ms if k.startswith("rate_") else v * per_ms)
                for k, v in res.history.items()}
        res = replace(res, params=dict(method=method, **in_ms(res.params)),
                      tuned=in_ms(res.tuned), start=in_ms(res.start), bounds=in_ms(res.bounds),
                      history=hist, units="ms")
        logger.info(f"Tuned the blink interpolation on {res.n_blinks + res.n_refine} "
                    "transplanted blinks: "
                    f"error {res.loss_start:.4g} -> {res.loss:.4g}"
                    + (f" ({res.test_loss_start:.4g} -> {res.test_loss:.4g} on "
                       f"{res.n_test} test blinks)" if res.n_test else ""))
        return res

    @step
    @keephistory
    def blinks_extend_adaptive(self, eyes=[], max_margin: float=500, grid_step: float=25,
                               kernel="3min", window=None, sites: int=50, pad: float=100,
                               clearance: float=1000, kalman_window: float=500,
                               mode: str="multiplicative", max_core: float=500,
                               se: float=1.0,
                               min_eff: float=10, fallback: bool=True, seed=None,
                               inplace=None) -> "EyeData":
        """
        Extend the blinks to cover slow openings of the lid, with a margin
        tuned for each part of the recording.

        After some blinks the lid opens slowly: the first few hundred ms of
        valid samples after the dropout are too low and climb back to the
        pupil. These samples change at a pace the pupil could manage, so
        the blink detection (:meth:`blinks_detect`) does not find them, and
        the interpolation follows them. How slowly the lid opens differs
        between people and changes over a session, so a fixed margin does
        not fit.

        This method extends the end of each detected blink by a margin
        tuned on transplanted blinks (see
        :func:`~pypillometry.signal.autotune.tune_post_margins`): the
        artifacts of the blinks around each point of the recording
        (weighted with a Gaussian `kernel` over time) are pooled into their
        median, which keeps the slow opening (the same after all of them)
        and removes the fluctuations of the pupil after each single blink.
        Only the part where the pooled artifact lowers the signal counts.
        It is put into clean stretches of the recording and interpolated
        (Kalman smoother, see :meth:`blinks_interpolate`) with each margin
        from 0 to `max_margin` (in steps of `grid_step`), and the shortest
        margin that is about as good as the best one (within `se` standard
        errors) is used. Between these points, the margins of the blinks
        are interpolated.

        The extended blinks replace the ``"blink"`` layer of the pupil;
        blinks that overlap after extending are merged. Run it right after
        :meth:`blinks_detect` (and before masks that cover the samples
        after the blinks, e.g. :meth:`mask_transients`), then interpolate
        the stored blinks as they are (e.g.,
        ``blinks_interpolate(method="kalman")``, which replaces exactly the
        stored blinks). Running it
        again extends the blinks only a little more (their ends are then
        after the slow openings). Eyes whose pupil has interpolated samples
        are skipped with a warning, and so are eyes whose data are too
        fragmented for the tuning (no blink with a clean window, or no
        stretch of clean signal long enough for the transplanted blinks;
        the warning says how much is needed); such an eye gets the margins
        tuned on another eye instead (`fallback`).

        Parameters
        ----------
        eyes : str or list
            eyes to process; if empty, all eyes with pupil data
        max_margin : float, str or Quantity
            longest margin after a blink (in ms, or with units; default
            500 ms). Longer margins could mask the response of the pupil to
            the blink.
        grid_step : float, str or Quantity
            step of the margins that are tried (in ms, or with units;
            default 25 ms)
        kernel : float, str, Quantity or None
            standard deviation of the Gaussian weights of the blinks over
            time (in ms, or with units; default ``"3min"``); narrower
            follows faster changes, but with fewer blinks. `None`: one
            margin for the whole recording.
        window : tuple, optional
            time `(before, after)` the blinks that is transplanted (in ms,
            or with units); after the blink, it must be longer than
            `max_margin`. Default: ``(200, max_margin + 300)``.
        sites : int
            number of places in clean signal the pooled artifact is put
            into (more: more reliable, but slower)
        pad : float, str or Quantity
            clean signal on each side of a transplanted window that counts
            for the error (in ms, or with units)
        clearance : float, str or Quantity
            minimum distance of the transplanted blinks from blinks and
            missing samples of the recording (in ms, or with units)
        kalman_window : float, str or Quantity
            signal before and after each interpolated stretch that the
            Kalman smoother uses (in ms, or with units)
        mode : str
            ``"multiplicative"`` (default): the artifacts are ratios to the
            baseline (the lid covers a share of the pupil), for raw data
            (area or diameter), which must be positive; ``"additive"``:
            differences, e.g. for log-transformed data
        max_core : float, str, Quantity or None
            blinks longer than this (in ms, or with units) are not used for
            the artifacts (they still get a margin)
        se : float
            number of standard errors a margin may be worse than the best
            one; 0 uses the best one
        min_eff : float
            a warning is given where fewer blinks (effective number, with
            the weights of the kernel) are around
        fallback : bool
            an eye whose data are too fragmented for the tuning gets the
            margins tuned on another eye (at the times of its own blinks;
            with a warning; default True); False: its blinks are not
            extended
        seed : int, optional
            seed of the random numbers (places of the transplanted blinks)
        inplace : bool or None
            if `True`, make change in-place and return the object
            if `False`, make and return copy before making changes
            if `None`, use the object-level setting

        Returns
        -------
        :class:`~pypillometry.EyeData`
            the object with the extended blinks

        Raises
        ------
        ValueError
            if no eye has blinks (run :meth:`blinks_detect` first)

        Examples
        --------
        >>> d = d.pupil.blinks_detect().pupil.blinks_extend_adaptive()  # doctest: +SKIP
        >>> d = d.pupil.blinks_interpolate(method="kalman")  # doctest: +SKIP
        """
        self._d._require("pupil")
        obj = self._d._get_inplace(inplace)
        eyes = self._d._eyes_with(eyes, "pupil")
        max_ix = obj._samples(max_margin, rounding="up")
        step_ix = max(1, obj._samples(grid_step, rounding="nearest"))
        grid = np.arange(0, max_ix + 1, step_ix)
        if window is None:
            window = (200, max_ix * 1000 / obj.fs + 300)
        pre, post = self._window(obj, window)
        kernel_ix = None if kernel is None else obj._samples(kernel)
        max_core_ix = None if max_core is None else obj._samples(max_core)
        rng = np.random.default_rng(seed)
        excl = obj._excluded_mask()
        tuned, failed = {}, []      # eye -> result; (eye, blinks, error)
        for eye, blinks in self._blinks_to_extend(obj, eyes).items():
            key = f"{eye}_pupil"
            try:
                res = autotune.tune_post_margins(
                    obj.data[key], blinks, obj.fs, grid, (pre, post), kernel=kernel_ix,
                    sites=sites, pad=obj._samples(pad, rounding="up"),
                    clearance=obj._samples(clearance, rounding="up"),
                    kalman_window=obj._samples(kalman_window), mode=mode,
                    missing=self._other_unusable(obj, eye), max_core=max_core_ix,
                    min_eff=min_eff, se=se, seed=rng)
            except autotune.NoCleanSignal as e:
                failed.append((eye, blinks, e))
                continue
            tuned[eye] = res
            self._extend_blinks(obj, eye, blinks, res.margins, excl)
            m = res.centre_margins * 1000 / obj.fs
            logger.info(f"{key}: blinks extended by {m.min():.0f}-{m.max():.0f} ms after "
                        f"them (median {np.median(res.margins) * 1000 / obj.fs:.0f} ms; "
                        f"from {res.n_donors} blinks at {res.n_sites} places)")
        for eye, blinks, e in failed:
            key = f"{eye}_pupil"
            if fallback and tuned:
                other, res = next(iter(tuned.items()))
                # the margins of the other eye at the ends of these blinks
                margins = np.round(np.interp(blinks[:, 1], res.centres,
                                             res.centre_margins)).astype(int)
                self._extend_blinks(obj, eye, blinks, margins, excl)
                logger.warning(f"{key}: data too fragmented for tuning the margins ({e}); "
                               f"blinks extended with the margins of {other}_pupil")
            else:
                hints = (["a smaller `clearance` needs less clean signal"]
                         if str(e).startswith("no clean stretch") else [])
                if not fallback:
                    hints.append("`fallback=True` uses the margins of another eye")
                elif not tuned:
                    hints.append("no other eye could be tuned either")
                logger.warning(f"{key}: blinks not extended, the data are too fragmented "
                               f"for tuning the margins ({e})"
                               + "".join(f"; {h}" for h in hints))
        return obj

    @step
    @keephistory
    def blinks_extend_kink(self, eyes=[], k: float=4, max_margin: float=400,
                           slope_window="auto", n_clean: int=150, clearance: float=200,
                           mode: str="multiplicative", layer: str="blink",
                           fallback: bool=True, seed=None, inplace=None) -> "EyeData":
        """
        Extend each blink to the end of its reopening, found from the kink
        of the interpolation where it meets the data again.

        After some blinks the lid opens slowly: the first valid samples
        after the dropout are still too low and climb back to the pupil
        over a few hundred ms. When a blink is interpolated only up to the
        end of its dropout, the interpolation follows them. This method
        extends each blink on its own until the data after it are no longer
        part of the reopening.

        For each blink and each margin after the end of its core (its last
        missing sample), the blink is bridged by a straight line from the
        signal just before it to the signal at the end of the margin, and
        the slope of the data from there on is compared with the slope of
        the line (both from straight lines fitted to `slope_window`). While
        the lid is still opening, the data rise much more steeply than the
        line: the interpolation has a kink where it meets the data. As the
        margin moves past the reopening, the kink shrinks to the size of
        the kinks the pupil makes by itself. These are measured in the same
        recording: the gaps of the blinks are put into clean stretches
        (`n_clean`, at least `clearance` away from blinks and missing data)
        and bridged in the same way. A kink counts as reopening if it is
        larger than the median of the clean kinks plus `k` times their
        spread (1.4826 x median absolute deviation) at the same margin. The
        margin of a blink is the end of its reopening: where its kinks
        first stay below this threshold for at least twice `slope_window`
        (shorter dips below it are noise). Anything later, e.g. another
        dip of the signal, does not extend the blink. The reopening also
        ends where the data after the margins are missing or masked for as
        long (e.g., the next blink, a partial blink or another mask);
        shorter gaps are bridged. Blinks without signal just before them
        are not extended.

        The extended blinks replace the ``"blink"`` layer of the pupil (or
        go into `layer`, see below); blinks that overlap after extending
        are merged. Run it right after :meth:`blinks_detect` (and
        :meth:`blinks_merge_close`), before :meth:`blinks_interpolate`.
        Running it again extends the blinks again from their new ends
        (with a warning). Eyes whose pupil has interpolated samples are
        skipped with a warning.

        Parameters
        ----------
        eyes : str or list
            eyes to process; if empty, all eyes with pupil data
        k : float
            how much larger than the kinks of the pupil a kink must be to
            count as reopening (in multiples of their spread). Smaller
            values extend more (also after some blinks without a slow
            reopening), larger values extend less (only clear reopenings);
            useful values are about 3 to 6.
        max_margin : float, str or Quantity
            longest margin after the end of the core of a blink (in ms, or
            with units; default 400 ms)
        slope_window : "auto", float, str or Quantity
            length of the straight lines fitted to the data before the
            blink and after each margin (in ms, or with units); "auto":
            20 ms, at least 5 samples. The kinks are also averaged over this
            many neighbouring margins, and the reopening ends only where
            the kinks stay below the threshold for twice this.
        n_clean : int
            number of gaps put into clean stretches for the kinks of the
            pupil
        clearance : float, str or Quantity
            minimum distance of these stretches from missing samples,
            blinks and the longest margin after them (in ms, or with units)
        mode : str
            ``"multiplicative"`` (default): kinks relative to the signal
            before the blink, for raw data (area or diameter);
            ``"additive"``: in data units, e.g. for log-transformed data
        layer : str
            ``"blink"`` (default): the extended blinks replace the blinks;
            another name: the extended blinks go into this layer (replacing
            it) and the blinks stay as they are, e.g. to compare both in
            :func:`~pypillometry.view`
        fallback : bool
            an eye whose data have too few clean stretches uses the
            threshold of another eye (with a warning; default True); False:
            its blinks are not extended
        seed : int, optional
            seed of the random numbers (places of the clean stretches)
        inplace : bool or None
            if `True`, make change in-place and return the object
            if `False`, make and return copy before making changes
            if `None`, use the object-level setting

        Returns
        -------
        :class:`~pypillometry.EyeData`
            the object with the extended blinks

        Raises
        ------
        ValueError
            if no eye has blinks (run :meth:`blinks_detect` first)

        See Also
        --------
        blinks_extend_adaptive : margins tuned on transplanted blinks, the
            same for all blinks around a point in time

        Examples
        --------
        >>> d = d.pupil.blinks_detect().pupil.blinks_extend_kink()  # doctest: +SKIP
        >>> d = d.pupil.blinks_interpolate(method="kalman")  # doctest: +SKIP
        """
        self._d._require("pupil")
        obj = self._d._get_inplace(inplace)
        eyes = self._d._eyes_with(eyes, "pupil")
        # earlier runs that extended the blinks (not only another layer)
        if layer == "blink" and any(
                ev.get("funcname") == "pupil.blinks_extend_kink"
                and ("layer=" not in ev["funcstring"] or "layer='blink'" in ev["funcstring"])
                for ev in getattr(obj, "history", None) or []):
            logger.warning("the blinks were extended with blinks_extend_kink() before; they "
                           "are extended again from their new ends")
        res = self._kink_margins(obj, eyes, k, max_margin, slope_window, n_clean, clearance,
                                 mode, fallback, seed)
        excl = obj._excluded_mask()
        notes = []
        for eye, r in res.items():
            key = f"{eye}_pupil"
            blinks, margins = r["blinks"], r["margins"]
            new_ends = np.maximum(blinks[:, 1], r["core_ends"] + np.maximum(margins, 0))
            self._extend_blinks(obj, eye, blinks, new_ends - blinks[:, 1], excl, layer)
            s = r["check"].summary()
            note = (f"{key}: {s['extended_pct']:.0f}% of the blinks extended beyond their "
                    f"detected end (median +{s['median_extension_ms']:.0f} ms); "
                    f"{s['expected_pct']:.0f}% expected by chance")
            no_signal = int(np.sum(margins < 0))
            logger.info(note + (f"; {no_signal} blinks without signal before them not "
                                "extended" if no_signal else ""))
            notes.append(note)
        if notes:
            obj._history_note = "; ".join(notes)
        return obj

    def blinks_check_kink(self, eyes=[], k: float=4, max_margin: float=400,
                          slope_window="auto", n_clean: int=150, clearance: float=200,
                          mode: str="multiplicative", fallback: bool=True,
                          seed=None) -> "KinkCheck":
        """
        Check whether slow reopenings after blinks are a problem in the
        data: how many blinks :meth:`blinks_extend_kink` would extend
        beyond their detected end, and by how much.

        The blinks are extended as in :meth:`blinks_extend_kink` (same
        parameters), without changing the data. The extension of a blink
        is how far its new end lies beyond the end from
        :meth:`blinks_detect` (0 if not extended). For comparison, the
        gaps in clean stretches (which give the threshold) are extended in
        the same way, each up to the detected end of the blink whose gap it
        is: the share of extended clean gaps is the share expected by
        chance. Many more extended blinks than that, or long extensions,
        mean that the lid often opens slowly after the detected blinks.

        Parameters
        ----------
        eyes, k, max_margin, slope_window, n_clean, clearance, mode, fallback, seed
            as in :meth:`blinks_extend_kink`

        Returns
        -------
        :class:`~pypillometry.signal.blinkkink.KinkCheck`
            the result per eye: the blinks with their extension (metadata
            ``extension_ms``), the summary (``.to_dict()``) and plots
            (``.plot()``, ``.plot_blinks(d)``)

        Raises
        ------
        ValueError
            if no eye has blinks (run :meth:`blinks_detect` first)

        Examples
        --------
        >>> d = d.pupil.blinks_detect()  # doctest: +SKIP
        >>> check = d.pupil.blinks_check_kink()  # doctest: +SKIP
        >>> check.to_dict()["left"]["extended_pct"]  # doctest: +SKIP
        >>> check.plot_blinks(d, "left")  # doctest: +SKIP
        """
        from ..signal import blinkkink
        self._d._require("pupil")
        obj = self._d
        eyes = self._d._eyes_with(eyes, "pupil")
        res = self._kink_margins(obj, eyes, k, max_margin, slope_window, n_clean, clearance,
                                 mode, fallback, seed)
        return blinkkink.KinkCheck({eye: r["check"] for eye, r in res.items()}, k)

    def _blinks_to_extend(self, obj, eyes) -> dict:
        """
        The blinks (samples, sorted) of the pupil of each eye in `eyes`
        that can be extended; eyes with interpolated samples or without
        blinks are left out (with a warning). Raises a ValueError if no
        eye has blinks.
        """
        found = {eye: np.array([(int(a), int(b)) for a, b in
                                obj.get_blinks(eye, "pupil", units="samples")[f"{eye}_pupil"]],
                               dtype=int).reshape(-1, 2) for eye in eyes}
        if not any(len(b) for b in found.values()):
            raise ValueError(f"no blinks in {', '.join(f'{e}_pupil' for e in eyes)}; "
                             "detect them first with d.pupil.blinks_detect()")
        out = {}
        for eye, blinks in found.items():
            key = f"{eye}_pupil"
            if obj.data.get_layer(key, "interpolated").any():
                logger.warning(f"{key} has interpolated samples; extending the blinks "
                               "skipped (extend them before interpolating)")
            elif len(blinks) == 0:
                logger.warning(f"{key}: no blinks to extend")
            else:
                out[eye] = blinks[np.argsort(blinks[:, 0])]
        return out

    def _kink_margins(self, obj, eyes, k, max_margin, slope_window, n_clean, clearance,
                      mode, fallback, seed) -> dict:
        """
        The margins of :meth:`blinks_extend_kink` for each eye: dict eye ->
        dict with ``blinks`` (samples), ``core_ends``, ``margins`` (samples
        after the core ends, -1 without signal before the blink) and
        ``check`` (:class:`~pypillometry.signal.blinkkink.KinkEye`).
        """
        from ..signal import blinkkink
        if mode not in ("multiplicative", "additive"):
            raise ValueError(f"mode must be 'multiplicative' or 'additive', got {mode!r}")
        max_ix = obj._samples(max_margin, rounding="up")
        width = (max(5, obj._samples(20, rounding="nearest")) if slope_window == "auto"
                 else max(3, obj._samples(slope_window, rounding="nearest")))
        level_window = max(width, obj._samples(100))
        clearance_ix = obj._samples(clearance, rounding="up")
        rng = np.random.default_rng(seed)
        common = dict(level_window=level_window, mode=mode)
        done, clean, failed = {}, {}, []
        for eye, blinks in self._blinks_to_extend(obj, eyes).items():
            sy, other = obj.data[f"{eye}_pupil"], self._other_unusable(obj, eye)
            done[eye] = (blinks, blinkkink.kink_curves(sy, blinks, obj.fs, max_ix, width,
                                                       unusable=other, **common))
            try:
                clean[eye] = blinkkink.clean_kink_curves(
                    sy, blinks, obj.fs, max_ix, width, n_clean=n_clean,
                    clearance=clearance_ix, unusable=other, seed=rng, return_donors=True,
                    **common)
            except autotune.NoCleanSignal as e:
                failed.append((eye, e))
        thresholds = {eye: blinkkink.kink_thresholds(c, k, smooth=width)
                      for eye, (c, _) in clean.items()}
        source = {eye: eye for eye in clean}
        for eye, e in failed:
            key = f"{eye}_pupil"
            if fallback and clean:
                src = source[eye] = next(iter(clean))
                logger.warning(f"{key}: {e}; the threshold of {src}_pupil is used")
            else:
                del done[eye]
                hint = ("; `fallback=True` uses the threshold of another eye" if not fallback
                        else "; no other eye has enough clean signal either")
                logger.warning(f"{key}: blinks not extended ({e}{hint})")
        ms = 1000 / obj.fs
        out = {}
        for eye, (blinks, curves) in done.items():
            src = source[eye]
            thr = thresholds[src]
            core_ends = blinkkink._core_ends(obj.data[f"{eye}_pupil"], blinks)
            margins = blinkkink.kink_margins(curves, thr, min_below=2 * width)
            ext = np.where(margins >= 0,
                           np.maximum(core_ends + margins - blinks[:, 1], 0) * ms, np.nan)
            # the clean gaps up to the detected end of the blink whose gap they are
            cc, donors = clean[src]
            src_blinks = done[src][0]
            cm = blinkkink.kink_margins(cc, thr, min_below=2 * width)
            offset = src_blinks[donors, 1] - blinkkink._core_ends(
                obj.data[f"{src}_pupil"], src_blinks)[donors]
            clean_ext = np.maximum(cm - offset, 0)[cm >= 0] * ms
            ivs = obj.get_blinks(eye, "pupil", units="ms")[f"{eye}_pupil"]
            ivs = ivs._copy_with(event_meta=dict(
                extension_ms=ext, core_ms=(core_ends - blinks[:, 0]) * ms,
                margin_ms=np.where(margins >= 0, margins * ms, np.nan)))
            with warnings.catch_warnings():     # margins without any kink
                warnings.simplefilter("ignore", RuntimeWarning)
                clean_median = np.nanmedian(cc, axis=0)
            check = blinkkink.KinkEye(
                blinks=ivs, clean_extension_ms=clean_ext,
                margins_ms=np.arange(curves.shape[1]) * ms, curves=curves,
                clean_median=clean_median, threshold=thr, threshold_from=src)
            out[eye] = dict(blinks=blinks, core_ends=core_ends, margins=margins, check=check)
        return out

    @staticmethod
    def _extend_blinks(obj, eye, blinks, margins, excl, layer="blink") -> None:
        """Store the `blinks` (samples) of `eye` extended by `margins` after
        them: through the mask, clipped to the data, without the excluded
        periods `excl`, overlapping blinks merged; as the blinks, or in
        `layer` of the pupil (replacing it) if that is not "blink"."""
        extended = Intervals(np.c_[blinks[:, 0], blinks[:, 1] + margins].tolist(),
                             "samples").to_mask(obj).astype(bool)
        if layer != "blink":
            obj.data.set_layer(f"{eye}_pupil", layer, extended & ~excl, replace=True)
            return
        obj.set_blinks(Intervals(Intervals.from_mask(extended & ~excl).intervals,
                                 "samples", label=f"{eye}_pupil_blinks"),
                       eyes=[eye], variables=["pupil"])

    def _interpolate_kalman(self, obj, eye, blinkwindow_ix, optimize, margin,
                            partial=False) -> tuple[np.ndarray, np.ndarray]:
        """blinks of `eye` in `obj` interpolated with
        :func:`~pypillometry.signal.preproc.interpolate_blinks_kalman`;
        returns the signal and the interpolated samples"""
        bls = self._blinks_to_interpolate(obj, eye, partial)
        excl = obj._excluded_mask()
        if margin is None:      # exactly the stored blinks
            inblink = bls.to_mask(obj).astype(bool)
        else:                   # their cores and the transients around them
            margin_ix = obj._samples(margin, rounding="up")
            stretches = preproc.blink_stretches(obj.data[eye, "pupil"], bls, margin_ix)
            inblink = Intervals(stretches.tolist(), "samples").to_mask(obj).astype(bool)
        blinks = Intervals.from_mask(inblink & ~excl).intervals
        # unusable samples (other masks, excluded periods) are no observations
        missing = excl | np.isnan(obj.get_values(eye, "pupil", "strict"))
        syr, interpolated, model = preproc.interpolate_blinks_kalman(
            obj.data[eye, "pupil"], blinks, obj.fs, blinkwindow_ix, missing=missing,
            optimize=optimize)
        if model is not None:
            pars = ", ".join(f"{k}={v:.4g}" for k, v in model.params.items())
            (logger.info if optimize else logger.debug)(
                f"{eye}_pupil: Kalman interpolation model {pars}")
        return syr, interpolated

    def _interpolate_mahot(self, obj, eye, blinkwindow_ix, winsize, rate_onset, rate_offset,
                           margin, interp_type, max_duration, level=None,
                           partial=False) -> tuple[np.ndarray, np.ndarray]:
        """blinks of `eye` in `obj` interpolated with
        :func:`~pypillometry.signal.preproc.interpolate_blinks_mahot`;
        returns the signal and the interpolated samples"""
        # parameters in sampling units (from ms)
        winsize_ix = _velocity_window(self._d, winsize)
        margin_ix=self._d._samples(margin, rounding="up")
        max_ix = None if max_duration is None else self._d._samples(max_duration)
        bls = self._blinks_to_interpolate(obj, eye, partial)
        
        # Use raw data for velocity computation - blink_onsets_mahot handles NaN/zeros internally
        # Don't use mask-applied data here because the mask includes blink regions,
        # which would smooth out the velocity transitions we need to detect boundaries
        pupil_data = obj.data[eye,"pupil"]
        
        # rates per sample
        key = f"{eye}_pupil"
        # the local level (rates in %/ms) from the samples usable under
        # "strict", apart from the blinks (as in the other functions)
        policy = _without_layer(_without_layer("strict", "blink"), "partial_blink")
        level_data = np.where(obj.data.get_policy_mask(key, policy).astype(bool),
                              np.nan, np.asarray(pupil_data, dtype=float))
        onset_ix = self._rate_per_sample(key, pupil_data, winsize_ix, rate_onset, "rate_onset",
                                         level, level_data)
        offset_ix = self._rate_per_sample(key, pupil_data, winsize_ix, rate_offset,
                                          "rate_offset", level, level_data)
        # samples that are masked for other reasons than blinks (e.g., by the
        # user or mask_signal, excluded periods) keep their values but must
        # not be anchor points (as for the Kalman interpolation)
        syr, interpolated, skipped = preproc.interpolate_blinks_mahot(
            pupil_data, bls, winsize_ix, onset_ix, offset_ix,
            margin_ix, blinkwindow_ix, interp_type=interp_type, tx=obj.tx,
            missing=self._other_unusable(obj, eye, partial), max_duration=max_ix)
        # the first one as a warning, the others in a summary (details: DEBUG)
        for i, (ix, (t1, t2, t3, t4), reason) in enumerate(skipped):
            log = logger.warning if i == 0 else logger.debug
            log(f"Skipping blink {ix} for {eye}: {reason} "
                f"(t1={t1}, t2={t2}, t3={t3}, t4={t4})")
        if len(skipped) > 1:
            reasons = Counter(reason.split(" (")[0] for _, _, reason in skipped)
            logger.warning(f"Skipped {len(skipped)} of {len(bls)} blinks for {eye} ("
                           + ", ".join(f"{n}: {r}" for r, n in reasons.items())
                           + "); details with pp.logging_set_level('DEBUG')")
        return syr, interpolated

    @step
    @keephistory
    def blinks_interpolate(self, eyes: str|list=[],
                                 store_as: str="pupil",
                                 method: str="mahot",
                                 blinkwindow: float=500, partial: bool=False,
                                 inplace=None, **kwargs) -> "EyeData":
        """Interpolating blinks in the pupillary signal.

        The blinks to interpolate are taken from the blinks stored in the object,
        so blinks have to be detected first (e.g., using :meth:`blinks_detect`).
        The interpolated samples get the ``"interpolated"`` layer (on the
        variable they are stored in, see `store_as`): they are used under the
        default mask policy and masked under the ``"strict"`` one (see
        :meth:`~pypillometry.EyeData.mask`); the interpolated blinks
        can be retrieved with
        :meth:`~pypillometry.EyeData.get_interpolated`.

        Methods:

        - ``"mahot"`` (default): the method by Mahot (2013). The on- and
          offsets of each blink are refined using the velocity profile, and
          the blink is replaced by a cubic curve through four anchor points
          around it. Blinks that are so close that the anchor points of one
          fall into the other are merged and interpolated together.
          Blinks with an anchor point that is masked for another reason
          (e.g., by :meth:`~pypillometry.EyeData.mask_intervals`, an
          excluded period or interpolated before) are skipped with a
          warning. This procedure relies heavily on eye-balling (reconstructing
          visually convincing signal), so it can help to inspect the result
          visually (e.g., using
          :meth:`d.plot.plot_blinks() <pypillometry.plot.PlotNamespace.plot_blinks>`)
          to set good parameter values for `winsize`, `rate_onset`,
          `rate_offset` and `margin` (see paper linked below).
        - ``"kalman"``: the blink samples are replaced by their expected
          value given the signal around them (Kalman smoother). Around each
          blink, `blinkwindow` before and after it is used, after removing a
          linear trend; the signal is modelled as a smooth Gauss-Markov
          process (a fast and a slow Matérn process, smoothness 3/2) plus
          measurement noise. The time scales of the components are fixed
          and the noise level is estimated from the data (with
          ``optimize=True``, all parameters are fitted, which is much
          slower). By default, exactly the stored blinks are replaced (as
          detected, which includes the transients around the dropout, or
          as extended by :meth:`blinks_extend_adaptive`); with `margin`,
          each blink is replaced from its core (its first to its last
          missing sample; the whole blink if it has none) with `margin`
          before and after it (see :meth:`blinks_optimize_parameters`).

        Each method has its own parameters (see below), passed as keyword
        arguments. Parameters of another method are ignored with a warning,
        so that the method can be switched quickly.

        Parameters
        ----------
        eyes : str or list
            str or list of eyes to process; if empty, all available eyes are processed
        store_as : str
            how to store the interpolated data; either "pupil" (default) which replaces
            the original pupil data or a string that will be used as the new variable
            name in the data (e.g., "pupilinterp")
        method : str
            method to use: ``"mahot"`` (default) or ``"kalman"``
        blinkwindow : float, str or Quantity
            how much time before and after each blink to use (in ms, or with
            units); for ``"mahot"``, the window in which the on- and offsets
            are searched; for ``"kalman"``, the signal the blink is
            predicted from
        partial : bool
            also interpolate the partial blinks (see
            :meth:`blinks_detect_partial`; default False)
        inplace : bool or None
            if `True`, make change in-place and return the object
            if `False`, make and return copy before making changes
            if `None`, use the object-level setting
        **kwargs
            parameters of the method (see below)

        Other Parameters
        ----------------
        winsize : float, str or Quantity
            ``"mahot"``: size of the Savitzky-Golay window (in ms, or with
            units; rounded to the nearest odd number of samples, at least 5);
            default 30
        rate_onset : float or str
            ``"mahot"``: how fast the pupil has to fall to find the start of
            the closing around each blink; default ``"2sd"``

            - ``"<k>sd"``: k robust standard deviations of the velocity of
              the recording (see :meth:`blinks_detect`), which works in any
              units
            - ``"<p>%/ms"``: p percent of the local pupil size per
              millisecond
            - a number: rate in pupil units per millisecond (e.g., 5.0)
        rate_offset : float or str
            ``"mahot"``: how fast the pupil has to rise to find the end of
            the reopening; default ``"2sd"`` (same forms)
        level : dict, optional
            ``"mahot"``: settings of the local pupil size that rates in
            ``"%/ms"`` refer to (``scales``, ``min_coverage``, ``max_dev``;
            see :meth:`~pypillometry.EyeData.local_level`); default: its
            defaults
        margin : Tuple[float,float] or Quantity
            ``"mahot"``: margin that is subtracted/added to onset and offset
            (in ms, or with units, e.g. ``(10, 30) * u.ms``); default
            ``(10, 30)``. ``"kalman"``: time before and after the core of
            each blink that is replaced too (the transients); default
            `None`: exactly the stored blinks
        interp_type : str
            ``"mahot"``: type of interpolation accepted by
            :func:`scipy.interpolate.interp1d()`; default ``"cubic"``. A
            blink whose anchor points are close on one side (because of a
            neighbouring blink) gets a monotone curve
            (:class:`scipy.interpolate.PchipInterpolator`) instead of the
            cubic, which would overshoot.
        max_duration : float, str, Quantity or None
            ``"mahot"``: maximum duration (in ms, or with units) of a stretch
            that is interpolated; blinks that are longer (with their margins,
            or after merging with neighbouring blinks whose anchor points
            overlap) are skipped with a warning; default 2000, `None`: no
            limit
        optimize : bool
            ``"kalman"``: fit all parameters of the model to the data
            instead of using the defaults; much slower, and usually changes
            the result little; default False

        Returns
        -------
        EyeData
            the object with the interpolated pupil data

        Raises
        ------
        ValueError
            if `method` is unknown
        TypeError
            if a keyword argument is not a parameter of any method

        References
        ----------
        Mahot, 2013:
        https://figshare.com/articles/A_simple_way_to_reconstruct_pupil_size_during_eye_blinks/688001.
        """
        pars = _interp_params(method, kwargs)
        self._d._require("pupil")
        obj = self._d._get_inplace(inplace)
        eyes=self._d._eyes_with(eyes, "pupil")
        blinkwindow_ix=self._d._samples(blinkwindow)

        for eye in eyes:
            logger.debug(f"Interpolating blinks for eye {eye} ({method})")
            if method == "kalman":
                syr, interpolated = self._interpolate_kalman(obj, eye, blinkwindow_ix,
                                                             partial=partial, **pars)
            else:
                syr, interpolated = self._interpolate_mahot(obj, eye, blinkwindow_ix,
                                                            partial=partial, **pars)

            # store interpolated data (with the masks and layers of the
            # pupil) and set the interpolated layer
            key, target = f"{eye}_pupil", f"{eye}_{store_as}"
            if target == key:
                obj.data.set_with_mask(key, syr, preserve_mask=True)
            else:
                obj.data._set_channel(target, syr, obj.data.layers[key])
            obj.data.set_layer(target, "interpolated", interpolated)
            logger.debug(f"Interpolated {interpolated.sum()} samples for {eye}")

        return obj
            


    def spectrum(self, eyes=[], variable: str="pupil", window="200 s",
                 overlap: float=0.5, max_missing: float=0.3, scale: str="original",
                 policy="default") -> dict[str, "Spectrum"]:
        """
        Power spectrum of the pupil size (Welch's method for data with gaps).

        The signal is cut into overlapping windows within the periods that
        are not excluded (see :meth:`~pypillometry.EyeData.exclude_intervals`).
        Windows with too many unusable samples are skipped; the gaps in the
        other windows are bridged linearly, and the periodograms of the
        windows are averaged (see :func:`~pypillometry.signal.spectrum`).
        Nothing has to be interpolated before, but blinks should be
        detected, so that they are treated as gaps.

        Parameters
        ----------
        eyes : str or list
            eyes to process; if empty, all eyes with the variable
        variable : str
            variable to use (default ``"pupil"``)
        window : float, str or Quantity
            length of the windows (plain numbers are ms; default 200 s);
            the lowest frequency is one cycle per window
        overlap : float
            overlap of neighbouring windows as a fraction of their length
            (default 0.5)
        max_missing : float
            windows with a larger fraction of unusable samples are skipped
            (default 0.3)
        scale : {"original", "log%"}
            ``"original"`` (default): spectrum of the signal in its units;
            ``"log%"``: of :math:`100 \\log(x / \\mathrm{median})`, the change
            relative to the median in percent, which makes recordings
            with different pupil units comparable
        policy : str, MaskPolicy or list of str
            mask policy that decides which samples are usable (see
            :meth:`~pypillometry.EyeData.mask`); default ``"default"``

        Returns
        -------
        dict
            :class:`~pypillometry.signal.Spectrum` (frequencies in Hz,
            power spectral density in units squared per Hz) for each eye,
            with keys like ``"left_pupil"``

        See Also
        --------
        pypillometry.plot.PlotNamespace.plot_pupil_spectrum : plot the spectra

        Examples
        --------
        >>> d = d.pupil.blinks_detect()  # doctest: +SKIP
        >>> sp = d.pupil.spectrum(window="100 s")["left_pupil"]  # doctest: +SKIP
        >>> sp.freqs, sp.power  # doctest: +SKIP
        """
        from ..signal.spectral import spectrum
        if scale not in ("original", "log%"):
            raise ValueError(f"scale must be 'original' or 'log%', got {scale!r}")
        d = self._d
        d._require(variable)
        segments = d.get_included("samples").intervals
        out = {}
        for eye in d._eyes_with(eyes, variable):
            x = d.get_values(eye, variable, policy)
            if scale == "log%":
                with np.errstate(invalid="ignore", divide="ignore"):
                    x = np.where(x > 0, x, np.nan)
                    x = 100.0 * np.log(x / np.nanmedian(x))
            out[f"{eye}_{variable}"] = spectrum(x, d.fs, window=window, overlap=overlap,
                                                max_missing=max_missing, segments=segments)
        return out

    @step
    @keephistory
    def estimate_baseline(self, eyes=[], variable="pupil",
                                method: str="envelope_iter_bspline_2", policy="default",
                                inplace=None, **kwargs) -> "EyeData":
        """
        Apply one of the baseline-estimation methods.

        The baseline is estimated from the usable samples under the mask
        `policy` (by default, interpolated samples are used, see
        :meth:`~pypillometry.EyeData.mask`). The unusable samples
        (masked or NaN, e.g., blinks that were not interpolated or the
        excluded periods) are bridged linearly between their neighbours.
        Interpolate blinks first (see :meth:`blinks_interpolate`) to
        use a better reconstruction than a straight line.
        
        Parameters
        ----------
        eyes : list or str
            str or list of eyes to process; if empty, all available eyes are processed
        variable : str
            default is to use the "pupil" but it could be used to process, e.g., 
            interpolated pupil data stored in a different variables, e.g., "pupilinterp"
        method : str
            - "envelope_iter_bspline_1":
              :func:`~pypillometry.signal.baseline.baseline_envelope_iter_bspline`
              with one iteration
            - "envelope_iter_bspline_2" (default):
              :func:`~pypillometry.signal.baseline.baseline_envelope_iter_bspline`
              with two iterations
        policy : str, MaskPolicy or list of str
            mask policy that decides which samples are usable (see
            :meth:`~pypillometry.EyeData.mask`); default ``"default"``
        inplace : bool or None
            if `True`, make change in-place and return the object
            if `False`, make and return copy before making changes                                        
            if `None`, use the object-level setting
        **kwargs : dict
            named arguments passed to the low-level function in
            :mod:`pypillometry.signal.baseline`.
            
        Returns
        -------
        EyeData
            object with baseline estimated (stored in ``data[eye, "baseline"]``)

        Raises
        ------
        ValueError
            if `method` is unknown or no sample is usable

        References
        ----------
        Mittner, M., & Groot, J. M. (2025). A novel method for modeling tonic and
        phasic pupil dynamics in humans. *Behavior Research Methods*, 57(9), 233.
        https://doi.org/10.3758/s13428-025-02755-7
        """
        from scipy import interpolate
        self._d._require(variable)
        obj = self._d._get_inplace(inplace)
        if not isinstance(variable, str):
            logger.warning("variable must be a string; using default 'pupil'")
            variable="pupil"
        eyes=self._d._eyes_with(eyes, variable)

        for eye in eyes:
            logger.debug("Estimating baseline for eye %s"%eye)
            sy = self._d.get_values(eye, variable, policy)
            unusable = np.isnan(sy)
            if unusable.all():
                raise ValueError(f"'{eye}_{variable}' has no usable samples; the "
                                 "baseline cannot be estimated")
            if unusable.any():
                logger.info(f"{eye}_{variable}: {unusable.sum()} unusable samples "
                            "(masked or NaN) bridged linearly for the baseline")
                sy = _bridge_gaps(sy)

            if method=="envelope_iter_bspline_2":
                txd,syd,base2,base1=baseline.baseline_envelope_iter_bspline(self._d.tx, sy,
                                                                            self._d.events.onsets,self._d.fs,**kwargs)
                f=interpolate.interp1d(txd, base2, kind="cubic", bounds_error=False, fill_value="extrapolate")
                obj.data[eye,"baseline"]=f(self._d.tx)
            elif method=="envelope_iter_bspline_1": 
                txd,syd,base2,base1=baseline.baseline_envelope_iter_bspline(self._d.tx, sy,
                                                                            self._d.events.onsets,self._d.fs,**kwargs)
                f=interpolate.interp1d(txd, base1, kind="cubic", bounds_error=False, fill_value="extrapolate")
                obj.data[eye,"baseline"]=f(self._d.tx)
            else:
                raise ValueError("Undefined method for baseline estimation: %s"%method)         
            
        return obj
        
    @step
    @keephistory
    def estimate_response(self, 
                          eyes=[], 
                          npar: str|float="free", tmax: str|float="free", 
                          verbose: int=50,
                          bounds: dict={"npar":(1,20), "tmax":(100,2000)},
                          min_valid: float=0.5,
                          policy="default",
                          inplace=None) -> "EyeData":
        """
        Estimate pupil-response based on event-onsets, see
        :func:`~pypillometry.signal.pupil.pupil_response`.

        The model has one response per event in ``d.events``: *all* events
        are used, whatever their label. To use only some of them, set the
        events first, e.g. ``d.set_events(d.events.filter("stim"))`` on a
        copy of the data.

        If a baseline has been estimated (see :meth:`estimate_baseline`),
        it is subtracted from the pupil signal before estimating the response;
        otherwise, a baseline of zero is used.

        Only the samples where the pupil (and its baseline, if any) is
        usable under the mask `policy` are used for the
        fit: by default, NaN, masked samples (e.g., blinks applied as mask)
        and the excluded periods (see
        :meth:`~pypillometry.EyeData.exclude_intervals`, e.g., breaks)
        are not used, interpolated samples (e.g., blinks) are. For each
        event, the share of its whole response that falls on usable samples
        (`valid`) and the share that falls on real data (`observed`:
        usable under the ``"strict"`` policy, i.e., not interpolated either)
        are stored with the parameters (weighted by the response, see
        :func:`~pypillometry.signal.pupil.pupil_response_coverage`). Events
        with a `valid` share below `min_valid` are left out of the fit;
        their coefficient is NaN.

        Parameters
        ----------
        eyes : list or str
            str or list of eyes to process; if empty, all available eyes are processed
        npar : float or str
            npar-parameter for the canonical response-function or "free";
            in case of "free", the function optimizes for this parameter
        tmax : float or str
            tmax-parameter for the canonical response-function or "free";
            in case of "free", the function optimizes for this parameter
        verbose : int
            verbosity level, passed on to
            :func:`~pypillometry.signal.pupil.pupil_response`
        bounds : dict
            in case that one or both parameters are estimated, give the lower
            and upper bounds for the parameters        
        min_valid : float
            events whose share `valid` is below this are left out of the
            fit (coefficient NaN), as their amplitude cannot be estimated
            reliably; default 0.5; 0 uses all events
        policy : str, MaskPolicy or list of str
            mask policy that decides which samples are usable (see
            :meth:`~pypillometry.EyeData.mask`); default ``"default"``
        inplace : bool or None
            if `True`, make change in-place and return the object
            if `False`, make and return copy before making changes                                        
            if `None`, use the object-level setting

        Returns
        -------
        EyeData
            the object with the estimated response

        Raises
        ------
        ValueError
            if the object has no events

        Notes
        -----
        The predicted response is stored in ``data[eye, "response"]``; the
        estimated parameters (`npar`, `tmax`, the coefficients `coef` and the
        `bounds`) are stored in ``params["response"]["<eye>_pupil"]`` (e.g.,
        ``params["response"]["left_pupil"]``), together with
        the shares `valid` and `observed` (0-1, one per event; of the whole
        response, so that an event near the end, whose response is mostly
        after the data, has a small share and a NaN coefficient). They
        are dropped when the events change (e.g., by
        :meth:`~pypillometry.EyeData.set_events` or
        :meth:`~pypillometry.EyeData.crop`).

        References
        ----------
        Mittner, M., & Groot, J. M. (2025). A novel method for modeling tonic and
        phasic pupil dynamics in humans. *Behavior Research Methods*, 57(9), 233.
        https://doi.org/10.3758/s13428-025-02755-7
        """
        self._d._require("pupil")
        obj = self._d._get_inplace(inplace)
        eyes=self._d._eyes_with(eyes, "pupil")

        if len(obj.events) == 0:
            raise ValueError("estimate_response needs events (one response per event); "
                             "the object has none (see set_events)")
        # replace the parameters of the processed eyes only
        obj.params["response"] = dict(obj.params.get("response", {}))
        for eye in eyes:
            logger.debug("Estimating response for eye %s"%eye)
            has_base = eye+"_baseline" in obj.data.keys()
            if not has_base:
                logger.warning("Eye %s: no baseline estimated yet, using zero as baseline"%eye)
                base=np.zeros(len(obj.tx))
            else:
                base=obj.data[eye,"baseline"]

            def usable(pol):
                """samples where the pupil and its baseline are usable under `pol`"""
                ok = ~obj.mask(eye, "pupil", pol)
                return ok & ~obj.mask(eye, "baseline", pol) if has_base else ok

            syd = obj.data[eye,"pupil"]-base
            valid = usable(policy) & np.isfinite(syd)
            pred, coef, npar_est, tmax_est, x1=pupil.pupil_response(obj.tx, syd, 
                                                            obj.events.onsets, obj.fs, 
                                                            npar=npar, tmax=tmax, verbose=verbose,
                                                            bounds=bounds, valid=valid,
                                                            min_valid=min_valid)
            # shares of the whole response (the part after the end is missing)
            total = pupil._kernel_sum(npar_est, tmax_est, obj.fs)
            share_valid = pupil.pupil_response_coverage(x1, valid, total)
            nout = int(np.sum(np.isnan(coef)))
            if nout > 0:
                logger.info(f"Eye {eye}: {nout} of {len(coef)} events left out of the "
                            f"response fit (less than {min_valid:g} of their response "
                            "on usable samples); their coefficient is NaN")
            share_observed = pupil.pupil_response_coverage(x1, usable("strict"), total)
            
            obj.data[eye+"_response"]=pred

            obj.params["response"][f"{eye}_pupil"]={"npar":npar_est,
                                "npar_free":True if npar=="free" else False,
                                "tmax":tmax_est,
                                "tmax_free":True if tmax=="free" else False,
                                "coef":coef,
                                "bounds":bounds,
                                "valid":share_valid,
                                "observed":share_observed,
                                "min_valid":min_valid
                            }
        
        return obj
    

    @step
    @keephistory
    def correct_foreshortening(self, eyes=[], midpoint=None, store_as="pupil",
                               inplace=None) -> "EyeData":
        r"""Correct pupil data using a simple algorithm to correct for foreshortening effects.

        Correct the pupil data for foreshortening effects caused
        by saccades/eye movements. This method is based on a simple algorithm
        that assumes the pupil appears perfectly circular when fixating `midpoint`:
        for each sample, the distance :math:`\Delta` (in mm) of the gaze position
        from `midpoint` is computed and the pupil signal is multiplied by the
        correction factor :math:`\sqrt{1+\Delta^2/d^2}`, where :math:`d` is the
        eye-to-screen distance from the experimental setup.
        Where the gaze is unusable (e.g., masked by
        :meth:`~pypillometry.EyeData.gaze.mask_offscreen`), the corrected
        pupil gets the layers that mask the gaze (where it is NaN, the
        corrected pupil is NaN); interpolated pupil samples (e.g., blinks)
        without usable gaze are not changed.
        For a more complete model that also estimates the camera position,
        see :meth:`fit_foreshortening`.

        Relevant publication (not the description of the algorithm used here):    
        https://link.springer.com/article/10.3758/s13428-015-0588-x

        Parameters 
        ----------
        eyes : list
            Which eyes to correct. If empty, correct all available eyes
            that have pupil and gaze (x, y) data.
        midpoint : tuple or None
            The center of the screen (x,y) in pixels where it is assumed that the pupil is completely circular.
            If None, the midpoint is taken to be the center of the screen as registered
            in the experimental_setup. 
        store_as : str
            name of the variable in which to store the corrected pupil data
            (as ``data[eye, store_as]``); the default "pupil" replaces the
            original pupil data
        inplace : bool or None
            Whether to modify the object in place or return a new object.
            `true`: modify in place
            `false`: return a new object
            `None`: use the object's default setting (initialized in __init__)

        Returns
        -------
        EyeData
            An EyeData object with the corrected pupil

        Raises
        ------
        ValueError
            if no experimental setup is set (see :meth:`~pypillometry.EyeData.set_experimental_setup`)
        """
        self._d._require("pupil", "x", "y")
        obj=self._d._get_inplace(inplace)
        eyes=self._d._eyes_with(eyes, ["pupil", "x", "y"])

        if not isinstance(store_as, str):
            logger.warning("store_as must be a string; using 'pupil' instead")
            store_as="pupil"

        # Require experimental_setup for this correction
        if self._d.experimental_setup is None:
            raise ValueError(
                "Cannot correct pupil foreshortening: experimental_setup not set. "
                "Use set_experimental_setup() to configure it."
            )
        setup = self._d.experimental_setup

        if midpoint is None:
            midpoint = (setup.screen_width / 2, setup.screen_height / 2)
        
        scaling_factor_x = setup.mm_per_pixel_x
        scaling_factor_y = setup.mm_per_pixel_y

        # calculate distance of x,y from midpoint
        for eye in eyes:
            vx="_".join([eye, "x"])
            vy="_".join([eye, "y"])
            xdist = np.abs(self._d.data[vx] - midpoint[0]) * scaling_factor_x
            ydist = np.abs(self._d.data[vy] - midpoint[1]) * scaling_factor_y
            dist = np.sqrt(xdist**2 + ydist**2)
            corr = np.sqrt((dist**2) / (setup.d**2) + 1)  # correction factor
            key, target = f"{eye}_pupil", f"{eye}_{store_as}"
            # the correction needs usable gaze; interpolated pupil samples
            # without it (e.g., blinks) are kept as they are
            gaze = obj.data.get_policy_mask(vx) | obj.data.get_policy_mask(vy)
            interp = obj.data.get_layer(key, "interpolated")
            corr = np.where(gaze & interp, 1., corr)
            # correct the masked samples too and keep the layers of the
            # pupil (NaN gaze gives NaN)
            corrected = self._d.data[eye, "pupil"] * corr
            if target == key:
                obj.data.set_with_mask(key, corrected, preserve_mask=True)
            else:
                obj.data._set_channel(target, corrected, obj.data.layers[key])
            # other samples with unusable gaze (e.g., offscreen) get the
            # layers that mask it
            bits = (obj.data.layers[vx] | obj.data.layers[vy]) & obj.data._missing_bits()
            other = gaze & ~interp
            obj.data.layers[target][other] |= bits[other]

        return obj

    def fit_foreshortening(
        self,
        eye: str,
        r: Optional[Union[float, str]] = None,
        d: Optional[Union[float, str]] = None,
        intervals: Optional[Intervals] = None,
        target_fs: float = 50.0,
        lowpass_freq: float = 4.0,
        lambda_smooth: float = 1.0,
        knots_per_second: float = 1.0,
        initial_theta: Optional[Union[float, str]] = None,
        initial_phi: Optional[Union[float, str]] = None,
        verbose: bool = True
    ) -> ForeshorteningCalibration:
        """
        Fit foreshortening correction model to estimate camera geometry and true pupil size.
        
        This method implements Stage 1 of the foreshortening correction algorithm,
        which jointly estimates the camera position (theta, phi) and the temporal
        dynamics of true pupil size A0(t) using B-splines. The data is automatically
        preprocessed (filtered and downsampled) before fitting, each stretch
        of consecutive usable samples (e.g., in `intervals`) on its own.
        
        Parameters
        ----------
        eye : str
            Which eye to fit ('left' or 'right')
        r : float, str, or Quantity, optional
            Eye-to-camera distance. If not provided, uses the 
            `r` from experimental_setup.

            - Plain number: assumed to be mm (with warning)
            - String: e.g., "600 mm", "60 cm"
            - Quantity: e.g., 600 * u.mm
        d : float, str, or Quantity, optional
            Eye-to-screen distance. If not provided, uses the 
            `d` from experimental_setup.

            - Plain number: assumed to be mm (with warning)
            - String: e.g., "700 mm", "70 cm"
            - Quantity: e.g., 700 * u.mm
        intervals : Intervals, optional
            Time intervals to use for fitting. If None, uses all available data.
            Useful for fitting only on calibration periods. Intervals in any
            time units or in sample indices (``units="samples"``) are accepted; a
            plain list of `(start, end)` tuples is taken as ms. Intervals are
            end-exclusive.
        target_fs : float, default 50.0
            Target sampling rate in Hz after downsampling for efficiency.
            Pupil dynamics are typically well-preserved at 50 Hz.
        lowpass_freq : float, default 4.0
            Lowpass filter cutoff frequency in Hz. Removes high-frequency noise
            before downsampling. Should be below target_fs/2 (Nyquist).
        lambda_smooth : float, default 1.0
            Smoothness regularization weight. Higher values produce smoother
            A0(t) estimates. Tune via cross-validation if needed.
        knots_per_second : float, default 1.0
            Number of B-spline knots per second. Controls temporal resolution
            of A0(t) model. Typical values: 0.5-2.0.
        initial_theta : float, str, or Quantity, optional
            Initial guess for camera polar angle. If None, uses
            pi/2 (horizontal) as starting point.

            - Plain number: assumed to be radians (with warning)
            - String: e.g., "20 degrees", "0.349 radians"
            - Quantity: e.g., 20 * u.deg
        initial_phi : float, str, or Quantity, optional
            Initial guess for camera azimuthal angle. If None,
            uses 0 (camera on x-axis) as starting point.

            - Plain number: assumed to be radians (with warning)
            - String: e.g., "-90 degrees", "-1.57 radians"
            - Quantity: e.g., -90 * u.deg
        verbose : bool, default True
            Print optimization progress and fit statistics.
        
        Returns
        -------
        calibration : ForeshorteningCalibration
            Fitted calibration object containing camera geometry (theta, phi),
            spline coefficients for A0(t), and fit quality metrics.
        
        Raises
        ------
        ValueError
            If specified eye doesn't exist or lacks gaze/pupil data, if the
            experimental setup is not set or lacks required information, if
            `lowpass_freq` is not below the Nyquist frequency or if fewer
            than 100 valid samples are available.
        
        Notes
        -----
        The model is:
            A_measured(x,y,t) = A0(t) * cos(alpha(x,y; theta, phi))
        
        where:

        - A0(t) = sum_k a_k * B_k(t) is modeled with B-splines
        - cos(alpha) is the foreshortening factor depending on viewing angle
        - theta, phi parameterize camera position in spherical coordinates
        
        The optimization minimizes:
            sum_i (A_i - A_pred_i)^2 + lambda_smooth * sum_k (a_{k+1} - a_k)^2
        
        Examples
        --------
        >>> import pypillometry as pp
        >>> data = pp.EyeData.from_eyelink('recording.edf')  # doctest: +SKIP
        >>> 
        >>> # Set experimental setup
        >>> data.set_experimental_setup(  # doctest: +SKIP
        ...     screen_resolution=(1920, 1080),
        ...     physical_screen_size=("52 cm", "29 cm"),
        ...     eye_to_screen_center="65 cm",
        ...     camera_offset=("0 cm", "-30 cm", "0 cm"),
        ... )
        >>> 
        >>> # Fit on calibration period (first 2 minutes)
        >>> cal_intervals = pp.Intervals([(0, 120000)], units="ms")  # doctest: +SKIP
        >>> calib = data.pupil.fit_foreshortening(  # doctest: +SKIP
        ...     eye='left',
        ...     intervals=cal_intervals
        ... )
        >>> 
        >>> # Or provide r and d explicitly
        >>> calib = data.pupil.fit_foreshortening(  # doctest: +SKIP
        ...     eye='left',
        ...     r="60 cm",
        ...     d="70 cm",
        ...     intervals=cal_intervals
        ... )
        >>> 
        >>> # Inspect fit quality
        >>> print(calib)  # doctest: +SKIP
        >>> print(f"R² = {calib.fit_metrics['r2']:.3f}")  # doctest: +SKIP
        >>> 
        >>> # Compute correction for all data
        >>> correction_factor = calib.get_correction_factor(  # doctest: +SKIP
        ...     data['left', 'x'], 
        ...     data['left', 'y']
        ... )
        >>> corrected_pupil = data['left', 'pupil'] * correction_factor  # doctest: +SKIP
        
        See Also
        --------
        ForeshorteningCalibration : Container for fitted parameters
        correct_foreshortening : Simple foreshortening correction method
        """
        from scipy import optimize
        # Validate eye
        self._d._require("pupil", "x", "y")
        if not isinstance(eye, str):
            raise TypeError(f"eye must be the name of one eye (e.g., 'left'), got {eye!r}")
        if eye not in self._d.eyes:
            raise ValueError(f"Eye '{eye}' not found in dataset. Available: {self._d.eyes}")
        
        # Check for required data
        x_var = f"{eye}_x"
        y_var = f"{eye}_y"
        pupil_var = f"{eye}_pupil"
        
        if x_var not in self._d.data or y_var not in self._d.data:
            raise ValueError(f"Gaze data (x, y) not available for {eye} eye")
        if pupil_var not in self._d.data:
            raise ValueError(f"Pupil data not available for {eye} eye")
        
        # Require experimental_setup for screen dimensions
        if self._d.experimental_setup is None:
            raise ValueError(
                "Cannot fit foreshortening: experimental_setup not set. "
                "Use set_experimental_setup() to configure it."
            )
        setup = self._d.experimental_setup
        
        # Get geometric parameters from experimental_setup or explicit args
        if r is None:
            if not setup.has_camera_position():
                raise ValueError(
                    "Camera position not set in experimental_setup. "
                    "Either provide r explicitly or set camera_offset in experimental_setup."
                )
            r = setup.r
            if verbose:
                logger.info(f"Using camera distance from experimental_setup: {r:.1f} mm")
        else:
            r = parse_distance(r)
        
        if d is None:
            if not setup.has_eye_distance():
                raise ValueError(
                    "Eye-to-screen distance not set in experimental_setup. "
                    "Either provide d explicitly or set eye_to_screen_center in experimental_setup."
                )
            d = setup.d
            if verbose:
                logger.info(f"Using screen distance from experimental_setup: {d:.1f} mm")
        else:
            d = parse_distance(d)
        
        # Parse angle parameters if provided
        if initial_theta is not None:
            initial_theta = parse_angle(initial_theta)
        
        if initial_phi is not None:
            initial_phi = parse_angle(initial_phi)
        
        # Validate geometric parameters
        if r <= 0:
            raise ValueError(f"Eye-to-camera distance r must be positive, got {r}")
        if d <= 0:
            raise ValueError(f"Eye-to-screen distance d must be positive, got {d}")
        
        if verbose:
            logger.info(f"Eye-to-camera distance: {r} mm")
            logger.info(f"Eye-to-screen distance: {d} mm")
        
        # Extract data (using masked array access to exclude blinks/artifacts)
        time = self._d["time_ms"].copy()
        x_gaze = self._d[eye, 'x'].copy()
        y_gaze = self._d[eye, 'y'].copy()
        pupil = self._d[eye, 'pupil'].copy()
        index = np.arange(len(time))   # sample numbers (for the stretches)
        
        # Apply interval mask if provided
        if intervals is not None:
            if not isinstance(intervals, Intervals):
                intervals = Intervals(intervals, units="ms")  # plain list in ms
            mask = intervals.to_mask(self._d).astype(bool)
            
            time = time[mask]
            index = index[mask]
            x_gaze = x_gaze[mask]
            y_gaze = y_gaze[mask]
            pupil = pupil[mask]
            
            if verbose:
                logger.info(f"Using {np.sum(mask)} samples from specified intervals")
        
        # mm relative to screen center, positive y = up
        x_gaze_mm, y_gaze_mm = setup.pixels_to_mm(x_gaze, y_gaze, centered=True)
        
        # Remove invalid samples (masked, NaN, pupil <= 0); the masks must be
        # checked explicitly, comparisons on masked arrays keep masked samples
        masked = (np.ma.getmaskarray(x_gaze_mm) | np.ma.getmaskarray(y_gaze_mm)
                  | np.ma.getmaskarray(pupil))
        x_gaze_mm = np.ma.getdata(x_gaze_mm)
        y_gaze_mm = np.ma.getdata(y_gaze_mm)
        pupil = np.ma.getdata(pupil)
        valid = (~masked & np.isfinite(x_gaze_mm) & np.isfinite(y_gaze_mm)
                 & np.isfinite(pupil) & (pupil > 0))

        time = time[valid]
        index = index[valid]
        x_gaze_mm = x_gaze_mm[valid]
        y_gaze_mm = y_gaze_mm[valid]
        pupil = pupil[valid]
        
        n_valid = len(time)
        if n_valid < 100:
            raise ValueError(f"Insufficient valid samples for fitting: {n_valid} < 100")
        
        if verbose:
            logger.info(f"Valid samples after preprocessing: {n_valid}")
        
        # Preprocessing: lowpass filter
        if verbose:
            logger.info(f"Applying {lowpass_freq} Hz lowpass filter")
        
        nyquist = self._d.fs / 2
        if lowpass_freq >= nyquist:
            raise ValueError(f"Lowpass frequency ({lowpass_freq} Hz) must be < Nyquist ({nyquist} Hz)")
        
        downsample_factor = (int(np.round(self._d.fs / target_fs))
                             if self._d.fs > target_fs else 1)
        if verbose and downsample_factor > 1:
            logger.info(f"Downsampling by factor {downsample_factor}: {self._d.fs} Hz → {self._d.fs/downsample_factor:.1f} Hz")

        # Butterworth lowpass filter (order 3) and downsampling, for each
        # stretch of consecutive samples on its own (no filter or average
        # across the samples left out); stretches too short for the filter
        # are not used
        starts = np.flatnonzero(np.r_[True, np.diff(index) != 1])
        stretches = np.split(np.arange(len(index)), starts[1:])
        min_len = 13   # the padding of filtfilt for order 3
        parts = []
        for st in stretches:
            if len(st) < min_len:
                continue
            filt = butter_lowpass_filter(pupil[st], cutoff=lowpass_freq, fs=self._d.fs,
                                         order=3)
            parts.append([downsample(v, downsample_factor)
                          for v in (time[st], x_gaze_mm[st], y_gaze_mm[st], filt)])
        if not parts:
            raise ValueError(f"no stretch of at least {min_len} consecutive valid samples "
                             "for fitting")
        time, x_gaze_mm, y_gaze_mm, pupil_filt = (np.concatenate(v) for v in zip(*parts))
        
        n_samples = len(time)
        
        # Setup B-spline basis
        t_min, t_max = time[0], time[-1]
        duration_sec = (t_max - t_min) / 1000.0
        
        knots = _determine_knots(t_min, t_max, knots_per_second)
        basis_matrix = _create_bspline_basis(time, knots, degree=3)
        n_basis = basis_matrix.shape[1]
        
        if verbose:
            logger.info(f"B-spline basis: {n_basis} functions over {duration_sec:.1f} seconds")
        
        # Initialize parameters
        # Spline coefficients: initialize to mean pupil size
        a_init = np.full(n_basis, np.mean(pupil_filt))
        
        # Camera angles: use provided or default
        theta_init = initial_theta if initial_theta is not None else np.pi / 2  # Horizontal
        phi_init = initial_phi if initial_phi is not None else 0.0  # x-axis
        
        params_init = np.concatenate([a_init, [theta_init, phi_init]])
        
        # Setup bounds for L-BFGS-B
        bounds = [(0.1 * np.mean(pupil_filt), 10 * np.mean(pupil_filt))] * n_basis  # Spline coeffs > 0
        bounds += [(0, np.pi/2)]  # theta: polar angle from z-axis, camera must be forward of eye (0=on-axis, π/2=perpendicular)
        bounds += [(-np.pi, np.pi)]  # phi: azimuthal in x-y plane (-π/2=below, 0=right, π/2=above, ±π=left)
        
        # check that the initial values are within the bounds
        for i, (lb, ub) in enumerate(bounds):
            if params_init[i] < lb or params_init[i] > ub:
                logger.warning(f"Initial parameter {i} is out of bounds: {params_init[i]} not in [{lb}, {ub}]")
                params_init[i] = (lb + ub) / 2

        # Run optimization
        if verbose:
            logger.info("Starting optimization...")
        
        result = optimize.minimize(
            fun=_objective_function,
            x0=params_init,
            args=(x_gaze_mm, y_gaze_mm, time, pupil_filt, basis_matrix, r, d, lambda_smooth, 0.0),
            method='L-BFGS-B',
            bounds=bounds,
            jac=_objective_gradient,
            options={'maxiter': 500}
        )
        
        if not result.success:
            logger.warning(f"Optimization did not converge: {result.message}")
        elif verbose:
            logger.info(f"Optimization converged in {result.nit} iterations")
        
        # Extract fitted parameters
        params_opt = result.x
        spline_coeffs_opt, theta_opt, phi_opt = _split_params(params_opt, n_basis)
        
        # Compute fit metrics
        from .foreshortening_calibration import _compute_cos_alpha_vectorized
        
        A0_fit = basis_matrix @ spline_coeffs_opt
        cos_alpha_fit = _compute_cos_alpha_vectorized(x_gaze_mm, y_gaze_mm, theta_opt, phi_opt, r, d, 0.0)
        pupil_pred = A0_fit * cos_alpha_fit
        
        residuals = pupil_filt - pupil_pred
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((pupil_filt - np.mean(pupil_filt)) ** 2)
        r2 = 1 - ss_res / ss_tot
        rmse = np.sqrt(np.mean(residuals ** 2))
        
        fit_metrics = {
            'r2': r2,
            'rmse': rmse,
            'n_samples': n_samples,
            'loss': result.fun,
            'n_iterations': result.nit,
            'converged': result.success
        }
        
        if verbose:
            logger.info(f"Fit quality: R² = {r2:.4f}, RMSE = {rmse:.4f}")
            logger.info(f"Camera position: theta = {np.degrees(theta_opt):.1f}°, phi = {np.degrees(phi_opt):.1f}°")
        
        # Create ForeshorteningCalibration object
        calibration = ForeshorteningCalibration(
            eye=eye,
            theta=theta_opt,
            phi=phi_opt,
            experimental_setup=setup,
            spline_coeffs=spline_coeffs_opt,
            spline_knots=knots,
            spline_degree=3,
            fit_intervals=intervals,
            fit_metrics=fit_metrics,
            r=r,
            d=d,
        )
        
        return calibration
