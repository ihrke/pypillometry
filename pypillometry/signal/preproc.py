"""
preproc.py
==========

preprocessing functions (blinks, smoothing, missing data...)
"""
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
from loguru import logger

if TYPE_CHECKING:
    from .gaussmarkov import GaussMarkovModel

__all__ = [
    "smooth_window", "velocity_savgol", "detect_blinks", "detect_partial_blinks", "detect_transients", "detect_transients_excess", "excess_flank", "find_islands", "detect_comb", "flank_run", "local_level",
    "blink_onsets_mahot", "interpolate_blinks_mahot",
    "interpolate_blinks_kalman", "blink_stretches", "zscale",
]


def smooth_window(x, window_len=11, window='hanning', direction='center') -> np.ndarray:
    """
    Smooth the data using a window with requested size.
    
    This method is based on the convolution of a scaled window with the signal.
    The direction parameter controls whether the smoothing uses past, future, 
    or both samples relative to each point. 

    Note: If using backward or forward smoothing, the smoothed signal will be shifted 
    by half the window size. This is intentional for onset and offset detection, 
    where the smoothed signal is used to detect the onset and offset of the blink.
    
    Adapted from SciPy Cookbook: `<https://scipy-cookbook.readthedocs.io/items/SignalSmooth.html>`_.
    
    Parameters
    ----------
    x : np.ndarray
        The input signal
    window_len : int
        The dimension of the smoothing window; should be an odd integer
    window : str
        The type of window from 'flat', 'hanning', 'hamming', 'bartlett', 'blackman'.
        'flat' window will produce a moving average smoothing.
    direction : str
        - 'center': symmetric smoothing using both past and future samples (default)
        - 'backward': only uses current and past samples (useful for onset detection
          before missing data, where future NaN shouldn't affect the estimate)
        - 'forward': only uses current and future samples (useful for offset detection
          after missing data, where past NaN shouldn't affect the estimate)

    Returns
    -------
    np.ndarray
        The smoothed signal (same length as input)
        
    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> signal = np.sin(np.linspace(0, 10, 200)) + rng.normal(0, 0.1, 200)
    >>> # Standard centered smoothing
    >>> smoothed = smooth_window(signal, window_len=11, window='hanning')
    >>> smoothed.shape
    (200,)
    >>> # Backward-looking for onset detection
    >>> smoothed_back = smooth_window(signal, window_len=11, direction='backward')
    >>> # Forward-looking for offset detection
    >>> smoothed_fwd = smooth_window(signal, window_len=11, direction='forward')
    """
    x = np.asarray(x, dtype=float)
    
    if x.ndim != 1:
        raise ValueError("smooth only accepts 1 dimension arrays.")

    if x.size < window_len:
        raise ValueError("Input vector needs to be bigger than window size.")
    
    if np.any(np.isnan(x)):
        raise ValueError("Input signal contains NaN values. Handle missing data before smoothing "
                        "(e.g., interpolate or use a masked approach).")

    if window_len < 3:
        return x.copy()

    if window not in ['flat', 'hanning', 'hamming', 'bartlett', 'blackman']:
        raise ValueError("Window should be one of 'flat', 'hanning', 'hamming', 'bartlett', 'blackman'")
    
    if direction not in ['center', 'backward', 'forward']:
        raise ValueError("direction should be one of 'center', 'backward', 'forward'")

    # Create window weights
    if window == 'flat':
        w = np.ones(window_len, 'd')
    else:
        w = getattr(np, window)(window_len)
    w = w / w.sum()

    if direction == 'center':
        # Symmetric padding with reflected signal
        s = np.r_[x[window_len-1:0:-1], x, x[-2:-window_len-1:-1]]
        y = np.convolve(w, s, mode='same')
        return y[(window_len-1):(-window_len+1)]
    
    elif direction == 'backward':
        # Backward-looking: y[i] depends on x[i-window_len+1:i+1] (current and past)
        # This causes a phase lag, which is intentional for onset detection
        padded = np.r_[np.full(window_len-1, x[0]), x]
        y = np.convolve(w, padded, mode='valid')
        return y
    
    else:
        # Forward-looking: y[i] depends on x[i:i+window_len] (current and future)
        # This causes a phase lead, which is intentional for offset detection
        padded = np.r_[x, np.full(window_len-1, x[-1])]
        y = np.convolve(w, padded, mode='valid')
        return y


def zscale(y) -> np.ndarray:
    """
    Z-transform an array, ignoring NaNs.

    Parameters
    ----------
    y : np.ndarray
        input array

    Returns
    -------
    np.ndarray
        `y` with mean subtracted and divided by its standard deviation
        (both computed with :func:`numpy.nanmean`/:func:`numpy.nanstd`);
        NaNs are kept
    """
    return (y-np.nanmean(y))/np.nanstd(y)


def velocity_savgol(x, window_len=11, polyorder=2, direction='center') -> np.ndarray:
    """
    Compute velocity (first derivative) using Savitzky-Golay filter.
    
    This computes velocity by fitting a polynomial to a window of samples
    and evaluating its derivative, which is more robust than simple differencing.
    The direction parameter controls whether the velocity estimate uses past, 
    future, or both samples relative to each point.
    
    Parameters
    ----------
    x : np.ndarray
        The input signal
    window_len : int
        The dimension of the smoothing window; should be an odd integer.
        Must be greater than polyorder.
    polyorder : int
        Order of the polynomial to fit. Default is 2 (quadratic).
    direction : str
        'center' - symmetric, uses both past and future samples (default)
        'backward' - only uses current and past samples (useful for onset detection)
        'forward' - only uses current and future samples (useful for offset detection)
        
    Returns
    -------
    np.ndarray
        The velocity (first derivative) in units per sample (same length as input)
        
    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> signal = np.sin(np.linspace(0, 10, 200)) + rng.normal(0, 0.1, 200)
    >>> # Standard centered velocity
    >>> vel = velocity_savgol(signal, window_len=11)
    >>> vel.shape
    (200,)
    >>> # Backward-looking for onset detection
    >>> vel_back = velocity_savgol(signal, window_len=11, direction='backward')
    >>> # Forward-looking for offset detection
    >>> vel_fwd = velocity_savgol(signal, window_len=11, direction='forward')
    """
    from scipy.signal import savgol_coeffs
    from scipy.ndimage import convolve1d
    x = np.asarray(x, dtype=float)
    
    if x.ndim != 1:
        raise ValueError("velocity_savgol only accepts 1 dimension arrays.")
    
    if x.size < window_len:
        raise ValueError("Input vector needs to be bigger than window size.")
    
    # Ensure minimum window size for Savitzky-Golay (must be > polyorder and >= 3)
    min_window = max(3, polyorder + 1)
    if window_len < min_window:
        logger.warning(f"window_len={window_len} too small for polyorder={polyorder}, increasing to {min_window}")
        window_len = min_window
        
    # Ensure window_len is odd
    if window_len % 2 == 0:
        window_len += 1
        
    if direction not in ['center', 'backward', 'forward']:
        raise ValueError("direction should be one of 'center', 'backward', 'forward'")
    
    # Set position parameter based on direction
    # pos is the index within the window where the output value is evaluated
    if direction == 'center':
        pos = window_len // 2  # center of window (default)
    elif direction == 'backward':
        pos = window_len - 1   # rightmost position (current sample at end of window)
    else:  # forward
        pos = 0                # leftmost position (current sample at start of window)
    
    # Get Savitzky-Golay coefficients for first derivative
    coeffs = savgol_coeffs(window_len, polyorder, deriv=1, pos=pos)

    # The convolution centres the window on each sample, so the coefficients
    # give the derivative at sample i + (pos - half) from the window around i.
    # Evaluate the windows around i - (pos - half) instead, so that the
    # window ends (backward) or starts (forward) at sample i. The signal is
    # extended by its first and last values.
    half = window_len // 2
    shift = pos - half
    padded = np.pad(x, half, mode="edge")
    vel = convolve1d(padded, coeffs, mode='nearest')
    return vel[half - shift:half - shift + x.size]


def _velocity_profiles(sy, smooth_winsize
                       ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray]:
    """
    Velocity profiles for :func:`detect_blinks`: the backward- and
    forward-looking velocity of `sy` (invalid samples, NaN or 0, are filled
    linearly before, and the velocity is 0 there), and the invalid samples.
    The velocities are `None` if there are no valid samples.
    """
    sy = np.asarray(sy, dtype=float)
    invalid = np.isnan(sy) | (sy == 0)
    valid = np.where(~invalid)[0]
    if len(valid) == 0:
        return None, None, invalid
    filled = sy.copy()
    if invalid.any():
        filled[invalid] = np.interp(np.where(invalid)[0], valid, sy[valid])
    # backward-looking for onsets, forward-looking for offsets: the missing
    # samples of the blink do not affect the estimate at its edges. The
    # one-sided windows fit a line (the mean slope): a quadratic, evaluated
    # at the end of its window, overshoots at kinks (e.g. at the end of the
    # reopening) and would find onsets there
    vel_backward = velocity_savgol(filled, smooth_winsize, polyorder=1, direction="backward")
    vel_forward = velocity_savgol(filled, smooth_winsize, polyorder=1, direction="forward")
    vel_backward[invalid] = 0
    vel_forward[invalid] = 0
    return vel_backward, vel_forward, invalid


def _threshold_runs(crossing, min_len) -> tuple[np.ndarray, np.ndarray]:
    """First and last sample (both inclusive) of the runs of `crossing` with
    at least `min_len` samples."""
    x = np.diff(np.r_[0, np.asarray(crossing, dtype=np.int8), 0])
    starts, ends = np.where(x == 1)[0], np.where(x == -1)[0] - 1
    keep = ends - starts + 1 >= min_len
    return starts[keep], ends[keep]


def flank_run(vel, unusable, edge, direction, low, high, min_len=1,
              tolerance=0, sign=None, max_len=None, bridge=0,
              max_gap=0) -> tuple[int, int, bool] | None:
    """
    The run of fast change that touches a gap: a flank of a blink (the
    closing before the gap, the reopening after it) or of another transient.

    Starting at the sample next to the gap (`edge`), the run grows away from
    the gap while the velocity is beyond `low` (hysteresis): its length
    comes from the data, not from a fixed window. The first `tolerance`
    samples next to the gap may be below `low` (the last samples before a
    dropout are often odd). The run stops at unusable samples.

    Parameters
    ----------
    vel : np.ndarray
        velocity of the signal (per sample); before a gap the backward-,
        after a gap the forward-looking one
    unusable : np.ndarray of bool
        samples without data (missing or masked)
    edge : int
        the first sample next to the gap (the last one before it, or the
        first one after it)
    direction : int
        -1: the flank before the gap (the run grows to earlier samples);
        +1: the flank after it
    low, high : float or np.ndarray
        rates (positive; one for all samples, or one per sample): the run
        consists of the samples
        beyond `low`; it is a flank if at least `min_len` of them are
        beyond `high`. The sign of the change comes from `direction`:
        before a gap, the signal falls (velocity below ``-low``); after it,
        the signal rises (above ``low``).
    min_len : int
        number of samples beyond `high` that make it a flank
    tolerance : int
        samples next to the gap that may be below `low`
    sign : int, optional
        the sign of the change (-1: falling, +1: rising) if it is not the
        one given by `direction` (e.g., to extend a fall to later samples)
    max_len : int, optional
        the run stops after this many samples (a safety bound)
    bridge : int
        the run goes on across up to this many samples below `low` if it
        continues after them (noise in slow parts of a transient)
    max_gap : int
        the run goes on across up to this many unusable samples in a row
        (e.g., a short dropout during the reopening) if it continues right
        after them; they do not count as below `low` or beyond `high`

    Returns
    -------
    (first, last, is_flank) or None
        the run (both inclusive, ``first <= last``) and whether it is a
        flank; None if there is no usable sample next to the gap (no
        information)
    """
    n = len(vel)
    if sign is None:
        sign = -1.0 if direction < 0 else 1.0   # falling before, rising after
    limit = n if max_len is None else max_len
    i = edge
    if not 0 <= i < n or unusable[i]:
        return None
    # skip the odd samples next to the gap
    skipped = 0
    lo = np.broadcast_to(np.asarray(low, dtype=float), (n,))
    hi = np.broadcast_to(np.asarray(high, dtype=float), (n,))
    while skipped < tolerance and 0 <= i < n and not unusable[i] and sign * vel[i] < lo[i]:
        i += direction
        skipped += 1
    start = i
    n_high = 0
    stop = i - direction                        # the last sample of the run
    below = 0                                   # samples below `low` in a row
    gap = 0                                     # unusable samples in a row
    while 0 <= i < n and abs(i - start) < limit:
        if unusable[i]:
            gap += 1
            if gap > max_gap:
                break
        elif sign * vel[i] >= lo[i]:
            n_high += sign * vel[i] >= hi[i]
            stop, below, gap = i, 0, 0
        elif gap:                               # no continuation after a gap
            break
        else:
            below += 1
            if below > bridge:
                break
        i += direction
    if (stop - start) * direction < 0:          # empty run
        first = last = edge
    else:
        first, last = min(start, stop), max(start, stop)
    return first, last, bool(n_high >= min_len)


@overload
def detect_blinks(sy, smooth_winsize, flank_low, flank_high, min_len, max_len=None,
                  flank_min_len=5, require="either", tolerance=0,
                  unusable=None, max_gap=0, method="velocity", noise=None, smooth=5,
                  min_scale=10, max_scale=300, z=4.0, ratio=None, max_fragment=0,
                  max_fragment_dev=0.4,
                  candidates: Literal[False] = False
                  ) -> tuple[np.ndarray, np.ndarray]: ...
@overload
def detect_blinks(sy, smooth_winsize, flank_low, flank_high, min_len, max_len=None,
                  flank_min_len=5, require="either", tolerance=0,
                  unusable=None, max_gap=0, method="velocity", noise=None, smooth=5,
                  min_scale=10, max_scale=300, z=4.0, ratio=None, max_fragment=0,
                  max_fragment_dev=0.4, *,
                  candidates: Literal[True]
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
def detect_blinks(sy, smooth_winsize, flank_low, flank_high, min_len, max_len=None,
                  flank_min_len=5, require="either", tolerance=0,
                  unusable=None, max_gap=0, method="velocity", noise=None, smooth=5,
                  min_scale=10, max_scale=300, z=4.0, ratio=None, max_fragment=0,
                  max_fragment_dev=0.4, candidates=False
                  ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Blinks in the pupil signal `sy`: runs of missing samples (NaN) whose
    flanks look like a blink (for dips without missing samples, see
    :func:`detect_partial_blinks`).

    A blink leaves its mark next to the dropout: the lid covering the pupil
    makes the signal fall fast before it, and the reopening makes it rise
    fast after it. The flanks have no fixed length; they are found with one
    of two tests (`method`): ``"velocity"``, the run where the velocity is
    beyond the thresholds (see :func:`flank_run`), or ``"excess"``, a change
    faster than the pupil can manage over many scales (see
    :func:`excess_flank`; the signal falls before and rises after the
    dropout). Runs of missing samples without this (e.g., loss of tracking, looking
    away) are not blinks; they stay missing.

    Masked samples (`unusable`) right next to the missing samples belong to
    the dropout (e.g., the margin of another mask): the flanks are looked
    for beyond them. A stretch of masked samples without missing ones is
    not a blink. On a side without a flank, the blink ends with the missing
    samples (the masked ones stay masked by their own layer).

    During a long closure, the tracker often finds a "pupil" between the
    missing samples for a few ms at a time (e.g., the part that the lid
    leaves free), far from the size of the pupil. With `ratio` and
    `max_fragment`, such fragments join the dropouts on both sides into
    one: a stretch of data between two dropouts of at most `max_fragment`
    samples whose median `ratio` (the signal relative to the local pupil
    size) is off from 1 by more than `max_fragment_dev`. The flanks are
    then looked for at the outer edges of the joined dropout, and a blink
    includes the fragments. A fragment of a plausible size ends the
    dropout, so that blinks with a short opening between them stay apart.

    Parameters
    ----------
    sy : np.ndarray
        pupil data (NaN for missing values; convert codes like 0 before)
    smooth_winsize : int
        size of the Savitzky-Golay window of the velocity in samples (odd;
        ``method="velocity"``)
    flank_low, flank_high : float or np.ndarray
        rates of the flanks (per sample, positive), see
        :func:`flank_run`; with ``method="excess"``, `flank_high` is the
        largest plausible rate of the pupil and `flank_low` is not used
    min_len : int
        minimum number of samples of a blink (with its flanks)
    max_len : int or None
        maximum number of samples of a blink (with its flanks; None: no
        limit); longer runs of missing samples (from the first to the last
        missing sample of a dropout) are not blinks
    flank_min_len : int
        number of samples beyond `flank_high` for a closing or reopening
        (``method="velocity"``)
    require : str
        - ``"either"``: a closing before or a reopening after the dropout
        - ``"both"``: a closing before and a reopening after it
        - ``"none"``: every run of missing samples (between `min_len` and
          `max_len`) is a blink, without looking at the flanks (e.g., for
          data where the tracker does not show the transients)
    tolerance : int
        samples next to the dropout that may be below the thresholds
        (``method="velocity"``)
    unusable : np.ndarray of bool, optional
        samples masked for other reasons: no flank is found in them; next to
        missing samples, they belong to the dropout (see above)
    max_gap : int
        a flank goes on across up to this many missing or masked samples in
        a row (see :func:`flank_run`, :func:`excess_flank`)
    method : str
        test of the flanks: ``"velocity"`` (default) or ``"excess"``
    noise : float, optional
        standard deviation of the noise of a sample (``method="excess"``;
        required)
    smooth, min_scale, max_scale : int
        width of the running median and range of the scales (samples;
        ``method="excess"``, see :func:`excess_flank`)
    z : float
        threshold of the excess change (``method="excess"``)
    ratio : np.ndarray, optional
        the signal relative to the local pupil size (1: the usual size),
        for the fragments between dropouts (see above); None: no fragments
        are joined
    max_fragment : int
        longest stretch of data (samples) between two dropouts that can
        join them (default 0: none)
    max_fragment_dev : float
        how far the median `ratio` of a fragment has to be from 1 to join
        the dropouts (default 0.4: outside 60-140 % of the pupil size)
    candidates : bool
        also return the dropouts that are not blinks for lack of a flank
        (see Returns)

    Returns
    -------
    blinks, other : np.ndarray
        arrays (n x 2) of first/last sample (both inclusive): the blinks
        (sorted; with their flanks, i.e. from the start of the closing to
        the end of the reopening), and the runs of missing samples that are
        not blinks
    candidates : np.ndarray, only with `candidates`
        array (n x 4) of the dropouts in `other` that are no blinks only
        because no flank (or not both, with ``require="both"``) was found,
        i.e. not too long: first/last missing sample and first/last sample
        with the flanks that were found (all inclusive). Evidence from
        elsewhere (e.g., a blink of the other eye) can make them blinks.
    """
    if require not in ("either", "both", "none"):
        raise ValueError(f"require must be 'either', 'both' or 'none', got {require!r}")
    if method not in ("velocity", "excess"):
        raise ValueError(f"method={method!r}: use 'velocity' or 'excess'")
    if method == "excess" and noise is None:
        raise ValueError("method='excess' needs the noise of the signal")
    sy = np.asarray(sy, dtype=float)
    n = len(sy)
    empty = np.zeros((0, 2), dtype=int)
    missing = np.isnan(sy)
    masked = (np.zeros(n, dtype=bool) if unusable is None
              else np.asarray(unusable, dtype=bool) & ~missing)
    vel_back, vel_fwd, _ = _velocity_profiles(np.where(masked, np.nan, sy), smooth_winsize)
    if vel_back is None:
        return (empty, empty, np.zeros((0, 4), dtype=int)) if candidates else (empty, empty)
    no_data = missing | masked

    blinks, other, cands = [], [], []
    for rs, re_, s, e in _dropouts(missing, no_data, ratio, max_fragment, max_fragment_dev):
        dur = e - s + 1
        if max_len is not None and dur > max_len:
            other.append((s, e))
            continue
        if require == "none":
            if dur >= min_len:
                blinks.append((s, e))
            continue
        if method == "excess":
            # the signal grows away from the dropout on both sides
            before, after = (excess_flank(sy, no_data, edge, direction, flank_high, noise,
                                          smooth, min_scale, max_scale, z, sign=1,
                                          max_gap=max_gap)
                             for edge, direction in ((rs - 1, -1), (re_ + 1, +1)))
        else:
            before = flank_run(vel_back, no_data, rs - 1, -1, flank_low, flank_high,
                               flank_min_len, tolerance, max_gap=max_gap)
            after = flank_run(vel_fwd, no_data, re_ + 1, +1, flank_low, flank_high,
                              flank_min_len, tolerance, max_gap=max_gap)
        # no data on both sides (e.g., between masked periods): no blink
        evidence = [f[2] for f in (before, after) if f is not None]
        if not evidence:
            is_blink = False
        elif require == "either":
            is_blink = any(evidence)
        else:
            is_blink = all(evidence)
        # the blink includes its flanks (the closing and the reopening)
        first = before[0] if before is not None and before[2] else s
        last = after[1] if after is not None and after[2] else e
        length = last - first + 1
        if max_len is not None and length > max_len:
            if dur >= min_len:
                other.append((s, e))
        elif is_blink:
            if length >= min_len:
                blinks.append((first, last))
        elif dur >= min_len:
            other.append((s, e))
            if length >= min_len:
                cands.append((s, e, first, last))

    blinks = np.array(sorted(blinks), dtype=int).reshape(-1, 2)
    if len(blinks) > 1:                 # flanks of close blinks can overlap
        blinks = _merge_overlapping(blinks)
    other = np.array(other, dtype=int).reshape(-1, 2)
    if candidates:
        return blinks, other, np.array(cands, dtype=int).reshape(-1, 4)
    return blinks, other


def _dropouts(missing, no_data, ratio=None, max_fragment=0, max_dev=0.4):
    """
    The dropouts of :func:`detect_blinks`: runs of missing or masked samples
    with at least one missing sample, joined across fragments of data far
    from the pupil size (`ratio` off from 1 by more than `max_dev`, at most
    `max_fragment` samples). Yields ``(rs, re, s, e)``: first and last
    sample of the dropout (with the masked samples at its ends, beyond which
    the flanks are looked for) and its first and last missing sample (all
    inclusive).
    """
    run_starts, run_ends = _threshold_runs(no_data, 1)
    runs = []
    for rs, re_ in zip(run_starts.tolist(), run_ends.tolist()):
        miss = np.flatnonzero(missing[rs:re_ + 1])
        if miss.size:                              # masked only: no dropout
            runs.append([rs, re_, rs + int(miss[0]), rs + int(miss[-1])])
    if ratio is None or max_fragment <= 0 or not runs:
        yield from map(tuple, runs)
        return
    ratio = np.asarray(ratio, dtype=float)
    cur = runs[0]
    for nxt in runs[1:]:
        # the data between two dropouts (masked-only runs may lie in it)
        span = slice(cur[1] + 1, nxt[0])
        data = ratio[span][~no_data[span]]
        data = data[np.isfinite(data)]
        far = data.size > 0 and abs(np.median(data) - 1) > max_dev
        if nxt[0] - cur[1] - 1 <= max_fragment and far:
            cur = [cur[0], nxt[1], cur[2], nxt[3]]
        else:
            yield tuple(cur)
            cur = nxt
    yield tuple(cur)


def detect_transients(sy, smooth_winsize, low, high, min_len=5, free_high=None,
                      max_len=None, tolerance=0, unusable=None, max_gap=0,
                      min_change=None, flanks=True) -> np.ndarray:
    """
    Transients in the pupil signal `sy`: fast changes that are artifacts.

    Two kinds, with the same hysteresis (see :func:`flank_run`):

    - the flanks of dropouts (runs of missing or masked samples, blinks or
      not): the fall before and the rise after a dropout, if they reach
      `high`; a masked stretch counts like a missing one, also next to a
      missing one (e.g., the margin of another mask right at a blink)
    - free transients (with `free_high`): runs where the signal falls or
      rises faster than `free_high` anywhere else (e.g., partial blinks,
      jumps, spikes); without a dropout as evidence, `free_high` should be
      stricter than `high`, since fast responses of the pupil also have a
      high velocity

    At a dropout, the flank can go either way (an artifact can also make the
    signal jump up). Each transient extends down to `low` on both sides;
    transients that overlap or are closer than a window (e.g., the fall and
    the rise of a spike) are merged.

    Parameters
    ----------
    sy : np.ndarray
        pupil data (NaN or 0 for missing values)
    smooth_winsize : int
        size of the Savitzky-Golay window of the velocity in samples (odd)
    low, high : float or np.ndarray
        rates (per sample, positive) of the flanks of dropouts
    min_len : int
        number of samples beyond the threshold (`high` or `free_high`)
    free_high : float or np.ndarray, optional
        rate (per sample, positive) of free transients; None:
        only the flanks of dropouts
    max_len : int, optional
        maximum length of one flank or side of a transient (safety bound)
    tolerance : int
        samples next to a dropout that may be below the thresholds; also
        the number of samples below `low` that a transient goes on across
        (noise in its slow parts)
    unusable : np.ndarray of bool, optional
        samples masked for other reasons: they are not part of a transient,
        a transient stops at them (unless they are bridged), and they are
        dropouts whose flanks are transients
    max_gap : int
        a transient goes on across up to this many missing or masked
        samples in a row (e.g., a short dropout during the reopening; see
        :func:`flank_run`)
    min_change : float, optional
        a flank or free transient only counts if the signal changes by more
        than this across it (from its first to its last sample; e.g., a few
        times the noise, against fast but tiny changes)
    flanks : bool
        False: only free transients (e.g., with the flanks of dropouts from
        :func:`detect_transients_excess`)

    Returns
    -------
    np.ndarray
        array (n x 2) of first/last sample (both inclusive), sorted
    """
    sy = np.asarray(sy, dtype=float)
    empty = np.zeros((0, 2), dtype=int)
    missing = np.isnan(sy) | (sy == 0)
    masked = (np.zeros(len(sy), dtype=bool) if unusable is None
              else np.asarray(unusable, dtype=bool) & ~missing)
    sy = np.where(masked, np.nan, sy)
    vel_back, vel_fwd, invalid = _velocity_profiles(sy, smooth_winsize)
    if vel_back is None:
        return empty
    kw = dict(tolerance=tolerance, max_len=max_len, bridge=tolerance, max_gap=max_gap)

    def big(first, last):
        return min_change is None or abs(sy[last] - sy[first]) > min_change

    out = []
    # the flanks of dropouts (an artifact can go either way); masked samples
    # count as dropouts too: otherwise a flank next to a masked sample (e.g.,
    # the margin of another mask right at a blink) is never looked at
    starts, ends = _threshold_runs(missing | masked, 1)
    if not flanks:
        starts, ends = starts[:0], ends[:0]
    for s, e in zip(starts.tolist(), ends.tolist()):
        for vel, edge, direction in ((vel_back, s - 1, -1), (vel_fwd, e + 1, +1)):
            for sign in (-1, 1):
                f = flank_run(vel, invalid, edge, direction, low, high, min_len,
                              sign=sign, **kw)
                if f is not None and f[2] and big(f[0], f[1]):
                    out.append((f[0], f[1]))
    # free transients: fast falls and rises (centered velocity, so that
    # they are in place), extended on both sides
    if free_high is not None:
        valid = np.flatnonzero(~invalid)
        filled = np.interp(np.arange(len(sy)), valid, sy[valid])
        vel = velocity_savgol(filled, smooth_winsize, polyorder=1, direction="center")
        vel[invalid] = 0
        for sign in (-1, 1):
            runs_s, runs_e = _threshold_runs((sign * vel >= free_high) & ~invalid, min_len)
            for a, b in zip(runs_s.tolist(), runs_e.tolist()):
                # a and b are usable samples, so there is always a run
                back = flank_run(vel, invalid, a, -1, low, free_high, sign=sign,
                                 max_len=max_len, bridge=tolerance, max_gap=max_gap)
                fwd = flank_run(vel, invalid, b, +1, low, free_high, sign=sign,
                                max_len=max_len, bridge=tolerance, max_gap=max_gap)
                first, last = (back[0] if back else a), (fwd[1] if fwd else b)
                if big(first, last):
                    out.append((first, last))
    if not out:
        return empty
    # merge the ones that overlap or are closer than a window (e.g., the
    # rise and the fall of a spike); across at most `max_gap` missing or
    # masked samples in a row
    def gap_ok(a, b):
        runs_s, runs_e = _threshold_runs(invalid[a:b], 1)
        return not len(runs_s) or (runs_e - runs_s + 1).max() <= max_gap

    out = np.array(sorted(out), dtype=int)
    merged = [[int(out[0, 0]), int(out[0, 1])]]
    for row in out[1:]:
        a, b = int(row[0]), int(row[1])
        if a <= merged[-1][1] + smooth_winsize and gap_ok(merged[-1][1] + 1, a):
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return np.array(merged, dtype=int)


def excess_flank(sy, unusable, edge, direction, rate, noise, smooth=5, min_scale=10,
                 max_scale=300, z=4.0, n_scales=16, sign=None,
                 max_gap=0) -> tuple[int, int, bool] | None:
    """
    The flank of a dropout as a change faster than the pupil can manage,
    tested over many scales.

    Over any interval of Δ samples, the pupil changes by at most
    ``rate * Δ`` plus noise. From the edge of the dropout, away from it,
    the excess change is

        E(Δ) = ±(p(edge + Δ) - p(edge)) - rate * Δ

    with `p` lightly smoothed (a running median of `smooth` samples) and
    ``p(edge)`` the median of the first `smooth` samples (the samples next
    to a dropout are often odd; Δ counts from the middle of these). The
    noise of the difference stays about constant over the scales, the
    allowed change grows with Δ, and an artifact grows quickly and then
    stops: at some scale it clearly exceeds both, also if it is too slow
    to stand out in a short window.

    It is a flank if ``E(Δ) > z * sqrt(2) * noise`` at one of `n_scales`
    log-spaced scales between `min_scale` and `max_scale` (in either
    direction). It ends where E is largest: the excess grows only while the
    signal changes faster than `rate`, so its maximum is where the change
    has slowed to a pace the pupil could manage.

    Δ runs only over usable samples, up to the next unusable one or
    `max_scale`; a usable stretch shorter than that is also tested over its
    full length (e.g., a short stretch between two dropouts). Runs of up
    to `max_gap` unusable samples do not stop it (e.g., a short dropout
    during the reopening): Δ goes on after them, with the same start value,
    and the allowed change grows over them too.

    Parameters
    ----------
    sy : np.ndarray
        pupil data
    unusable : np.ndarray of bool
        samples without data (missing or masked)
    edge : int
        the first sample next to the gap (the last one before it, or the
        first one after it)
    direction : int
        -1: the flank before the gap (Δ runs to earlier samples); +1: after
    rate : float or np.ndarray
        the largest plausible change of the pupil per sample (positive; one
        for all samples or one per sample: the allowed change over an
        interval is the sum over its samples)
    noise : float
        standard deviation of the noise of a sample
    smooth : int
        width (samples) of the running median and of the anchor
    min_scale, max_scale : int
        range of the scales (samples) of the test; `max_scale` also bounds
        the length of the flank
    z : float
        threshold in standard deviations of the noise of a difference
    n_scales : int
        number of scales of the test
    sign : int, optional
        the direction of the change away from the gap: +1, the signal
        grows away from it (for a blink, on both sides: it falls before
        and rises after the gap); -1, it shrinks; None (default): either
    max_gap : int
        Δ goes on across up to this many unusable samples in a row (see
        above)

    Returns
    -------
    (first, last, is_flank) or None
        the flank (both inclusive; ``(edge, edge, False)`` if there is
        none); None if there is no usable sample next to the gap
    """
    from scipy.ndimage import median_filter
    n = len(sy)
    if not 0 <= edge < n or unusable[edge]:
        return None
    # the samples from the edge, away from the gap, up to max_scale; cut at
    # the first run of unusable samples longer than max_gap
    span = np.arange(edge, edge + direction * (max_scale + 1), direction)
    span = span[(span >= 0) & (span < n)]
    bad = np.asarray(unusable, dtype=bool)[span]
    starts, ends = _threshold_runs(bad, 1)
    long_runs = np.flatnonzero(ends - starts + 1 > max_gap)
    if long_runs.size:
        span, bad = span[:starts[long_runs[0]]], bad[:starts[long_runs[0]]]
    pos = np.flatnonzero(~bad)                      # usable: offsets in span
    m = len(pos)
    k = max(1, min(int(smooth), m))
    c = int(pos[(k - 1) // 2])                      # the anchor's middle
    if pos[-1] <= c:                                # too short to tell
        return edge, edge, False
    seg = np.asarray(sy, dtype=float)[span[pos]]
    sm = median_filter(seg, size=k, mode="nearest") if k > 1 else seg
    change = sm - np.median(seg[:k])
    # the allowed change grows over all samples, also unusable ones (the
    # pupil goes on changing in a gap)
    rates = np.broadcast_to(np.asarray(rate, dtype=float), (n,))[span]
    allowed = np.cumsum(np.where(np.arange(len(span)) > c, rates, 0.0))[pos]
    # the scales of the test (offsets from the anchor's middle; the usable
    # sample at or after each), and the full length of the stretch
    longest = int(pos[-1]) - c
    lo = min(max(1, int(min_scale)), longest)
    targets = np.r_[np.geomspace(lo, longest, max(2, int(n_scales))), longest] + c
    grid = np.unique(np.searchsorted(pos, np.ceil(targets - 1e-9)))
    after = pos > c
    threshold = z * np.sqrt(2) * noise
    best = None
    for sg in ((-1.0, 1.0) if sign is None else (float(np.sign(sign)),)):
        excess = sg * change - allowed
        peak = excess[grid].max()
        if peak > threshold and (best is None or peak > best[0]):
            best = (peak, excess)
    if best is None:
        return edge, edge, False
    j = int(np.flatnonzero(after)[np.argmax(best[1][after])])
    end = int(span[pos[j]])
    return min(edge, end), max(edge, end), True


def detect_transients_excess(sy, rate, noise, smooth=5, min_scale=10, max_scale=300,
                             z=4.0, unusable=None, max_gap=0) -> np.ndarray:
    """
    The flanks of dropouts that change faster than the pupil can manage,
    tested over many scales (see :func:`excess_flank`): the change before
    and after each run of missing or masked samples, in either direction.

    Parameters
    ----------
    sy : np.ndarray
        pupil data (NaN or 0 for missing values)
    rate : float or np.ndarray
        the largest plausible change of the pupil per sample (positive; one
        for all samples or one per sample)
    noise : float
        standard deviation of the noise of a sample
    smooth, min_scale, max_scale : int
        width of the running median and range of the scales (samples; see
        :func:`excess_flank`)
    z : float
        threshold in standard deviations of the noise of a difference
    unusable : np.ndarray of bool, optional
        samples masked for other reasons: they are dropouts too, and a
        flank stops at them
    max_gap : int
        a flank goes on across up to this many missing or masked samples in
        a row (see :func:`excess_flank`)

    Returns
    -------
    np.ndarray
        array (n x 2) of first/last sample (both inclusive), sorted, the
        ones that overlap or touch merged
    """
    sy = np.asarray(sy, dtype=float)
    invalid = np.isnan(sy) | (sy == 0)
    if unusable is not None:
        invalid = invalid | np.asarray(unusable, dtype=bool)
    out = []
    starts, ends = _threshold_runs(invalid, 1)
    for s, e in zip(starts.tolist(), ends.tolist()):
        for edge, direction in ((s - 1, -1), (e + 1, +1)):
            f = excess_flank(sy, invalid, edge, direction, rate, noise, smooth,
                             min_scale, max_scale, z, max_gap=max_gap)
            if f is not None and f[2]:
                out.append((f[0], f[1]))
    if not out:
        return np.zeros((0, 2), dtype=int)
    out.sort()
    merged = [list(out[0])]
    for a, b in out[1:]:
        if a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return np.array(merged, dtype=int)


def _window_medians(x, w, step, chunk=2000):
    """Median and coverage (share of non-NaN samples) of `x` (NaN: not
    usable) in windows of `w` samples, every `step` samples; returns the
    centers of the windows, the medians and the coverage."""
    import warnings
    from numpy.lib.stride_tricks import sliding_window_view
    starts = np.arange(0, len(x) - w + 1, step)
    if starts.size and starts[-1] != len(x) - w:
        starts = np.r_[starts, len(x) - w]
    view = sliding_window_view(x, w)
    med = np.empty(starts.size)
    cov = np.empty(starts.size)
    for i in range(0, starts.size, chunk):
        block = view[starts[i:i + chunk]]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # windows without data
            med[i:i + chunk] = np.nanmedian(block, axis=1)
        cov[i:i + chunk] = np.isfinite(block).mean(axis=1)
    return starts + w // 2, med, cov


@overload
def local_level(x, scales, usable=None, min_coverage=0.5, max_dev=0.2,
                details: Literal[False] = False) -> tuple[np.ndarray, np.ndarray]: ...
@overload
def local_level(x, scales, usable=None, min_coverage=0.5, max_dev=0.2, *,
                details: Literal[True]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]: ...
def local_level(x, scales, usable=None, min_coverage=0.5, max_dev=0.2,
                details=False
                ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    The local level of a signal: a robust, multi-scale moving median.

    For each scale (window length, ascending), the median of the usable
    samples in a window around each sample is computed (on a grid of a
    quarter of the window, interpolated in between), and the share of usable
    samples in it (coverage). For each sample, the level is then chosen from
    coarse to fine: it starts with the coarsest scale whose coverage is at
    least `min_coverage` (the median of all usable samples if there is
    none); the next finer scale is taken if its coverage is at least
    `min_coverage` and its median deviates by at most `max_dev` (a fraction)
    from the level chosen so far; at the first scale that fails, the coarser
    level is kept. So the level follows the data closely where they are good, while
    gaps or long artifacts (which make a fine window deviate from the
    coarser ones) lead to a coarser scale. Finally, the level is smoothed
    with a moving average over the finest window (so that it does not jump
    where the scale changes).

    Parameters
    ----------
    x : np.ndarray
        the signal
    scales : sequence of int
        window lengths in samples (e.g., 2, 4, ..., 128 s); scales longer
        than the signal are left out
    usable : np.ndarray of bool, optional
        the samples that count (default: the finite ones)
    min_coverage : float
        minimum share (0-1) of usable samples in a window
    max_dev : float
        maximum deviation of a scale from the next coarser chosen level, as
        a fraction of that level
    details : bool
        also return the medians and coverage of each scale (for plots)

    Returns
    -------
    level : np.ndarray
        the local level of each sample (NaN if no sample is usable)
    scale : np.ndarray of int
        the index (into `scales`) of the scale chosen for each sample; -1:
        the median of all usable samples
    details : dict, only with `details`
        ``"scales"`` (the scales used) and, per scale, ``"centers"``,
        ``"median"`` and ``"coverage"`` (on the grid)
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    ok = np.isfinite(x) if usable is None else np.asarray(usable, dtype=bool) & np.isfinite(x)
    xm = np.where(ok, x, np.nan)
    scales = sorted(int(w) for w in scales if 1 <= int(w) <= n)
    level = np.full(n, np.nan)
    scale = np.full(n, -1, dtype=int)
    info = {"scales": scales, "centers": [], "median": [], "coverage": []}
    if ok.any():
        level[:] = np.median(x[ok])
        grids = [_window_medians(xm, w, max(1, w // 4)) for w in scales]
        started = np.zeros(n, dtype=bool)      # a scale was taken
        refining = np.ones(n, dtype=bool)      # no scale has failed after that
        t = np.arange(n)
        for i in range(len(scales) - 1, -1, -1):          # coarse to fine
            centers, med, cov = grids[i]
            good = np.isfinite(med)
            if not good.any():
                refining &= ~started
                continue
            m = np.interp(t, centers[good], med[good])
            c = np.interp(t, centers, cov) >= min_coverage
            close = np.abs(m - level) <= max_dev * np.abs(level)
            take = (~started & c) | (started & refining & c & close)
            refining &= ~started | take        # a failed step ends the refinement
            level[take] = m[take]
            scale[take] = i
            started |= take
        if scales:                                         # no jumps between scales
            from scipy.ndimage import uniform_filter1d
            level = uniform_filter1d(level, scales[0], mode="nearest")
        for (centers, med, cov) in grids:
            info["centers"].append(centers)
            info["median"].append(med)
            info["coverage"].append(cov)
    if details:
        return level, scale, info
    return level, scale


def find_islands(usable, max_len, max_gap=0, min_density=None, ratio=None,
                 min_dev=None) -> np.ndarray:
    """
    Islands: short stretches of usable data between unusable ones.

    Unusable stretches of up to `max_gap` samples do not separate (e.g.,
    single missing samples every few samples in otherwise good data); the
    usable data then fall into segments, separated by longer unusable
    stretches (or the start and end of the data). A segment is an island if
    its span (from its first to its last usable sample) is at most
    `max_len`, or, with `min_density`, if less than this fraction of its
    span is usable. With `min_dev`, it is an island only if, in addition,
    the median of `ratio` over its usable samples (the signal relative to
    its usual size) is off from 1 by more than `min_dev`.

    Parameters
    ----------
    usable : np.ndarray of bool
        the usable samples
    max_len : int
        longest span of an island (in samples); longer segments are kept
    max_gap : int
        longest unusable stretch that does not separate segments
    min_density : float, optional
        minimum fraction (0-1) of usable samples in a segment; None: no
        minimum
    ratio : np.ndarray, optional
        the signal relative to its usual size (e.g., the local level), for
        `min_dev`
    min_dev : float, optional
        a segment is an island only if its median `ratio` is off from 1 by
        more than this; None: no condition

    Returns
    -------
    np.ndarray of bool
        the usable samples that belong to islands
    """
    usable = np.asarray(usable, dtype=bool)
    n = len(usable)
    out = np.zeros(n, dtype=bool)
    idx = np.flatnonzero(usable)
    if idx.size == 0:
        return out
    # segments: split where the distance between usable samples means a
    # gap longer than max_gap
    breaks = np.flatnonzero(np.diff(idx) - 1 > max_gap)
    firsts = idx[np.r_[0, breaks + 1]]
    lasts = idx[np.r_[breaks, idx.size - 1]]
    counts = np.diff(np.r_[0, breaks + 1, idx.size])
    span = lasts - firsts + 1
    bad = span <= max_len
    if min_density is not None:
        bad |= counts / span < min_density
    if min_dev is not None:
        if ratio is None:
            raise ValueError("find_islands: min_dev needs ratio")
        ratio = np.asarray(ratio, dtype=float)
        for i in np.flatnonzero(bad).tolist():
            a, b = firsts[i], lasts[i]
            r = ratio[a:b + 1][usable[a:b + 1]]
            r = r[np.isfinite(r)]
            bad[i] = r.size > 0 and abs(np.median(r) - 1) > min_dev
    for a, b in zip(firsts[bad].tolist(), lasts[bad].tolist()):
        out[a:b + 1] = usable[a:b + 1]
    return out


def detect_comb(sy, width, depth, max_gap=0) -> np.ndarray:
    """
    Comb artifacts: short drops of the signal that come back up within a few
    samples (the teeth of a comb).

    The upper envelope of the signal is its grey closing (a running maximum
    followed by a running minimum) over `width` samples, which fills in
    drops narrower than `width`. A sample is a tooth if it lies more than
    `depth` below the envelope.

    Gaps (unusable samples) of at most `max_gap` samples do not pull the
    envelope down: for the envelope, they are filled with the highest usable
    sample within `width` around them, so that the low samples at the edges
    of the dropouts of a comb (or of masked samples between them) are found.
    Next to longer gaps (e.g., blinks), the envelope falls to the gap and
    nothing is found, so that the flanks of blinks are not taken for teeth.

    Parameters
    ----------
    sy : np.ndarray
        the signal; NaN: unusable samples (never teeth)
    width : int
        size of the closing (in samples); teeth narrower than this are found
    depth : float
        how far below the envelope a sample has to lie (in units of the
        signal)
    max_gap : int
        longest gap (in samples) that does not count for the envelope;
        default 0 (all gaps count)

    Returns
    -------
    np.ndarray of bool
        the samples in teeth
    """
    from scipy.ndimage import grey_closing
    x = np.asarray(sy, dtype=float)
    ok = np.isfinite(x)
    width = int(width)
    fill = np.zeros(len(x))
    if max_gap > 0:
        d = np.diff(np.r_[0, (~ok).astype(np.int8), 0])
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            if b - a <= max_gap:
                # short gap: the highest usable sample around it
                around = x[max(a - width, 0):b + width]
                around = around[np.isfinite(around)]
                if len(around):
                    fill[a:b] = around.max()
    env = grey_closing(np.where(ok, x, fill), size=width)
    return ok & (env - np.where(ok, x, 0) > depth)


def detect_partial_blinks(sy, smooth_winsize, low, high, min_len=5, max_len=None,
                          unusable=None, max_bottom=None, method="velocity", noise=None,
                          smooth=5, min_scale=10, max_scale=300, z=4.0) -> np.ndarray:
    """
    Partial blinks in the pupil signal `sy`: a fast fall followed by a fast
    rise without missing samples between them (the lid covers part of the
    pupil, but the tracker does not lose it).

    With ``method="excess"``, the tip of the dip takes the place of the
    dropout of a blink: from each minimum of the signal (smoothed with a
    running median of `smooth` samples) that stands out by more than the
    threshold of the test, the signal has to grow faster than the pupil can
    manage on both sides (the fall before and the rise after it, see
    :func:`excess_flank`; `high` is the largest plausible rate of the
    pupil). The partial blink extends to where the excess is largest on
    each side. A dip whose flank reaches missing or masked samples is the
    flank of a blink, not a partial blink.

    With ``method="velocity"``, the fall and the rise are runs of at least `min_len` samples beyond
    `high` of the centred velocity; each fall is paired with the next rise,
    unless another fall comes first. The partial blink extends from the fall
    and the rise with hysteresis down to `low` (see :func:`flank_run`), so
    its edges come from the data. A fall right after a fast rise, or a rise
    right before a fast fall (within `smooth_winsize`), is the edge of an
    upward jump, not of a partial blink. Dips with missing samples are not
    partial blinks (see :func:`detect_blinks`).

    A partial blink is V-shaped: the lid goes down and straight back up.
    With `max_bottom`, a dip with a longer bottom is not a partial blink
    (e.g., a step down and a later step up of the signal, such as the
    transients of two saccades). The bottom is measured on the signal, not
    on the (smoothed) velocity: the stretch from the first to the last
    sample within 20% of the depth of the dip above its minimum (the depth
    from the lower of its two edges), less the 20% of the width of the dip
    that a V of straight lines has there (so 0 for a sharp V, about the
    length of the flat part for a dip with a flat bottom).

    Parameters
    ----------
    sy : np.ndarray
        pupil data (NaN or 0 for missing values)
    smooth_winsize : int
        size of the Savitzky-Golay window of the velocity in samples (odd)
    low, high : float or np.ndarray
        rates (per sample, positive)
    min_len : int
        number of samples beyond `high` of the fall and of the rise
    max_len : int or None
        maximum number of samples of a partial blink (None: no limit)
    unusable : np.ndarray of bool, optional
        samples masked for other reasons: no partial blink includes them
    max_bottom : int or None
        maximum number of samples of the bottom of a partial blink beyond
        that of a V (None: no limit)
    method : str
        ``"velocity"`` (default) or ``"excess"`` (see above); with
        ``"excess"``, `smooth_winsize`, `low` and `min_len` are not used
    noise : float, optional
        standard deviation of the noise of a sample (``method="excess"``;
        required)
    smooth, min_scale, max_scale : int
        width of the running median and range of the scales (samples;
        ``method="excess"``, see :func:`excess_flank`); `max_scale` also
        bounds the length of each side of a partial blink
    z : float
        threshold of the excess change (``method="excess"``)

    Returns
    -------
    np.ndarray
        array (n x 2) of first/last sample (both inclusive), sorted
    """
    if method not in ("velocity", "excess"):
        raise ValueError(f"method={method!r}: use 'velocity' or 'excess'")
    sy = np.asarray(sy, dtype=float)
    empty = np.zeros((0, 2), dtype=int)
    if unusable is not None:
        sy = np.where(np.asarray(unusable, dtype=bool), np.nan, sy)
    if method == "excess":
        if noise is None:
            raise ValueError("method='excess' needs the noise of the signal")
        out = _partial_blinks_excess(sy, high, noise, smooth, min_scale, max_scale, z,
                                     max_len, max_bottom)
        return _merge_overlapping(out) if len(out) else empty
    vel_back, vel_fwd, invalid = _velocity_profiles(sy, smooth_winsize)
    if vel_back is None:
        return empty
    # falls and rises are found and paired with the centred velocity, on the
    # time line of the signal (the one-sided ones lag or lead it by up to a
    # window, so that the rise of a short dip seemed to start before its
    # fall, and the fall was paired with a later, unrelated rise)
    filled = np.where(invalid, np.nan, sy)
    valid = np.flatnonzero(~invalid)
    filled[invalid] = np.interp(np.flatnonzero(invalid), valid, sy[valid])
    vel = velocity_savgol(filled, smooth_winsize, polyorder=1, direction="center")
    vel[invalid] = 0
    falls, fall_ends = _threshold_runs((vel <= -high) & ~invalid, min_len)
    rise_starts, rise_ends = _threshold_runs((vel >= high) & ~invalid, min_len)
    out = []
    for i, f in enumerate(falls.tolist()):
        j = np.searchsorted(rise_starts, fall_ends[i], "right")
        if j >= len(rise_starts):
            break
        if i + 1 < len(falls) and falls[i + 1] < rise_starts[j]:
            continue                        # another fall comes first
        # the edges from the one-sided velocities (sharp at the onset of the
        # fall and the end of the rise), from the far end of each run
        # the ends of the runs are usable samples, so there is always a run
        back = flank_run(vel_back, invalid, int(fall_ends[i]), -1, low, high)
        fwd = flank_run(vel_fwd, invalid, int(rise_starts[j]), +1, low, high)
        first = back[0] if back else int(fall_ends[i])
        last = fwd[1] if fwd else int(rise_starts[j])
        # a fall right after a fast rise (or a rise right before a fast
        # fall) is the edge of an upward jump (e.g., a plateau), not a dip
        if (np.any((rise_ends < first) & (rise_ends >= first - smooth_winsize))
                or np.any((falls > last) & (falls <= last + smooth_winsize))):
            continue
        if invalid[first:last + 1].any():
            continue                        # with missing samples: a blink
        if max_len is not None and last - first + 1 > max_len:
            continue
        if max_bottom is not None and _dip_bottom(sy, first, last) > max_bottom:
            continue                        # not V-shaped
        out.append((first, last))
    if not out:
        return empty
    return _merge_overlapping(np.array(out, dtype=int))


def _partial_blinks_excess(sy, rate, noise, smooth, min_scale, max_scale, z,
                           max_len, max_bottom) -> np.ndarray:
    """
    Partial blinks with the excess test from the tips of the dips (see
    :func:`detect_partial_blinks`); `sy` has NaN where it is missing or
    masked. Returns an array (n x 2) of first/last sample (both inclusive),
    not merged.
    """
    from scipy.ndimage import median_filter
    from scipy.signal import find_peaks
    invalid = np.isnan(sy) | (sy == 0)
    threshold = z * np.sqrt(2) * noise
    k = max(1, int(smooth))
    out = []
    # candidate tips: minima that stand out by more than the threshold, in
    # each stretch of usable samples
    starts, ends = _threshold_runs(~invalid, 1)
    for a, b in zip(starts.tolist(), ends.tolist()):
        if b - a + 1 < 3:
            continue
        seg = sy[a:b + 1]
        sm = median_filter(seg, size=min(k, len(seg)), mode="nearest") if k > 1 else seg
        tips, _ = find_peaks(-sm, prominence=threshold)
        for t in (a + tips).tolist():
            # the signal grows away from the tip on both sides
            before = excess_flank(sy, invalid, t, -1, rate, noise, smooth, min_scale,
                                  max_scale, z, sign=+1)
            after = excess_flank(sy, invalid, t, +1, rate, noise, smooth, min_scale,
                                 max_scale, z, sign=+1)
            if not (before and after and before[2] and after[2]):
                continue
            first, last = before[0], after[1]
            # a flank that runs up to missing or masked samples: a blink
            if (first > 0 and invalid[first - 1]) or (last + 1 < len(sy) and invalid[last + 1]):
                continue
            if max_len is not None and last - first + 1 > max_len:
                continue
            if max_bottom is not None and _dip_bottom(sy, first, last) > max_bottom:
                continue                    # not V-shaped
            out.append((first, last))
    return np.array(sorted(out), dtype=int).reshape(-1, 2)


def _dip_bottom(sy, first, last, frac=0.2) -> float:
    """
    Number of samples of the bottom of the dip `first`-`last` (both
    inclusive, without missing samples) beyond that of a V: the stretch from
    the first to the last sample within `frac` of the depth above the
    minimum (the depth from the lower of the two edges), less the `frac` of
    the width of the dip that a V of straight lines has there. 0 for a
    sharp V (or a dip without depth).
    """
    seg = sy[first:last + 1]
    m = int(np.argmin(seg))
    depth = min(seg[0], seg[-1]) - seg[m]
    if depth <= 0:
        return 0.0
    below = np.flatnonzero(seg <= seg[m] + frac * depth)
    return max(0.0, float(below[-1] - below[0] + 1) - frac * len(seg))


def _merge_overlapping(b) -> np.ndarray:
    """Sorted intervals (n x 2, both inclusive) with overlapping ones merged."""
    out = [list(b[0])]
    for on, off in b[1:].tolist():
        if on <= out[-1][1]:
            out[-1][1] = max(out[-1][1], off)
        else:
            out.append([on, off])
    return np.array(out, dtype=int)


def _blink_core(sy, start, end) -> tuple[int, int]:
    """
    Core of the blink stored as `start`-`end` (end-exclusive): the stretch
    from the first to the last missing (NaN or 0) sample in it, or the
    smallest pupil if it has no missing samples. Returns `(first, last)`
    (both inclusive). It does not depend on how far the stored blink was
    extended (e.g., by the `margin` of the detection).
    """
    seg = sy[start:end]
    missing = np.where(np.isnan(seg) | (seg == 0))[0]
    if missing.size > 0:
        return start + missing[0], start + missing[-1]
    if seg.size == 0:
        return start, max(start, end - 1)
    m = start + int(np.argmin(seg))
    return m, m


def _velocity_runs(cands, max_gap, min_len) -> np.ndarray:
    """
    Runs of the (sorted) sample indices `cands`, as an array (nruns x 2) of
    first/last index (both inclusive). Runs separated by at most `max_gap`
    samples are joined (e.g., a drop that briefly falls below the
    threshold); runs shorter than `min_len` samples are dropped (after
    joining).
    """
    if cands.size == 0:
        return np.zeros((0, 2), dtype=int)
    brk = np.flatnonzero(np.diff(cands) > max_gap + 1)
    first = cands[np.concatenate(([0], brk + 1))]
    last = cands[np.concatenate((brk, [cands.size - 1]))]
    keep = last - first + 1 >= min_len
    return np.stack((first[keep], last[keep]), axis=1)


def blink_onsets_mahot(sy, blinks, smooth_winsize, rate_onset, rate_offset, margin, blinkwindow,
                       min_onset_len=1, min_offset_len=1, max_gap=None) -> np.ndarray:
    """
    Method for finding the on- and offset for each blink (including the transient).
    See https://figshare.com/articles/A_simple_way_to_reconstruct_pupil_size_during_eye_blinks/688001.

    The search starts from the core of each blink: the stretch from its first
    to its last missing (NaN or 0) sample, or its smallest pupil if it has no
    missing samples. The onset is the start of the closest closing transient
    (falling faster than `rate_onset`) that starts before the core, the offset
    the end of the closest opening transient (rising faster than
    `rate_offset`) that
    ends after it. The search (and the margins) stop at the neighbouring
    blinks, so that a transient of a neighbour is not taken for one of the
    blink. The result therefore does not depend on how far the
    blinks were extended when they were detected, and for a blink that
    contains several transients (e.g., merged blinks), the outermost ones
    are used.
    
    Uses asymmetric Savitzky-Golay velocity estimation:
    - Backward-looking velocity for onset detection (so future zeros/NaN don't affect the estimate)
    - Forward-looking velocity for offset detection (so past zeros/NaN don't affect the estimate)
    
    Parameters
    ----------
    sy : np.ndarray
        pupil data (can contain NaN or zeros for missing values)
    blinks : np.ndarray or Intervals
        blink start/end sample indices (nblinks x 2, end-exclusive), e.g. an
        :class:`~pypillometry.Intervals` object in index units; anything
        that iterates over `(start, end)` pairs works
    smooth_winsize : int
        size of the Savitzky-Golay window in samples (odd)
    rate_onset : float or np.ndarray
        rate (in units per sample) of the fall at the onset of the blink (its
        absolute value is used; one for all samples, or one per sample)
    rate_offset : float or np.ndarray
        rate (in units per sample) of the rise at the offset of the blink
    margin : tuple of int
        `(before, after)` margin that is subtracted/added to onset and offset (in samples)
    blinkwindow : int
        how far before and after the core of each blink to search for the
        on-/offset (in samples)
    min_onset_len : int
        minimum number of consecutive samples in an onset run to be considered valid
    min_offset_len : int
        minimum number of consecutive samples in an offset run to be considered valid
    max_gap : int or None
        runs of threshold crossings separated by at most this many samples
        are joined into one transient; `None` (default) uses `smooth_winsize`

    Returns
    -------
    np.ndarray
        array (n x 2) of refined onset/offset sample indices, one row per
        input blink; if no transient is found before (after) the core of a
        blink, the start (end) of the core is used
    """
    # Asymmetric velocity profiles (lines fitted to one-sided windows, see
    # _velocity_profiles): backward-looking for the onset, forward-looking
    # for the offset (neither peeks into the blink)
    vel_backward = velocity_savgol(sy, smooth_winsize, polyorder=1, direction="backward")
    vel_forward = velocity_savgol(sy, smooth_winsize, polyorder=1, direction="forward")
    if max_gap is None:
        max_gap = smooth_winsize
    n = len(sy)

    pairs = [(int(start), int(end)) for start, end in blinks]
    # the neighbours of each blink: the end of the previous one and the
    # start of the next one (in the order of their starts)
    order = sorted(range(len(pairs)), key=lambda i: pairs[i])
    prev_end, next_start, last = {}, {}, 0
    for k, i in enumerate(order):
        prev_end[i] = last
        last = max(last, pairs[i][1])
        next_start[i] = pairs[order[k + 1]][0] if k + 1 < len(order) else n
    newblinks = []
    for ix, (start, end) in enumerate(pairs):
        cstart, cend = _blink_core(sy, start, end)
        lo, hi = min(prev_end[ix], cstart), max(next_start[ix], cend + 1)
        winstart, winend = max(lo, cstart - blinkwindow), min(cend + blinkwindow + 1, hi, n)

        # onset: closest closing transient that starts before the core
        on = np.abs(rate_onset[winstart:winend]) if np.ndim(rate_onset) else abs(rate_onset)
        runs = _velocity_runs(np.where(vel_backward[winstart:winend] <= -on)[0]
                              + winstart,
                              max_gap, min_onset_len)
        runs = runs[runs[:, 0] < cstart]
        if runs.shape[0] > 0:
            onset = runs[-1, 0]
        else:
            # e.g. the signal does not drop before the blink: keep the
            # core instead of dropping the blink
            logger.debug(f"Blink {ix} (samples {start}-{end}): no onset crossing, using blink core")
            onset = cstart
        onset = max(0, lo, onset - margin[0])

        # offset: closest opening transient that ends after the core
        off = np.abs(rate_offset[winstart:winend]) if np.ndim(rate_offset) \
            else abs(rate_offset)
        runs = _velocity_runs(np.where(vel_forward[winstart:winend] >= off)[0]
                              + winstart,
                              max_gap, min_offset_len)
        runs = runs[runs[:, 1] > cend]
        if runs.shape[0] > 0:
            offset = runs[0, 1]
        else:
            logger.debug(f"Blink {ix} (samples {start}-{end}): no offset crossing, using blink core")
            offset = cend
        offset = min(n - 1, hi - 1, offset + margin[1])

        newblinks.append([onset, offset])

    return np.array(newblinks)


def _merge_overlapping_blink_windows(blinks, n) -> list[tuple[int, int, int, int]]:
    """Anchor points of the blinks, merging only blinks that overlap.

    Each blink `(t2, t3)` is interpolated from the anchor points
    ``t1 = t2-(t3-t2)`` and ``t4 = t3+(t3-t2)``. Blinks whose stretches
    `(t2, t3)` overlap or touch are merged (the anchor points are from the
    first and the last of them). If the anchor points of a blink would
    reach into a neighbouring blink, they are moved closer instead: at most
    to the on- or offset of the neighbour (which is not replaced by its
    curve); with anchor points that close, the blink is interpolated with
    a monotone curve instead of the cubic (see `_anchors_close`). Merging these blinks instead would replace the signal between
    them, and the anchor points of the merged blink would reach further
    blinks (chains of several seconds in real data).

    Returns
    -------
    list of tuple
        ``(t1, t2, t3, t4)`` for each (merged) blink
    """
    groups = []     # [t1, t2, t3, t4] before moving the anchor points
    for on, off in sorted((int(b[0]), int(b[1])) for b in blinks):
        t1, t4 = 2 * on - off, 2 * off - on
        if groups and on <= groups[-1][2]:
            groups[-1][2] = max(groups[-1][2], off)
            groups[-1][3] = max(groups[-1][3], t4)
            continue
        groups.append([t1, on, off, t4])
    out = []
    for i, (t1, t2, t3, t4) in enumerate(groups):
        lo = groups[i - 1][2] if i > 0 else 0
        hi = groups[i + 1][1] if i + 1 < len(groups) else n - 1
        out.append((max(t1, lo), t2, t3, min(t4, hi)))
    return out

def _anchors_close(t1, t2, t3, t4) -> bool:
    """Whether an anchor point of the blink `(t2, t3)` is less than half of
    its length away from it (moved because of a neighbouring blink or the
    end of the data, see `_merge_overlapping_blink_windows`)."""
    return min(t2 - t1, t4 - t3) < (t3 - t2) / 2


def _lagrange(xp, yp, x) -> np.ndarray:
    """Polynomial through the points `(xp, yp)`, evaluated at `x`."""
    out = np.zeros(len(x))
    for i in range(len(xp)):
        w = np.full(len(x), float(yp[i]))
        for j in range(len(xp)):
            if j != i:
                w *= (x - xp[j]) / (xp[i] - xp[j])
        out += w
    return out


def interpolate_blinks_mahot(sy, blinks, smooth_winsize, rate_onset, rate_offset, margin,
                             blinkwindow, interp_type="cubic", tx=None, missing=None,
                             max_duration=None
                             ) -> tuple[np.ndarray, np.ndarray,
                                        list[tuple[int, tuple[int, ...], str]]]:
    """
    Interpolate blinks with the method by Mahot (2013).

    The on- and offset of each blink (including the transients) are found
    in the velocity profile (see :func:`blink_onsets_mahot`), and the samples
    between them are replaced by a curve through four anchor points: the
    onset `t2`, the offset `t3`, and the points one blink duration before
    and after them (``t1 = t2-(t3-t2)``, ``t4 = t3+(t3-t2)``). Blinks that
    are so close that the anchor points of one fall into the other are
    merged and interpolated together. Blinks that are too short or have an
    unusable anchor point are skipped.

    Parameters
    ----------
    sy : np.ndarray
        pupil data (can contain NaN or zeros for missing values)
    blinks : np.ndarray or Intervals
        blink start/end sample indices (nblinks x 2, end-exclusive); only
        the core of each blink is used (see :func:`blink_onsets_mahot`)
    smooth_winsize, rate_onset, rate_offset, margin, blinkwindow
        see :func:`blink_onsets_mahot` (samples, and units per sample)
    interp_type : str
        type of interpolation accepted by :func:`scipy.interpolate.interp1d`
    tx : np.ndarray, optional
        time of each sample; default: the sample index
    missing : np.ndarray of bool, optional
        samples that cannot be used as anchor points (e.g., excluded
        periods); NaN samples never can
    max_duration : int, optional
        maximum number of samples that are replaced for one blink (with its
        margins, or after merging it with neighbouring blinks); longer ones
        are skipped (e.g., chains of merged blinks); `None`: no limit

    Returns
    -------
    filled : np.ndarray
        copy of `sy` with the blinks replaced
    interpolated : np.ndarray of bool
        the replaced samples
    skipped : list
        the blinks that were not interpolated, as tuples
        ``(index, (t1, t2, t3, t4), reason)``

    References
    ----------
    Mahot, 2013:
    https://figshare.com/articles/A_simple_way_to_reconstruct_pupil_size_during_eye_blinks/688001.
    """
    from scipy.interpolate import interp1d
    sy = np.asarray(sy, dtype=float)
    n = len(sy)
    tx = np.arange(n, dtype=float) if tx is None else np.asarray(tx)
    filled, interpolated, skipped = sy.copy(), np.zeros(n, dtype=bool), []
    if len(blinks) == 0:
        return filled, interpolated, skipped
    unusable = np.isnan(sy)
    if missing is not None:
        unusable |= np.asarray(missing, dtype=bool)

    onsets = blink_onsets_mahot(sy, blinks, smooth_winsize, rate_onset, rate_offset,
                                margin, blinkwindow)
    logger.debug(f"Refined {len(onsets)} blink boundaries")
    # the anchor points of a blink must not fall into a neighbouring
    # blink (they would be NaN), so merge blinks with overlapping windows
    for ix, (t1, t2, t3, t4) in enumerate(_merge_overlapping_blink_windows(onsets, n)):
        # Ensure all 4 time points are distinct and in order
        if t1 == t2:
            t2 += 1
        if t3 == t4:
            t3 -= 1
        pts = [t1, t2, t3, t4]
        if not (t1 < t2 < t3 < t4):
            skipped.append((ix, tuple(pts), "blink too short to interpolate"))
            continue
        # e.g., several blinks merged into one long stretch: a curve through
        # four points cannot replace it
        if max_duration is not None and t3 - t2 > max_duration:
            skipped.append((ix, tuple(pts), f"longer than max_duration ({t3 - t2} samples)"))
            continue
        # e.g., a blink that ends in an excluded period (a break)
        if unusable[pts].any():
            skipped.append((ix, tuple(pts), "no usable data at its anchor points"))
            continue
        if interp_type == "cubic" and _anchors_close(t1, t2, t3, t4):
            # a cubic through anchor points that are close on one side and
            # far on the other overshoots; a monotone curve cannot
            from scipy.interpolate import PchipInterpolator
            filled[t2:t3] = PchipInterpolator(tx[pts], sy[pts])(tx[t2:t3])
        elif interp_type == "cubic":
            # the cubic polynomial through the four points (what interp1d
            # gives for them, but much faster)
            filled[t2:t3] = _lagrange(tx[pts], sy[pts], tx[t2:t3])
        else:
            filled[t2:t3] = interp1d(tx[pts], sy[pts], kind=interp_type)(tx[t2:t3])
        interpolated[t2:t3] = True
    return filled, interpolated, skipped


def _blink_groups(blinks, window, n) -> list[tuple[int, int, list[tuple[int, int]]]]:
    """
    Local windows for Kalman interpolation: blinks (`(start, end)`,
    end-exclusive) whose `window`-neighbourhoods overlap share one window.
    Returns a list of `(wstart, wend, [blinks])`.
    """
    groups = []
    for start, end in sorted((int(a), int(b)) for a, b in blinks):
        ws, we = max(0, start - window), min(n, end + window)
        if groups and ws < groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], we)
            groups[-1][2].append((start, end))
        else:
            groups.append([ws, we, [(start, end)]])
    return [(g[0], g[1], g[2]) for g in groups]


def _local_trend(y, valid, gap_start, gap_end) -> np.ndarray:
    """
    Linear trend fitted to the valid samples of `y`; a constant if all valid
    samples are on one side of the gap `gap_start`-`gap_end` (no
    extrapolation of a slope into the gap).
    """
    t = np.arange(len(y))
    tv = t[valid]
    deg = 1 if (tv < gap_start).any() and (tv >= gap_end).any() else 0
    coef = np.polyfit(tv, y[valid], deg)
    return np.polyval(coef, t)


def _noise_sd(residuals) -> float:
    """
    SD of the white measurement noise from the second differences of the
    (detrended) windows: for white noise, the variance of the second
    difference is 6 times the noise variance; the signal hardly contributes
    at the sampling rates of eye trackers. Robust (MAD) estimate.
    """
    d2 = np.concatenate([r[2:] - 2 * r[1:-1] + r[:-2] for r in residuals])
    d2 = d2[~np.isnan(d2)]
    if d2.size < 2:
        return np.nan
    return 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6)


def blink_stretches(sy, blinks, margin, blink_val=0) -> np.ndarray:
    """
    The stretches of the signal that are replaced for the `blinks`: the
    core of each blink (from its first to its last missing sample, as in
    :func:`blink_onsets_mahot`; the whole blink if it has no missing
    samples, e.g. a blink that does not close the eye completely) extended
    by `margin` on both sides. Stretches that overlap are merged.

    Parameters
    ----------
    sy : np.ndarray
        pupil data
    blinks : np.ndarray or Intervals
        blink start/end sample indices (n x 2, end-exclusive)
    margin : int or tuple of int
        samples `(before, after)` the core that are replaced too (the
        transients around it)
    blink_val : float
        "missing value" code in addition to NaN (default 0)

    Returns
    -------
    np.ndarray
        the stretches (m x 2, end-exclusive, sorted)

    Examples
    --------
    >>> y = np.ones(100)
    >>> y[20:30] = np.nan
    >>> blink_stretches(y, [(18, 32), (60, 70)], (5, 10))
    array([[15, 40],
           [55, 80]])
    """
    sy = np.asarray(sy, dtype=float)
    n = len(sy)
    before, after = (margin, margin) if np.ndim(margin) == 0 else margin
    missing = np.isnan(sy) if blink_val is None or np.isnan(blink_val) else \
        np.isnan(sy) | (sy == blink_val)
    out = []
    for a, b in sorted((int(a), int(b)) for a, b in blinks):
        ix = np.flatnonzero(missing[a:b])
        if ix.size:
            a, b = a + ix[0], a + ix[-1] + 1
        a, b = max(0, a - int(before)), min(n, b + int(after))
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        elif b > a:
            out.append([a, b])
    return np.array(out, dtype=int).reshape(-1, 2)


def interpolate_blinks_kalman(sy, blinks, fs, window, missing=None, optimize=False,
                              max_fit_windows=100
                              ) -> tuple[np.ndarray, np.ndarray, "GaussMarkovModel | None"]:
    """
    Interpolate blinks with a Gauss-Markov model (Kalman smoother).

    Around each blink, a local window of `window` samples on each side is
    taken (blinks with overlapping windows share one window) and a linear
    trend fitted to its valid samples is removed. The residuals are modelled
    as the sum of a fast and a slow Matérn process (smoothness 3/2) plus
    white measurement noise. The blink samples are replaced by the smoothed
    mean (Kalman filter + RTS smoother) plus the trend.

    By default, the time scales of the components are fixed (5 and 300 ms),
    their standard deviations are 0.1 and 1 times the SD of the residuals,
    and the SD of the noise is estimated from the second differences of the
    residuals. The smoothed mean depends only on the ratios of these SDs, so
    the defaults do not depend on the units of the pupil data. With
    `optimize=True`, all parameters are fitted instead (maximum likelihood
    over the windows, exact for the missing samples), which is much slower
    and changes the result little.

    Parameters
    ----------
    sy : np.ndarray
        pupil data (NaN or 0 for missing values)
    blinks : iterable of (start, end)
        blinks in samples (end-exclusive); these samples are replaced
    fs : float
        sampling rate in Hz
    window : int
        number of samples before and after each blink to use
    missing : np.ndarray of bool, optional
        further samples that are not used as observations (e.g., excluded
        periods or other blinks); the blinks, NaN and 0 are always missing
    optimize : bool
        fit all parameters of the model instead of using the defaults
    max_fit_windows : int
        with `optimize=True`, at most this many (evenly spaced) windows are
        used to fit the parameters

    Returns
    -------
    filled : np.ndarray
        copy of `sy` with the blinks replaced
    interpolated : np.ndarray of bool
        the replaced samples
    model : GaussMarkovModel or None
        the model used (None if there was nothing to interpolate)
    """
    from scipy.optimize import minimize
    from .gaussmarkov import GaussMarkovModel, Matern, kalman_filter, kalman_loglik, rts_smoother

    sy = np.asarray(sy, dtype=float)
    n = len(sy)
    filled, interpolated = sy.copy(), np.zeros(n, dtype=bool)
    inblink = np.zeros(n, dtype=bool)
    for start, end in blinks:
        inblink[max(0, int(start)):min(n, int(end))] = True
    obs_missing = inblink | np.isnan(sy) | (sy == 0)
    if missing is not None:
        obs_missing |= np.asarray(missing, dtype=bool)

    # detrended windows
    wins, skipped = [], []
    for ws, we, bls in _blink_groups(blinks, window, n):
        valid = ~obs_missing[ws:we]
        if valid.sum() < 2:
            # the first one as a warning, the others in a summary (details: DEBUG)
            log = logger.debug if skipped else logger.warning
            log(f"Skipping blinks in samples {ws}-{we}: no usable data around them")
            skipped.append(len(bls))
            continue
        y = sy[ws:we]
        trend = _local_trend(np.where(valid, y, 0.0), valid, bls[0][0] - ws, bls[-1][1] - ws)
        wins.append((ws, we, bls, np.where(valid, y - trend, np.nan), trend))
    if len(skipped) > 1:
        logger.warning(f"Skipped {sum(skipped)} of {len(blinks)} blinks ({len(skipped)} "
                       "windows) with no usable data around them; details with "
                       "pp.logging_set_level('DEBUG')")
    if not wins:
        return filled, interpolated, None

    # default model: fixed time scales, SDs relative to the residuals, noise
    # estimated. A fast and a slow component: with only a slow one, the
    # fast fluctuations are not accounted for and the fill is worse; with
    # only a fast one, the fill reverts to the trend within a few tens of ms.
    residuals = [w[3] for w in wins]
    sd = max(np.nanstd(np.concatenate(residuals)), 1e-12)
    noise = _noise_sd(residuals)
    noise = min(max(noise if np.isfinite(noise) else 0.01 * sd, 1e-4 * sd), sd)
    model = GaussMarkovModel([Matern(sigma=0.1 * sd, ell=5.0, nu=1.5),
                              Matern(sigma=sd, ell=300.0, nu=1.5)], noise=noise)

    if optimize:
        # all parameters (log scale, bounded) on up to max_fit_windows windows
        fitwins = [residuals[i] for i in
                   np.unique(np.linspace(0, len(wins) - 1, min(len(wins), max_fit_windows)).astype(int))]
        bounds = [(np.log(1e-3 * sd), np.log(100 * sd)),         # fast: sigma
                  (np.log(1000.0 / fs), np.log(200.0)),          # fast: ell (ms)
                  (np.log(1e-3 * sd), np.log(100 * sd)),         # slow: sigma
                  (np.log(20.0), np.log(10000.0)),               # slow: ell (ms)
                  (np.log(1e-4 * sd), np.log(10 * sd))]          # noise

        def negll(theta) -> float:
            try:
                ssm = model.from_theta(theta).to_lgssm(fs)
                ll = sum(kalman_loglik(ssm, r) for r in fitwins)
            except np.linalg.LinAlgError:
                return np.inf
            return -ll if np.isfinite(ll) else np.inf

        theta0 = np.clip(model.theta, [b[0] for b in bounds], [b[1] for b in bounds])
        opt = minimize(negll, theta0, method="L-BFGS-B", bounds=bounds)
        if np.isfinite(opt.fun) and (opt.success or opt.fun < negll(theta0)):
            model = model.from_theta(opt.x)
        else:
            logger.warning(f"Fitting the Kalman interpolation model failed ({opt.message}); "
                           "using the default parameters")
    logger.debug(f"Kalman interpolation model: {model.params}")

    # smooth each window and fill the blinks
    ssm = model.to_lgssm(fs)
    for ws, we, bls, r, trend in wins:
        sres = rts_smoother(ssm, kalman_filter(ssm, r))
        est = sres.signal + trend
        for start, end in bls:
            a, b = max(0, start), min(n, end)
            filled[a:b] = est[a - ws:b - ws]
            interpolated[a:b] = True
    return filled, interpolated, model
