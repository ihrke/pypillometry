"""
pupil.py
========

functions related to pupillary responses.
"""
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = [
    "lowpass_filter_iterative", "pupil_signal_quality", "pupil_kernel_t",
    "pupil_get_max_duration", "pupil_kernel", "plot_prf",
    "pupil_build_design_matrix", "pupil_response", "pupil_response_coverage",
    "pupilresponse_nnls",
    "pupil_eye_offset",
]


def _bridge_gaps(signal) -> np.ndarray:
    """
    Copy of `signal` with the NaN values replaced by a linear bridge
    between the neighbouring valid samples (before the first and after
    the last valid sample: its value). All-NaN signals are returned as
    they are.
    """
    signal = np.asarray(signal, dtype=float)
    valid = ~np.isnan(signal)
    out = signal.copy()
    if valid.any() and not valid.all():
        idx = np.arange(len(signal))
        out[~valid] = np.interp(idx[~valid], idx[valid], signal[valid])
    return out


def lowpass_filter_iterative(signal, cutoff, fs, order=2, max_iter=5) -> np.ndarray:
    """
    Lowpass filter that handles NaN values via iterative interpolation.
    
    NaN values are initially bridged linearly between the neighbouring
    valid samples (see :func:`_bridge_gaps`), then iteratively replaced
    with filtered values.
    
    Parameters
    ----------
    signal : np.ndarray
        Input signal (can contain NaN values)
    cutoff : float
        Lowpass filter cutoff frequency in Hz
    fs : float
        Sampling rate in Hz
    order : int, optional
        Butterworth filter order (default: 2)
    max_iter : int, optional
        Maximum number of iterations (default: 5)
        
    Returns
    -------
    filtered : np.ndarray
        Lowpass-filtered signal with NaN gaps smoothly filled
        
    Notes
    -----
    The iterative approach works by:
    1. Fill NaN positions by a linear bridge between the valid samples
    2. Apply lowpass filter to the filled signal
    3. Replace NaN positions with the filtered values
    4. Repeat steps 2-3 until max_iter reached
    
    This converges to a smooth solution that respects the observed data
    while filling gaps with values consistent with the surrounding signal.
    
    Examples
    --------
    >>> signal = np.sin(np.arange(1000) / 100)
    >>> signal[300:320] = np.nan  # a gap
    >>> filtered = lowpass_filter_iterative(signal, cutoff=2.0, fs=100)
    >>> bool(np.isnan(filtered).any())
    False
    """
    valid = ~np.isnan(signal)
    n_valid = np.sum(valid)
    
    if n_valid == 0:
        # All NaN - return as is
        return signal.copy()
    
    # Import here to avoid circular import (baseline.py imports from pupil.py)
    from .baseline import butter_lowpass_filter
    
    if n_valid == len(signal):
        # No NaN - just apply regular filter
        return butter_lowpass_filter(signal, cutoff, fs, order)
    
    # Initialize: bridge the gaps linearly (starting from the global mean
    # biases the valid samples next to the gaps, finding 3.3)
    filled = _bridge_gaps(signal)
    
    # Iterative filtering
    for _ in range(max_iter):
        # Filter the filled signal
        smoothed = butter_lowpass_filter(filled, cutoff, fs, order)
        # Replace only the NaN positions with filtered values
        filled[~valid] = smoothed[~valid]
    
    # Final filter pass
    result = butter_lowpass_filter(filled, cutoff, fs, order)
    return result


def pupil_signal_quality(signal, fs, mask=None, lowpass_cutoff=4.0, 
                         window_size_ms=500, metric="snr") -> np.ma.MaskedArray:
    """
    Compute local signal quality metric for pupil signal.
    
    Estimates signal quality by separating the signal into a slow "true signal"
    component (via lowpass filtering) and a fast "noise" component (the residual).
    Quality is then computed in sliding windows.
    
    Parameters
    ----------
    signal : np.ndarray or np.ma.MaskedArray
        Pupil signal. Can be either:

        - A regular numpy array, in which case `mask` must be provided
        - A numpy masked array, in which case its mask is used
    fs : float
        Sampling rate in Hz
    mask : np.ndarray, optional
        Boolean mask where True indicates invalid/masked samples.
        Required if `signal` is a regular numpy array.
        Ignored if `signal` is a masked array.
    lowpass_cutoff : float, optional
        Cutoff frequency for separating signal from noise (default: 4.0 Hz).
        Pupil responses are typically < 4 Hz, so higher frequencies are noise.
    window_size_ms : float, optional
        Window size for local quality estimation in milliseconds (default: 500 ms)
    metric : str, optional
        Quality metric to return:

        - "snr": signal-to-noise ratio (signal_power / noise_power)
        - "snr_db": SNR in decibels, 10 * log10(snr)
          (0 dB = equal, +10 dB = 10x better, -10 dB = 10x worse)
        - "noise_power": raw noise power (signal units squared)
        - "noise_cv": coefficient of variation (noise_std / signal),
          interpretable as fractional noise (0.05 = 5% noise)
          
    Returns
    -------
    quality : np.ma.MaskedArray
        Local quality metric as a masked array (same length as input).
        Masked at the same locations as the input.
        
    Raises
    ------
    ValueError
        If metric is not one of the supported options.
        If signal is a regular array and mask is not provided.
        If there are NaN values in the unmasked (valid) portion of the signal.
        
    Notes
    -----
    The signal-noise separation assumes pupil dynamics are slow (< lowpass_cutoff Hz).
    The "signal" estimate is the lowpass-filtered version, and "noise" is the
    high-frequency residual (original - lowpass).
    
    Local power is computed as the mean of squared values in a sliding window
    (for the noise, of the valid samples in the window).
    SNR = signal_power / noise_power indicates how much true signal there is
    relative to measurement noise.
    
    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> pupil = 4000 + 100 * np.sin(np.arange(5000) / 500) + rng.normal(0, 10, 5000)
    >>> pupil[1000:1100] = 0  # a blink
    >>> # With explicit mask
    >>> mask = pupil == 0  # e.g., blinks marked as 0
    >>> snr = pupil_signal_quality(pupil, fs=500, mask=mask, metric="snr")

    >>> # With masked array
    >>> pupil_ma = np.ma.array(pupil, mask=(pupil == 0))
    >>> snr = pupil_signal_quality(pupil_ma, fs=500, metric="snr")

    >>> # Get noise as coefficient of variation (fraction)
    >>> noise_cv = pupil_signal_quality(pupil, fs=500, mask=mask, metric="noise_cv")
    >>> bool(np.mean(noise_cv[~mask]) < 0.01)  # below 1% noise
    True
    """
    from scipy.ndimage import uniform_filter1d
    valid_metrics = ["snr", "snr_db", "noise_power", "noise_cv"]
    if metric not in valid_metrics:
        raise ValueError(f"metric must be one of {valid_metrics}, got '{metric}'")
    
    # Handle masked array vs regular array + mask
    if isinstance(signal, np.ma.MaskedArray):
        data = np.array(signal.data, dtype=float)
        invalid_mask = signal.mask
        # Handle scalar mask (all False or all True)
        if isinstance(invalid_mask, np.bool_):
            invalid_mask = np.full(data.shape, invalid_mask, dtype=bool)
    else:
        if mask is None:
            raise ValueError("mask must be provided when signal is a regular numpy array")
        data = np.array(signal, dtype=float)
        invalid_mask = np.asarray(mask, dtype=bool)
    
    # Check for NaN in valid (unmasked) data
    valid_data = data[~invalid_mask]
    if np.any(np.isnan(valid_data)):
        raise ValueError("NaN values found in unmasked (valid) portion of signal. "
                        "All invalid samples should be marked in the mask.")
    
    # Convert window size to samples
    window_samples = int(window_size_ms / 1000 * fs)
    if window_samples < 3:
        window_samples = 3
    
    # Prepare signal for filtering: set masked values to NaN for iterative filter
    signal_with_nan = data.copy()
    signal_with_nan[invalid_mask] = np.nan
    
    # Get signal estimate via iterative lowpass filter
    signal_smooth = lowpass_filter_iterative(signal_with_nan, lowpass_cutoff, fs, order=2)
    
    # Compute noise (residual) only for valid samples
    # For masked samples, use 0 (they won't contribute to the result anyway)
    noise = np.zeros_like(data)
    noise[~invalid_mask] = data[~invalid_mask] - signal_smooth[~invalid_mask]
    
    # Compute local power using sliding window
    # uniform_filter1d computes local mean, so we apply it to squared values
    signal_power = uniform_filter1d(signal_smooth**2, window_samples, mode='nearest')
    # the noise power is the mean over the valid samples in the window only
    noise_sum = uniform_filter1d(noise**2, window_samples, mode='nearest')
    n_valid = uniform_filter1d((~invalid_mask).astype(float), window_samples, mode='nearest')
    with np.errstate(invalid="ignore", divide="ignore"):
        noise_power = np.where(n_valid > 0, noise_sum / n_valid, 0.)
    
    # Small epsilon to avoid division by zero
    eps = 1e-10
    
    # Compute requested metric
    if metric == "snr":
        result = signal_power / (noise_power + eps)
    elif metric == "snr_db":
        snr = signal_power / (noise_power + eps)
        result = 10 * np.log10(snr + eps)
    elif metric == "noise_power":
        result = noise_power
    elif metric == "noise_cv":
        # CV = noise_std / signal_mean = sqrt(noise_power) / abs(signal_smooth)
        noise_std = np.sqrt(noise_power)
        result = noise_std / (np.abs(signal_smooth) + eps)
    
    # Return as masked array with same mask as input
    return np.ma.array(result, mask=invalid_mask)


def pupil_kernel_t(t,npar,tmax) -> np.ndarray:
    r"""
    According to Hoeks and Levelt (1993,
    https://link.springer.com/content/pdf/10.3758%2FBF03204445.pdf),
    the PRF can be described by the so-called Erlang gamma function
    $$h_{HL}(t) = t^n e^{-nt/t_{max}}$$
    which we normalize to
    $$h(t)=\frac{1}{h_{max}} h_{HL}(t)$$
    where $$h_{max} = \max_t{\left(h_{HL}(t)\right)} = e^{-n}t_{max}^{n}$$
    which yields a maximum value of 1 for this function.
    The function $h(t)$ is implemented in :py:func:`pupil_kernel()`.

    This version of the function evaluates the PRF at inputs `t`.

    Parameters
    ----------
    t : float or np.ndarray
        time(s) at which to evaluate the PRF, in ms
    npar : float
        n in the equation above
    tmax : float
        $t_{max}$ in the equation above (time of the peak), in ms

    Returns
    -------
    h : np.ndarray
        PRF evaluated at `t`
    """
    t=np.array(t)
    npar=float(npar)
    tmax=float(tmax)
    hmax=np.exp(-npar)*tmax**npar ## theoretical maximum
    h = t**(npar) * np.exp(-npar*t / tmax)   #Erlang gamma function Hoek & Levelt (1993)
    h=h/hmax
    return h

def pupil_get_max_duration(npar,tmax,thr=1e-8,stepsize=1.) -> float:
    """
    Get the time when the PRF with parameters $n$ and $t_{max}$ is decayed to
    `thr`. This gives an indication of how long the `duration` parameter
    in :py:func:`pupil_kernel()` should be chosen.
    
    Parameters
    ----------
    npar : float
        PRF parameter $n$, see :py:func:`pupil_kernel()`
    tmax : float
        PRF parameter $t_{max}$ in ms, see :py:func:`pupil_kernel()`
    thr : float
        desired value to which the PRF is decayed (the lower `thr`, the longer the duration)
    stepsize : float
        precision of the maximum duration in ms

    Returns
    -------
    tdur : float
        first value of t (in ms, searched from `tmax` onwards in steps of
        `stepsize`) so that PRF(t) <= `thr`
    """
    # start looking from `tmax` (which is time of the peak)
    tdur=tmax
    while pupil_kernel_t(tdur,npar,tmax)>thr:
        tdur=tdur+stepsize # in steps of `stepsize` ms
    return tdur

def pupil_kernel(duration=4000, fs=1000, npar=10.1, tmax=930.0) -> np.ndarray:
    r"""
    According to Hoeks and Levelt (1993,
    https://link.springer.com/content/pdf/10.3758%2FBF03204445.pdf),
    the PRF can be described by the so-called Erlang gamma function
    $$h_{HL}(t) = t^n e^{-nt/t_{max}}$$
    which we normalize to
    $$h(t)=\frac{1}{h_{max}} h_{HL}(t)$$
    where $$h_{max} = \max_t{\left(h_{HL}(t)\right)} = e^{-n}t_{max}^{n}$$
    which yields a maximum value of 1 for this function.
    The function $h(t)$ is implemented in `pp.signal.pupil_kernel()`.

    Parameters
    ----------
    duration : float
        in ms; maximum of the time window for which to calculate the PRF [0,duration]
    fs : float
        sampling rate in Hz for resolving the PRF
    npar : float
        n in the equation above
    tmax : float
        $t_{max}$ in the equation above, in ms

    Returns
    -------
    h : np.ndarray
        sampled version of h(t) at sampling rate `fs`, starting at t=0, with
        `int(duration/1000*fs)` samples
    """
    n=int(duration/1000.*fs)
    t = np.arange(n, dtype=float) * 1000./fs
    h=pupil_kernel_t(t,npar,tmax)
    #h = t**(npar) * np.exp(-npar*t / tmax)   #Erlang gamma function Hoek & Levelt (1993)
    #hmax=np.exp(-npar)*tmax**npar ## theoretical maximum
    return h#/h.max() # rescale to height=1

def plot_prf(npar=10.1,tmax=930,max_duration="estimate",fs=500,title=None,ax=None,
             **kwargs) -> "Axes":
    """
    Plot profile of the pupil-response function (PRF) with
    parameters `npar` and `tmax`.

    Parameters
    ----------
    npar : float
        PRF parameter $n$, see :py:func:`pupil_kernel()`
    tmax : float
        PRF parameter $t_{max}$ in ms, see :py:func:`pupil_kernel()`
    max_duration : float or "estimate"
        length of the plotted time window in ms; "estimate" uses
        :py:func:`pupil_get_max_duration()`
    fs : float
        sampling rate in Hz used to evaluate the PRF
    title : str, optional
        title of the plot
    ax : matplotlib.axes.Axes, optional
        axes to plot on; default: the current axes
    **kwargs
        passed on to :meth:`matplotlib.axes.Axes.plot`

    Returns
    -------
    matplotlib.axes.Axes
        the axes of the plot

    Examples
    --------
    The default response function and one that peaks earlier:

    .. plot::

       >>> import pypillometry as pp
       >>> import matplotlib.pyplot as plt
       >>> fig, ax = plt.subplots()
       >>> ax = pp.signal.plot_prf(ax=ax)
       >>> ax = pp.signal.plot_prf(npar=5, tmax=500, ax=ax)
    """
    if max_duration=="estimate":
        max_duration=pupil_get_max_duration(npar,tmax)
    n=int(fs*(max_duration/1000.))
    tx=np.linspace(0,max_duration,n)
    prf=pupil_kernel_t(tx,npar,tmax)
    from ..plot._axes import get_ax
    ax = get_ax(ax)
    ax.plot(tx,prf,**kwargs)
    ax.set_xlabel("time [ms]")
    ax.set_ylabel("AU")
    if title is not None:
        ax.set_title(title)
    return ax
    

def pupil_build_design_matrix(tx,event_onsets,fs,npar,tmax,max_duration="estimate") -> np.ndarray:
    """
    Construct design matrix (nevents x n).
    Each row has a single pupil-kernel with parameters `npar`, `tmax` starting at
    each `event_onset`.

    Parameters
    ----------
    tx : np.ndarray
        time-vector in ms, sampled at `fs`
    event_onsets : np.ndarray
        timing of the events in ms (each onset is assigned to the closest
        sample in `tx`)
    fs : float
        sampling rate (Hz)
    npar : float
        n in the equation of :py:func:`pupil_kernel()`
    tmax : float
        $t_{max}$ in :py:func:`pupil_kernel()`, in ms
    max_duration : float or "estimate"
        either maximum duration in milliseconds or string "estimate" which
        causes the function to determine an appropriate duration based on the
        kernel parameters `npar` and `tmax`

    Returns
    -------
    x1 : np.ndarray
        design matrix (nevents x n), where `n` is the length of `tx`
    """
    if max_duration=="estimate":
        max_duration=pupil_get_max_duration(npar,tmax)

        
    h=pupil_kernel(duration=max_duration, fs=fs, npar=npar, tmax=tmax) ## pupil kernel

    # event-onsets for each event
    x1 = np.zeros((event_onsets.size, tx.size), dtype=float) # onsets

    # event-onsets as indices of the txd array
    evon_ix=np.argmin(np.abs(np.tile(event_onsets, (tx.size,1)).T-tx), axis=1)

    for i in range(evon_ix.size):
        slic_add=h.size if (evon_ix[i]+h.size)<x1.shape[1] else x1.shape[1]-evon_ix[i]            
        x1[i,evon_ix[i]:evon_ix[i]+slic_add]=h[0:slic_add]
                
      
    ## old, vectorized version (I thought it would be faster but it is, in fact, a lot slower :-(
    # # prepare stimulus and response-regressors
    # h=pupil_kernel(duration=max_duration, fs=fs, npar=npar, tmax=tmax) ## pupil kernel
    # 
    # # event-onsets for each event
    # x1 = np.zeros((event_onsets.size, tx.size), dtype=float) # onsets
    # 
    # # event-onsets as indices of the txd array
    # evon_ix=np.argmin(np.abs(np.tile(event_onsets, (tx.size,1)).T-tx), axis=1)
    # 
    # X=np.meshgrid(np.arange(x1.shape[1]), np.arange(x1.shape[0]))[0]
    # evon_ix_M1=np.tile(evon_ix, (x1.shape[1],1)).T
    # evon_ix_M2=np.tile(evon_ix+h.size, (x1.shape[1],1)).T
    # 
    # x1[ np.arange(event_onsets.size), evon_ix ]=1
    # x1[ np.logical_and(X>=evon_ix_M1, X<evon_ix_M2) ]=np.tile(h, evon_ix.size)
    return x1

def _nnls_gram(x, y) -> tuple[np.ndarray, float]:
    """
    Non-negative least squares ``min ||x.T @ c - y||`` with ``c >= 0``.

    `x` has one row per regressor (event) and one column per sample. The
    solution depends only on ``x @ x.T`` (regressors x regressors) and
    ``x @ y``, so the NNLS is solved on this small form instead of the tall
    matrix with all samples (much faster for long recordings). The small
    form is factorized with an eigendecomposition, which also works if
    ``x @ x.T`` is singular (e.g., events without data).

    Returns
    -------
    coef : np.ndarray
        non-negative coefficients (one per row of `x`)
    sse : float
        sum of squared residuals
    """
    import scipy.optimize
    gram = np.dot(x, x.T)
    b = np.dot(x, y)
    yy = float(np.dot(y, y))
    coef = np.zeros(x.shape[0])
    if x.shape[0] == 0:
        return coef, yy
    # regressors without data keep coefficient 0; left in, rounding noise in
    # the eigenvectors can give them huge coefficients
    use = np.diag(gram) > np.diag(gram).max() * 1e-12
    if not use.any():
        return coef, yy
    s, v = np.linalg.eigh(gram[np.ix_(use, use)])
    keep = s > max(s.max(), 0) * 1e-12
    sq = np.sqrt(s[keep])
    a = sq[:, None] * v[:, keep].T            # a.T @ a = gram (on its range)
    c = np.dot(v[:, keep].T, b[use]) / sq     # a.T @ c = b
    coef[use] = scipy.optimize.nnls(a, c)[0]
    sse = yy - 2 * np.dot(b, coef) + np.dot(coef, np.dot(gram, coef))
    return coef, max(float(sse), 0.)


def pupil_response(tx, sy, event_onsets, fs, npar="free", tmax="free", verbose=10, 
                   bounds={"npar":(1,20), "tmax":(100,2000)}, display_progress=True,
                   valid=None, min_valid=0
                   ) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """
    Estimate pupil-response based on event-onsets.

    The amplitudes of one PRF per event (see :py:func:`pupil_kernel()`) are
    estimated with non-negative least-squares (NNLS). If `npar` and/or
    `tmax` are "free", they are optimized (minimizing the sum of squared
    residuals) within `bounds`. Only the valid samples (see `valid`) are
    used for the fit; the prediction is computed for all samples. Events
    whose response falls mostly on invalid samples (see `min_valid`) are
    left out of the fit; their coefficient is NaN.

    Parameters
    ----------
    tx : np.ndarray
        time-vector in milliseconds
    sy : np.ndarray
        (baseline-corrected) pupil signal; NaN samples are not used
    event_onsets : np.ndarray
        onsets of events (stimuli/responses) in milliseconds
    fs : float
        sampling rate in Hz
    npar : float or "free"
        npar-parameter for the canonical response-function or "free";
        in case of "free", the function optimizes for this parameter
    tmax : float or "free"
        tmax-parameter (in ms) for the canonical response-function or "free";
        in case of "free", the function optimizes for this parameter
    verbose : int
        not used (progress is reported via the logger)
    bounds : dict
        in case that one or both parameters are estimated, give the lower
        and upper bounds for the parameters (keys "npar" and "tmax", `tmax`
        in ms)
    display_progress : bool
        show the progress of the optimization (if both parameters are free,
        each iteration is logged; otherwise passed as `disp` option to
        :func:`scipy.optimize.minimize_scalar`)
    valid : np.ndarray or None
        boolean array (same length as `sy`), True for the samples that are
        used for the fit (e.g., False in long gaps); None: all samples
        that are not NaN
    min_valid : float
        events whose share of the whole response on valid samples (see
        :py:func:`pupil_response_coverage()`; the part after the end of the
        data is not valid) is below this are left out of the fit (their
        amplitude cannot be estimated reliably); default 0 (all events are
        used)

    Returns
    -------
    pred : np.ndarray
        predicted signal (same length as `sy`)
    coef : np.ndarray
        non-negative amplitude of each event's PRF (NaN for events left
        out, see `min_valid`)
    npar : float
        `npar` used (estimated if "free")
    tmax : float
        `tmax` used in ms (estimated if "free")
    x1 : np.ndarray
        design matrix (nevents x len(tx)),
        see :py:func:`pupil_build_design_matrix()`
    """
    import scipy.optimize
    sy = np.asarray(sy, dtype=float)
    valid = np.isfinite(sy) if valid is None else np.asarray(valid, dtype=bool) & np.isfinite(sy)
    if not valid.any():
        raise ValueError("no valid samples to estimate the response")
    syv = sy[valid]

    def fit(npar, tmax) -> tuple[np.ndarray, np.ndarray, float]:
        """Design matrix, coefficients and sum of squared residuals."""
        maxdur=pupil_get_max_duration(npar,tmax)
        logger.debug("npar,tmax,maxdur=(%.2f,%.2f,%i)"%(npar,tmax,maxdur))
        x1=pupil_build_design_matrix(tx, event_onsets, fs, npar, tmax, maxdur)
        coef=np.full(x1.shape[0], np.nan)
        use = np.ones(x1.shape[0], dtype=bool) if min_valid <= 0 \
            else pupil_response_coverage(x1, valid, _kernel_sum(npar, tmax, fs)) >= min_valid
        coef[use], sse = _nnls_gram(x1[use][:, valid], syv)
        return x1, coef, sse

    if npar=="free" and tmax=="free":
        logger.info("optimizing both npar and tmax, might take a while...")
        # L-BFGS-B has no `disp` option (in recent scipy): log iterations instead
        def log_progress(xk) -> None:
            logger.info("npar=%.2f, tmax=%.2f" % (xk[0], xk[1]))
        r=scipy.optimize.minimize(lambda x: fit(x[0], x[1])[2], (10,900),
                                  bounds=[bounds["npar"],bounds["tmax"]],
                                  callback=log_progress if display_progress else None)
        npar,tmax=r.x[0],r.x[1]
    elif npar=="free":
        logger.info("optimizing npar only, might take a while...")
        r=scipy.optimize.minimize_scalar(lambda x: fit(x, tmax)[2], bounds=bounds["npar"],
                                  method="bounded", options={"disp":display_progress,"xatol":.1})        
        npar=r.x
    elif tmax=="free":
        logger.info("optimizing tmax only, might take a while...")
        r=scipy.optimize.minimize_scalar(lambda x: fit(npar, x)[2], bounds=bounds["tmax"],
                                  method="bounded",options={"disp":display_progress,"xatol":1})        
        tmax=r.x
  
    x1, coef, _ = fit(npar, tmax)
    pred=np.dot(x1.T, np.nan_to_num(coef))  ## predicted signal (events left out: 0)
    
    return pred, coef, npar, tmax, x1


def _kernel_sum(npar, tmax, fs) -> float:
    """Sum of the samples of the whole kernel of
    :py:func:`pupil_build_design_matrix()` (the response of one event)."""
    return float(pupil_kernel(duration=pupil_get_max_duration(npar, tmax), fs=fs,
                              npar=npar, tmax=tmax).sum())


def pupil_response_coverage(x1, valid, total=None) -> np.ndarray:
    """
    Share of each event's response that falls on valid samples.

    The share is weighted by the response (the event's row in the design
    matrix), so samples near the peak of the response count more than
    samples in its tail: an event whose peak is missing gets a low share
    even if most of its (long) tail is valid.

    Parameters
    ----------
    x1 : np.ndarray
        design matrix (nevents x n), see :py:func:`pupil_build_design_matrix()`
    valid : np.ndarray
        boolean array (length n), True for valid samples
    total : float or None
        the sum of the whole response of an event (the kernel), so that
        the part of the response after the end of the data counts as not
        valid (an event at the very end gets a share near 0); None: the
        sum of each row of `x1` (the part of the response in the data)

    Returns
    -------
    np.ndarray
        share (0-1) for each event; NaN for events without response in
        the data if `total` is None
    """
    total = x1.sum(axis=1) if total is None else np.full(x1.shape[0], float(total))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, np.dot(x1, np.asarray(valid, dtype=float)) / total,
                        np.nan)

        
     
def pupilresponse_nnls(tx, sy, event_onsets, fs, npar=10.1, tmax=930
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Estimate single-event pupil responses based on canonical PRF (`pupil_kernel()`)
    using non-negative least-squares (NNLS).
        
    Parameters
    ----------
    tx : np.ndarray
        time-vector in milliseconds
    sy : np.ndarray
        (baseline-corrected) pupil signal
    event_onsets : np.ndarray
        onsets of events (stimuli/responses) in milliseconds
    fs : float
        sampling rate in Hz
    npar : float
        parameter $n$ for :py:func:`pupil_kernel()`
    tmax : float
        parameter $t_{max}$ (in ms) for :py:func:`pupil_kernel()`

    Returns
    -------
    coef : np.ndarray
        purely-positive regression coefficients (one per event)
    pred : np.ndarray
        predicted signal
    resid : np.ndarray
        residuals (sy-pred)
    """
    x1=pupil_build_design_matrix(tx, event_onsets, fs, npar, tmax, "estimate")
    
    ## we use a non-negative least squares solver to force the PRF-coefficients to be positive
    coef=_nnls_gram(x1, sy)[0]
    pred=np.dot(x1.T, coef)  ## predicted signal
    resid=sy-pred         ## residual

    return coef,pred,resid


def pupil_eye_offset(left, right, fs, left_mask=None, right_mask=None, 
                     lowpass_cutoff=0.2, max_iter=10) -> np.ndarray:
    """
    Compute a slowly-varying offset between left and right pupil signals.
    
    This function calculates the local inter-ocular difference (left - right)
    to account for drift over an experimental session. The offset is computed
    where both eyes have valid data, and lowpass filtered using an iterative
    method that properly handles missing values (NaN gaps).
    
    Parameters
    ----------
    left : np.ndarray or np.ma.MaskedArray
        Left eye pupil signal. Can be:
        - A regular numpy array (requires `left_mask`)
        - A numpy masked array (mask is extracted automatically)
    right : np.ndarray or np.ma.MaskedArray
        Right eye pupil signal. Same format options as `left`.
    fs : float
        Sampling rate in Hz.
    left_mask : np.ndarray, optional
        Boolean mask for left eye where True = invalid/masked.
        Required if `left` is a regular numpy array.
        Ignored if `left` is a masked array.
    right_mask : np.ndarray, optional
        Boolean mask for right eye where True = invalid/masked.
        Required if `right` is a regular numpy array.
        Ignored if `right` is a masked array.
    lowpass_cutoff : float, optional
        Cutoff frequency for lowpass filtering the offset (default: 0.2 Hz).
        Lower values produce a more stable offset that only tracks very slow
        drift. Higher values allow faster changes but may introduce noise.
    max_iter : int, optional
        Maximum iterations for iterative lowpass filtering (default: 10).
        The iterative filter fills NaN gaps by repeatedly filtering and
        replacing NaN values until convergence.
        
    Returns
    -------
    offset : np.ndarray
        The local offset signal (left - right), smoothly lowpass filtered.
        Can be added to right eye data to align it with left eye level:
        `right_corrected = right + offset`.
        
    Notes
    -----
    The offset is computed as follows:
    1. Calculate raw difference (left - right) where both eyes are valid
    2. Apply iterative lowpass filter that handles NaN gaps properly
    
    The iterative filtering approach (see `lowpass_filter_iterative`) ensures
    that only actual measurements influence the result, not interpolated values.
    NaN gaps are filled with values consistent with the surrounding signal
    through an iterative process that converges to a smooth solution.
    
    This handles session-long drift by allowing the offset to vary slowly
    over time, rather than assuming a constant inter-ocular difference.
    
    For typical pupillometry experiments, a lowpass cutoff of 0.1-0.5 Hz
    is recommended. This corresponds to changes over 2-10 seconds, which
    captures drift while ignoring trial-by-trial noise.
    
    Examples
    --------
    >>> rng = np.random.default_rng(0)
    >>> left = 4000 + 100 * np.sin(np.arange(5000) / 500) + rng.normal(0, 10, 5000)
    >>> right = left - 200 + rng.normal(0, 10, 5000)
    >>> left_mask = np.zeros(5000, dtype=bool)
    >>> left_mask[1000:1100] = True
    >>> right_mask = np.zeros(5000, dtype=bool)
    >>> right_mask[3000:3100] = True
    >>> left_ma = np.ma.array(left, mask=left_mask)
    >>> right_ma = np.ma.array(right, mask=right_mask)
    >>> # With masked arrays
    >>> offset = pupil_eye_offset(left_ma, right_ma, fs=500)
    >>> right_corrected = right_ma + offset
    >>> round(float(np.mean(offset)), -1)
    200.0

    >>> # With explicit masks
    >>> offset = pupil_eye_offset(left, right, fs=500, 
    ...                           left_mask=left_mask, right_mask=right_mask)

    >>> # Merge eyes using the offset
    >>> both_valid = ~left_mask & ~right_mask
    >>> merged = np.where(both_valid, 
    ...                   (left + right + offset) / 2,
    ...                   np.where(~left_mask, left, right + offset))
    
    See Also
    --------
    lowpass_filter_iterative : Lowpass filter that handles NaN values
    """
    # Extract data and masks from masked arrays if needed
    if isinstance(left, np.ma.MaskedArray):
        left_data = left.data.copy()
        left_mask = left.mask
        if isinstance(left_mask, np.bool_):
            left_mask = np.full(left_data.shape, left_mask, dtype=bool)
    else:
        left_data = np.asarray(left).copy()
        if left_mask is None:
            raise ValueError("left_mask must be provided when left is a regular numpy array")
        left_mask = np.asarray(left_mask, dtype=bool)
    
    if isinstance(right, np.ma.MaskedArray):
        right_data = right.data.copy()
        right_mask = right.mask
        if isinstance(right_mask, np.bool_):
            right_mask = np.full(right_data.shape, right_mask, dtype=bool)
    else:
        right_data = np.asarray(right).copy()
        if right_mask is None:
            raise ValueError("right_mask must be provided when right is a regular numpy array")
        right_mask = np.asarray(right_mask, dtype=bool)
    
    # Find where both eyes are valid
    both_valid = ~left_mask & ~right_mask
    
    # Compute raw difference where both valid (NaN elsewhere)
    raw_diff = np.full(len(left_data), np.nan)
    raw_diff[both_valid] = left_data[both_valid] - right_data[both_valid]
    
    # Check for sufficient valid data
    n_valid = np.sum(both_valid)
    
    if n_valid == 0:
        # No valid data - return zeros
        logger.warning("No timepoints with both eyes valid. Returning zero offset.")
        return np.zeros(len(left_data))
    
    if n_valid == 1:
        # Only one valid point - use constant offset
        logger.warning("Only one timepoint with both eyes valid. Using constant offset.")
        valid_idx = np.where(both_valid)[0][0]
        return np.full(len(left_data), raw_diff[valid_idx])
    
    # Use iterative lowpass filter that properly handles NaN values
    # This fills gaps with values consistent with surrounding valid data
    offset = lowpass_filter_iterative(raw_diff, lowpass_cutoff, fs, order=2, max_iter=max_iter)
    
    return offset
