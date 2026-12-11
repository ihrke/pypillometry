"""
baseline.py
===========

Functions for estimating tonic pupillary fluctuations (baseline).
"""
import numpy as np
import math
import os
from typing import TYPE_CHECKING
from importlib.resources import files
from loguru import logger


from .pupil import pupil_kernel, pupil_response
from ..convenience import _user_cache_dir

if TYPE_CHECKING:
    from cmdstanpy import CmdStanModel

__all__ = [
    "bspline", "butter_lowpass", "butter_lowpass_filter", "downsample",
    "baseline_envelope_iter_bspline", "baseline_envelope",
    "baseline_pupil_model",
]


_stan_models = {}

def _get_stan_model(name) -> "CmdStanModel":
    """Return the compiled Stan model `name` of the package (cached per session).

    The model is compiled next to the .stan file. If that directory is not
    writable (e.g., a read-only install) and there is no up-to-date
    executable, the .stan file is copied to the user cache directory and
    compiled there.
    """
    if name not in _stan_models:
        import filecmp
        import shutil
        import cmdstanpy  # imported only when needed (slow, imports readline)
        fpath = str(files('pypillometry.stan').joinpath(name + ".stan"))
        exe = os.path.splitext(fpath)[0] + (".exe" if os.name == "nt" else "")
        exe_ok = os.path.exists(exe) and os.path.getmtime(exe) >= os.path.getmtime(fpath)
        if not exe_ok and not os.access(os.path.dirname(fpath), os.W_OK):
            cache = os.path.join(_user_cache_dir(), "stan")
            os.makedirs(cache, exist_ok=True)
            target = os.path.join(cache, name + ".stan")
            if not os.path.exists(target) or not filecmp.cmp(fpath, target, shallow=False):
                shutil.copy(fpath, target)
            fpath = target
        logger.debug("Compiling/loading Stan model: %s" % fpath)
        _stan_models[name] = cmdstanpy.CmdStanModel(stan_file=fpath)
    return _stan_models[name]

def bspline(txd, knots, spline_degree=3) -> np.ndarray:
    """
    Re-implementation from https://mc-stan.org/users/documentation/case-studies/splines_in_stan.html.
    Similar behaviour as R's bs() function from the splines-library.
    
    Parameters
    ----------
    txd : np.ndarray
        time-vector (any unit, same as `knots`)
    knots : np.ndarray
        location of the knots (including the boundary knots)
    spline_degree : int
        degree of the spline (default 3, cubic)

    Returns
    -------
    B : np.ndarray
        matrix of basis functions, shape
        `(len(txd), len(knots)+spline_degree-1)`
    """
    n=txd.shape[0]
    num_knots=knots.shape[0]

    def build_b_spline(t, ext_knots, ind, order) -> np.ndarray:
        n=t.shape[0]
        b_spline=np.zeros(n)
        w1=np.zeros(n)
        w2=np.zeros(n)
        if order==1:
            b_spline=np.zeros(n)
            b_spline[np.logical_and(t>=ext_knots[ind], t<ext_knots[ind+1]) ]=1
        else:
            if ext_knots[ind] != ext_knots[ind+order-1]:
                w1=(t-np.array([ext_knots[ind]]*n))/(ext_knots[ind+order-1]-ext_knots[ind])
            if ext_knots[ind+1]!=ext_knots[ind+order]:
                w2=1-(t-np.array([ext_knots[ind+1]]*n))/(ext_knots[ind+order]-ext_knots[ind+1])
            b_spline=w1*build_b_spline(t,ext_knots,ind,order-1)+w2*build_b_spline(t,ext_knots,ind+1,order-1)
        return b_spline

    num_basis = num_knots + spline_degree - 1; # total number of B-splines
    B=np.zeros( (num_basis, n) )
    ext_knots=np.concatenate( ([knots[0]]*spline_degree, knots, 
                              [knots[num_knots-1]]*spline_degree) )
    for i in range(num_basis):
        B[i,:] = build_b_spline(txd, ext_knots, i, spline_degree+1)
    # the intervals are half-open: the last basis function is 1 at the
    # upper boundary knot
    B[num_basis-1, txd == knots[num_knots-1]] = 1
    return B.T

def butter_lowpass(cutoff, fs, order=5) -> tuple[np.ndarray, np.ndarray]:
    """
    Get lowpass-filter coefficients for Butterworth-filter.
    
    Parameters
    ----------
    cutoff : float
        lowpass-filter cutoff in Hz
    fs : float
        sampling rate in Hz
    order : int
        filter order

    Returns
    -------
    b, a : np.ndarray
        numerator and denominator filter coefficients
        (see :func:`scipy.signal.butter`)

    Raises
    ------
    ValueError
        if `cutoff` is not between 0 and the Nyquist frequency (`fs`/2)
    """
    import scipy.signal as signal
    nyq = 0.5 * fs
    if not 0 < cutoff < nyq:
        raise ValueError(f"lowpass cutoff must be between 0 and fs/2 = {nyq:g} Hz "
                         f"(sampling rate {fs:g} Hz), got {cutoff!r}")
    normal_cutoff = cutoff / nyq
    b, a = signal.butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

def butter_lowpass_filter(data, cutoff, fs, order=5) -> np.ndarray:
    """
    Lowpass-filter signal using a Butterworth-filter.

    The filter is applied forward and backward (:func:`scipy.signal.filtfilt`),
    so the result has zero phase shift. `data` must not contain NaN values.

    Parameters
    ----------
    data : np.ndarray
        data to lowpass-filter
    cutoff : float
        lowpass-filter cutoff in Hz
    fs : float
        sampling rate in Hz
    order : int
        filter order

    Returns
    -------
    y : np.ndarray
        filtered data
    """
    import scipy.signal as signal
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = signal.filtfilt(b, a, data)
    return y

def downsample(y,R) -> np.ndarray:
    """
    Simple downsampling scheme using mean within the downsampling window.

    The signal is split into consecutive windows of `R` samples and each
    window is replaced by its mean (ignoring NaN). If the length of `y` is
    not a multiple of `R`, the last window is shorter.

    Parameters
    ----------
    y : np.ndarray
        signal to downsample
    R : int
        decimate-factor (number of samples per window)

    Returns
    -------
    y2 : np.ndarray
        downsampled data of length `ceil(len(y)/R)`
    """
    pad_size = int(math.ceil(float(y.size)/R)*R - y.size)
    y_padded = np.append(y, np.zeros(pad_size)*np.nan)
    y2=np.nanmean(y_padded.reshape(-1,R), axis=1)
    return y2


    
def baseline_envelope_iter_bspline(tx,sy,event_onsets,fs, fsd=10, lp=2, 
                                   lam_sig=1, lam_min=1, lam_max=100,
                                   verbose=0, seed=None
                                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract baseline based on (re-)estimating the lower envelope using B-splines.
    The signal is downsampled (to `fsd` Hz) for speed.

    The B-spline fits are done with a Stan model
    (`baseline_model_asym_laplac.stan`, variational inference via
    :mod:`cmdstanpy`); in between, the event-related responses are
    estimated with :func:`pupil_response` (fixed `npar=10`, `tmax=917`) and
    removed before the second round of peak detection.

    Parameters
    ----------
    tx : np.ndarray
        time-vector in milliseconds
    sy : np.ndarray
        raw pupil signal (must not contain NaN)
    event_onsets : np.ndarray
        onsets of events (stimuli/responses) in milliseconds
    fs : float
        sampling rate in Hz
    fsd : float
        downsampled sampling rate in Hz (if too slow, decrease); the signal
        is downsampled by the factor ``int(fs/fsd)``, so the rate is
        ``fs/int(fs/fsd)`` (`fsd` only if `fs` is a multiple of it)
    lp : float
        lowpass-filter cutoff in Hz (applied before downsampling)
    lam_sig : float
        parameter steering how much the baseline is shaped by the non-peaks of the signal
    lam_min : float
        weight given to the lowest-prominence peaks; peak prominences are
        mapped linearly to `[lam_min, lam_max]`
    lam_max : float
        weight given to the highest-prominence peaks
    verbose : int
        not used (progress is reported via the logger)
    seed : int or None
        random seed for the variational inference (for reproducible results)

    Returns
    -------
    txd : np.ndarray
        downsampled time-vector (ms)
    syd : np.ndarray
        downsampled and lowpass-filtered pupil signal
    base2 : np.ndarray
        final baseline estimate (after the second round), sampled at `txd`
    base1 : np.ndarray
        baseline estimate after the first round, sampled at `txd`

    Raises
    ------
    ValueError
        if the downsampled signal has no troughs (e.g., it is flat or
        monotonic)

    References
    ----------
    Mittner, M., & Groot, J. M. (2025). A novel method for modeling tonic and
    phasic pupil dynamics in humans. *Behavior Research Methods*, 57(9), 233.
    https://doi.org/10.3758/s13428-025-02755-7
    """
    import scipy.signal as signal
    dsfac=int(fs/fsd) # calculate downsampling factor
    logger.debug("Downsampling factor is %i"%dsfac)
    
    # downsampling
    syc=butter_lowpass_filter(sy, lp, fs, order=2)
    syd=downsample(syc, dsfac)

    # z-scale for easier model-fitting
    symean,sysd=np.mean(syd),np.std(syd)
    syd=(syd-symean)/sysd
    txd=downsample(tx, dsfac)
    logger.debug("Downsampling done")

    # peak finding and spline-building
    peaks_ix=signal.find_peaks(-syd)[0]
    prominences=signal.peak_prominences(-syd, peaks_ix)[0]
    peaks=txd[peaks_ix]
    logger.debug("Peak-detection done, %i peaks detected"%peaks.shape[0])
    knots=np.concatenate( ([txd.min()], peaks, [txd.max()]) ) ## peaks as knots
    B=bspline(txd, knots, 3)
    logger.debug("B-spline matrix built, dims=%s"%str(B.shape))    

    # convert
    def prominence_to_lambda(w, lam_min=1, lam_max=100) -> np.ndarray:
        if len(w) == 0:
            raise ValueError("no troughs found in the (lowpass-filtered, downsampled) "
                             "signal (e.g., it is flat or monotonic); the baseline "
                             "is fitted through troughs")
        rng = np.max(w) - np.min(w)
        if rng == 0:   # one trough or equal prominences: all are the most prominent
            return np.full(len(w), float(lam_max))
        return lam_min + (w - np.min(w)) / rng * (lam_max - lam_min)
    
    w=prominence_to_lambda(prominences, lam_min=lam_min, lam_max=lam_max)
    
    # load or compile model
    sm = _get_stan_model('baseline_model_asym_laplac')
    
    ## put the data for the model together
    data={
        'n':syd.shape[0],
        'sy':syd,
        'ncol':B.shape[1],
        'B':B,
        'npeaks':peaks_ix.shape[0],
        'peakix':peaks_ix+1,  # Stan indices start at 1
        'lam_sig':lam_sig,
        'pa':0.05,
        'lam_prominences':w
    }
    
    ## variational optimization
    logger.debug("Optimizing Stan model")    
    opt=sm.variational(data=data, seed=seed)
    vbc=opt.stan_variable("coef")#, mean=True)
    meansigvb=np.dot(B, vbc)
    
    ## PRF model
    # new "signal"
    syd2=syd-meansigvb

    logger.debug("Estimating PRF model (NNLS)")    
    #coef,pred,resid=pupilresponse_nnls(txd,syd2,event_onsets,fs=fsd)
    # the rate of the downsampled signal (fsd only if fs is a multiple of it)
    pred, coef, _, _, _=pupil_response(txd, syd2, event_onsets, fs / dsfac, npar=10, tmax=917)
    resid=syd-pred
    
    ### 2nd iteration
    ## get new peaks
    syd3=syd-pred
    peaks2_ix=signal.find_peaks(-syd3)[0]
    prominences2=signal.peak_prominences(-syd3, peaks2_ix)[0]
    peaks2=txd[peaks2_ix]
    logger.debug("2nd Peak-detection done, %i peaks detected"%peaks2.shape[0])

    knots2=np.concatenate( ([txd.min()], peaks2, [txd.max()]) ) ## peaks as knots
    B2=bspline(txd, knots2, 3)
    logger.debug("2nd B-spline matrix built, dims=%s"%str(B2.shape))

    w2=prominence_to_lambda(prominences2, lam_min=lam_min, lam_max=lam_max)

    data2={
        'n':syd3.shape[0],
        'sy':syd3,
        'ncol':B2.shape[1],
        'B':B2,
        'npeaks':peaks2_ix.shape[0],
        'peakix':peaks2_ix+1,
        'lam_sig':lam_sig,
        'pa':0.05,
        'lam_prominences':w2
    }
    
    ##  variational optimization
    logger.debug("Optimizing 2nd Stan model")
    opt=sm.variational(data=data2, seed=seed)
    vbc2=opt.stan_variable("coef")#, mean=True)
    meansigvb2=np.dot(B2, vbc2)  
    
    return txd,(syd*sysd)+symean,(meansigvb2*sysd)+symean, (meansigvb*sysd)+symean

def baseline_envelope(tx,sy,event_onsets, fs=1000, lp=2, prominence_thr=80,
                      interp_method="cubic") -> np.ndarray:
    """
    Extract baseline based on the lower envelope of the (filtered) signal.

    Steps: 
    
    - filter away noise
    - detect high-prominence troughs in the signal
    - calculate lower envelope based on these peaks

    Parameters
    ----------
    tx : np.ndarray
        time-vector (any unit; the baseline is evaluated at `tx`)
    sy : np.ndarray
        raw pupil signal (must not contain NaN)
    event_onsets : np.ndarray
        onsets of events (stimuli/responses); currently not used
    fs : float
        sampling rate in Hz
    lp : float
        low-pass filter cutoff in Hz for removing random noise
    prominence_thr : float
        percentile (in [0, 100]) of the prominence distribution (of the peaks) to
        use for determining prominent peaks (see :func:`scipy.signal.peak_prominences`)
    interp_method : {"cubic", "linear", "spline"}
        - "linear": linear interpolation between the high-prominence peaks
        - "cubic": cubic interpolation through all high-prominence peaks
        - "spline": a smoothing spline that is guaranteed to go through all
          high-prominence peaks and smoothes through all the other
          (lower-prominence) peaks

    Returns
    -------
    base : np.ndarray
        baseline estimate (same length as `tx`)

    Raises
    ------
    ValueError
        if `interp_method` is not one of the supported methods
    """
    import scipy.signal as signal
    import scipy.interpolate
    from scipy.interpolate import interp1d
    syc=butter_lowpass_filter(sy, fs=fs, order=2, cutoff=lp)
    peaks_ix=signal.find_peaks(-syc)[0]
    prominences=signal.peak_prominences(-syc, peaks_ix)[0]
    res=signal.peak_widths(-syc, peaks_ix)
    width_locs=(-res[1],res[2]/fs,res[3]/fs)
    widths=res[0]
    peaks=tx[peaks_ix]
    widths=widths/fs # in seconds
    prominence_cutoff=np.percentile(prominences,prominence_thr)
    real_peaks=peaks[prominences>prominence_cutoff]
    real_peaks_ix=peaks_ix[prominences>prominence_cutoff]
    
    if interp_method in ["linear","cubic"]:
        ## interpolate only most prominent peaks
        xinterp=np.concatenate( ([tx.min()],real_peaks,[tx.max()]) )
        yinterp=np.concatenate( ([syc[0]], syc[real_peaks_ix], [syc[-1]]) )
        f=interp1d(xinterp,yinterp, kind=interp_method)
    elif interp_method=="spline":
        ## use all peaks for interpolation and use "real" peaks as inner knots
        xinterp=np.concatenate( ([tx.min()],peaks,[tx.max()]) )
        yinterp=np.concatenate( ([syc[0]], syc[peaks_ix], [syc[-1]]) )
        f=scipy.interpolate.LSQUnivariateSpline(xinterp,yinterp,real_peaks)
    else:
        raise ValueError("interp_method must be one of 'linear','cubic','spline'")
    x0=f(tx)
    
    return x0


def baseline_pupil_model(tx,sy,event_onsets, fs=1000, lp1=2, lp2=0.2) -> np.ndarray:
    """
    Extract baseline based on filtering after removing stim-locked activity.
    
    Steps:
    
    - filter away noise
    - regress out event-locked activity from the filtered signal using NNLS
    - remove modeled signal from filtered data
    - run another lowpass-filter to get rid of spurious signals
    
    Parameters
    ----------
    tx : np.ndarray
        time-vector
    sy : np.ndarray
        raw pupil signal (must not contain NaN)
    event_onsets : np.ndarray
        onsets of events (stimuli/responses), in the same units as `tx`
        (each onset is assigned to the closest sample in `tx`)
    fs : float
        sampling rate in Hz
    lp1 : float
        low-pass filter cutoff in Hz for removing random noise
    lp2 : float
        low-pass filter cutoff in Hz for removing spurious peaks from the baseline-signal

    Returns
    -------
    base : np.ndarray
        baseline estimate (same length as `sy`)
    """
    import scipy.optimize
    syc=butter_lowpass_filter(sy, fs=fs, order=2, cutoff=lp1)
    
    # calculate indices for event-onsets
    event_onsets_ix=np.argmin(np.abs(np.tile(event_onsets, (sy.size,1)).T-tx), axis=1)

    # set up a single regressor
    x1=np.zeros(sy.size, dtype=float)
    x1[event_onsets_ix]=1
    kernel=pupil_kernel(4000, fs=fs)  # duration in ms
    x1=np.convolve(x1, kernel, mode="full")[0:x1.size]

    # solve with non-negative least-squares
    X=np.stack( (x1, np.ones(x1.size)))
    coef=scipy.optimize.nnls(X.T, syc)[0]
    pred=coef[1]+coef[0]*x1
    resid=syc-pred+coef[1]

    resid_lp=butter_lowpass_filter(resid, fs=fs, order=2, cutoff=lp2)
    x0 = resid_lp
    
    return x0
