"""
model.py
========

:class:`TimescaleModel`: a state-space model of the pupil size of one
recording with a fast component and slow components at fixed time scales
(see :mod:`pypillometry.signal.gaussmarkov.bank` for the mathematics).
"""
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from loguru import logger

from ..signal import block_mean, semivariogram, spectrum
from ..logging import _show_progress
from ..signal import gaussmarkov as gm
from ..signal.gaussmarkov.bank import DEFAULT_TIMESCALES
from ..units import parse_time
from .plots import TimescalePlots

if TYPE_CHECKING:
    import pandas as pd

    from ..eyedata.eyedata import EyeData
    from ..signal import Spectrum, Variogram
    from ..sim import SimEyeData, TimescalePupil

__all__ = ["TimescaleModel"]

#: name of the merged eye of a binocular model (as in
#: :meth:`~pypillometry.EyeData.merge_eyes`)
MERGED = "mean"

#: keys of :attr:`TimescaleModel.params` that describe the structure of the
#: model; the other keys are the units
_STRUCTURE = ("timescales", "nu")


def _from_params(params, units, eyes, binocular, timescales, nu) -> tuple:
    """eyes, binocular, timescales and nu of a model with `params` (see
    :attr:`TimescaleModel.params`); arguments that are given must agree"""
    if not units:
        raise ValueError("params has no parameters of an eye (or 'both')")
    binocular_p = "both" in units
    if binocular_p and len(units) > 1:
        raise ValueError(f"params of a binocular model has only the unit 'both', "
                         f"got {list(units)}")
    if binocular is not None and bool(binocular) != binocular_p:
        raise ValueError(f"binocular={binocular} does not agree with params "
                         f"(units {list(units)})")
    if binocular_p:
        # the order of the eyes matters (gain of the second eye)
        eyes_p = [k[len("noise_sd_"):] for k in units["both"] if k.startswith("noise_sd_")]
    else:
        eyes_p = list(units)
    if isinstance(eyes, str):
        eyes = [eyes]
    if len(eyes) and set(eyes) != set(eyes_p):
        raise ValueError(f"eyes={list(eyes)} do not agree with params (eyes {eyes_p})")
    for key, value in (("timescales", timescales), ("nu", nu)):
        if key not in params:
            continue
        given = params[key]
        if value is not None:
            if key == "timescales":
                ms = [float(parse_time(t, to="ms")) for t in value]
                same = len(ms) == len(given) and np.allclose(ms, given)
            else:
                same = np.isclose(float(value), float(given))
            if not same:
                raise ValueError(f"{key}={value} does not agree with params ({given})")
    timescales = params.get("timescales", timescales)
    nu = params.get("nu", nu)
    return eyes_p, binocular_p, timescales, nu


class TimescaleModel:
    """
    Model of the slow and fast fluctuations of the pupil size of one
    recording (experimental).

    The log pupil size is described as a mean per segment, one fast
    component (Matérn-3/2 with free standard deviation and length scale),
    a bank of slow components ("atoms") at fixed time scales whose
    variances are estimated, and white noise. The model answers how much
    the pupil varies at each time scale, returns the slow part of the
    signal (with uncertainty) and reconstructs the signal where it is
    missing.

    The constructor prepares the data and keeps the bookkeeping that is
    needed to get back to the original samples:

    1. the samples that are unusable under the mask policy are left out;
       the masks are used as they are, so blinks and other artifacts,
       with their transients, have to be masked before (see
       :meth:`d.pupil.blinks_detect() <pypillometry.eyedata.pupil.PupilNamespace.blinks_detect>`
       and
       :meth:`d.pupil.mask_transients() <pypillometry.eyedata.pupil.PupilNamespace.mask_transients>`);
    2. the signal is reduced to about `fs` Hz by means of the valid samples
       in consecutive blocks (:func:`~pypillometry.signal.block_mean`;
       nothing is interpolated or filtered);
    3. it is converted to log-%, :math:`100 \\log(\\text{pupil} /
       \\text{median})`, which makes the variability independent of the
       size of the pupil and of its units;
    4. it is split into segments with a mean each: the periods that are not
       excluded (see :meth:`~pypillometry.EyeData.exclude_intervals`), or
       `segments`.

    Parameters
    ----------
    data : EyeData
        the recording, with blinks and artifacts masked
    eyes : str or list
        eyes to model; if empty, all eyes with pupil data
    binocular : bool
        if False (default; with `params`: as in `params`), each eye gets
        its own model; if True, one model
        for both eyes: the fast component and the atoms are common to the
        eyes (with a gain between the eyes, which can differ in
        amplitude), each eye has its own mean and noise, and one more
        component describes the difference between the eyes.
        :meth:`predict`, :meth:`store` and :meth:`components` then also
        know the merged eye ``"mean"``: the average of the two eyes on
        the log scale (the geometric mean of the pupil sizes), in which the
        difference between the eyes cancels. It uses the data of both
        eyes, weighted by their noise, also where one eye is missing, and
        its posterior interval and standard deviation include the
        uncertainty of the missing eye, but at most as much as if the
        merged eye relied on the other eye alone (its signal with the
        average gain of the eyes, at the level of the average of the means
        of both eyes in the segment), so that they do not grow without
        limit in long gaps of one eye. In segments without data of one eye,
        the merged eye is the signal of the other eye on the scale of the
        merged eye (about its pupil size times the square root of the
        ratio of the median pupil sizes of the other eye to its own).
        A model of a single eye also accepts ``"mean"`` there: it is that
        eye (so that every recording of a study can have a merged eye).
    timescales : sequence of float, str or Quantity
        time scales of the atoms (plain numbers are ms); default 3, 10, 30,
        100 and 300 s (with `params`: as in `params`)
    segments : Intervals or list of tuple, optional
        independent stretches of the recording with a mean each (e.g.,
        blocks with different luminance), as for
        :meth:`~pypillometry.EyeData.exclude_intervals`; data outside of
        them are not used. Default: the periods that are not excluded
        (:meth:`~pypillometry.EyeData.get_included`).
    fs : float
        sampling rate of the model in Hz (default 20); the rate that is
        used is the sampling rate of the data divided by a whole number
    policy : str, MaskPolicy or list of str
        mask policy that decides which samples are usable (see
        :meth:`~pypillometry.EyeData.mask`); default ``"strict"``: also
        interpolated samples are left out, so that only measured data go
        into the model
    variable : str
        variable to model (default ``"pupil"``)
    nu : float
        smoothness of the atoms (default 1.5; with `params`: as in
        `params`)
    keep_data : bool
        keep a reference to `data` (default), so that
        :meth:`interpolate` and :meth:`store` work without an argument;
        the model itself only needs the reduced data
    name : str, optional
        name of the model (default: the name of `data`)
    params : dict, optional
        parameters of an earlier model (its :attr:`params`, e.g. stored in
        ``d.info``). The structure of the model (eyes, `binocular`,
        `timescales`, `nu`) is taken from them; arguments that are given
        must agree. The model can then be used without :meth:`fit`
        (components, plots, simulation, :meth:`store`, ...), as if it had
        been fitted with these parameters, but without standard errors
        and prior; :meth:`fit` starts from them.

    Attributes
    ----------
    eyes : list of str
    units : list of str
        the separately fitted models: the eyes, or ``["both"]`` for a
        binocular model
    bank : TimescaleBank
        structure of the model
    fits : dict
        unit -> :class:`~pypillometry.signal.gaussmarkov.BankFit` (after
        :meth:`fit`, or with `params`)
    fs : float
        sampling rate of the model (Hz)
    time : np.ndarray
        times of the samples of the model (centres of the blocks, ms)
    y : dict
        eye -> the signal the model is fitted to (log-%, NaN where missing)
    segments : list of (start, stop)
        segments in samples of the model
    scale : dict
        eye -> median pupil size (the reference of the log-%)

    Examples
    --------
    >>> import pypillometry as pp
    >>> d = pp.get_example_data("rlmw_002").pupil.blinks_detect()  # doctest: +SKIP
    >>> m = pp.TimescaleModel(d, eyes="left").fit()  # doctest: +SKIP
    >>> m.summary()  # doctest: +SKIP
    >>> m.plot.decomposition()  # doctest: +SKIP
    >>> d = m.interpolate()  # doctest: +SKIP
    """

    def __init__(self, data, eyes=[], binocular=None, timescales=None,
                 segments=None, fs=20.0, policy="strict",
                 variable="pupil", nu=None, keep_data=True, name=None,
                 params=None) -> None:
        data._require(variable)
        self.name = data.name if name is None else name
        self.variable = variable
        self.policy = policy
        units = None
        if params is not None:
            units = {k: v for k, v in params.items() if k not in _STRUCTURE}
            eyes, binocular, timescales, nu = _from_params(params, units, eyes, binocular,
                                                           timescales, nu)
        timescales = DEFAULT_TIMESCALES if timescales is None else timescales
        nu = 1.5 if nu is None else nu
        self.eyes = list(data._eyes_with(eyes, variable))
        self.binocular = bool(binocular)
        if self.binocular and len(self.eyes) != 2:
            raise ValueError("a binocular model needs two eyes with "
                             f"'{variable}' data, got {self.eyes}")
        timescales = [float(parse_time(t, to="ms")) for t in timescales]
        self.bank = gm.TimescaleBank(timescales, nu=nu,
                                     channels=tuple(self.eyes) if self.binocular else 1)
        self.units = ["both"] if self.binocular else list(self.eyes)
        self._unit_eyes = ({"both": tuple(self.eyes)} if self.binocular
                           else {e: (e,) for e in self.eyes})
        self.fits = {}
        self.individual = {}
        self._smoothed = {}
        self._variants = None
        self._given = set()     # units whose parameters were set, not fitted
        self._data = data if keep_data else None
        self._prepare(data, segments, fs)
        if units is not None:
            self._set_params(units)

    # -- preparation ---------------------------------------------------------
    def _usable(self, data, eye) -> np.ndarray:
        """samples of `eye` in `data` that the model can use (bool array)"""
        raw = np.asarray(data.data[eye, self.variable], dtype=float)
        with np.errstate(invalid="ignore"):
            bad = np.asarray(data.mask(eye, self.variable, self.policy), dtype=bool) \
                | ~np.isfinite(raw) | (raw <= 0)
        return ~bad

    def _prepare(self, data, segments, fs) -> None:
        n = len(data)
        self._n_samples, self._fs_data, self._t0 = n, float(data.fs), float(data.tx[0])
        k = max(int(round(data.fs / fs)), 1)
        self.factor, self.fs = k, data.fs / k
        if segments is None:
            spans = data.get_included("samples").intervals
        else:
            spans = data._as_spans(segments).to_units("samples", data).intervals
        spans = sorted((max(int(round(a)), 0), min(int(round(b)), n)) for a, b in spans)
        spans = [(a, b) for a, b in spans if b > a]
        if any(b > a2 for (_, b), (a2, _) in zip(spans, spans[1:])):
            raise ValueError("segments must not overlap")
        if not spans:
            raise ValueError("no data: all of the recording is excluded")

        dt = 1000.0 / data.fs
        ys = {e: [] for e in self.eyes}
        ns = {e: [] for e in self.eyes}
        raw, usable = {}, {}
        for e in self.eyes:
            raw[e] = np.asarray(data.data[e, self.variable], dtype=float)
            usable[e] = self._usable(data, e)
            strict = np.asarray(data.mask(e, self.variable, "strict"), dtype=bool)
            if (usable[e] & strict).any():
                logger.warning(
                    f"{self.name}: '{e}_{self.variable}' has interpolated samples that "
                    f"the model treats as data under policy={self.policy!r}; use "
                    "policy='strict' (the default) to leave them out")
            if not usable[e].any():
                raise ValueError(f"'{e}_{self.variable}' has no usable samples")
        self.scale = {e: float(np.median(raw[e][usable[e]])) for e in self.eyes}
        kept, bins, times, start = [], [], [], 0
        for a, b in spans:
            nb = -(-(b - a) // k)       # blocks; the last one may be incomplete
            parts = {}
            for e in self.eyes:
                x = np.full(nb * k, np.nan)
                x[:b - a] = np.where(usable[e][a:b], raw[e][a:b], np.nan)
                parts[e] = block_mean(x, k)
            if not any(np.isfinite(parts[e][0]).any() for e in self.eyes):
                logger.warning(f"{self.name}: segment of samples {a}-{b} has no usable "
                               "data and is left out")
                continue
            for e in self.eyes:
                ys[e].append(100.0 * np.log(parts[e][0] / self.scale[e]))
                ns[e].append(parts[e][1])
            kept.append((a, b))
            bins.append((start, start + nb))
            times.append(data.tx[a] + (np.arange(nb) * k + (k - 1) / 2.0) * dt)
            start += nb
        if not kept:
            raise ValueError("no segment with usable data")
        self._spans = kept
        self.segments = bins
        self.time = np.concatenate(times)
        self.y = {e: np.concatenate(ys[e]) for e in self.eyes}
        self.n = {e: np.concatenate(ns[e]) for e in self.eyes}
        longest = max(b - a for a, b in bins) / self.fs
        slowest = self.bank.timescales[-1] / 1000.0
        if longest < 2 * slowest:
            logger.warning(
                f"{self.name}: the longest segment ({longest:.0f} s) is shorter than "
                f"twice the slowest time scale ({slowest:g} s); the data say little "
                "about the slowest atoms, whose variance then follows the prior")

    def _Y(self, unit) -> np.ndarray:
        """the signal of a unit: (T,) for one eye, (T, 2) for both"""
        eyes = self._unit_eyes[unit]
        return self.y[eyes[0]] if len(eyes) == 1 else np.column_stack([self.y[e] for e in eyes])

    def _where(self, eye) -> tuple[str, int]:
        """unit and index of the channel of an eye"""
        eye = self._real(eye)
        for unit, eyes in self._unit_eyes.items():
            if eye in eyes:
                return unit, eyes.index(eye)
        raise ValueError(f"the model has no eye {eye!r}; eyes: {self.eyes}")

    def _is_merged(self, eye) -> bool:
        """is `eye` the merged eye of a binocular model?"""
        return self.binocular and eye == MERGED and eye not in self.eyes

    def _is_alias(self, eye) -> bool:
        """is `eye` the merged eye of a model of a single eye (that eye)?"""
        return len(self.eyes) == 1 and eye == MERGED and eye not in self.eyes

    def _real(self, eye) -> str:
        """the eye of the model behind `eye` (the single eye for its alias
        ``"mean"``)"""
        return self.eyes[0] if self._is_alias(eye) else eye

    def _eyes(self, eyes, merged=False) -> list[str]:
        """the eyes (default: all eyes of the model); with `merged`, the
        merged eye of a binocular model (or of a model of a single eye) is
        allowed too"""
        if isinstance(eyes, str):
            eyes = [eyes]
        eyes = list(eyes) if len(eyes) else list(self.eyes)
        for e in eyes:
            if self._is_merged(e) or self._is_alias(e):
                if not merged:
                    raise ValueError(f"the merged eye {e!r} is only available in "
                                     "predict(), store() and components()")
                if self._is_alias(e) and not getattr(self, "_alias_logged", False):
                    logger.info(f"{self.name}: the model has one eye; the merged eye "
                                f"{e!r} is a copy of {self.eyes[0]!r}")
                    self._alias_logged = True
                continue
            self._where(e)
        return eyes

    def _select(self, eye, what, cutoff) -> tuple[str, np.ndarray, bool]:
        """unit of `eye`, weights of the state for part `what` of its signal,
        (variants, dim), and whether the part contains the mean. A single
        eye has one variant; the merged eye has the variants of
        :meth:`_choice`: the average of the two eyes (in which the difference
        cancels), and for each channel c its own signal (with the average
        gain) with the average of the means of both eyes (1 + 2 c) or with
        its own mean (2 + 2 c)"""
        if self._is_merged(eye):
            unit = self.units[0]
            theta = self._fit(unit).theta
            ws = [self.bank.select(what, cutoff, channel=ch, theta=theta) for ch in range(2)]
            gains = self.bank.gains(theta)
            W = [0.5 * (ws[0] + ws[1])]
            for ch, w in enumerate(ws):
                # the common part with the average gain of the merged eye
                w = w * (gains.mean() / gains[ch])
                both = w.copy()
                if w[ch] != 0:
                    both[:2] = 0.5
                W += [both, w]
            W = np.array(W)
        else:
            unit, ch = self._where(eye)
            W = self.bank.select(what, cutoff, channel=ch, theta=self._fit(unit).theta)[None]
        return unit, W, bool((W[:, :self.bank.n_channels] != 0).any())

    def _choice(self, eye) -> tuple[np.ndarray, np.ndarray]:
        """for each sample of the model, the variant of the weights of
        :meth:`_select` for the mean and the variance, and whether the
        variance is limited by that of the other variants with the mean of
        both eyes (1 and 3; for the merged eye where an eye is missing). The
        merged eye uses 0 (average of the eyes), and 2 + 2 c (channel c
        alone) in segments with data of channel c only."""
        T = len(self.time)
        if not self._is_merged(eye):
            return np.zeros(T, dtype=int), np.zeros(T, dtype=bool)
        if self._variants is None:
            main = np.zeros(T, dtype=int)
            has = [np.isfinite(self.y[e]) for e in self.eyes]
            limit = ~(has[0] & has[1])
            for a, b in self.segments:
                for c in range(2):
                    if has[c][a:b].any() and not has[1 - c][a:b].any():
                        main[a:b], limit[a:b] = 2 + 2 * c, False
            self._variants = (main, limit)
        return self._variants

    def _scale(self, eye) -> float:
        """reference of the log-% of `eye`: its median pupil size, for the
        merged eye the geometric mean of those of the two eyes"""
        if self._is_merged(eye):
            return float(np.sqrt(np.prod([self.scale[e] for e in self.eyes])))
        return self.scale[self._real(eye)]

    def _source_eyes(self, eye) -> tuple[str, ...]:
        """the eyes whose data go into `eye`"""
        return tuple(self.eyes) if self._is_merged(eye) else (self._real(eye),)

    def _eye(self, eye) -> str:
        """one eye for the plots of a single eye (default: the first)"""
        return self.eyes[0] if eye is None else self._eyes(eye)[0]

    def _cutoff(self, cutoff) -> float:
        return float(parse_time(cutoff, to="ms"))

    def __repr__(self) -> str:
        ts = ", ".join(self.bank.atom_names)
        dur = sum(b - a for a, b in self.segments) / self.fs / 60.0
        valid = {e: float(np.isfinite(self.y[e]).mean()) for e in self.eyes}
        valid = ", ".join(f"{e} {v:.0%}" for e, v in valid.items())
        state = ("not fitted" if not self.fits
                 else "parameters set (not fitted)" if self._given else "fitted")
        return (f"TimescaleModel({self.name!r}, {'binocular, ' if self.binocular else ''}"
                f"eyes={self.eyes}, timescales=({ts}), {len(self.segments)} segment(s), "
                f"{dur:.1f} min at {self.fs:g} Hz, valid: {valid}; {state})")

    # -- fitting -------------------------------------------------------------
    def fit(self, prior="medium", hessian=True, maxiter=400, n_jobs=None,
            progress=None) -> Self:
        """
        Estimate the parameters of the model.

        Maximises the restricted likelihood of the parameters (Kalman
        filter; the means of the segments are integrated out) plus the log
        density of the prior.

        Parameters
        ----------
        prior : str, GaussianPrior or None
            - ``"weak"``, ``"medium"`` (default) or ``"strong"``: the
              general prior, which describes how the parameters vary
              between recordings of several experiments (see
              :func:`~pypillometry.signal.gaussmarkov.general_prior`)
            - a :class:`~pypillometry.signal.gaussmarkov.GaussianPrior`,
              e.g. ``group.prior`` of a :class:`TimescaleGroup`
            - None: maximum likelihood. Atoms without variance then stay
              at zero, and the split of the variance between neighbouring
              atoms follows the noise of the recording.
        hessian : bool
            compute the Hessian at the estimate (for standard errors);
            default True
        maxiter : int
            maximum number of iterations of the optimiser
        n_jobs : int or None
            number of threads for the likelihood evaluations of the
            optimiser and the Hessian (at most one per parameter); None
            (default): all cores but one; negative as in joblib (-1: all
            cores). Inside a parallel process (e.g. ``ds.preprocessed(n_jobs=4)``),
            "all cores" is its share.
        progress : bool or None
            show a progress bar; None (default): if the logging level is
            "INFO" or "DEBUG"

        Returns
        -------
        TimescaleModel
            the model itself (fitted)

        Notes
        -----
        The optimiser starts from the parameters given with `params` (see
        :class:`TimescaleModel`), otherwise from values derived from the
        semivariogram of the signal.
        """
        if progress is None:
            progress = _show_progress()
        for unit in self.units:
            logger.info(f"{self.name}: fitting the timescale model of {unit} "
                        f"({np.isfinite(self._Y(unit)).sum()} valid samples at "
                        f"{self.fs:g} Hz)")
            theta0 = self.fits[unit].theta if unit in self._given else None
            fit = gm.fit_bank(self.bank, self._Y(unit), self.fs, segments=self.segments,
                              prior=prior, theta0=theta0, hessian=hessian, maxiter=maxiter,
                              n_jobs=n_jobs, progress=progress,
                              desc=f"{self.name}, {unit}")
            if not fit.success:
                logger.warning(f"{self.name}, {unit}: the optimiser did not converge "
                               f"({fit.message})")
            self._set_fit(unit, fit)
        return self

    def _set_fit(self, unit, fit) -> None:
        self.fits[unit] = fit
        self._given.discard(unit)
        self._smoothed.pop(unit, None)

    def _set_params(self, units) -> None:
        """set the parameters of the units (unit -> parameters on their
        natural scale) without fitting"""
        if set(units) != set(self.units):
            raise ValueError(f"params has the units {list(units)}, the model "
                             f"{self.units}")
        if self.binocular:
            order = [k[len("noise_sd_"):] for k in units["both"] if k.startswith("noise_sd_")]
            if order != self.eyes:
                raise ValueError(f"the eyes of the data ({self.eyes}) are in another "
                                 f"order than in params ({order})")
        for unit in self.units:
            theta = self.bank.theta(**units[unit])
            Y = self.bank._y(self._Y(unit))
            n_obs = int(sum(np.isfinite(Y[a:b]).sum() for a, b in self.segments))
            # the log-likelihood is computed when it is needed (_evaluated)
            fit = gm.BankFit(self.bank, theta, loglik=np.nan, n_obs=n_obs,
                             n_segments=len(self.segments), message="parameters set")
            self._set_fit(unit, fit)
            self._given.add(unit)

    def _evaluated(self, unit) -> gm.BankFit:
        """the fit of a unit, with the log-likelihood (also for parameters
        that were set)"""
        fit = self._fit(unit)
        if np.isnan(fit.loglik):
            fit.loglik = float(self.bank.loglik(fit.theta, self._Y(unit), self.fs,
                                                self.segments))
        return fit

    def _fit(self, unit) -> gm.BankFit:
        if unit not in self.fits:
            raise ValueError("the model is not fitted yet; call fit() first")
        return self.fits[unit]

    @property
    def params(self) -> dict[str, Any]:
        """
        Parameters of the model (estimated, or set with `params`), as a
        dict of plain numbers that can be stored (e.g., in ``d.info``) and
        passed to the `params` argument of :class:`TimescaleModel` to
        build the model with them again:

        - ``"timescales"``: time scales of the atoms (ms)
        - ``"nu"``: smoothness of the atoms
        - one entry per unit (each eye, or ``"both"`` for a binocular
          model): dict with the standard deviation (log-%) and length
          scale (ms) of the fast component (``fast_sd``, ``fast_ell``),
          the standard deviation of the noise (``noise_sd``) and of each
          atom (``sd_3s``, ...); see
          :meth:`~pypillometry.signal.gaussmarkov.TimescaleBank.params`.

        Examples
        --------
        >>> m = pp.TimescaleModel(d).fit()  # doctest: +SKIP
        >>> m.params["left"]["fast_sd"]  # doctest: +SKIP
        >>> m2 = pp.TimescaleModel(d, params=m.params)  # doctest: +SKIP
        """
        return {"timescales": [float(t) for t in self.bank.timescales],
                "nu": float(self.bank.nu),
                **{u: self._fit(u).params for u in self.units}}

    @property
    def loglik(self) -> dict[str, float]:
        """unit -> restricted log-likelihood at the estimate (without the prior)"""
        return {u: self._evaluated(u).loglik for u in self.units}

    @property
    def aic(self) -> dict[str, float]:
        """unit -> Akaike information criterion (see :attr:`BankFit.aic
        <pypillometry.signal.gaussmarkov.BankFit.aic>`); lower is better"""
        return {u: self._evaluated(u).aic for u in self.units}

    @property
    def bic(self) -> dict[str, float]:
        """unit -> Bayesian information criterion (see :attr:`BankFit.bic
        <pypillometry.signal.gaussmarkov.BankFit.bic>`); lower is better"""
        return {u: self._evaluated(u).bic for u in self.units}

    def slow_sd(self, cutoff="10 s") -> dict[str, float]:
        """
        Total standard deviation (log-%) of the atoms with a time scale of
        at least `cutoff`: how much the pupil varies slowly. A single
        recording determines this sum much better than its split between
        neighbouring atoms.

        Returns
        -------
        dict
            unit -> float
        """
        cutoff = self._cutoff(cutoff)
        return {u: self.bank.slow_sd(self._fit(u).theta, cutoff) for u in self.units}

    def summary(self, cutoff="10 s") -> "pd.DataFrame":
        """
        Table of the estimates.

        Parameters
        ----------
        cutoff : float, str or Quantity
            time scale from which on the atoms count as slow (plain numbers
            are ms; default 10 s)

        Returns
        -------
        pandas.DataFrame
            one row per unit: the parameters (see :attr:`params`), the
            total slow standard deviation (``slow_sd``), the number of
            valid samples, the log-likelihood, AIC and BIC
        """
        import pandas as pd
        rows = {}
        for u in self.units:
            fit = self._evaluated(u)
            rows[u] = {**fit.params, "slow_sd": self.bank.slow_sd(fit.theta, self._cutoff(cutoff)),
                       "n_obs": fit.n_obs, "loglik": fit.loglik, "aic": fit.aic,
                       "bic": fit.bic}
        return pd.DataFrame.from_dict(rows, orient="index")

    # -- smoothing -----------------------------------------------------------
    def _smooth(self, unit) -> tuple[gm.FilterResult, gm.SmootherResult]:
        if unit not in self._smoothed:
            self._smoothed[unit] = self.bank.smooth(self._fit(unit).theta, self._Y(unit),
                                                    self.fs, self.segments)
        return self._smoothed[unit]

    def components(self, eyes=[],
                   cutoff="10 s") -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
        """
        Smoothed components at the sampling rate of the model, in log-%.

        Parameters
        ----------
        eyes : str or list
            eyes; if empty, all eyes of the model. A binocular model also
            has the merged eye ``"mean"`` (see the class description); for
            a model of a single eye, ``"mean"`` is that eye.
        cutoff : float, str or Quantity
            time scale from which on the atoms count as slow (plain numbers
            are ms; default 10 s)

        Returns
        -------
        dict
            eye -> dict of name -> ``(mean, sd)``, the posterior mean and
            standard deviation of each part at the times :attr:`time`. The
            parts are the components (``"mean"``, ``"fast"``, the atoms
            ``"3s"``, ``"10s"``, ..., and ``"diff"`` for a binocular model)
            and the sums ``"slow"`` (mean plus atoms from `cutoff`),
            ``"detrended"`` (everything else) and ``"signal"`` (everything
            except the noise).
        """
        cutoff = self._cutoff(cutoff)
        out = {}
        for eye in self._eyes(eyes, merged=True):
            names = ["mean", "fast"] + (["diff"] if self.binocular else []) \
                + self.bank.atom_names + ["slow", "detrended", "signal"]
            parts = {}
            for name in names:
                unit, W, _ = self._select(eye, name, cutoff)
                _, sres = self._smooth(unit)
                main, limit = self._choice(eye)
                w = W[main]
                var = np.einsum("ti,tij,tj->t", w, sres.P_smooth, w)
                for alt in (1, 3) if limit.any() else ():
                    var[limit] = np.minimum(var[limit], np.einsum(
                        "i,tij,j->t", W[alt], sres.P_smooth[limit], W[alt]))
                parts[name] = (np.einsum("ti,ti->t", sres.m_smooth, w),
                               np.sqrt(np.maximum(var, 0.0)))
            out[eye] = parts
        return out

    def innovations(self, eyes=[]) -> dict[str, np.ndarray]:
        """
        Standardised one-step prediction errors of the model (standard
        normal and uncorrelated if the model is right).

        Returns
        -------
        dict
            eye -> array at the times :attr:`time` (NaN where missing; the
            first sample of each segment, which only determines the mean,
            is NaN too)
        """
        out = {}
        for eye in self._eyes(eyes):
            unit, ch = self._where(eye)
            fres, _ = self._smooth(unit)
            z = fres.std_innov[:, ch].copy()
            for a, b in self.segments:
                valid = np.flatnonzero(np.isfinite(z[a:b]))
                if len(valid):
                    z[a + valid[0]] = np.nan
            out[eye] = z
        return out

    # -- simulation ------------------------------------------------------------
    def process(self) -> list["TimescalePupil"]:
        """
        The fitted model as steps of a simulation (see :mod:`pypillometry.sim`).

        Returns
        -------
        list of :class:`~pypillometry.sim.TimescalePupil`
            one step per separately fitted unit (each eye, or both eyes for
            a binocular model), with the estimated parameters (without the
            noise, see :meth:`simulate`)

        Examples
        --------
        >>> sim = pp.sim.Simulation("5 min", fs=20, eyes=m.eyes).pupil(*m.process())  # doctest: +SKIP
        """
        from ..sim import TimescalePupil
        steps = []
        for unit in self.units:
            params = {k: v for k, v in self._fit(unit).params.items()
                      if not k.startswith("noise_sd")}
            steps.append(TimescalePupil(params=params, timescales=self.bank.timescales,
                                        nu=self.bank.nu, binocular=self.binocular,
                                        eyes=self._unit_eyes[unit]))
        return steps

    def simulate(self, duration=None, fs=None, seed=None, name=None) -> "SimEyeData":
        """
        Simulate a new recording from the fitted model.

        The latent pupil size is drawn from the model with the estimated
        parameters (:meth:`process`), scaled to the median pupil size of
        each eye (:attr:`scale`), and white noise with the estimated
        standard deviation is added.

        Parameters
        ----------
        duration : float, str or Quantity, optional
            duration (plain numbers are ms); default: the duration of the
            segments of the model
        fs : float, optional
            sampling rate in Hz; default: the rate of the model. The noise
            of the model is that of block means at the rate of the model; at
            another rate, its standard deviation is scaled by
            :math:`\\sqrt{f_s / f_{s,\\text{model}}}` (as for white noise
            of the raw samples; the noise of real trackers is not white).
        seed : int, optional
            seed of the random numbers
        name : str, optional
            name of the data (default: the name of the model with ``_sim``)

        Returns
        -------
        SimEyeData
            the simulated data, with the true components in ``d.truth``
            (see :class:`~pypillometry.sim.TimescalePupil`)

        Examples
        --------
        >>> d = pp.TimescaleModel(data).fit().simulate("10 min", seed=1)  # doctest: +SKIP
        >>> d.plot.plot_components()  # doctest: +SKIP
        """
        from ..sim import Simulation, WhiteNoise
        if duration is None:
            duration = sum(b - a for a, b in self.segments) * 1000.0 / self.fs
        fs = self.fs if fs is None else float(fs)
        sim = (Simulation(duration, fs=fs, eyes=self.eyes, seed=seed,
                          name=f"{self.name}_sim" if name is None else name)
               .pupil(*self.process())
               .units({e: self.scale[e] for e in self.eyes}))
        for unit in self.units:
            params = self._fit(unit).params
            for eye in self._unit_eyes[unit]:
                sd = params["noise_sd" if not self.binocular else f"noise_sd_{eye}"]
                sim = sim.add(WhiteNoise(sd * np.sqrt(fs / self.fs), eyes=eye))
        return sim.run()

    # -- back to the original samples ------------------------------------------
    def _check_data(self, data) -> "EyeData":
        data = self._data if data is None else data
        if data is None:
            raise ValueError("the model keeps no reference to the data "
                             "(keep_data=False); pass the EyeData object")
        if len(data) != self._n_samples or not np.isclose(data.fs, self._fs_data) \
                or not np.isclose(data.tx[0], self._t0):
            raise ValueError("the data do not have the samples the model was built "
                             "from (the number of samples, the sampling rate or the "
                             "start differ, e.g. after cropping or downsampling)")
        return data

    def _upsampled(self, eye, weights, samples=None) -> tuple[np.ndarray, np.ndarray]:
        """
        Posterior mean and variance (log-%) of parts of the signal of an eye
        at the original samples: (parts, samples of the data). `weights`
        has one entry per part, the weights of :meth:`_select` (variants,
        dim), of which :meth:`_choice` picks the ones per block. NaN outside the
        segments, in segments without data of the eye and (to save time)
        outside the range of sample indices `samples`.
        """
        unit = self.units[0] if self._is_merged(eye) else self._where(eye)[0]
        _, sres = self._smooth(unit)
        W = [np.atleast_2d(w) for w in weights]
        main, limit = self._choice(eye)
        has_y = np.any([np.isfinite(self.y[e]) for e in self._source_eyes(eye)], axis=0)
        k = self.factor
        lo, hi = (0, self._n_samples) if samples is None else samples
        # the blocks that cover the range, with one more on each side so
        # that the first and last block have their real neighbours
        todo = []
        for (a, b), (s0, s1) in zip(self.segments, self._spans):
            if s1 <= lo or s0 >= hi or not has_y[a:b].any():
                continue
            ba = max(a + (max(lo, s0) - s0) // k - 1, a)
            bb = min(a + -(-(min(hi, s1) - s0) // k) + 1, b)
            todo.append((ba, bb, a, b, s0, s1))
        out_m = np.full((len(W), self._n_samples), np.nan)
        out_v = np.full((len(W), self._n_samples), np.nan)
        if not todo:
            return out_m, out_v
        # only the variants of the weights that are used
        used = np.unique(np.concatenate([main[t[0]:t[1]] for t in todo]))
        if any(limit[t[0]:t[1]].any() for t in todo):
            used = np.union1d(used, [1, 3])
        pos = np.zeros(max(len(w) for w in W), dtype=int)
        pos[used] = np.arange(len(used))
        mean, var = self.bank.upsample(self._fit(unit).theta, self.fs, sres, k,
                                       np.vstack([w[used] for w in W]),
                                       segments=[t[:2] for t in todo])
        for ba, bb, a, b, s0, s1 in todo:
            # the samples of the blocks ba..bb, without the half blocks at
            # the ends that are not ends of the segment (they lack a neighbour)
            first = s0 + (ba - a) * k
            r0 = first + (k // 2 if ba > a else 0)
            r1 = min(s0 + (bb - a) * k - (k // 2 if bb < b else 0), s1)
            fine = ba * k + (r0 - first) + np.arange(r1 - r0)
            t = np.minimum(fine // k, b - 1)
            row, lim = pos[main[t]], limit[t]
            for p in range(len(W)):
                out_m[p, r0:r1] = mean[p * len(used) + row, fine]
                v = var[p * len(used) + row, fine]
                for alt in (1, 3) if lim.any() else ():
                    v[lim] = np.minimum(v[lim], var[p * len(used) + pos[alt], fine[lim]])
                out_v[p, r0:r1] = v
        return out_m, out_v

    def predict(self, what="signal", eyes=[], cutoff="10 s", scale="original",
                interval=None, _samples=None
                ) -> dict[str, np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Parts of the signal at the original samples.

        The smoother runs at the sampling rate of the model; the model is
        defined in continuous time, so the posterior of the signal at the
        original samples follows exactly from the smoothed states
        (:meth:`~pypillometry.signal.gaussmarkov.TimescaleBank.upsample`).

        Parameters
        ----------
        what : str or list of str
            - ``"signal"`` (default): the pupil size without the noise
              (all components), also where the data are missing
            - ``"slow"``: the mean and the atoms with a time scale of at
              least `cutoff` (the slowly changing level of the pupil)
            - ``"detrended"``: the signal minus its slow part
            - the name of a component (``"mean"``, ``"fast"`` for the fast
              component alone, ``"3s"``, ..., ``"diff"``) or a list of them
        eyes : str or list
            eyes; if empty, all eyes of the model. A binocular model also
            has the merged eye ``"mean"`` (see the class description); for
            a model of a single eye, ``"mean"`` is that eye.
        cutoff : float, str or Quantity
            time scale from which on the atoms count as slow (plain numbers
            are ms; default 10 s)
        scale : {"original", "log%"}
            ``"original"`` (default): in the units of the data. Parts with
            the mean (signal, slow) are ``median * exp(part / 100)`` (with
            the posterior mean of the part: the posterior median on the
            original scale, not its mean);
            parts without it are the difference between the signal and
            the signal without the part, so that slow + detrended =
            signal.
            ``"log%"``: on the scale of the model, :math:`100
            \\log(\\text{pupil} / \\text{median})`, where the parts add up.
        interval : float, optional
            if given (e.g. 0.95), also return the limits of the pointwise
            posterior interval with this probability. On the original
            scale only for parts that contain the mean.

        Returns
        -------
        dict
            eye -> array with one value per sample of the data (NaN outside
            the segments); with `interval`, eye -> ``(estimate, lower,
            upper)``
        """
        if scale not in ("original", "log%"):
            raise ValueError(f"scale must be 'original' or 'log%', got {scale!r}")
        cutoff = self._cutoff(cutoff)
        out = {}
        for eye in self._eyes(eyes, merged=True):
            _, w, has_mean = self._select(eye, what, cutoff)
            _, wsig, _ = self._select(eye, "signal", cutoff)  # (variants, dim)
            ref = self._scale(eye)
            if scale == "original" and not has_mean:
                if interval is not None:
                    raise ValueError("on the original scale, intervals are only "
                                     "available for parts that contain the mean "
                                     "(e.g. 'signal', 'slow'); use scale='log%'")
                (sig, rest), _ = self._upsampled(eye, [wsig, wsig - w], _samples)
                out[eye] = ref * (np.exp(sig / 100.0) - np.exp(rest / 100.0))
                continue
            (m,), (v,) = self._upsampled(eye, [w], _samples)
            back = (lambda x: ref * np.exp(x / 100.0)) if scale == "original" \
                else (lambda x: x)
            if interval is None:
                out[eye] = back(m)
            else:
                from scipy.stats import norm
                z = norm.ppf(0.5 + interval / 2.0) * np.sqrt(v)
                out[eye] = (back(m), back(m - z), back(m + z))
        return out

    def _record(self, obj, call) -> None:
        obj.add_to_history({"funcstring": f"TimescaleModel.{call}",
                            "funcname": f"TimescaleModel.{call.split('(')[0]}"})

    def _sd(self, what, eyes, cutoff="10 s") -> dict[str, np.ndarray]:
        """Posterior standard deviation of part `what` (with the mean) at the
        original samples, in the units of the data (to first order: the
        value times the standard deviation in log-% / 100)."""
        cutoff = self._cutoff(cutoff)
        out = {}
        for eye in self._eyes(eyes, merged=True):
            _, w, has_mean = self._select(eye, what, cutoff)
            if not has_mean:
                raise ValueError("the standard deviation in the units of the data is only "
                                 "available for parts that contain the mean (e.g. 'signal', "
                                 "'slow')")
            (m,), (v,) = self._upsampled(eye, [w])
            out[eye] = self._scale(eye) * np.exp(m / 100.0) * np.sqrt(v) / 100.0
        return out

    def interpolate(self, data=None, eyes=[], store_as=None, sd: bool = False,
                    inplace=None) -> "EyeData":
        """
        Replace the unusable samples of the whole recording (blinks,
        artifacts, signal losses of any length) by the signal predicted by
        the model.

        The samples that are unusable under the mask policy of the model
        are replaced by ``predict("signal")``: the
        posterior median of the pupil size given all usable data of the
        segment. Other
        than the interpolation of single blinks
        (:meth:`d.pupil.blinks_interpolate() <pypillometry.eyedata.pupil.PupilNamespace.blinks_interpolate>`),
        this uses one model for the whole recording, which also bridges
        long gaps (with the slow components). The replaced samples get the
        ``"interpolated"`` layer. Samples outside the segments of the model
        (e.g., excluded periods) are not changed.

        With `sd`, the posterior standard deviation of the replaced samples
        is stored as ``<store_as>_sd`` (e.g., ``d["left", "pupil_sd"]``; 0
        for the other samples). Segments of the data
        (:meth:`~pypillometry.EyeData.get_segments`) take it as the
        uncertainty of the values, which their averages and plots include in
        the error of the mean (see :class:`~pypillometry.SegmentedEyeData`).

        Parameters
        ----------
        data : EyeData, optional
            object to interpolate; default: the data the model was built
            from. It must have the same samples.
        eyes : str or list
            eyes; if empty, all eyes of the model
        store_as : str, optional
            variable the result is stored in; default: the variable of the
            model (``"pupil"``), which is replaced
        sd : bool
            also store the posterior standard deviation of the replaced
            samples (see above); default False
        inplace : bool or None
            if `True`, change `data` in place and return it; if `False`,
            return a changed copy; if `None`, use the setting of the object

        Returns
        -------
        EyeData
            the object with the interpolated data
        """
        data = self._check_data(data)
        obj = data._get_inplace(inplace)
        eyes = self._eyes(eyes)
        store_as = self.variable if store_as is None else store_as
        signal = self.predict("signal", eyes)
        sds = self._sd("signal", eyes) if sd else {}
        for eye in eyes:
            key, target = f"{eye}_{self.variable}", f"{eye}_{store_as}"
            replace = ~self._usable(obj, eye) & np.isfinite(signal[eye])
            values = np.asarray(obj.data[key], dtype=float).copy()
            values[replace] = signal[eye][replace]
            if target == key:
                obj.data.set_with_mask(key, values, preserve_mask=True)
            else:
                obj.data._set_channel(target, values, obj.data.layers[key])
            obj.data.set_layer(target, "interpolated", replace)
            if sd:
                obj.data[eye, f"{store_as}_sd"] = np.where(replace, sds[eye], 0.)
            logger.debug(f"{target}: {replace.sum()} samples replaced by the model")
        self._record(obj, f"interpolate(eyes={eyes},store_as={store_as!r}"
                          f"{',sd=True' if sd else ''})")
        return obj

    def store(self, what="slow", store_as=None, data=None, eyes=[], cutoff="10 s",
              interval=None, sd: bool = True, inplace=None) -> "EyeData":
        """
        Store a part of the signal as a variable of the data (in the units
        of the data, one value per sample; see :meth:`predict`).

        ``store("signal")`` low-pass filters and interpolates in one step:
        it is the posterior median of the pupil size without the noise,
        also where the data are missing. Where the model had no data (samples unusable
        under its mask policy), the stored values get the
        ``"interpolated"`` layer, as with :meth:`interpolate`.

        With `interval`, the limits of the pointwise posterior interval are
        stored too, as ``<store_as>_lower`` and ``<store_as>_upper`` (e.g.,
        ``d["left", "pupilsmooth_lower"]``). They are wide where the model
        had no data. The interval is asymmetric, since the model works on
        a log scale. Later steps treat the limits as any other variable;
        after averaging (e.g., downsampling or segment means) they are only
        approximately the limits of the averaged signal.

        With `sd` (default), the posterior standard deviation is stored as
        ``<store_as>_sd`` (in the units of the data, to first order), for
        parts that contain the mean (``"signal"``, ``"slow"``).
        Segments of the data (:meth:`~pypillometry.EyeData.get_segments`)
        take it as the uncertainty of the values (see
        :class:`~pypillometry.SegmentedEyeData`).

        Parameters
        ----------
        what : str or list of str
            part of the signal: ``"slow"`` (default), ``"signal"`` (the
            smoothed signal), ``"detrended"`` (the signal minus its slow
            part) or component names
        store_as : str, optional
            name of the variable; default ``"pupilslow"``, ``"pupilsmooth"``
            (for ``"signal"``) or ``"pupildetrended"``
        data : EyeData, optional
            object to store the result in; default: the data the model was
            built from. It must have the same samples.
        eyes : str or list
            eyes; if empty, all eyes of the model. A binocular model also
            has the merged eye ``"mean"`` (see the class description); for
            a model of a single eye, ``"mean"`` is that eye.
        cutoff : float, str or Quantity
            time scale from which on the atoms count as slow (plain numbers
            are ms; default 10 s)
        interval : float, optional
            if given (e.g. 0.95), also store the limits of the pointwise
            posterior interval with this probability (see above); only for
            parts that contain the mean (``"signal"``, ``"slow"``)
        sd : bool
            also store the posterior standard deviation (see above);
            default True. Parts without the mean (e.g. ``"detrended"``) have
            no standard deviation in the units of the data; for them it is
            not stored.
        inplace : bool or None
            if `True`, change `data` in place and return it; if `False`,
            return a changed copy; if `None`, use the setting of the object

        Returns
        -------
        EyeData
            the object with the new variable (e.g., ``d["left", "pupilslow"]``)
        """
        if store_as is None:
            names = {"slow": "slow", "signal": "smooth", "detrended": "detrended"}
            if not isinstance(what, str) or what not in names:
                raise ValueError("store_as is needed for parts other than 'slow', "
                                 "'signal' and 'detrended'")
            store_as = self.variable + names[what]
        data = self._check_data(data)
        obj = data._get_inplace(inplace)
        eyes = self._eyes(eyes, merged=True)
        names = [store_as] if interval is None else \
            [store_as, f"{store_as}_lower", f"{store_as}_upper"]
        sd = sd and all(self._select(e, what, self._cutoff(cutoff))[2] for e in eyes)
        sds = self._sd(what, eyes, cutoff) if sd else {}
        for eye, values in self.predict(what, eyes, cutoff=cutoff,
                                        interval=interval).items():
            no_data = ~np.any([self._usable(obj, e) for e in self._source_eyes(eye)], axis=0)
            values = [values] if interval is None else list(values)
            for name, v in zip(names + ([f"{store_as}_sd"] if sd else []),
                               values + ([sds[eye]] if sd else [])):
                obj.data[eye, name] = v
                obj.data.set_layer(f"{eye}_{name}", "interpolated",
                                   no_data & np.isfinite(v), replace=True)
        self._record(obj, f"store({what!r},store_as={store_as!r},eyes={eyes},"
                          f"cutoff={cutoff!r},interval={interval!r}"
                          f"{',sd=True' if sd else ''})")
        return obj

    # -- checks --------------------------------------------------------------
    def variogram(self, eyes=[], per_decade=12) -> dict[str, "Variogram"]:
        """
        Semivariogram of the data of the model (log-%, pooled within the
        segments) at about log-spaced lags.

        Returns
        -------
        dict
            eye -> :class:`~pypillometry.signal.Variogram` (lags in ms)
        """
        max_lag = max(b - a for a, b in self.segments) / 2.0 / self.fs * 1000.0
        return {e: semivariogram(self.y[e], self.fs, max_lag=max_lag,
                                 segments=self.segments).at_log_lags(per_decade)
                for e in self._eyes(eyes)}

    def spectrum(self, eyes=[], window="200 s", **kwargs) -> dict[str, "Spectrum"]:
        """
        Power spectrum of the data of the model (log-%, Welch's method
        within the segments; see :func:`~pypillometry.signal.spectrum`).

        Returns
        -------
        dict
            eye -> :class:`~pypillometry.signal.Spectrum`
        """
        return {e: spectrum(self.y[e], self.fs, window=window, segments=self.segments,
                            **kwargs) for e in self._eyes(eyes)}

    def variogram_check(self, eyes=[], n_sim=40,
                        rng=None) -> dict[str, gm.VariogramCheck]:
        """
        Semivariogram of the data against simulations of the fitted model
        with the gaps of the data (see
        :func:`~pypillometry.signal.gaussmarkov.variogram_check`).

        Returns
        -------
        dict
            eye -> :class:`~pypillometry.signal.gaussmarkov.VariogramCheck`
        """
        out = {}
        for eye in self._eyes(eyes):
            unit, ch = self._where(eye)
            out[eye] = gm.variogram_check(self.bank, self._fit(unit).theta, self._Y(unit),
                                          self.fs, self.segments, n_sim=n_sim,
                                          channel=ch, rng=rng)
        return out

    def forecast_calibration(self, horizons=("50 ms", "200 ms", "1 s", "5 s", "20 s", "60 s"),
                             step="1 s") -> "pd.DataFrame":
        """
        Accuracy and calibration of forecasts over several horizons.

        From the state given the data up to a time point, the model
        predicts the signal `horizons` later. A model that describes the
        dependence over a horizon gives standardised errors with a
        standard deviation of 1 (below 1: it expects more variability
        than there is, above 1: less).

        Parameters
        ----------
        horizons : sequence of float, str or Quantity
            how far ahead to predict (plain numbers are ms)
        step : float, str or Quantity
            time between the starting points of the forecasts (default 1 s)

        Returns
        -------
        pandas.DataFrame
            one row per eye and horizon: ``horizon`` (s), ``rmse`` (root
            mean squared error, log-%), ``z_sd`` (standard deviation of
            the standardised errors) and ``n`` (number of forecasts)
        """
        import pandas as pd
        hs = np.unique([max(int(round(parse_time(h, to="samples", fs=self.fs))), 1)
                        for h in horizons])
        step = max(int(round(parse_time(step, to="samples", fs=self.fs))), 1)
        rows = []
        for unit in self.units:
            E, Z = self.bank.forecast_errors(self._fit(unit).theta, self._Y(unit), self.fs,
                                             hs, step=step, segments=self.segments)
            for ch, eye in enumerate(self._unit_eyes[unit]):
                for j, h in enumerate(hs):
                    e, z = E[:, j, ch], Z[:, j, ch]
                    ok = np.isfinite(z)
                    rows.append(dict(eye=eye, horizon=h / self.fs,
                                     rmse=float(np.sqrt(np.mean(e[ok]**2))) if ok.any() else np.nan,
                                     z_sd=float(np.std(z[ok])) if ok.any() else np.nan,
                                     n=int(ok.sum())))
        return pd.DataFrame(rows)

    def cross_validate(self, block="60 s", folds=5, refit=True) -> dict[str, float]:
        """
        Blocked cross-validation: the log predictive density of held-out
        blocks given the rest of the recording (see
        :func:`~pypillometry.signal.gaussmarkov.blocked_cv`). Unlike the
        likelihood, the score is sensitive to the slow components; use it
        to compare models of the same data (e.g., with different time
        scales).

        Parameters
        ----------
        block : float, str or Quantity
            length of the blocks (plain numbers are ms; default 60 s)
        folds : int
            number of folds (default 5)
        refit : bool
            re-estimate the parameters for each fold (default); takes
            about as long as the fit

        Returns
        -------
        dict
            unit -> score (higher is better)
        """
        return {u: gm.blocked_cv(self.bank, self._fit(u).theta, self._Y(u), self.fs,
                                 self.segments, prior=self._fit(u).prior, block=block,
                                 folds=folds, refit=refit) for u in self.units}

    @property
    def plot(self) -> TimescalePlots:
        """plots of the model (:class:`~pypillometry.timescale.plots.TimescalePlots`)"""
        return TimescalePlots(self)
