"""
autotune.py
===========

Tuning of the parameters of the interpolation of blinks on transplanted
blinks (see :mod:`~pypillometry.signal.transplant`): blinks that were put
into clean signal, where the signal without the blink is known.

All functions work on plain numpy arrays, in samples.
"""
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from loguru import logger

from .preproc import blink_stretches, interpolate_blinks_kalman, interpolate_blinks_mahot
from .transplant import BlinkTransplant, blink_cores
from ..logging import _show_progress

__all__ = ["transplant_error_mahot", "tune_blinks_mahot", "transplant_error_kalman",
           "tune_blinks_kalman", "BlinkTuneResult", "tune_post_margins", "PostMarginResult",
           "NoCleanSignal"]

# the tuned values: the parameters of interpolate_blinks_mahot(), with both
# margins
_NAMES = ("smooth_winsize", "rate_onset", "rate_offset", "margin_before", "margin_after",
          "blinkwindow")
# maximum number of changes of a parameter per round of the search
_MAX_MOVES = 20
# searched on a logarithmic scale
_LOG = np.array([True, True, True, False, False, True])


def _as_list(transplants) -> list[BlinkTransplant]:
    return [transplants] if isinstance(transplants, BlinkTransplant) else list(transplants)


def _to_vector(params) -> np.ndarray:
    """Values (see `_NAMES`) from parameters of interpolate_blinks_mahot()."""
    return np.array([params["smooth_winsize"], abs(params["rate_onset"]), abs(params["rate_offset"]),
                     params["margin"][0], params["margin"][1], params["blinkwindow"]], dtype=float)


def _to_params(x) -> dict[str, Any]:
    """Valid parameters of interpolate_blinks_mahot() from values (see `_NAMES`)."""
    winsize = max(3, int(round(x[0])))
    return dict(smooth_winsize=winsize + (winsize % 2 == 0),
                rate_onset=float(f"{x[1]:.4g}"), rate_offset=float(f"{x[2]:.4g}"),
                margin=(max(0, int(round(x[3]))), max(0, int(round(x[4])))),
                blinkwindow=max(1, int(round(x[5]))))


def transplant_error_mahot(transplants, smooth_winsize, rate_onset, rate_offset, margin,
                           blinkwindow, interp_type="cubic", max_duration=None,
                           per_blink=False) -> float | np.ndarray:
    """
    Error of the Mahot interpolation of transplanted blinks.

    The transplanted blinks are interpolated with
    :func:`~pypillometry.signal.preproc.interpolate_blinks_mahot` and
    compared to the signal without them (see
    :func:`~pypillometry.signal.transplant.transplant_error`). The error is
    the mean over the blinks of their root mean squared errors, which
    depends less on a few blinks with a large error than the root mean
    squared error over all of them.

    As in the interpolation of a recording, the other runs of missing
    samples of the signal (e.g., its own blinks; not the ones longer than
    `max_duration`, which are not blinks) are interpolated together with
    the transplanted blinks, so that a blink whose anchor points fall into
    them is merged with them instead of being skipped. Only the error at
    the transplanted blinks counts.

    Parameters
    ----------
    transplants : BlinkTransplant or list of BlinkTransplant
        signal(s) with transplanted blinks (e.g., one per eye), see
        :func:`~pypillometry.signal.transplant.transplant_blinks`
    smooth_winsize, rate_onset, rate_offset, margin, blinkwindow, interp_type, max_duration
        parameters of the interpolation (in samples, and units per sample);
        a transplanted blink that is skipped (e.g., longer than
        `max_duration` after merging) is not replaced and has a large error
    per_blink : bool
        return the errors of all blinks instead of their mean

    Returns
    -------
    float or np.ndarray
        the mean error per blink, or the error of each blink
    """
    errors = []
    for tr in _as_list(transplants):
        filled, _, _ = interpolate_blinks_mahot(tr.signal, _all_blinks(tr, max_duration),
                                                smooth_winsize,
                                                rate_onset, rate_offset, margin, blinkwindow,
                                                interp_type, max_duration=max_duration)
        errors.append(tr.error(filled, per_site=True))
    errors = np.concatenate(errors) if errors else np.zeros(0)
    if per_blink:
        return errors
    return float(errors.mean()) if errors.size else np.nan


def _all_blinks(tr, max_len=None) -> np.ndarray:
    """The transplanted blinks of `tr` and the other runs of missing
    samples of its signal (n x 2, sorted); without the runs longer than
    `max_len` (they are not blinks, e.g. breaks)."""
    if len(tr) == 0:
        return tr.blinks
    other = blink_cores(tr.signal)
    if max_len is not None:
        other = other[other[:, 1] - other[:, 0] <= max_len]
    if len(other):
        # runs that overlap a transplanted blink are part of it
        k = np.searchsorted(tr.blinks[:, 0], other[:, 1], side="left")
        hit = (k > 0) & (tr.blinks[np.maximum(k - 1, 0), 1] > other[:, 0])
        other = other[~hit]
    blinks = np.vstack([tr.blinks, other])
    return blinks[np.argsort(blinks[:, 0], kind="stable")]


def _context(transplants, hi) -> int:
    """Number of samples around the sites of transplanted blinks that the
    Mahot interpolation can use with parameters up to `hi` (see `_NAMES`):
    the search for the on-/offsets (`blinkwindow` and the margins), the
    anchor points (one interpolated stretch further out) and the smoothing
    window of the velocity."""
    core = max((int(np.max(tr.blinks[:, 1] - tr.blinks[:, 0])) for tr in transplants
                if len(tr)), default=0)
    winsize, _, _, before, after, blinkwindow = (int(np.ceil(v)) for v in hi)
    stretch = core + 2 * blinkwindow + before + after
    return blinkwindow + max(before, after) + stretch + winsize + 10   # + rounding


def _crop(tr, context) -> BlinkTransplant:
    """The transplant `tr` with only the samples within `context` of its
    sites. The interpolation of the transplanted blinks and its error do not
    change if `context` covers all samples it uses (see `_context`), and
    are much faster for a long signal with few transplanted blinks."""
    n = len(tr.signal)
    if len(tr) == 0:
        return tr
    keep = []
    for a, b in zip(np.maximum(tr.sites[:, 0] - context, 0),
                    np.minimum(tr.sites[:, 1] + context, n)):
        if keep and a <= keep[-1][1]:
            keep[-1][1] = max(keep[-1][1], b)
        else:
            keep.append([a, b])
    if sum(b - a for a, b in keep) >= n:
        return tr
    # new index of the first sample of each kept stretch
    starts = np.array([a for a, b in keep])
    shift = starts - np.r_[0, np.cumsum([b - a for a, b in keep])[:-1]]

    def move(iv) -> np.ndarray:
        k = np.searchsorted(starts, iv[:, 0], side="right") - 1
        return iv - shift[k][:, None]
    take = np.concatenate([np.arange(a, b) for a, b in keep])
    return replace(tr, signal=tr.signal[take], clean=tr.clean[take], blinks=move(tr.blinks),
                   windows=move(tr.windows), sites=move(tr.sites))


def _default_bounds(transplants) -> dict[str, tuple[float, float]]:
    """Search ranges (lower, upper) of the values (see `_NAMES`) from the
    windows of the transplanted blinks and the velocities in them."""
    pre = max(tr.window[0] for tr in transplants)
    post = max(tr.window[1] for tr in transplants)
    noise, fastest = [], []
    for tr in transplants:
        for (a, b), (c0, c1) in zip(tr.windows, tr.blinks):
            noise.append(np.diff(tr.clean[a:b]))
            # the changes in the artifacts (not into or out of the core)
            fastest.append(np.nanmax(np.abs(np.r_[np.diff(tr.signal[a:c0]),
                                                  np.diff(tr.signal[c1:b]), 0])))
    noise = np.concatenate(noise) if noise else np.zeros(1)
    noise = 1.4826 * np.nanmedian(np.abs(noise - np.nanmedian(noise)))
    fastest = np.percentile(fastest, 99) if fastest else 1.0
    if not noise > 0:    # e.g., a signal without noise
        noise = fastest / 1000 if fastest > 0 else 1e-6
    vel = (0.1 * noise, max(fastest, noise))
    winmax = max(5, pre // 2)
    return {"smooth_winsize": (3, winmax + (winmax % 2 == 0)),
            "rate_onset": vel, "rate_offset": vel,
            "margin_before": (0, max(1, pre)), "margin_after": (0, max(1, post)),
            "blinkwindow": (max(1, pre // 20), pre + post)}


@dataclass
class BlinkTuneResult:
    """
    Result of tuning the parameters of the interpolation of blinks.

    Attributes
    ----------
    params : dict
        the parameters to use: the tuned ones (`tuned`) if they are better
        than the starting ones on the blinks that were not used for tuning
        (or if there are none), otherwise the starting ones (`start`)
    tuned : dict
        the tuned parameters
    start : dict or None
        the parameters the search started with
    loss, loss_start : float
        the error (mean error per blink, see
        :func:`transplant_error_mahot`) with the tuned and the starting
        parameters, on the blinks that were used for tuning (for the
        search and for the refinement)
    test_loss, test_loss_start : float
        the same on the blinks that were not used for tuning (NaN without)
    success : bool
        whether the tuned parameters are used (see `params`)
    bounds : dict
        the search range `(lower, upper)` of each value
    history : dict
        all evaluated parameters: one array per value (``"smooth_winsize"``,
        ``"rate_onset"``, ``"rate_offset"``, ``"margin_before"``,
        ``"margin_after"``, ``"blinkwindow"``), their ``"loss"`` and the
        ``"stage"`` (1: search on a set of `train`, 2: choice and
        refinement; the losses are on different blinks) and the
        ``"search"`` (index of the set of `train`; -1 in stage 2)
    n_blinks, n_refine, n_test : int
        number of transplanted blinks used for the searches (all sets), for
        the refinement (in addition) and for testing
    n_searches : int
        number of searches (sets of `train`)
    units : str
        units of the parameters, the bounds and the history:
        ``"samples"``, or ``"ms"`` (as the arguments of
        :meth:`~pypillometry.eyedata.pupil.PupilNamespace.blinks_interpolate`)
    """
    params: dict[str, Any]
    tuned: dict[str, Any]
    start: dict[str, Any] | None
    loss: float
    loss_start: float
    test_loss: float
    test_loss_start: float
    success: bool
    bounds: dict[str, tuple[float, float]] = field(repr=False)
    history: dict[str, np.ndarray] = field(repr=False)
    n_blinks: int = 0
    n_refine: int = 0
    n_test: int = 0
    n_searches: int = 1
    units: str = "samples"

    def __repr__(self) -> str:
        def fmt(p) -> str:
            if p is None:
                return "-"
            return ", ".join(f"{k}=" + (v if isinstance(v, str) else "(%.4g, %.4g)" % tuple(v)
                                        if np.ndim(v) else f"{v:.4g}")
                             for k, v in p.items())
        search = (f"{self.n_blinks} for {self.n_searches} searches" if self.n_searches > 1
                  else f"{self.n_blinks} for the search")
        lines = [f"BlinkTuneResult ({self.units}; transplanted blinks: {search}, "
                 f"{self.n_refine} more for refining, {self.n_test} for testing)",
                 f"  tuned : {fmt(self.tuned)}",
                 f"          error {self.loss:.4g}, on test blinks {self.test_loss:.4g}",
                 f"  start : {fmt(self.start)}",
                 f"          error {self.loss_start:.4g}, on test blinks {self.test_loss_start:.4g}",
                 f"  params: the {'tuned' if self.success else 'starting'} parameters"]
        return "\n".join(lines)




def _coordinate_search(loss, u, best, free, width, n_grid, rounds, tol
                       ) -> tuple[np.ndarray, float, float]:
    """From `u` (with error `best`), make the best change of one parameter
    at a time on a grid of `n_grid` values within `width` around it, until
    no change reduces the error by more than `tol`; `rounds` times, halving
    the width each time. Returns the parameters, their error and the width
    after the last round."""
    for r in range(rounds):
        for _ in range(_MAX_MOVES):
            move, move_loss = None, best * (1 - tol)
            for j in free:
                grid = np.unique(np.clip(u[j] + np.linspace(-width, width, n_grid), 0, 1))
                cands = np.repeat(u[None], len(grid), axis=0)
                cands[:, j] = grid
                losses = np.array([loss(c) for c in cands])
                if losses.min() < move_loss:
                    move, move_loss = cands[np.argmin(losses)], losses.min()
            if move is None:
                break
            u, best = move, move_loss
        logger.debug(f"Tuning: round {r + 1}: {best:.4g}")
        width /= 2
    return u, best, width


def tune_blinks_mahot(train, test=None, refine=None, start=None, bounds=None, fixed=None,
                      n_init=None, n_grid=9, sweeps=3, tol=0.01, max_duration=None,
                      seed=None) -> BlinkTuneResult:
    """
    Tune the parameters of the Mahot interpolation on transplanted blinks.

    Searches for the parameters of
    :func:`~pypillometry.signal.preproc.interpolate_blinks_mahot` with
    the smallest error on transplanted blinks (see
    :func:`transplant_error_mahot`). The error is not a smooth function of
    the parameters, so they are searched without derivatives: from the
    starting parameters, each parameter is tried at `n_grid` values around
    its current value, and the one change that reduces the error most is
    made. This is repeated until no change reduces the error by more than
    `tol`, in `sweeps` rounds with finer and finer grids (the first one
    covers the whole search range). Different parameters can give nearly
    the same error (e.g., a lower threshold or a larger margin); with
    `tol`, the search stays close to the starting parameters then.
    Without starting parameters (or with `n_init`), the search starts
    from the best of `n_init` parameter sets that cover the search range
    evenly (a Sobol sequence).

    The search needs many evaluations, so it can be run on a few blinks
    (`train`, e.g. 10 different blinks, each transplanted a few times).
    With few blinks, the result depends on which blinks they are, so the
    search can be run several times on different blinks (`train` as a list
    of such sets). The results (and the starting parameters) are compared
    on further transplanted blinks (`refine`, or else on all sets of
    `train`), and the best one is refined on its own blinks and `refine`
    with one more round on the finest grid.

    With many parameters and few blinks, the tuned parameters can fit the
    blinks they were tuned on better than other blinks. If transplanted
    blinks that were not used for tuning are given (`test`), the tuned
    parameters are only used if they are better on those than the starting
    parameters.

    Parameters
    ----------
    train : BlinkTransplant, list of BlinkTransplant, or list of lists
        signal(s) with transplanted blinks to search the parameters on (see
        :func:`~pypillometry.signal.transplant.transplant_blinks`); a list
        of lists (or of lists and BlinkTransplant) is several sets, with one
        search on each
    test : BlinkTransplant or list of BlinkTransplant, optional
        signal(s) with other transplanted blinks, to check the tuned
        parameters (e.g., using other blinks of the same recording, see
        `cores` of :func:`~pypillometry.signal.transplant.transplant_blinks`)
    refine : BlinkTransplant or list of BlinkTransplant, optional
        signal(s) with further transplanted blinks, to choose the best of
        the searches and refine it on (together with its `train` set)
    start : dict, optional
        starting parameters: `smooth_winsize`, `rate_onset`, `rate_offset`,
        `margin` and `blinkwindow` (in samples, and units per sample)
    bounds : dict, optional
        search range `(lower, upper)` for ``"smooth_winsize"``,
        ``"rate_onset"``, ``"rate_offset"`` (absolute values),
        ``"margin_before"``, ``"margin_after"`` or ``"blinkwindow"``.
        Default: from the data. The windows of the transplanted blinks
        `(before, after)` limit the margins (up to the window), the
        smoothing window (3 samples to half of `before`) and `blinkwindow`
        (up to the whole window); the rates are between a
        tenth of the noise of the clean signal (the robust standard
        deviation of its sample-to-sample changes) and the fastest changes
        in the artifacts.
    fixed : dict, optional
        parameters that are not tuned, with their values (e.g.,
        ``{"blinkwindow": 250}``); `margin` as `(before, after)`
    n_init : int, optional
        number of parameter sets (rounded up to a power of 2) to choose
        the start of the search from, in addition to `start`; default: 0
        with starting parameters, otherwise 64
    n_grid : int
        number of values per parameter and round
    sweeps : int
        number of rounds of the search
    tol : float
        minimum relative reduction of the error for changing a parameter
    max_duration : int, optional
        `max_duration` of the interpolation (samples; not tuned)
    seed : int or np.random.Generator, optional
        seed of the random numbers (only used with `n_init`)

    Returns
    -------
    BlinkTuneResult
        the tuned parameters (``result.params`` can be passed to
        :func:`~pypillometry.signal.preproc.interpolate_blinks_mahot`),
        their errors and all evaluated parameters

    Examples
    --------
    >>> from pypillometry.signal import transplant_blinks, interpolate_blinks_mahot
    >>> rng = np.random.default_rng(1)
    >>> y = 1000 + np.cumsum(rng.normal(0, 1, 20000))
    >>> for s in range(1000, 20000, 2000):       # blinks
    ...     y[s-20:s] -= np.linspace(0, 500, 20)
    ...     y[s+50:s+90] -= np.linspace(500, 0, 40)
    ...     y[s:s+50] = np.nan
    >>> tr = transplant_blinks(y, window=(100, 150), pad=50, seed=1)
    >>> res = tune_blinks_mahot(tr, n_init=16, sweeps=1, seed=1)
    >>> filled, interpolated, _ = interpolate_blinks_mahot(tr.signal, tr.blinks, **res.params)
    """
    from scipy.stats import qmc
    train = _as_list(train)
    if any(isinstance(t, (list, tuple)) for t in train):
        sets = [_as_list(t) for t in train]
    else:
        sets = [train]
    train = [tr for trs in sets for tr in trs]
    test = [] if test is None else _as_list(test)
    refine = [] if refine is None else _as_list(refine)
    n_blinks, n_test = sum(len(tr) for tr in train), sum(len(tr) for tr in test)
    n_refine = sum(len(tr) for tr in refine)
    if n_blinks == 0:
        raise ValueError("no transplanted blinks to tune the parameters on")
    rng = np.random.default_rng(seed)

    # search ranges; fixed parameters have a range without size
    ranges = _default_bounds(train)
    for name, (lo, hi) in (bounds or {}).items():
        if name not in ranges:
            raise ValueError(f"unknown parameter {name!r} in bounds; use {', '.join(_NAMES)}")
        lo, hi = sorted((abs(lo), abs(hi)))
        if hi <= 0 and _LOG[_NAMES.index(name)]:
            raise ValueError(f"the bounds of {name} must not be 0")
        ranges[name] = (lo, hi)
    fixed = dict(fixed or {})
    if "margin" in fixed:
        fixed["margin_before"], fixed["margin_after"] = fixed.pop("margin")
    for name, value in fixed.items():
        if name not in ranges:
            raise ValueError(f"unknown parameter {name!r} in fixed; use "
                             "smooth_winsize, rate_onset, rate_offset, margin, blinkwindow")
        ranges[name] = (abs(value), abs(value))
    lo = np.array([ranges[name][0] for name in _NAMES], dtype=float)
    hi = np.array([ranges[name][1] for name in _NAMES], dtype=float)
    free = np.where(hi > lo)[0]
    # the lower bound of a logarithmic scale must be positive
    lo_log = np.where(_LOG, np.maximum(lo, 1e-12 * np.maximum(hi, 1e-300)), lo)

    hi_log = np.maximum(hi, lo_log)

    # only the signal around the transplanted blinks is needed
    context = _context(train + refine + test, hi)
    sets, test, refine = ([[_crop(tr, context) for tr in trs] for trs in sets],
                          [_crop(tr, context) for tr in test],
                          [_crop(tr, context) for tr in refine])

    def to_x(u) -> np.ndarray:
        """values from the unit cube"""
        with np.errstate(invalid="ignore", divide="ignore"):
            log = np.exp(np.log(lo_log) + u * (np.log(hi_log) - np.log(lo_log)))
        return np.where(_LOG, log, lo + u * (hi - lo))

    def to_u(x) -> np.ndarray:
        x = np.clip(x, lo_log, hi_log)
        with np.errstate(invalid="ignore", divide="ignore"):
            u = np.where(_LOG, (np.log(x) - np.log(lo_log)) / (np.log(hi_log) - np.log(lo_log)),
                         (x - lo) / (hi - lo))
        return np.where(hi > lo, u, 0.0)

    history = []
    from tqdm import tqdm
    stage2 = bool(n_refine) or len(sets) > 1
    bar = tqdm(total=len(sets) + stage2 + bool(n_test), desc="Tuning blink interpolation",
               unit="step", disable=not _show_progress())

    def make_loss(transplants, stage, search=-1) -> Callable[[np.ndarray], float]:
        """error on `transplants` of the parameters at a point of the unit cube"""
        cache = {}

        def loss(u) -> float:
            params = _to_params(to_x(u))
            key = (params["smooth_winsize"], params["rate_onset"], params["rate_offset"],
                   params["margin"], params["blinkwindow"])
            if key not in cache:
                cache[key] = transplant_error_mahot(transplants, max_duration=max_duration,
                                                    **params)
                history.append((_to_vector(params), cache[key], stage, search))
                bar.set_postfix(evaluations=len(history), error=f"{cache[key]:.4g}",
                                refresh=False)
            return cache[key]
        return loss

    # stage 1: search on each set of `train`, from the starting parameters
    # or the best of an even cover of the search range
    if n_init is None:
        n_init = 64 if start is None else 0
    if start is None and n_init < 1:
        raise ValueError("the search needs starting parameters or n_init > 0")
    points = np.zeros((0, len(_NAMES)))
    if n_init > 0:
        points = qmc.Sobol(len(_NAMES), seed=rng).random_base2(int(np.ceil(np.log2(n_init))))
    if start is not None:
        start = _to_params(_to_vector(start))
        start_u = to_u(_to_vector(start))
        start_u[hi <= lo] = 0.0
        points = np.vstack([start_u, points])
    points[:, hi <= lo] = 0.0
    found = []
    for i, trs in enumerate(sets):
        loss = make_loss(trs, 1, i)
        losses = np.array([loss(u) for u in points])
        u, best = points[np.argmin(losses)].copy(), losses.min()
        u, best, width = _coordinate_search(loss, u, best, free, 0.5, n_grid, sweeps, tol)
        found.append(u)
        logger.debug(f"Tuning: search {i + 1} of {len(sets)}: {best:.4g}")
        bar.update()

    # stage 2: the best of the searches (or the starting parameters, as the
    # searches can fit their few blinks too closely) on further blinks,
    # refined on them and its own blinks with one more round on the finest grid
    k, best_u, tuning = 0, found[0], sets[0] + refine
    if stage2:
        choose = make_loss(refine if n_refine else train, 2)
        cands = found + ([start_u] if start is not None else [])
        losses = [choose(u) for u in cands]
        k = int(np.argmin(losses))
        best_u = cands[k]
        if k == len(found):
            logger.debug("Tuning: refining from the starting parameters")
            k = 0
        tuning = (sets[k] if n_refine else []) + (refine if n_refine else train)
        logger.debug(f"Tuning: refining on {sum(len(tr) for tr in tuning)} blinks")
        loss = make_loss(tuning, 2)
        best_u, best, _ = _coordinate_search(loss, best_u, loss(best_u), free, 2 * width,
                                             n_grid, 1, tol)
        bar.update()

    tuned = _to_params(to_x(best_u))
    md = dict(max_duration=max_duration)
    loss_start = transplant_error_mahot(tuning, **start, **md) if start is not None else np.nan
    test_loss = transplant_error_mahot(test, **tuned, **md) if n_test else np.nan
    test_loss_start = (transplant_error_mahot(test, **start, **md)
                       if n_test and start is not None else np.nan)
    bar.update(bool(n_test))
    bar.close()
    # use the tuned parameters unless they are worse on the test blinks
    success = not (test_loss >= test_loss_start)
    if not success:
        logger.warning("The tuned parameters are not better than the starting parameters on "
                       f"the blinks that were not used for tuning (error {test_loss:.4g} vs. "
                       f"{test_loss_start:.4g}): keeping the starting parameters")
    hist = {name: np.array([h[0][i] for h in history]) for i, name in enumerate(_NAMES)}
    hist["loss"] = np.array([h[1] for h in history])
    hist["stage"] = np.array([h[2] for h in history], dtype=int)
    hist["search"] = np.array([h[3] for h in history], dtype=int)
    out_bounds = {name: (float(lo[i]), float(hi[i])) for i, name in enumerate(_NAMES)}
    return BlinkTuneResult(params=dict(tuned if success else start), tuned=tuned, start=start,
                           loss=float(best), loss_start=float(loss_start),
                           test_loss=float(test_loss), test_loss_start=float(test_loss_start),
                           success=bool(success), bounds=out_bounds, history=hist,
                           n_blinks=n_blinks, n_refine=n_refine, n_test=n_test,
                           n_searches=len(sets))


def transplant_error_kalman(transplants, margin, fs, window, per_blink=False) -> float | np.ndarray:
    """
    Error of the Kalman interpolation of transplanted blinks.

    The core of each transplanted blink with `margin` around it (see
    :func:`~pypillometry.signal.preproc.blink_stretches`) is interpolated
    with :func:`~pypillometry.signal.preproc.interpolate_blinks_kalman` and
    compared to the signal without the blinks, as in
    :func:`transplant_error_mahot`.

    Parameters
    ----------
    transplants : BlinkTransplant or list of BlinkTransplant
        signal(s) with transplanted blinks
    margin : tuple of int
        samples `(before, after)` the core that are replaced too
    fs : float
        sampling rate (Hz)
    window : int
        samples before and after each stretch that the Kalman smoother uses
    per_blink : bool
        return the errors of all blinks instead of their mean

    Returns
    -------
    float or np.ndarray
        the mean error per blink, or the error of each blink
    """
    errors = []
    for tr in _as_list(transplants):
        if len(tr) == 0:
            continue
        stretches = blink_stretches(tr.signal, tr.blinks, margin)
        filled, _, _ = interpolate_blinks_kalman(tr.signal, stretches, fs, window)
        errors.append(tr.error(filled, per_site=True))
    errors = np.concatenate(errors) if errors else np.zeros(0)
    if per_blink:
        return errors
    return float(errors.mean()) if errors.size else np.nan


def tune_blinks_kalman(train, fs, window, test=None, refine=None, start=None, bounds=None,
                       n_grid=6, n_fine=5) -> BlinkTuneResult:
    """
    Tune the margins of the Kalman interpolation on transplanted blinks.

    The Kalman interpolation (see
    :func:`~pypillometry.signal.preproc.interpolate_blinks_kalman`) has no
    parameters for finding the transients around a blink: it replaces the
    core of the blink and a `margin` before and after it. The margins are
    searched on a grid of `n_grid` x `n_grid` values within `bounds` (on
    the blinks in `train`), and then on a finer grid of `n_fine` x `n_fine`
    values around the best one (on the blinks in `train` and `refine`).
    The error changes smoothly with the margins, so the grid suffices. If
    `test` is given, the tuned margins are only used if they are better on
    those blinks than the starting margins.

    Parameters
    ----------
    train : BlinkTransplant or list of BlinkTransplant
        signal(s) with transplanted blinks (see
        :func:`~pypillometry.signal.transplant.transplant_blinks`); a list
        of lists is flattened
    fs : float
        sampling rate (Hz)
    window : int
        samples before and after each blink that the Kalman smoother uses
    test, refine : BlinkTransplant or list of BlinkTransplant, optional
        further transplanted blinks to check the result and for the fine grid
    start : tuple of int, optional
        starting margins `(before, after)` (samples); default: the middle
        of `bounds`
    bounds : tuple of tuple, optional
        search ranges `((lo, hi), (lo, hi))` of the margins before and after
        the core (samples); default: from 0 to the window of the
        transplanted blinks on each side
    n_grid, n_fine : int
        number of values per margin on the coarse and the fine grid

    Returns
    -------
    BlinkTuneResult
        ``result.params`` are ``{"margin": (before, after)}`` (samples); the
        history has ``"margin_before"``, ``"margin_after"``, ``"loss"`` and
        ``"stage"`` (1: coarse grid, 2: fine grid)
    """
    from tqdm import tqdm
    train = [tr for t in _as_list(train) for tr in (t if isinstance(t, (list, tuple)) else [t])]
    test = [] if test is None else _as_list(test)
    refine = [] if refine is None else _as_list(refine)
    n_blinks, n_test = sum(len(tr) for tr in train), sum(len(tr) for tr in test)
    n_refine = sum(len(tr) for tr in refine)
    if n_blinks == 0:
        raise ValueError("no transplanted blinks to tune the margins on")
    if bounds is None:
        pre, post = train[0].window
        bounds = ((0, pre), (0, post))
    (lo0, hi0), (lo1, hi1) = bounds
    if start is None:
        start = ((lo0 + hi0) // 2, (lo1 + hi1) // 2)
    start = (int(start[0]), int(start[1]))
    history = []
    bar = tqdm(total=n_grid ** 2 + n_fine ** 2 + 2 * bool(n_test), unit="evaluation",
               desc="Tuning Kalman margins", disable=not _show_progress())

    def make_loss(transplants, stage) -> Callable[[tuple[int, int]], float]:
        cache = {}

        def loss(m) -> float:
            m = (int(m[0]), int(m[1]))
            if m not in cache:
                cache[m] = transplant_error_kalman(transplants, m, fs, window)
                history.append((m[0], m[1], cache[m], stage))
                bar.set_postfix(error=f"{cache[m]:.4g}", refresh=False)
            bar.update()
            return cache[m]
        return loss

    def grid(lo, hi, n) -> np.ndarray:
        return np.unique(np.round(np.linspace(lo, hi, n)).astype(int))

    # coarse grid on `train`
    loss = make_loss(train, 1)
    g0, g1 = grid(lo0, hi0, n_grid), grid(lo1, hi1, n_grid)
    best = min(((a, b) for a in g0 for b in g1), key=loss)
    # fine grid around the best margins, on `train` and `refine`
    step0 = (g0[1] - g0[0]) if len(g0) > 1 else 0
    step1 = (g1[1] - g1[0]) if len(g1) > 1 else 0
    tuning = train + refine
    loss = make_loss(tuning, 2)
    f0 = grid(max(lo0, best[0] - step0), min(hi0, best[0] + step0), n_fine)
    f1 = grid(max(lo1, best[1] - step1), min(hi1, best[1] + step1), n_fine)
    best = min(((a, b) for a in f0 for b in f1), key=loss)
    best_loss = loss(best)

    loss_start = transplant_error_kalman(tuning, start, fs, window)
    test_loss = transplant_error_kalman(test, best, fs, window) if n_test else np.nan
    test_loss_start = transplant_error_kalman(test, start, fs, window) if n_test else np.nan
    bar.update(2 * bool(n_test))
    bar.close()
    success = not (test_loss >= test_loss_start)
    if not success:
        logger.warning("The tuned margins are not better than the starting margins on the "
                       f"blinks that were not used for tuning (error {test_loss:.4g} vs. "
                       f"{test_loss_start:.4g}): keeping the starting margins")
    tuned, start_pars = {"margin": best}, {"margin": start}
    hist = {"margin_before": np.array([h[0] for h in history], dtype=float),
            "margin_after": np.array([h[1] for h in history], dtype=float),
            "loss": np.array([h[2] for h in history]),
            "stage": np.array([h[3] for h in history], dtype=int)}
    out_bounds = {"margin_before": (float(lo0), float(hi0)),
                  "margin_after": (float(lo1), float(hi1))}
    return BlinkTuneResult(params=dict(tuned if success else start_pars), tuned=tuned,
                           start=start_pars, loss=float(best_loss), loss_start=float(loss_start),
                           test_loss=float(test_loss), test_loss_start=float(test_loss_start),
                           success=bool(success), bounds=out_bounds, history=hist,
                           n_blinks=n_blinks, n_refine=n_refine, n_test=n_test)


def _weighted_median(x, w) -> np.ndarray:
    """Weighted median over the rows of `x` (n x m) with weights `w` (n),
    for each column."""
    order = np.argsort(x, axis=0)
    xs = np.take_along_axis(x, order, axis=0)
    cw = np.cumsum(w[order], axis=0)
    k = (cw < 0.5 * cw[-1]).sum(axis=0)
    return xs[k, np.arange(x.shape[1])]


class NoCleanSignal(ValueError):
    """
    The data are too fragmented to tune the margins after the blinks
    (:func:`tune_post_margins`): no blink has its window free of missing
    samples, or there is no stretch of clean signal long enough for the
    transplanted blinks. The message says how much clean signal is needed.
    """


@dataclass(repr=False)
class PostMarginResult:
    """
    Margins after the blinks, tuned on transplanted blinks (see
    :func:`tune_post_margins`).

    Attributes
    ----------
    margins : np.ndarray
        margin after each blink (samples; in the order of `blinks`)
    centres : np.ndarray
        samples at which the margin was tuned (the centres of the kernel;
        one for a single margin per recording)
    centre_margins : np.ndarray
        the margin tuned at each centre (samples)
    grid : np.ndarray
        the margins that were tried (samples)
    errors : np.ndarray
        mean error of the transplanted blinks for each centre and margin
        (centres x grid); NaN for the margins that were not tried
    se : np.ndarray
        standard error of the difference of the errors to those of the
        best margin (centres x grid; NaN for those not tried)
    profiles : np.ndarray
        the pooled artifact after the reopening at each centre (centres x
        samples after the blink)
    n_donors : int
        number of blinks the artifacts were taken from
    n_eff : np.ndarray
        effective number of these blinks at each centre (with the weights
        of the kernel)
    n_sites : int
        number of places the pooled artifact was transplanted to
    """
    margins: np.ndarray
    centres: np.ndarray
    centre_margins: np.ndarray
    grid: np.ndarray
    errors: np.ndarray = field(repr=False)
    se: np.ndarray = field(repr=False)
    profiles: np.ndarray = field(repr=False)
    n_donors: int = 0
    n_eff: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    n_sites: int = 0

    def __repr__(self) -> str:
        m = self.centre_margins
        return (f"PostMarginResult({len(self.margins)} blinks, {len(m)} centres, margins "
                f"{m.min()}-{m.max()} samples, from {self.n_donors} blinks transplanted "
                f"to {self.n_sites} places)")


def tune_post_margins(sy, blinks, fs, grid, window, kernel=None, centres=None, sites=50,
                      pad=0, clearance=0, kalman_window=None, mode="multiplicative",
                      missing=None, max_core=None, min_eff=10, se=1.0, coarse=4,
                      blink_val=0, seed=None) -> PostMarginResult:
    """
    Tune the margin after each blink (e.g., against slow openings of the lid)
    on transplanted blinks.

    After some blinks the lid opens slowly: the first samples after the
    reopening are too low and climb back to the pupil over a few hundred
    ms. A margin after the blink masks them, but a longer margin also makes
    the interpolated stretch longer. Which margin is best is found on
    transplanted blinks (see :mod:`~pypillometry.signal.transplant`): the
    signal around each blink with a `window` around it is cut out and a
    slow baseline is removed (see
    :func:`~pypillometry.signal.transplant.extract_blink_artifacts`). A
    single one of these artifacts also contains the fluctuations of the
    pupil around that blink, which cannot be told apart from the lid; they
    would make the margin longer the more the pupil moves after a blink. So
    the artifacts of the neighbouring blinks are pooled first: their
    weighted median (aligned at the start and the end of the blinks, with
    a Gaussian `kernel` over time as weights) keeps what is the same after
    all of them (the lid) and removes the fluctuations, which differ from
    blink to blink. Only the part where the pooled artifact is below the
    baseline (a ratio below 1, or a negative difference) counts (the lid
    lowers the pupil; a rise of the pupil after blinks is a response of
    the pupil and not masked).

    The pooled artifact (with a core of the typical length of the blinks)
    is put into `sites` places of clean signal, which are interpolated
    (:func:`~pypillometry.signal.preproc.interpolate_blinks_kalman`) with
    each margin of the `grid` after the core. The error is the root mean
    squared difference to the clean signal over the whole window (with
    `pad`), the same samples for all margins, averaged over the places
    (the same places at all centres). The margin is the shortest one whose
    error is at most `se` standard errors (of the difference to the best
    margin, paired over the places) above that of the best one, so that
    margins that hardly help are not used. Not all margins of the grid are
    tried: first every `coarse`-th one, then the steps around the best and
    the chosen margin are halved until their neighbours on the grid are
    tried. Between
    the centres, the margins of the blinks are interpolated linearly.

    Parameters
    ----------
    sy : np.ndarray
        pupil data (NaN or `blink_val` for missing values)
    blinks : np.ndarray
        the blinks (n x 2, end-exclusive, sorted), e.g. from the blink
        detection; the samples in them are missing in the artifacts
    fs : float
        sampling rate (Hz)
    grid : sequence of int
        margins after the blinks to try (samples)
    window : int or tuple of int
        samples `(before, after)` the blinks that are cut out; after the
        blink, it should be longer than the largest margin plus the
        context of the interpolation
    kernel : float, optional
        standard deviation (samples) of the Gaussian weights of the blinks
        around each centre; None: all blinks have the same weight (one
        margin for all blinks)
    centres : sequence of int, optional
        samples at which the margin is tuned; default: one in the middle
        without `kernel`, otherwise every half `kernel` from the first to
        the last blink
    sites : int
        number of places the pooled artifact is put into
    pad : int
        clean samples on each side of the window of a transplanted blink
        that count for the error
    clearance : int
        minimum distance of the places (with `pad`) from missing samples,
        `blinks` and `missing`
    kalman_window : int, optional
        samples before and after each interpolated stretch that the Kalman
        smoother uses; default: half a second
    mode : str
        ``"multiplicative"`` (default; the lid covers a share of the pupil,
        for a positive signal) or ``"additive"`` (e.g., log-transformed
        data); see
        :func:`~pypillometry.signal.transplant.extract_blink_artifacts`
    missing : np.ndarray of bool, optional
        further samples without usable signal (e.g., other masks); blinks
        with such samples in their window are not used, and no blinks are
        put near them
    max_core : int, optional
        blinks longer than this are not used for the artifacts
    min_eff : float
        a warning is given for centres with fewer blinks (effective number,
        with the weights of the kernel)
    se : float
        number of standard errors (see above); 0: the margin with the
        smallest error
    coarse : int
        step (in margins of the grid) of the first, coarse search; 1: all
        margins of the grid are tried
    blink_val : float
        "missing value" code in addition to NaN (default 0)
    seed : int or np.random.Generator, optional
        seed of the random numbers (the places)

    Returns
    -------
    PostMarginResult
        the margins of the blinks and the errors

    Raises
    ------
    NoCleanSignal
        if the data are too fragmented: no blink can be used, or no clean
        stretch is long enough for the transplanted blinks (the message
        gives the length needed and the longest clean stretch)
    """
    from .transplant import (_missing, _mask, _pair, extract_blink_artifacts, clean_stretches,
                             place_blink_artifacts, insert_blink_artifacts, transplant_error)
    sy = np.asarray(sy, dtype=float)
    n = len(sy)
    blinks = np.asarray(blinks, dtype=int).reshape(-1, 2)
    grid = np.unique(np.asarray(grid, dtype=int))
    if len(blinks) == 0:
        raise ValueError("no blinks")
    if coarse < 1:
        raise ValueError(f"coarse must be at least 1, got {coarse}")
    if len(grid) == 0 or grid[0] < 0:
        raise ValueError(f"grid must have non-negative margins, got {grid}")
    pre, post = _pair(window, "window")
    if post <= grid[-1]:
        raise ValueError(f"the window after the blinks ({post} samples) must be longer than "
                         f"the largest margin ({grid[-1]})")
    if mode not in ("additive", "multiplicative"):
        raise ValueError(f"mode must be 'additive' or 'multiplicative', got {mode!r}")
    if kalman_window is None:
        kalman_window = int(round(fs / 2))
    rng = np.random.default_rng(seed)

    # the blinks are missing in the artifacts; donors have no other missing
    # or unusable samples (or blinks) in their window
    inblink = _mask(blinks, n)
    unusable = _missing(sy, blink_val) | inblink
    if missing is not None:
        unusable |= np.asarray(missing, dtype=bool)
    nbad = np.r_[0, np.cumsum(unusable)]
    a, b = blinks[:, 0], blinks[:, 1]
    ok = (a - pre >= 0) & (b + post <= n)
    if max_core is not None:
        ok &= b - a <= max_core
    aa, bb = np.clip(a - pre, 0, n), np.clip(b + post, 0, n)
    ok &= (nbad[a.clip(0, n)] - nbad[aa] == 0) & (nbad[bb] - nbad[b.clip(0, n)] == 0)
    donors = blinks[ok]
    if len(donors) == 0:
        raise NoCleanSignal("no blink can be used: each needs the window around it without "
                         "missing samples, other blinks or masks")
    holes = np.where(inblink, np.nan, sy)
    arts = extract_blink_artifacts(holes, donors, (pre, post), mode=mode, blink_val=blink_val)
    before = np.array([x[:pre] for x in arts])
    after = np.array([x[len(x) - post:] for x in arts])
    cores = donors[:, 1] - donors[:, 0]
    t = donors[:, 1]            # time of a blink: its end (the reopening)

    if centres is None:
        if kernel is None:
            centres = [int(np.median(t))]
        else:
            step = max(1, int(kernel // 2))
            centres = np.arange(blinks[0, 1], blinks[-1, 1] + step, step)
    centres = np.asarray(centres, dtype=int).reshape(-1)

    # places in clean signal (the same for all centres), with the core of
    # the longest pooled artifact
    def weights(c) -> np.ndarray:
        if kernel is None:
            return np.ones(len(t))
        return np.exp(-0.5 * ((t - c) / kernel) ** 2)
    core_len = [max(1, int(round(_weighted_median(cores[:, None].astype(float),
                                                  weights(c))[0]))) for c in centres]
    size = pre + max(core_len) + post
    dirty = unusable.copy()
    if clearance > 0:
        bad = np.r_[0, np.cumsum(dirty)]
        i = np.arange(n)
        dirty = bad[np.minimum(i + clearance + 1, n)] - bad[np.maximum(i - clearance, 0)] > 0
    stretches = clean_stretches(dirty, 0, size + 2 * pad)
    places = place_blink_artifacts(stretches, [size], sites, pad, rng)[:, 0]
    if len(places) == 0:
        need = size + 2 * pad + 2 * clearance
        runs = np.diff(np.flatnonzero(np.diff(np.r_[1, unusable.astype(np.int8), 1])))
        longest = int(runs[::2].max()) if len(runs) else 0     # runs of usable signal
        raise NoCleanSignal(
            f"no clean stretch for the transplanted blinks: needs {need / fs:.1f} s "
            f"without missing samples or blinks ({size / fs:.1f} s of artifact, "
            f"{pad / fs:.1f} s pad and {clearance / fs:.1f} s clearance on each side), "
            f"the longest clean stretch is {longest / fs:.1f} s")
    if len(places) < sites:
        logger.warning(f"only {len(places)} places in clean signal for the transplanted "
                       f"blinks ({sites} wanted)")
    other = None if missing is None else np.asarray(missing, dtype=bool) & ~inblink
    clip = 0.0 if mode == "additive" else 1.0

    errors = np.zeros((len(centres), len(grid)))
    ses = np.zeros_like(errors)
    best = np.zeros(len(centres), dtype=int)
    profiles = np.zeros((len(centres), post))
    n_eff = np.zeros(len(centres))
    from tqdm import tqdm
    for k, c in enumerate(tqdm(centres, desc="Tuning margins after blinks", unit="centre",
                               disable=not _show_progress() or len(centres) == 1)):
        w = weights(c)
        n_eff[k] = w.sum() ** 2 / (w ** 2).sum()
        if n_eff[k] < min_eff:
            logger.warning(f"only {n_eff[k]:.1f} blinks (effective number) around sample "
                           f"{c}: the margin there is unreliable (a wider kernel helps)")
        # pooled artifact: only below the baseline
        m0 = np.minimum(_weighted_median(before, w), clip)
        m1 = np.minimum(_weighted_median(after, w), clip)
        profiles[k] = m1
        art = np.r_[m0, np.full(core_len[k], np.nan), m1]
        # all at the same place in the windows of the longest core
        start = places + (max(core_len) - core_len[k])
        signal = insert_blink_artifacts(sy, [art], np.c_[start, np.zeros_like(start)], mode)
        sites_k = np.c_[start - pad, start + len(art) + pad]
        core0, core1 = start + pre, start + pre + core_len[k]
        e = np.full((len(places), len(grid)), np.nan)

        def evaluate(js) -> None:
            for j in js:
                filled, _, _ = interpolate_blinks_kalman(
                    signal, np.c_[core0, core1 + grid[j]], fs, kalman_window, missing=other)
                e[:, j] = transplant_error(filled, sy, sites_k, per_site=True)

        # coarse to fine: every `coarse`-th margin, then halve the steps
        # around the best and the chosen one until their neighbours on the
        # grid are known
        evaluate(np.unique(np.r_[np.arange(0, len(grid), coarse), len(grid) - 1]))
        while True:
            done = np.flatnonzero(~np.isnan(e[0]))
            errors[k] = np.nan
            errors[k, done] = e[:, done].mean(axis=0)
            jbest = done[np.argmin(errors[k, done])]
            d = e[:, done] - e[:, [jbest]]
            ses[k] = np.nan
            ses[k, done] = d.std(axis=0, ddof=1) / np.sqrt(len(places)) if len(places) > 1 else 0
            ok = done[errors[k, done] <= errors[k, jbest] + se * ses[k, done]]
            best[k] = ok[0]
            new = set()
            for j in (jbest, ok[0]):
                left, right = done[done < j], done[done > j]
                if len(left) and j - left[-1] > 1:
                    new.add((left[-1] + j) // 2)
                if len(right) and right[0] - j > 1:
                    new.add((j + right[0]) // 2)
            if not new:
                break
            evaluate(sorted(new))
    centre_margins = grid[best]
    tb = blinks[:, 1]
    margins = (np.full(len(blinks), centre_margins[0]) if len(centres) == 1 else
               np.round(np.interp(tb, centres, centre_margins)).astype(int))
    logger.debug(f"tuned the margins after the blinks at {len(centres)} centres from "
                 f"{len(donors)} blinks at {len(places)} places: {centre_margins}")
    return PostMarginResult(margins=margins, centres=centres, centre_margins=centre_margins,
                            grid=grid, errors=errors, se=ses, profiles=profiles,
                            n_donors=len(donors), n_eff=n_eff, n_sites=len(places))
