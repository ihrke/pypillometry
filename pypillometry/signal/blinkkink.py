"""
blinkkink.py
============

Margins after blinks from the kink at the end of the interpolated stretch.

After some blinks the lid opens slowly, and the first valid samples after
the blink are still too low. If the interpolated stretch ends inside this
reopening, a straight line over it arrives nearly flat while the data
leave it rising steeply: the interpolation has a kink at its end. As the
end moves past the reopening, the kink shrinks to the size of the kinks
the pupil itself makes. The margin of a blink is where its kink is no
longer larger than those in clean stretches of the same recording.

All functions work on plain numpy arrays, in samples.
"""
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from loguru import logger

from .transplant import _missing, clean_stretches, place_blink_artifacts
from .autotune import NoCleanSignal

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from ..intervals import Intervals

__all__ = ["kink_curves", "clean_kink_curves", "kink_thresholds", "kink_margins",
           "KinkCheck", "KinkEye"]

# MAD -> SD for normal data
_MAD_SD = 1.4826


def _core_ends(sy, blinks, blink_val=0) -> np.ndarray:
    """End of the core (last missing sample + 1) of each blink; the end of
    the blink if it has no missing samples."""
    missing = _missing(sy, blink_val)
    ends = np.asarray(blinks, dtype=int)[:, 1].copy()
    for i, (a, b) in enumerate(np.asarray(blinks, dtype=int)):
        ix = np.flatnonzero(missing[a:b])
        if ix.size:
            ends[i] = a + ix[-1] + 1
    return ends


def _line_fits(t, y, valid, width) -> tuple[np.ndarray, np.ndarray]:
    """Value at the start and slope of a straight line fitted to the valid
    samples of each window ``[k, k + width)`` (NaN with fewer than half of
    the window, at least 3 samples, valid)."""
    v = valid.astype(float)
    yv = np.where(valid, y, 0.0)

    def wsum(x) -> np.ndarray:
        cs = np.r_[0.0, np.cumsum(x)]
        return cs[width:] - cs[:-width]
    s0, s1, s2 = wsum(v), wsum(v * t), wsum(v * t * t)
    sy, sty = wsum(yv), wsum(yv * t)
    with np.errstate(invalid="ignore", divide="ignore"):
        den = s0 * s2 - s1 ** 2
        slope = (s0 * sty - s1 * sy) / den
        value = sy / s0 + slope * (t[:len(s0)] - s1 / s0)
    bad = (s0 < max(3, width // 2)) | ~(den > 0)
    slope[bad], value[bad] = np.nan, np.nan
    return value, slope


def _kink_curve(sy, valid, start, core_end, n_margins, width, level_window, fs, mode
                ) -> np.ndarray:
    """Kink for the margins ``0 .. n_margins - 1`` after `core_end` of one
    blink starting at `start` (see :func:`kink_curves`)."""
    n = len(sy)
    out = np.full(n_margins, np.nan)
    # level and value just before the blink
    lo = max(0, start - max(width, level_window))
    pre_t = np.arange(lo, start, dtype=float)
    pre_ok = valid[lo:start]
    if pre_ok[-width:].sum() < max(3, width // 2):
        return out
    lw = max(0, start - level_window)
    level = np.median(sy[lw:start][valid[lw:start]]) if valid[lw:start].any() else np.nan
    if mode == "multiplicative" and not level > 0:
        return out
    tw, yw, vw = pre_t[-width:], sy[lo:start][-width:], pre_ok[-width:]
    coef = np.polyfit(tw[vw] - tw[-1], yw[vw], 1)
    y0 = coef[1]                                   # at start - 1
    # value and slope of the data from each candidate join on
    hi = min(n, core_end + n_margins - 1 + width)
    if hi - core_end < width:
        return out
    t = np.arange(hi - core_end, dtype=float)
    value, slope = _line_fits(t, sy[core_end:hi], valid[core_end:hi], width)
    k = min(n_margins, len(value))
    line = (value[:k] - y0) / (core_end + np.arange(k) - (start - 1))
    out[:k] = (slope[:k] - line) * fs / 10           # per 100 ms
    if mode == "multiplicative":
        out *= 100 / level                           # in % of the level
    return _running_mean(out, width)


def _running_mean(x, width) -> np.ndarray:
    """Running mean of the finite values of `x` over `width` samples
    (centred); NaN stays NaN."""
    from scipy.ndimage import uniform_filter1d
    ok = np.isfinite(x)
    if width <= 1 or not ok.any():
        return x
    num = uniform_filter1d(np.where(ok, x, 0.0), width, mode="nearest")
    den = uniform_filter1d(ok.astype(float), width, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~ok] = np.nan
    return out


def _occupied_counts(blinks, core_ends, n_margins, n) -> np.ndarray:
    """How many blinks, each from its start to its core end + the longest
    margin, cover each sample."""
    d = np.zeros(n + 1, dtype=int)
    for a, c in zip(np.asarray(blinks)[:, 0], core_ends):
        d[max(0, a)] += 1
        d[min(n, c + n_margins - 1)] -= 1
    return np.cumsum(d)[:n]


def kink_curves(sy, blinks, fs, max_margin, width, unusable=None, level_window=None,
                mode="multiplicative", blink_val=0) -> np.ndarray:
    """
    Kink of the interpolation at its end, for each blink and each margin.

    For a blink from `start` to `end` whose core (missing samples) ends at
    `c`, and a margin `m`, the stretch from `start` to the join ``j = c + m``
    is replaced by a straight line from the signal just before the blink
    (a line fitted to the `width` samples before `start`) to the signal at
    the join. The kink is the slope of the data after the join (a line
    fitted to the `width` samples from `j` on) minus the slope of this
    line, per 100 ms: positive where the data rise more steeply than the
    line, e.g. while the lid is still opening. The kinks are averaged over
    `width` neighbouring margins (running mean), which smooths out the
    noise of the slopes.

    Only valid samples count: not missing, not `unusable`, and not in other
    blinks; after the blink, not within `max_margin` after the core of
    another blink either. Margins where the data after the join are missing
    are NaN, and so are all margins of a blink without valid data just
    before it.

    Parameters
    ----------
    sy : np.ndarray
        pupil data
    blinks : np.ndarray
        blinks (n x 2, start/end sample indices, end-exclusive)
    fs : float
        sampling rate (Hz)
    max_margin : int
        longest margin (samples); margins 0 to `max_margin`
    width : int
        samples of the line fits (the slope of the data after the join and
        the signal before the blink)
    unusable : np.ndarray of bool, optional
        samples that are unusable for other reasons (other masks)
    level_window : int, optional
        samples before the blink whose median is the level (multiplicative
        mode); default `width`
    mode : str
        ``"multiplicative"`` (default): kinks in % of the level before the
        blink, for raw pupil data; ``"additive"``: in data units, e.g. for
        log-transformed data
    blink_val : float
        "missing value" code in addition to NaN (default 0)

    Returns
    -------
    np.ndarray
        kinks (n x (max_margin + 1)), per 100 ms
    """
    sy = np.asarray(sy, dtype=float)
    blinks = np.asarray(blinks, dtype=int).reshape(-1, 2)
    n, n_m = len(sy), int(max_margin) + 1
    level_window = width if level_window is None else int(level_window)
    bad = _missing(sy, blink_val)
    if unusable is not None:
        bad = bad | np.asarray(unusable, dtype=bool)
    ends = _core_ends(sy, blinks, blink_val)
    occ = _occupied_counts(blinks, ends, n_m, n)
    inblink = _occupied_counts(blinks, blinks[:, 1], 1, n) > 0
    out = np.full((len(blinks), n_m), np.nan)
    for i, ((a, _), c) in enumerate(zip(blinks, ends)):
        lo = max(0, a - max(width, level_window))
        hi = min(n, c + n_m - 1 + width)
        own = np.zeros(hi - lo, dtype=int)
        own[a - lo:min(hi, c + n_m - 1) - lo] = 1
        valid = np.zeros(n, dtype=bool)
        valid[lo:hi] = ~bad[lo:hi] & (occ[lo:hi] - own == 0)
        # before the blink, only other blinks themselves are excluded (not
        # the margins after them), so that blinks soon after another one
        # still have a level
        valid[lo:a] = ~bad[lo:a] & ~inblink[lo:a]
        valid[a:c] = False
        out[i] = _kink_curve(sy, valid, a, c, n_m, width, level_window, fs, mode)
    return out


def clean_kink_curves(sy, blinks, fs, max_margin, width, n_clean=150, clearance=0,
                      unusable=None, level_window=None, mode="multiplicative",
                      blink_val=0, min_clean=None, seed=None, return_donors=False
                      ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    The kinks of :func:`kink_curves` where there is no blink: the gaps of
    randomly chosen `blinks` (from their start to the end of their core)
    put into clean stretches of `sy` (no missing or `unusable` samples, no
    blinks or margins after them within `clearance`).

    Parameters
    ----------
    sy, blinks, fs, max_margin, width, unusable, level_window, mode, blink_val
        as in :func:`kink_curves`
    n_clean : int
        number of gaps put into clean stretches
    clearance : int
        samples between the clean stretches and missing or unusable
        samples, blinks and the longest margin after them
    min_clean : int, optional
        fewest gaps that are needed (default: a fifth of `n_clean`, at
        least 10)
    seed : int or np.random.Generator, optional
        seed of the random numbers
    return_donors : bool
        also return the index (in `blinks`) of the blink whose gap was
        used for each row

    Returns
    -------
    np.ndarray
        kinks (n_gaps x (max_margin + 1)), per 100 ms
    np.ndarray
        with `return_donors`: the index of the blink of each row

    Raises
    ------
    NoCleanSignal
        if fewer than `min_clean` gaps fit into clean stretches
    """
    sy = np.asarray(sy, dtype=float)
    blinks = np.asarray(blinks, dtype=int).reshape(-1, 2)
    rng = np.random.default_rng(seed)
    n, n_m = len(sy), int(max_margin) + 1
    level_window = width if level_window is None else int(level_window)
    min_clean = max(10, n_clean // 5) if min_clean is None else int(min_clean)
    bad = _missing(sy, blink_val)
    if unusable is not None:
        bad = bad | np.asarray(unusable, dtype=bool)
    ends = _core_ends(sy, blinks, blink_val)
    dirty = bad | (_occupied_counts(blinks, ends, n_m, n) > 0)
    donors = rng.permutation(len(blinks))[:n_clean]
    gaps = (ends - blinks[:, 0])[donors]
    pre = max(width, level_window)
    lengths = pre + gaps + n_m - 1 + width
    stretches = clean_stretches(dirty, int(clearance), int(lengths.min()) if len(lengths) else 1)
    places = place_blink_artifacts(stretches, lengths, n_clean, seed=rng)
    if len(places) < min_clean:
        raise NoCleanSignal(
            f"only {len(places)} clean stretches for the gaps of the blinks ({min_clean} "
            f"needed): each needs {int(lengths.mean()) / fs:.2f} s without missing samples, "
            f"blinks or margins after them, and {clearance / fs:.2f} s clearance on each side")
    if len(places) < n_clean:
        logger.debug(f"{len(places)} clean stretches for the gaps of the blinks "
                     f"({n_clean} wanted)")
    out = np.full((len(places), n_m), np.nan)
    for r, (p, g) in enumerate(places):
        a = p + pre
        c = a + gaps[g]
        valid = np.zeros(n, dtype=bool)
        valid[p:p + lengths[g]] = ~dirty[p:p + lengths[g]]
        valid[a:c] = False
        out[r] = _kink_curve(sy, valid, a, c, n_m, width, level_window, fs, mode)
    if return_donors:
        return out, donors[places[:, 1]]
    return out


def kink_thresholds(clean, k=3.0, smooth=1) -> np.ndarray:
    """
    Threshold of the kink at each margin: median plus `k` times the robust
    spread (1.4826 x median absolute deviation) of the kinks in clean
    stretches (:func:`clean_kink_curves`), both smoothed over the margins
    with a running median of `smooth` samples.

    Parameters
    ----------
    clean : np.ndarray
        kinks in clean stretches (n x n_margins)
    k : float
        multiple of the spread; larger: shorter margins (only clear
        reopenings), smaller: longer margins
    smooth : int
        samples of the running median over the margins

    Returns
    -------
    np.ndarray
        thresholds (n_margins,)
    """
    from scipy.ndimage import median_filter
    clean = np.asarray(clean, dtype=float)
    med = np.nanmedian(clean, axis=0)
    spread = _MAD_SD * np.nanmedian(np.abs(clean - med), axis=0)
    if smooth > 1:
        size = int(smooth) | 1
        med = median_filter(med, size=size, mode="nearest")
        spread = median_filter(spread, size=size, mode="nearest")
    return med + k * spread


def kink_margins(curves, thresholds, min_below=1) -> np.ndarray:
    """
    Margin of each blink: the end of the reopening, i.e. the sample after
    the last kink above the threshold before the kinks first stay at or
    below it for at least `min_below` margins with data, or before a gap
    of at least `min_below` margins without data (NaN; e.g. a partial
    blink, another mask or the next blink); 0 if the kinks start below it.
    Shorter dips below the threshold and shorter gaps are ignored; if the
    data end before either, the margin ends after the last kink above the
    threshold.

    Parameters
    ----------
    curves : np.ndarray
        kinks (n_blinks x n_margins), see :func:`kink_curves`
    thresholds : np.ndarray
        thresholds (n_margins,), see :func:`kink_thresholds`
    min_below : int
        shortest stretch at or below the threshold, and shortest gap
        without data, that ends the reopening (default 1)

    Returns
    -------
    np.ndarray
        margins in samples (int, at most n_margins - 1); -1 for blinks
        without any kink (no valid data before or after them)

    Examples
    --------
    >>> kink_margins(np.array([[9., 5., 1., 4., 4., 1., 1.]]), np.full(7, 3.))
    array([2])
    >>> kink_margins(np.array([[9., 5., 1., 4., 4., 1., 1.]]), np.full(7, 3.), min_below=2)
    array([5])
    >>> kink_margins(np.array([[9., 5., np.nan, np.nan, 4., 1., 1.]]), np.full(7, 3.),
    ...              min_below=2)
    array([2])
    """
    curves = np.atleast_2d(np.asarray(curves, dtype=float))
    thresholds = np.broadcast_to(np.asarray(thresholds, dtype=float), curves.shape[1:])
    n_m = curves.shape[1]
    margins = np.full(len(curves), -1)

    def long_runs(x) -> np.ndarray:
        """starts of the runs of True in `x` at least `min_below` long"""
        edges = np.diff(np.r_[0, x.astype(int), 0])
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        return starts[ends - starts >= min_below]

    for r, row in enumerate(curves):
        finite = np.isfinite(row)
        ix = np.flatnonzero(finite)
        if not ix.size:
            continue
        above = row[ix] > thresholds[ix]
        # stretches at or below the threshold (over the margins with data)
        below = ix[long_runs(~above)]
        # gaps without data after the first kink
        gaps = ix[0] + long_runs(~finite[ix[0]:])
        stop = min(np.r_[below[:1], gaps[:1], n_m])
        last = ix[above & (ix < stop)]
        margins[r] = min(last[-1] + 1, n_m - 1) if last.size else 0
    return margins


def _pct(x) -> float:
    """share of True in `x` (%), NaN if empty"""
    x = np.asarray(x)
    return float(100 * x.mean()) if x.size else float("nan")


@dataclass(repr=False)
class KinkEye:
    """
    Result of :meth:`~pypillometry.eyedata.pupil.PupilNamespace.blinks_check_kink`
    for one eye.

    Attributes
    ----------
    blinks : Intervals
        the detected blinks (ms), with the metadata ``extension_ms`` (how
        far :meth:`~pypillometry.eyedata.pupil.PupilNamespace.blinks_extend_kink`
        extends them beyond their end; NaN for blinks without signal
        before them), ``core_ms`` (from the start of the blink to the end
        of its core, the last missing sample) and ``margin_ms`` (the margin
        after the end of the core)
    clean_extension_ms : np.ndarray
        the same extensions for the gaps in clean stretches (chance), with
        the end of the blink whose gap was used
    margins_ms : np.ndarray
        the margins after the cores at which the kinks are computed
    curves : np.ndarray
        kink of each blink at each margin (n_blinks x n_margins; per 100
        ms, % of the level in multiplicative mode; NaN where the data after
        the margin are missing)
    clean_median : np.ndarray
        median kink in the clean stretches at each margin
    threshold : np.ndarray
        threshold of the kink at each margin
    threshold_from : str
        the eye whose clean stretches gave the threshold (another eye with
        the fallback)
    """
    blinks: "Intervals"
    clean_extension_ms: np.ndarray
    margins_ms: np.ndarray
    curves: np.ndarray
    clean_median: np.ndarray
    threshold: np.ndarray
    threshold_from: str

    @property
    def mean_kink(self) -> np.ndarray:
        """mean kink of the blinks at each margin"""
        import warnings
        with warnings.catch_warnings():     # margins without any kink
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(self.curves, axis=0)

    @property
    def extension_ms(self) -> np.ndarray:
        """extension of each blink beyond its detected end (ms)"""
        return np.asarray(self.blinks.event_meta["extension_ms"], dtype=float)

    def summary(self) -> dict[str, float]:
        """
        The numbers of the check: ``n_blinks``, ``extended_pct`` (% of the
        blinks with signal before them that are extended), ``expected_pct``
        (% of the clean gaps extended: chance), ``excess_pct`` (their
        difference), ``median_extension_ms`` and ``p90_extension_ms`` (of
        the extended blinks).
        """
        ext = self.extension_ms
        ext = ext[np.isfinite(ext)]
        on = ext[ext > 0]
        extended, expected = _pct(ext > 0), _pct(self.clean_extension_ms > 0)
        return dict(n_blinks=len(self.blinks), extended_pct=extended,
                    expected_pct=expected, excess_pct=extended - expected,
                    median_extension_ms=float(np.median(on)) if on.size else 0.0,
                    p90_extension_ms=float(np.percentile(on, 90)) if on.size else 0.0)


@dataclass(repr=False)
class KinkCheck:
    """
    Result of :meth:`~pypillometry.eyedata.pupil.PupilNamespace.blinks_check_kink`:
    how many blinks :meth:`~pypillometry.eyedata.pupil.PupilNamespace.blinks_extend_kink`
    would extend beyond their detected end, and by how much.

    Attributes
    ----------
    eyes : dict
        one :class:`KinkEye` per eye (e.g., ``"left"``)
    k : float
        the `k` of the check
    """
    eyes: dict
    k: float

    def __getitem__(self, eye) -> KinkEye:
        return self.eyes[eye]

    def to_dict(self) -> dict[str, dict[str, float]]:
        """the summary of each eye (see :meth:`KinkEye.summary`), by eye"""
        return {eye: res.summary() for eye, res in self.eyes.items()}

    def __repr__(self) -> str:
        lines = [f"KinkCheck (k={self.k:g})"]
        for eye, s in self.to_dict().items():
            lines.append(f"  {eye}: {s['extended_pct']:.0f}% of {s['n_blinks']} blinks "
                         f"extended beyond their detected end (median "
                         f"+{s['median_extension_ms']:.0f} ms, 90% +{s['p90_extension_ms']:.0f} "
                         f"ms); {s['expected_pct']:.0f}% expected by chance")
        return "\n".join(lines)

    def plot(self, eyes=None, figsize=None) -> "Figure":
        """
        Overview, one row per eye: the extensions beyond the detected ends
        of the blinks and of the clean gaps (chance), and the mean kink of
        the blinks against the margin with the median of the clean kinks
        and the threshold (a mean kink above the threshold far out: most
        blinks reopen slowly; below it early while many blinks are
        extended: some blinks do).

        Parameters
        ----------
        eyes : str or list, optional
            eyes to plot; default all
        figsize : tuple, optional
            size of the figure

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt
        eyes = list(self.eyes) if eyes is None else [eyes] if isinstance(eyes, str) else list(eyes)
        fig, axs = plt.subplots(len(eyes), 2, squeeze=False,
                                figsize=figsize or (11, 3.6 * len(eyes)))
        for row, eye in zip(axs, eyes):
            res, s = self.eyes[eye], self.eyes[eye].summary()
            ext = res.extension_ms
            ext = ext[np.isfinite(ext)]
            top = max(10.0, float(np.nanmax(np.r_[ext, res.clean_extension_ms, 0])))
            bins = np.linspace(0, top, 25)
            for x, col, lab in [(ext, "C3", "blinks"), (res.clean_extension_ms, "0.5", "clean gaps")]:
                w = np.full(len(x), 100 / max(1, len(x)))
                row[0].hist(x[x > 0], bins, weights=w[x > 0], histtype="step", lw=2,
                            color=col, label=f"{lab}: {_pct(x > 0):.0f}% extended")
            row[0].set_xlabel("extension beyond the detected end (ms)")
            row[0].set_ylabel("% of the blinks / gaps")
            row[0].set_title(f"{eye}: {s['excess_pct']:.0f}% more blinks extended than by chance",
                             loc="left")
            row[0].legend(fontsize=8)
            row[1].plot(res.margins_ms, res.mean_kink, color="C3", label="blinks: mean")
            row[1].plot(res.margins_ms, res.clean_median, color="0.5", label="clean: median")
            row[1].plot(res.margins_ms, res.threshold, color="k", ls="--",
                        label=f"threshold (k={self.k:g}"
                        + (f", from {res.threshold_from}" if res.threshold_from != eye else "")
                        + ")")
            row[1].axhline(0, color="k", lw=0.5)
            hi = np.nanmax(res.threshold)
            row[1].set_ylim(min(-0.5 * hi, np.nanmin(res.clean_median)), 4 * hi)
            row[1].set_xlabel("margin after the end of the core (ms)")
            row[1].set_ylabel("kink (per 100 ms)")
            row[1].set_title("mean kink against the margin", loc="left")
            row[1].legend(fontsize=8)
        fig.tight_layout()
        return fig

    def plot_blinks(self, d, eye=None, n=12, which="extended", kinks=False, seed=None,
                    **kwargs) -> "Figure | list[Figure]":
        """
        Plot blinks with their extension: the detected blink shaded (light
        blue), the extension beyond it in orange and the end of the margin
        from the kinks (dashed; also when it lies within the detected
        blink). The panels are labelled with the index of the blink in
        ``check[eye].blinks``. Built on
        :meth:`~pypillometry.plot.PlotNamespace.plot_intervals`.

        Parameters
        ----------
        d : EyeData
            the data the check was made on
        eye : str, optional
            the eye; default the first one
        n : int
            number of blinks
        which : str or list of int
            ``"extended"`` (default): the most extended blinks;
            ``"random"``: randomly chosen blinks (e.g., to check those that
            are not extended); or the indices of the blinks (as labelled
            in the plots)
        kinks : bool
            under each blink, its kink against the time of the join (end
            of the core + margin), with the threshold and the median of the
            clean kinks (kinks beyond the axis at its edge): the margin
            ends where the kinks first stay below the threshold long enough
            (default False)
        seed : int, optional
            seed for ``which="random"``
        **kwargs
            passed to :meth:`~pypillometry.plot.PlotNamespace.plot_intervals`
            (e.g., `ncols`, `pdf_file`; not `pdf_file` with `kinks`); `pad`
            defaults to 200 ms before and the longest margin after the
            blinks

        Returns
        -------
        matplotlib.figure.Figure or list of Figure
        """
        import matplotlib.pyplot as plt
        from ..intervals import Intervals
        eye = next(iter(self.eyes)) if eye is None else eye
        res = self.eyes[eye]
        ext = np.nan_to_num(res.extension_ms, nan=-1.0)
        if which == "extended":
            order = np.argsort(-ext, kind="stable")
            order = order[ext[order] > 0][:n]
        elif which == "random":
            rng = np.random.default_rng(seed)
            order = rng.choice(len(ext), min(n, len(ext)), replace=False)
        elif isinstance(which, str):
            raise ValueError(f"which must be 'extended', 'random' or blink indices, "
                             f"got {which!r}")
        else:
            order = np.unique(np.asarray(which, dtype=int))
            if order.size and (order.min() < 0 or order.max() >= len(ext)):
                raise IndexError(f"blink indices must be 0 to {len(ext) - 1}")
        if len(order) == 0:
            raise ValueError(f"no blinks of {eye} to plot (none is extended)")
        if kinks and kwargs.get("pdf_file") is not None:
            raise ValueError("kinks=True cannot be written to a pdf_file")
        order = np.sort(order)
        sel = res.blinks.filter(np.isin(np.arange(len(ext)), order))
        starts = np.array([a for a, _ in sel.intervals], dtype=float)
        ends = np.array([b for _, b in sel.intervals], dtype=float)
        extension = Intervals(np.c_[ends, ends + np.maximum(ext[order], 0)].tolist(), "ms")
        meta = res.blinks.event_meta
        core = np.asarray(meta["core_ms"], dtype=float)[order]
        join_end = core + np.asarray(meta["margin_ms"], dtype=float)[order]
        kwargs.setdefault("pad", (200, float(res.margins_ms[-1])))
        kwargs["show_index"] = False
        kink_axes = []
        if kinks:
            m = len(order)
            nc = max(1, min(kwargs.pop("ncols", None) or 4, m))
            nr = int(np.ceil(m / nc))
            fig = plt.figure(figsize=kwargs.pop("figsize", None) or (3.2 * nc, 3.8 * nr + 0.4),
                             layout="constrained")
            gs = fig.add_gridspec(2 * nr, nc, height_ratios=[2, 1] * nr)
            top = [fig.add_subplot(gs[2 * (j // nc), j % nc]) for j in range(m)]
            kink_axes = [fig.add_subplot(gs[2 * (j // nc) + 1, j % nc], sharex=top[j])
                         for j in range(m)]
            kwargs["axes"] = top
        out = d.plot.plot_intervals(sel, eyes=eye, variables="pupil",
                                    highlight=[sel, extension],
                                    highlight_color=["lightblue", "orange"], **kwargs)
        figs = out if isinstance(out, list) else [out]
        axs = [ax for f in figs for ax in f.axes if ax not in kink_axes]
        for ax, i, x in zip(axs, order, join_end):
            ax.text(0.02, 0.97, f"#{i}", transform=ax.transAxes, fontsize=8, va="top",
                    ha="left", color="0.4")
            if np.isfinite(x):
                ax.axvline(x, color="k", ls="--", lw=0.8)
        hi = float(np.nanmax(res.threshold))
        for j, (ax, i) in enumerate(zip(kink_axes, order)):
            t = core[j] + res.margins_ms
            # kinks beyond the axis at its edge
            ax.plot(t, np.clip(res.curves[i], -2 * hi, 5 * hi), color="C3", lw=1)
            ax.plot(t, res.threshold, color="k", ls="--", lw=0.8)
            ax.plot(t, res.clean_median, color="0.5", lw=0.8)
            ax.axhline(0, color="k", lw=0.4)
            if np.isfinite(join_end[j]):
                ax.axvline(join_end[j], color="k", ls="--", lw=0.8)
            ax.set_ylim(-2.2 * hi, 5.2 * hi)
            if j % nc == 0:
                ax.set_ylabel("kink")
        if kink_axes:
            for ax in axs:
                ax.set_xlabel("")
            kink_axes[-1].figure.supxlabel("time (ms)", fontsize="medium")
        return out
