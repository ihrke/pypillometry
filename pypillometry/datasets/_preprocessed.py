"""
A dataset with all recordings preprocessed: :class:`PreprocessedDataset`.

Made by :meth:`Dataset.preprocessed <pypillometry.datasets.Dataset.preprocessed>`:
it runs :meth:`Dataset.preprocess` on each recording once (to know which
recordings it excludes) and keeps the results in a cache folder, if one is
given. The folder is used as it is (no check whether it is up to date).
"""

import copy
import json
import os
from typing import TYPE_CHECKING, Any, Iterator, NoReturn, Optional, Self

from loguru import logger

from .. import __version__
from ._annotations import AnnotationsMixin
from ._base import Dataset, Exclude

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.figure import Figure

    from ..eyedata import EyeData
    from ..intervals import Intervals
    from ..quality import QualityReports
    from ..segmented import SegmentedEyeData

SETTINGS_FILE = "settings.json"
EXCLUSIONS_FILE = "exclusions.csv"
INFO_FILE = "preprocess_info.json"

#: color of the raw data in :meth:`PreprocessedDataset.view` (vispy, RGBA)
#: and :meth:`PreprocessedDataset.plot` (matplotlib line style)
RAW_COLOR = (0.5, 0.5, 0.5, 0.6)
RAW_STYLE = {"color": "0.6", "linewidth": 1, "zorder": 1.9}


def _settings(kwargs: dict) -> dict[str, Any]:
    """The arguments as they are stored in the settings file (JSON)."""
    return json.loads(json.dumps(kwargs, default=repr, sort_keys=True))


def _describe(kwargs: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in sorted(kwargs.items())) or "no arguments"


def _jsonable(value, where: str):
    """`value` as it can be stored in JSON: numpy numbers as numbers, lists,
    tuples and dicts element by element; anything else (e.g. an array) as a
    short text, with a warning (the info is meant for parameters)."""
    import numpy as np
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic) and np.ndim(value) == 0:
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v, f"{where}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict):
        return {str(k): _jsonable(v, f"{where}.{k}") for k, v in value.items()}
    if isinstance(value, np.ndarray):
        text = f"<array {value.shape} {value.dtype}>"
    else:
        text = repr(value)
        text = text if len(text) <= 80 else text[:77] + "..."
    logger.warning(f"{where} is a {type(value).__name__}, not a parameter: stored "
                   f"as text in {INFO_FILE} (the recording keeps it in "
                   "d.info['preprocess'])")
    return text


def _info_of(d, name: str) -> Optional[dict[str, Any]]:
    """``d.info["preprocess"]`` as it is stored in the table (None if not set)."""
    info = d.info.get("preprocess")
    if info is None:
        return None
    if not isinstance(info, dict):
        logger.warning(f"d.info['preprocess'] of {name} is a {type(info).__name__}, "
                       "not a dict: not stored")
        return None
    return _jsonable(info, f"d.info['preprocess'] of {name}")


def _preprocess_one(ds, subject, task, kwargs, fname):
    """Load and preprocess one recording; write it to `fname` (if given).

    Returns ``(d, None, info)`` or ``(None, (reason, "preprocess"), None)``
    if :meth:`Dataset.preprocess` excluded it; `info` is
    ``d.info["preprocess"]`` (see :func:`_info_of`).
    """
    from ..eyedata import EyeData
    d = ds.load(subject, task)
    try:
        d = ds.preprocess(d, **kwargs)
    except Exclude as e:
        return None, (str(e) or "excluded by preprocess()", "preprocess"), None
    if not isinstance(d, EyeData):
        raise TypeError(f"preprocess() of '{ds.name}' must return the EyeData "
                        f"object, not {type(d).__name__}")
    d.info["preprocess_args"] = _describe(kwargs)
    info = _info_of(d, ds._recording_name(subject, task))
    if fname is not None:
        tmp = fname + ".part"           # no half-written file if interrupted
        d.write_file(tmp)
        os.replace(tmp, fname)
    return d, None, info


def _job(shared, job):
    """One recording of :meth:`PreprocessedDataset._run` -> (subject, task,
    exclusion or None, info or None); errors as exclusions if `skip`.

    `shared` is ``(dataset, kwargs, skip)`` (the same for all recordings),
    `job` is ``(subject, task, fname)``."""
    ds, kwargs, skip = shared
    subject, task, fname = job
    try:
        _, hit, info = _preprocess_one(ds, subject, task, kwargs, fname)
        return subject, task, hit, info
    except Exception as e:
        if not skip:
            raise
        return subject, task, (f"error: {e}", "error"), None


class PreprocessedDataset(AnnotationsMixin):
    """A dataset with all recordings preprocessed.

    Made by :meth:`Dataset.preprocessed
    <pypillometry.datasets.Dataset.preprocessed>`; it has the same methods
    as the dataset, but :meth:`load` gives preprocessed recordings and the
    recordings excluded while preprocessing are left out everywhere
    (:meth:`subjects`, :meth:`recordings`, the tables, ...) and listed in
    :meth:`excluded`.

    Attributes
    ----------
    raw : Dataset
        the dataset (raw recordings) with the same subjects, tasks and
        exclusions
    cache : str or None
        the folder with the preprocessed recordings
    kwargs : dict
        the arguments passed on to :meth:`Dataset.preprocess`

    What the preprocessing stores in ``d.info["preprocess"]`` (a dict, e.g.
    tuned parameters) is collected for all recordings: see
    :meth:`preprocess_info`.

    The annotations (regions selected in :meth:`view`; see
    :meth:`annotations`) are those of the dataset: stored on the clock of the
    raw recording, so that they stay valid when the preprocessing changes
    (also after ``overwrite=True``), and given on the clock of the
    preprocessed recordings.
    """

    raw: Dataset
    cache: Optional[str]
    kwargs: dict[str, Any]

    def __init__(self, dataset: Dataset, cache: Optional[str] = None,
                 overwrite: bool = False, n_jobs: int = 1, on_error: str = "raise",
                 **kwargs):
        if type(dataset).preprocess is Dataset.preprocess:
            raise NotImplementedError(f"'{dataset.name}' has no preprocessing: "
                                      "implement its preprocess() method")
        if on_error not in ("raise", "skip"):
            raise ValueError(f"on_error must be 'raise' or 'skip', not '{on_error}'")
        self.kwargs = dict(kwargs)
        self.cache = os.path.abspath(cache) if cache is not None else None
        self.raw = dataset
        self.raw = self._run(dataset, overwrite, n_jobs, on_error == "skip")

    # ------------------------------------------------------------------
    # preprocessing and the cache folder

    def _file(self, subject, task) -> Optional[str]:
        if self.cache is None:
            return None
        return os.path.join(self.cache, self.raw._recording_name(subject, task) + ".pypil")

    def _read_exclusions(self) -> dict[tuple[str, str | None], tuple[str, str]]:
        import pandas as pd
        fname = os.path.join(self.cache, EXCLUSIONS_FILE)
        if not os.path.exists(fname):
            return {}
        df = pd.read_csv(fname, dtype=str, keep_default_na=False)
        return {(s, t or None): (r, src) for s, t, r, src in
                zip(df["subject"], df["task"], df["reason"], df["source"])}

    def _write_exclusions(self, excluded: dict) -> None:
        import pandas as pd
        rows = [{"subject": s, "task": t if t is not None else "", "reason": r,
                 "source": src} for (s, t), (r, src) in excluded.items()]
        pd.DataFrame(rows, columns=["subject", "task", "reason", "source"]).to_csv(
            os.path.join(self.cache, EXCLUSIONS_FILE), index=False)

    def _read_info(self) -> dict[tuple[str, str | None], dict[str, Any]]:
        fname = os.path.join(self.cache, INFO_FILE)
        if not os.path.exists(fname):
            return {}
        with open(fname) as f:
            rows = json.load(f)
        return {(r["subject"], r.get("task")): r["info"] for r in rows}

    def _write_info(self, info: dict) -> None:
        rows = [{"subject": s, "task": t, "info": i} for (s, t), i in info.items()]
        fname = os.path.join(self.cache, INFO_FILE)
        with open(fname + ".part", "w") as f:
            json.dump(rows, f, indent=1)
        os.replace(fname + ".part", fname)

    def _clear(self, dataset: Dataset) -> None:
        """Delete the files written by preprocessed() (not other files)."""
        names = [os.path.join(self.cache, dataset._recording_name(s, t) + ext)
                 for s, t, _ in dataset._recording_index for ext in (".pypil", ".pypil.part")]
        names += [os.path.join(self.cache, f)
                  for f in (EXCLUSIONS_FILE, SETTINGS_FILE, INFO_FILE)]
        n = 0
        for fname in names:
            if os.path.exists(fname):
                os.remove(fname)
                n += fname.endswith(".pypil")
        logger.info(f"Deleted {n} preprocessed recordings in {self.cache}")

    def _check_cache(self, dataset: Dataset, todo: list, overwrite: bool):
        """Use the cache folder: (exclusions there (all), keys still to do)."""
        os.makedirs(self.cache, exist_ok=True)
        if overwrite:
            self._clear(dataset)
        cached_excl = self._read_exclusions()
        settings_file = os.path.join(self.cache, SETTINGS_FILE)
        settings = None
        if os.path.exists(settings_file):
            with open(settings_file) as f:
                settings = json.load(f)
        has_data = bool(cached_excl) or any(
            os.path.exists(self._file(s, t)) for s, t, _ in dataset._recording_index)
        n_files = sum(os.path.exists(self._file(s, t)) for s, t in todo)
        n_excl = sum(k in cached_excl for k in todo)
        remaining = [k for k in todo
                     if k not in cached_excl and not os.path.exists(self._file(*k))]
        if has_data:
            now = _settings(self.kwargs)
            if settings is None or settings.get("kwargs") != now:
                made = ("unknown arguments" if settings is None
                        else _describe(settings.get("kwargs", {})))
                msg = (f"Using {n_files} preprocessed recordings and {n_excl} "
                       f"exclusions in {self.cache}: they were made with {made}; "
                       f"the arguments given now ({_describe(self.kwargs)}) do not "
                       "apply to them. Use overwrite=True (or a new folder) to "
                       "preprocess again.")
                if remaining:
                    msg += (f" {len(remaining)} recordings are preprocessed now with "
                            "the arguments given now, so the folder mixes settings.")
                logger.warning(msg)
            else:
                logger.info(f"Using {n_files} preprocessed recordings and {n_excl} "
                            f"exclusions in {self.cache}; preprocessing "
                            f"{len(remaining)} recordings")
        if settings is None:
            with open(settings_file, "w") as f:
                json.dump({"dataset": dataset.name, "kwargs": _settings(self.kwargs),
                           "pypillometry": __version__}, f, indent=2)
        return cached_excl, remaining

    def _run(self, dataset: Dataset, overwrite: bool, n_jobs: int, skip: bool) -> Dataset:
        """Preprocess what is not in the cache; the dataset with the
        exclusions made while preprocessing."""
        from tqdm import tqdm
        from ..logging import _show_progress
        todo = [(s, t) for s, t, _ in dataset._index]
        if self.cache is None:
            logger.warning(f"No cache folder: the {len(todo)} recordings of "
                           f"'{dataset.name}' are preprocessed now (to find the "
                           "exclusions) and again at each load(); give cache= "
                           "to keep them")
            cached_excl, remaining = {}, todo
            info = {}
        else:
            cached_excl, remaining = self._check_cache(dataset, todo, overwrite)
            info = self._read_info()
        new, new_info = {}, {}
        try:
            shared = (dataset, self.kwargs, skip)
            jobs = [(s, t, self._file(s, t)) for s, t in remaining]
            # download first (one progress bar), then preprocess; recordings
            # that are converted already (in dataset.cache) need no raw files
            paths = []
            for s, t in remaining:
                files = dataset._recording_files(s, t)
                if not dataset._is_available(s, t, files):
                    paths += list(files.values())
            dataset._download_files(paths)
            with tqdm(total=len(jobs), desc=f"Preprocessing {dataset.name}",
                      unit="recording", disable=not _show_progress() or not jobs) as pbar:
                for s, t, hit, rec_info in self._map(shared, jobs, n_jobs):
                    if rec_info is not None:
                        new_info[(s, t)] = rec_info
                    if hit is not None:
                        new[(s, t)] = hit
                        log = logger.warning if hit[1] == "error" else logger.info
                        log(f"Excluded {dataset._recording_name(s, t)} of "
                            f"'{dataset.name}': {hit[0]}")
                    pbar.update(1)
        finally:
            if self.cache is not None and (new or not os.path.exists(
                    os.path.join(self.cache, EXCLUSIONS_FILE))):
                self._write_exclusions({**cached_excl, **new})
            if self.cache is not None and new_info:
                self._write_info({**info, **new_info})
            self._info = {**info, **new_info}
        todo_keys = set(todo)
        excluded = {k: v for k, v in {**cached_excl, **new}.items() if k in todo_keys}
        out = copy.copy(dataset)
        out._extra_exclusions = excluded
        return out

    def _map(self, shared, jobs, n_jobs
             ) -> Iterator[tuple[str, str | None, tuple[str, str] | None, dict | None]]:
        """The results of _job, in separate processes if n_jobs != 1 (also
        with a dataset class defined in a notebook: see
        :func:`~pypillometry._parallel.process_map`)."""
        from .._parallel import process_map
        yield from process_map(_job, shared, jobs, n_jobs,
                               what=f"the dataset '{shared[0].name}'")

    # ------------------------------------------------------------------
    # recordings

    @property
    def name(self) -> str:
        return self.raw.name

    @property
    def tasks(self) -> dict[str, str]:
        """task -> description (see :attr:`Dataset.tasks`)."""
        return self.raw.tasks

    @property
    def has_tasks(self) -> bool:
        return self.raw.has_tasks

    def subjects(self, task: Optional[str] = None) -> list[str]:
        """The subjects with a (not excluded) recording; see :meth:`Dataset.subjects`."""
        return self.raw.subjects(task)

    def recordings(self, subjects=None, tasks=None) -> "pd.DataFrame":
        """The (not excluded) recordings; see :meth:`Dataset.recordings`.

        With a cache, the column ``preprocessed`` holds the preprocessed
        file of each recording.
        """
        df = self.raw.recordings(subjects, tasks)
        if self.cache is not None:
            tasks = df["task"] if self.has_tasks else [None] * len(df)
            df["preprocessed"] = [self._file(s, t) for s, t in zip(df["subject"], tasks)]
        return df

    def excluded(self) -> "pd.DataFrame":
        """The excluded recordings, with the reason; see :meth:`Dataset.excluded`."""
        return self.raw.excluded()

    def preprocess_info(self) -> "pd.DataFrame":
        """What the preprocessing stored in ``d.info["preprocess"]``, for all
        recordings (without loading them).

        :meth:`Dataset.preprocess` can keep parameters there (a dict, e.g.
        tuned parameters or a quality value). They are collected while
        preprocessing and, with a cache, kept in ``preprocess_info.json``.
        Values that are not parameters (e.g. arrays) are stored as a short
        text; the recordings keep them as they are. Recordings excluded by
        the preprocessing have no info.

        Returns
        -------
        pandas.DataFrame
            one row per recording (index: subject, and task if the dataset
            has tasks), one column per key; nested dicts give columns like
            ``"blink.winsize"``
        """
        import pandas as pd
        keys = [(s, t) for s, t, _ in self.raw._index]
        rows = [self._info.get(k, {}) for k in keys]
        df = pd.json_normalize(rows) if rows else pd.DataFrame()
        if self.raw.has_tasks:
            df.index = pd.MultiIndex.from_tuples(keys, names=["subject", "task"])
        else:
            df.index = pd.Index([s for s, _ in keys], name="subject")
        return df

    def _select(self, subjects=None, tasks=None) -> "pd.DataFrame":
        return self.raw._select(subjects, tasks)

    def _recording_name(self, subject, task) -> str:
        return self.raw._recording_name(subject, task)

    def _subject_ids(self, subjects) -> Optional[list[str]]:
        return self.raw._subject_ids(subjects)

    def load(self, subject, task: Optional[str] = None,
             annotations=False) -> "EyeData":
        """Load one preprocessed recording.

        From the cache folder if it is there, else the raw recording is
        loaded and preprocessed (see :meth:`Dataset.preprocess`).

        Parameters
        ----------
        subject : str or int
            subject ID (see :meth:`subjects`)
        task : str, optional
            task (see :attr:`tasks`); can be left out if the dataset has
            only one task (or none)
        annotations : bool, str or list
            mask the annotated regions (see :meth:`annotations`) in all
            channels, in the mask layer ``"annotated"``: True for all
            labels, or the labels (default False: none)

        Returns
        -------
        EyeData
            ``d.info["preprocess_args"]`` holds the arguments of the
            preprocessing
        """
        raw = self.raw
        subject, task = raw._subject_ids(subject)[0], raw._task(task)
        return self._mask_annotated(subject, task, self._load_prep(subject, task),
                                    annotations)

    def _load_prep(self, subject: str, task: Optional[str]) -> "EyeData":
        """:meth:`load` with the subject ID and task."""
        from ..eyedata import EyeData
        raw = self.raw
        raw._recording_files(subject, task)     # error if excluded or unknown
        fname = self._file(subject, task)
        if fname is not None and os.path.exists(fname):
            return EyeData.from_file(fname)
        d, hit, _ = _preprocess_one(raw, subject, task, self.kwargs, fname)
        if hit is not None:
            raise ValueError(f"{self._recording_name(subject, task)} of '{self.name}' "
                             f"is excluded: {hit[0]}")
        return d

    @property
    def _annotations_path(self) -> str:
        return self.raw._annotations_path

    def _annotation_key(self, subject, task) -> tuple[str, Optional[str]]:
        return self.raw._annotation_key(subject, task)

    def _annotation_clock(self, subject: str, task: Optional[str]) -> "EyeData":
        """The preprocessed recording (also an excluded one; only the raw
        one if the preprocessing excludes it or fails)."""
        d, prep, _ = self._raw_and_preprocessed(subject, task, excluded=True)
        return d if prep is None else prep

    def iterload(self, subjects=None, tasks=None, on_error: str = "raise"
                 ) -> Iterator[tuple[str, str | None, "EyeData"]]:
        """Load many preprocessed recordings, one at a time.

        See :meth:`Dataset.iterload`.
        """
        return Dataset.iterload(self, subjects, tasks, on_error)

    def load_all(self, subjects=None, tasks=None, on_error: str = "raise"
                 ) -> dict[str | tuple[str, str | None], "EyeData"]:
        """Load many preprocessed recordings; see :meth:`Dataset.load_all`."""
        return Dataset.load_all(self, subjects, tasks, on_error)

    def quality_report(self, subjects=None, tasks=None, on_error: str = "raise",
                       **kwargs) -> "QualityReports":
        """Quality reports of the preprocessed recordings.

        See :meth:`Dataset.quality_report`.
        """
        return Dataset.quality_report(self, subjects, tasks, on_error, **kwargs)

    def segments(self, event=None, window=None, **kwargs) -> "SegmentedEyeData":
        """Segments of all preprocessed recordings, stacked into one object.

        See :meth:`Dataset.segments`.
        """
        return Dataset.segments(self, event, window, **kwargs)

    def _participant_columns(self, participants) -> dict[str, dict]:
        return Dataset._participant_columns(self, participants)

    # ------------------------------------------------------------------
    # raw and preprocessed together

    def _raw_and_preprocessed(self, subject, task, excluded: bool
                              ) -> tuple["EyeData", Optional["EyeData"], str]:
        """(raw, preprocessed, title) of a recording; the preprocessed
        recording is None if the preprocessing excludes it (only with
        `excluded`)."""
        from ..eyedata import EyeData
        raw = self.raw
        subject, task = raw._subject_ids(subject)[0], raw._task(task)
        which = f"{self._recording_name(subject, task)} of '{self.name}'"
        hit = raw._exclusion(subject, task)
        if hit is not None and not excluded:
            raise ValueError(f"{which} is excluded: {hit[0]} (excluded=True "
                             "shows it anyway)")
        d = raw._load(subject, task, excluded=True)
        title = d.name
        if hit is None:
            return d, self._load_prep(subject, task), title
        title += f" (excluded: {hit[0]})"
        fname = self._file(subject, task)
        if fname is not None and os.path.exists(fname):
            return d, EyeData.from_file(fname), title
        try:
            prep = raw.preprocess(d.copy(new_name=d.name), **self.kwargs)
        except Exclude as e:
            logger.warning(f"{which}: preprocess() excludes it ({e}); only the raw data")
            return d, None, title
        except Exception as e:
            if hit[1] != "error":
                raise
            logger.warning(f"{which}: preprocess() fails ({e}); only the raw data")
            return d, None, title
        return d, prep, title

    @staticmethod
    def _aligned_raw(d: "EyeData", prep: "EyeData") -> "EyeData":
        """The raw recording `d` on the clock of the preprocessed `prep`
        (see :meth:`EyeData.reset_time <pypillometry.EyeData.reset_time>`
        and :meth:`EyeData.remove_intervals
        <pypillometry.EyeData.remove_intervals>`): shifted, or, if gaps were
        closed, interpolated at the times of `prep`."""
        import numpy as np
        from ..eyedata import EyeData
        if not prep.params.get("removed_shifts"):
            zero = prep.params.get("time_zero", 0.0)
            return d.reset_time(zero, inplace=False) if zero else d
        t = prep._recording_time(prep.tx)
        data = {k: np.interp(t, d.tx, d.data[k], left=np.nan, right=np.nan)
                for k in d.data.keys()}
        std = ("left_x", "left_y", "left_pupil", "right_x", "right_y", "right_pupil")
        out = EyeData(time=prep.tx, sampling_rate=prep.fs, name=d.name,
                      fill_time_discontinuities=False,
                      **{k: v for k, v in data.items() if k in std})
        for k, v in data.items():
            if k not in std:
                out[k] = v
        return out

    def view(self, subject, task: Optional[str] = None, excluded: bool = False,
             annotate=True, annotations=True,
             **kwargs) -> Optional[dict[str, "Intervals"]]:
        """Show a preprocessed recording with the raw data in the viewer.

        Opens :func:`pypillometry.view` with the preprocessed recording and
        the raw recording as an overlay (in gray behind the data, labelled
        ``raw``), on the
        clock of the preprocessed recording (also after
        :meth:`~pypillometry.EyeData.reset_time` and
        :meth:`~pypillometry.EyeData.remove_intervals`). If the time axes
        differ (e.g., downsampled or cropped while preprocessing), the raw
        data are interpolated onto that of the preprocessed recording.
        The regions selected in the viewer are stored as annotations (see
        :meth:`annotations`), and the stored ones are shown as marks.

        Parameters
        ----------
        subject : str or int
            subject ID (see :meth:`subjects`)
        task : str, optional
            task (see :attr:`tasks`); can be left out if the dataset has
            only one task (or none)
        excluded : bool
            also show an excluded recording (else an error): preprocessed
            as with the other recordings; if the preprocessing excludes it
            (or fails), only the raw data
        annotate : bool or str
            store the regions selected in the viewer (``S`` key, then
            drag) as annotations (added to those stored already, see
            :meth:`annotations`): True (default) without a label, a str
            with this label (e.g., who annotates), False not
        annotations : bool, str or list
            show the stored annotations as marks, one lane per label
            (``annotations``, ``annotations:<label>``): True (default) all
            labels, False none, or the labels
        **kwargs
            passed on to :func:`pypillometry.view` (e.g., `variables`,
            `eyes`, `marks`); more overlays in `overlay` are added to the
            raw data, `colors` can change the color of the raw data (key
            ``"raw"``)

        Returns
        -------
        dict or None
            the selections made in the viewer (see :func:`pypillometry.view`)

        Examples
        --------
        >>> dsp = ds.preprocessed(cache="prep")  # doctest: +SKIP
        >>> dsp.view("002", variables="pupil")  # doctest: +SKIP
        >>> dsp.view(10, excluded=True)  # doctest: +SKIP
        >>> dsp.view("002", annotate="rater2")  # doctest: +SKIP
        """
        from ..viewer import view
        subject, task = self.raw._subject_ids(subject)[0], self.raw._task(task)
        d, prep, _ = self._raw_and_preprocessed(subject, task, excluded)
        if prep is None:
            return self._view_and_annotate(subject, task, d, annotate, annotations,
                                           view, d, **kwargs)
        d = self._aligned_raw(d, prep)
        d.name = "raw"
        overlay = kwargs.pop("overlay", None)
        others = [] if overlay is None else \
            list(overlay) if isinstance(overlay, (list, tuple)) else [overlay]
        colors = {"raw": RAW_COLOR, **(kwargs.pop("colors", None) or {})}
        behind = kwargs.pop("overlay_behind", None)
        behind = ["raw"] + ([behind] if isinstance(behind, str) else list(behind or []))
        return self._view_and_annotate(subject, task, prep, annotate, annotations,
                                       view, prep, overlay=[d] + others, colors=colors,
                                       overlay_behind=behind, **kwargs)

    def plot(self, subject, task: Optional[str] = None, excluded: bool = False,
             variables=None, eyes=None, **kwargs) -> "Figure":
        """Plot a preprocessed recording with the raw data.

        The preprocessed recording is plotted with
        :meth:`d.plot.plot_timeseries
        <pypillometry.plot.PlotNamespace.plot_timeseries>`, the raw data in gray
        below it (legend ``raw_<eye>``), in the plots of the variables
        that the raw recording has too, on the clock of the preprocessed
        recording (as in :meth:`view`).

        Parameters
        ----------
        subject : str or int
            subject ID (see :meth:`subjects`)
        task : str, optional
            task (see :attr:`tasks`); can be left out if the dataset has
            only one task (or none)
        excluded : bool
            also plot an excluded recording (else an error): preprocessed
            as with the other recordings; if the preprocessing excludes it
            (or fails), only the raw data
        variables, eyes : str or list, optional
            which variables and eyes (see :meth:`d.plot.plot_timeseries
            <pypillometry.plot.PlotNamespace.plot_timeseries>`); default all
        **kwargs
            passed on to :meth:`d.plot.plot_timeseries
            <pypillometry.plot.PlotNamespace.plot_timeseries>` of the preprocessed
            recording (e.g., `plot_range`, `units`, `show_layers`);
            `plot_range` and `units` also for the raw data. Default title:
            the recording (and why it is excluded)

        Returns
        -------
        matplotlib.figure.Figure

        Examples
        --------
        >>> dsp = ds.preprocessed(cache="prep")  # doctest: +SKIP
        >>> fig = dsp.plot("002", variables="pupil", plot_range=(0, 60))  # doctest: +SKIP
        """
        from ..plot._bands import without_band_variables
        d, prep, title = self._raw_and_preprocessed(subject, task, excluded)
        kwargs.setdefault("title", title)
        var_eyes = {} if variables is None else {"variables": variables}
        if eyes is not None:
            var_eyes["eyes"] = eyes
        if prep is None:
            return d.plot.plot_timeseries(**var_eyes, **kwargs)
        fig = prep.plot.plot_timeseries(**var_eyes, **kwargs)
        d = self._aligned_raw(d, prep)
        # the plots of the variables, in the order of plot_timeseries()
        pairs = prep.data.select(eyes or [], variables or [])
        shown_eyes = list(dict.fromkeys(e for e, _ in pairs))
        shown = list(dict.fromkeys(v for _, v in pairs))
        if kwargs.get("show_bands", True):
            shown = without_band_variables(shown)
        raw_kwargs = {k: kwargs[k] for k in ("plot_range", "units") if k in kwargs}
        for var, ax in zip(shown, fig.axes):
            raw_eyes = [e for e in shown_eyes if f"{e}_{var}" in d.data]
            if not raw_eyes:
                continue
            xlabel = ax.get_xlabel()
            d.plot.plot_timeseries(variables=var, eyes=raw_eyes, axes=[ax], label="raw",
                              style=RAW_STYLE, show_onsets="none", show_bands=False,
                              shade_masked=False, **raw_kwargs)
            ax.set_xlabel(xlabel)
        return fig

    def convert(self, out_dir: str, subjects=None, tasks=None, overwrite: bool = False,
                on_error: str = "raise") -> list[str]:
        """Write the preprocessed recordings as pypillometry files.

        See :meth:`Dataset.convert`; with a cache folder, the files are
        already there.
        """
        return Dataset.convert(self, out_dir, subjects, tasks, overwrite, on_error)

    def exclude(self, items, reason: str = "") -> Self:
        """The preprocessed dataset without some subjects or recordings.

        See :meth:`Dataset.exclude`; nothing is preprocessed again.
        """
        out = copy.copy(self)
        out.raw = self.raw.exclude(items, reason)
        return out

    def select(self, subjects=None, tasks=None) -> Self:
        """The preprocessed dataset with only some subjects and/or tasks.

        See :meth:`Dataset.select`; nothing is preprocessed again.
        """
        out = copy.copy(self)
        out.raw = self.raw.select(subjects, tasks)
        return out

    def preprocessed(self, *args, **kwargs) -> NoReturn:
        raise TypeError("This dataset is already preprocessed; call preprocessed() "
                        "on the raw dataset (with other arguments or overwrite=True)")

    # ------------------------------------------------------------------
    # tables, files, description (as the raw dataset)

    def table(self, name: str) -> "pd.DataFrame":
        """A table of the study; see :meth:`Dataset.table`."""
        return self.raw.table(name)

    def participants(self) -> "pd.DataFrame":
        """The participants; see :meth:`Dataset.participants`."""
        return self.raw.participants()

    def trials(self, task: Optional[str] = None, subject=None) -> "pd.DataFrame":
        """The behaviour of each trial; see :meth:`Dataset.trials`."""
        return self.raw.trials(task, subject)

    def files(self, pattern: Optional[str] = None) -> "pd.DataFrame":
        """The files of the dataset; see :meth:`Dataset.files`."""
        return self.raw.files(pattern)

    def fetch(self, path: str, progressbar: Optional[bool] = None) -> str:
        """A file of the dataset; see :meth:`Dataset.fetch`."""
        return self.raw.fetch(path, progressbar)

    def download(self, subjects=None, tasks=None, tables: bool = True,
                 n_jobs: int = 4, overwrite: bool = False) -> list[str]:
        """Download (and convert) the recordings; see :meth:`Dataset.download`."""
        return self.raw.download(subjects, tasks, tables, n_jobs, overwrite)

    def cite(self) -> str:
        return self.raw.cite()

    def info(self) -> dict[str, Any]:
        """A summary; see :meth:`Dataset.info` (plus ``cache`` and ``kwargs``)."""
        return {**self.raw.info(), "cache": self.cache, "kwargs": dict(self.kwargs)}

    def _repr_html_(self) -> str:
        """HTML display in notebooks."""
        from ..templates import render
        ctx = self.raw._html_context()
        ctx["class_name"] = f"Preprocessed {ctx['class_name']}"
        ctx["badges"] = ctx["badges"] + ["preprocessed"]
        ctx["overview"].insert(1, ("Preprocessing", [
            ("arguments", _describe(self.kwargs)),
            ("cache", self.cache or "none (preprocessed at each load)")]))
        return render("dataset_repr.html", **ctx)

    def __repr__(self) -> str:
        lines = repr(self.raw).split("\n")
        lines[0] = "Preprocessed " + lines[0]
        lines.insert(1, f"  preprocess: {_describe(self.kwargs)}")
        lines.insert(2, f"  cache:      {self.cache or 'none (preprocessed at each load)'}")
        return "\n".join(lines)
