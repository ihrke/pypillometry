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
from typing import TYPE_CHECKING, Any, Iterator, NoReturn, Optional, Self, overload

from loguru import logger

from .. import __version__
from . import _fixes
from ._annotations import AnnotationsMixin
from ._base import Dataset, Exclude

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    import pandas as pd
    from matplotlib.figure import Figure

    from ..eyedata import EyeData
    from ..intervals import Intervals
    from ..quality import QualityReports
    from ..segmented import SegmentedEyeData

SETTINGS_FILE = "settings.json"
EXCLUSIONS_FILE = "exclusions.csv"
INFO_FILE = "preprocess_info.json"
CHECKPOINT_DIR = "checkpoints"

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


def _preprocess_one(ds, subject, task, kwargs, fname, options=None):
    """Load and preprocess one recording; write it to `fname` (if given),
    the checkpoints as in `options` (see :class:`_fixes.Options`).

    Returns ``(d, None, info)`` or ``(None, (reason, source), None)``
    if :meth:`Dataset.preprocess` (source ``"preprocess"``) or a fix
    (``"fix"``) excluded it; `info` is ``d.info["preprocess"]`` (see
    :func:`_info_of`).
    """
    from ..eyedata import EyeData
    d = ds.load(subject, task)
    try:
        d = _fixes.with_options(ds.preprocess, options or _fixes.Options(), d, **kwargs)
    except Exclude as e:
        source = getattr(e, "_pp_source", "preprocess")
        return None, (str(e) or f"excluded by {'a fix' if source == 'fix' else 'preprocess()'}",
                      source), None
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

    `shared` is ``(dataset, kwargs, skip, options)`` (the same for all
    recordings), `job` is ``(subject, task, fname)``."""
    ds, kwargs, skip, options = shared
    subject, task, fname = job
    try:
        _, hit, info = _preprocess_one(ds, subject, task, kwargs, fname, options)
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
    checkpoints : True, tuple or None
        the checkpoints stored while preprocessing (see
        :meth:`Dataset.preprocessed`)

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
    checkpoints: Any

    def __init__(self, dataset: Dataset, cache: Optional[str] = None,
                 overwrite: bool = False, n_jobs: int = 1, on_error: str = "raise",
                 checkpoints=None, **kwargs):
        if type(dataset).preprocess is Dataset.preprocess:
            raise NotImplementedError(f"'{dataset.name}' has no preprocessing: "
                                      "implement its preprocess() method")
        if on_error not in ("raise", "skip"):
            raise ValueError(f"on_error must be 'raise' or 'skip', not '{on_error}'")
        if dataset._trial_fixes:
            raise ValueError("preprocessed() inside try_fix(): put the fix into the "
                             "dataset class first (see pp.datasets.fix)")
        if checkpoints is False or checkpoints is None:
            checkpoints = None
        elif cache is None:
            raise ValueError("checkpoints= needs a cache folder (cache=)")
        elif checkpoints is not True:
            names = [checkpoints] if isinstance(checkpoints, str) else list(checkpoints)
            checkpoints = tuple(_fixes.check_name(n) for n in names)
            if _fixes.RAW in checkpoints:
                raise ValueError(f"checkpoints: '{_fixes.RAW}' is the raw recording "
                                 "(not stored)")
        self.checkpoints = checkpoints
        subjects = {s for s, _, _ in dataset._recording_index}
        unknown = sorted({s for s, _, _ in dataset._class_fixes()} - subjects)
        if unknown:
            logger.warning(f"Fixes of '{dataset.name}' for unknown subjects: "
                           f"{', '.join(unknown)} (see subjects())")
        self.kwargs = dict(kwargs)
        self.cache = os.path.abspath(cache) if cache is not None else None
        self.raw = dataset
        self.raw = self._run(dataset, overwrite, n_jobs, on_error == "skip")
        if self._preprocessed_now and self.cache is not None and len(self._read_lines()):
            self.check_lines()      # says how many are off

    # ------------------------------------------------------------------
    # preprocessing and the cache folder

    def _file(self, subject, task) -> Optional[str]:
        if self.cache is None:
            return None
        return os.path.join(self._folder, self.raw._recording_name(subject, task) + ".pypil")

    @property
    def _folder(self) -> str:
        """The cache folder (only used when there is one)."""
        if self.cache is None:
            raise RuntimeError("no cache folder")
        return self.cache

    def _cached_file(self, subject, task) -> str:
        """The preprocessed file of a recording in the cache folder."""
        return os.path.join(self._folder, self.raw._recording_name(subject, task) + ".pypil")

    def _options(self) -> _fixes.Options:
        """Where to store the checkpoints while preprocessing."""
        folder = None if self.cache is None else os.path.join(self._folder, CHECKPOINT_DIR)
        return _fixes.Options(folder=folder, names=self.checkpoints)

    def _checkpoint_file(self, subject, task, name: str) -> Optional[str]:
        if self.cache is None:
            return None
        return os.path.join(self._folder, CHECKPOINT_DIR, name,
                            self.raw._recording_name(subject, task) + ".pypil")

    def _stored_checkpoints_of(self, subject, task) -> list[str]:
        """The names of the checkpoints stored for a recording."""
        if self.cache is None:
            return []
        return [os.path.basename(os.path.dirname(f))
                for f in self._checkpoint_files(self.raw, [(subject, task)])
                if f.endswith(".pypil")]

    def _checkpoint_files(self, dataset: Dataset, keys) -> list[str]:
        """The checkpoint files of the recordings `keys` that exist."""
        folder = os.path.join(self._folder, CHECKPOINT_DIR)
        if not os.path.isdir(folder):
            return []
        out = []
        for name in sorted(os.listdir(folder)):
            for s, t in keys:
                for ext in (".pypil", ".pypil.part"):
                    fname = os.path.join(folder, name, dataset._recording_name(s, t) + ext)
                    if os.path.exists(fname):
                        out.append(fname)
        return out

    def _trying(self, subject, task) -> bool:
        """True if a fix of the recording is tried (see :meth:`try_fix`)."""
        return any(s == subject and t in (task, None)
                   for s, t, _ in self.raw._trial_fixes)

    def _read_exclusions(self) -> dict[tuple[str, str | None], tuple[str, str]]:
        import pandas as pd
        fname = os.path.join(self._folder, EXCLUSIONS_FILE)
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
            os.path.join(self._folder, EXCLUSIONS_FILE), index=False)

    def _read_info(self) -> dict[tuple[str, str | None], dict[str, Any]]:
        fname = os.path.join(self._folder, INFO_FILE)
        if not os.path.exists(fname):
            return {}
        with open(fname) as f:
            rows = json.load(f)
        return {(r["subject"], r.get("task")): r["info"] for r in rows}

    def _write_info(self, info: dict) -> None:
        rows = [{"subject": s, "task": t, "info": i} for (s, t), i in info.items()]
        fname = os.path.join(self._folder, INFO_FILE)
        with open(fname + ".part", "w") as f:
            json.dump(rows, f, indent=1)
        os.replace(fname + ".part", fname)

    def _forget(self, dataset: Dataset, keys: list) -> None:
        """Delete what the cache folder has of the recordings `keys` (for
        ``overwrite=True``): their files and checkpoints, their rows in the
        exclusions and the info; the rest of the folder is kept."""
        n = 0
        for s, t in keys:
            fname = self._cached_file(s, t)
            for f in (fname, fname + ".part"):
                if os.path.exists(f):
                    os.remove(f)
                    n += f == fname
        n_cp = self._remove_files(self._checkpoint_files(dataset, keys))
        keys = set(keys)
        excl = self._read_exclusions()
        if keys & set(excl):
            self._write_exclusions({k: v for k, v in excl.items() if k not in keys})
        info = self._read_info()
        if keys & set(info):
            self._write_info({k: v for k, v in info.items() if k not in keys})
        if n or n_cp:
            logger.info(f"Deleted {n} preprocessed recordings"
                        + (f" and {n_cp} checkpoint files" if n_cp else "")
                        + f" in {self.cache} (overwrite=True)")

    def _write_settings(self, dataset: Dataset) -> None:
        with open(os.path.join(self._folder, SETTINGS_FILE), "w") as f:
            json.dump({"dataset": dataset.name, "kwargs": _settings(self.kwargs),
                       "pypillometry": __version__}, f, indent=2)

    def _remove_files(self, fnames: list[str]) -> int:
        """Delete checkpoint files (and checkpoint folders left empty); the
        number of .pypil files deleted."""
        for fname in fnames:
            os.remove(fname)
        folder = os.path.join(self._folder, CHECKPOINT_DIR)
        for name in sorted({os.path.dirname(f) for f in fnames}):
            if not os.listdir(name):
                os.rmdir(name)
        if os.path.isdir(folder) and not os.listdir(folder):
            os.rmdir(folder)
        return sum(f.endswith(".pypil") for f in fnames)

    def _check_cache(self, dataset: Dataset, todo: list, overwrite: bool):
        """Use the cache folder: (exclusions there (all), keys still to do)."""
        os.makedirs(self._folder, exist_ok=True)
        if overwrite:
            self._forget(dataset, todo)
            # all recordings selected: the folder is made with these arguments
            if all(dataset._is_selected(s, t) for s, t, _ in dataset._recording_index):
                self._write_settings(dataset)
        cached_excl = self._read_exclusions()
        settings_file = os.path.join(self._folder, SETTINGS_FILE)
        settings = None
        if os.path.exists(settings_file):
            with open(settings_file) as f:
                settings = json.load(f)
        has_data = bool(cached_excl) or any(
            os.path.exists(self._cached_file(s, t)) for s, t, _ in dataset._recording_index)
        n_files = sum(os.path.exists(self._cached_file(s, t)) for s, t in todo)
        n_excl = sum(k in cached_excl for k in todo)
        remaining = [k for k in todo
                     if k not in cached_excl and not os.path.exists(self._cached_file(*k))]
        if has_data:
            now = _settings(self.kwargs)
            if settings is None or settings.get("kwargs") != now:
                made = ("unknown arguments" if settings is None
                        else _describe(settings.get("kwargs", {})))
                if n_files or n_excl:
                    msg = (f"Using {n_files} preprocessed recordings and {n_excl} "
                           f"exclusions in {self.cache}: they were made with {made}; "
                           f"the arguments given now ({_describe(self.kwargs)}) do "
                           "not apply to them. Use overwrite=True (or a new folder) "
                           "to preprocess again.")
                else:
                    msg = (f"The other recordings in {self.cache} were made with "
                           f"{made}, not with the arguments given now "
                           f"({_describe(self.kwargs)}).")
                if remaining:
                    msg += (f" {len(remaining)} recordings are preprocessed now with "
                            "the arguments given now, so the folder mixes settings.")
                logger.warning(msg)
            else:
                logger.info(f"Using {n_files} preprocessed recordings and {n_excl} "
                            f"exclusions in {self.cache}; preprocessing "
                            f"{len(remaining)} recordings")
        if settings is None:
            self._write_settings(dataset)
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
            # checkpoints of the recordings preprocessed now (e.g. of an
            # interrupted run): not stale ones
            self._remove_files(self._checkpoint_files(dataset, remaining))
        self._preprocessed_now = bool(remaining)
        new, new_info = {}, {}
        try:
            shared = (dataset, self.kwargs, skip, self._options())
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
                    os.path.join(self._folder, EXCLUSIONS_FILE))):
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

    @overload
    def _subject_ids(self, subjects: None) -> None: ...
    @overload
    def _subject_ids(self, subjects: Any) -> list[str]: ...

    def _subject_ids(self, subjects) -> Optional[list[str]]:
        return self.raw._subject_ids(subjects)

    def load(self, subject, task: Optional[str] = None,
             annotations=False, checkpoint: Optional[str] = None) -> "EyeData":
        """Load one preprocessed recording.

        From the cache folder if it is there, else the raw recording is
        loaded and preprocessed (see :meth:`Dataset.preprocess`). With
        `checkpoint`, the recording at that checkpoint of the preprocessing
        (see :meth:`Dataset.checkpoint`), as stored in the cache folder.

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
        checkpoint : str, optional
            the recording at this checkpoint, before the fix there (if any;
            see :func:`~pypillometry.datasets.fix`), e.g. to develop a fix:
            read from ``<cache>/checkpoints/``, where
            :meth:`Dataset.preprocessed` stores it (`checkpoints`); an
            error if it is not stored there (``preprocess()`` is not run).
            ``"raw"`` (or ``"start"``): the raw recording; ``"end"``: the result of
            ``preprocess()`` before the fix at ``"end"`` (stored only if
            named in `checkpoints`)

        Returns
        -------
        EyeData
            ``d.info["preprocess_args"]`` holds the arguments of the
            preprocessing
        """
        raw = self.raw
        subject, task = raw._subject_ids(subject)[0], raw._task(task)
        d = (self._load_prep(subject, task) if checkpoint is None
             else self._load_checkpoint(subject, task, checkpoint))
        return self._mask_annotated(subject, task, d, annotations)

    def _load_checkpoint(self, subject: str, task: Optional[str], name: str,
                         excluded: bool = False) -> "EyeData":
        """The recording at the checkpoint `name` (before its fix), from the
        cache folder; never preprocessed (an error if it is not stored)."""
        from ..eyedata import EyeData
        raw = self.raw
        name = _fixes.check_name(name)
        raw._recording_files(subject, task, excluded)
        if name == _fixes.RAW:
            return raw._load(subject, task, excluded=True)
        which = f"{self._recording_name(subject, task)} of '{self.name}'"
        if self._trying(subject, task):
            raise ValueError(f"checkpoint='{name}' inside try_fix(): the checkpoints "
                             f"stored for {which} do not have the fix that is tried")
        fname = self._checkpoint_file(subject, task, name)
        if fname is None or not os.path.exists(fname):
            stored = self._stored_checkpoints_of(subject, task)
            raise ValueError(
                f"No checkpoint '{name}' stored for {which} ("
                + (f"stored: {', '.join(stored)}" if stored else "none stored")
                + "); checkpoints are stored by preprocessed(cache=..., "
                "checkpoints=...)")
        return EyeData.from_file(fname)

    def _load_prep(self, subject: str, task: Optional[str]) -> "EyeData":
        """:meth:`load` with the subject ID and task."""
        from ..eyedata import EyeData
        raw = self.raw
        raw._recording_files(subject, task)     # error if excluded or unknown
        fname = self._file(subject, task)
        if self._trying(subject, task):         # not from/to the cache
            d, hit, _ = _preprocess_one(raw, subject, task, self.kwargs, None)
        elif fname is not None and os.path.exists(fname):
            return EyeData.from_file(fname)
        else:
            d, hit, _ = _preprocess_one(raw, subject, task, self.kwargs, fname,
                                        self._options())
        if hit is not None:
            raise ValueError(f"{self._recording_name(subject, task)} of '{self.name}' "
                             f"is excluded: {hit[0]}")
        return d

    @property
    def _annotations_path(self) -> str:
        return self.raw._annotations_path

    def _annotation_key(self, subject, task) -> tuple[str, Optional[str]]:
        return self.raw._annotation_key(subject, task)

    def _recording_of(self, d: "EyeData", task=None) -> tuple[str, Optional[str]]:
        return self.raw._recording_of(d, task)

    def _annotation_clock(self, subject: str, task: Optional[str]) -> "EyeData":
        """The preprocessed recording (also an excluded one; only the raw
        one if the preprocessing excludes it or fails). The raw recording is
        loaded only for an excluded recording."""
        if self.raw._exclusion(subject, task) is None:
            return self._load_prep(subject, task)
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
        if fname is not None and os.path.exists(fname) and not self._trying(subject, task):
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

    def _shown_checkpoint(self, subject, task, name: str, excluded: bool) -> "EyeData":
        """The recording at the checkpoint `name` for :meth:`view` and
        :meth:`plot` (named after it)."""
        d = self._load_checkpoint(subject, task, name, excluded)
        d.name = f"{self._recording_name(subject, task)} (checkpoint '{name}')"
        return d

    @staticmethod
    def _aligned_raw(d: "EyeData", prep: "EyeData") -> "EyeData":
        """The raw recording `d` on the clock of
        the preprocessed `prep` (see :meth:`EyeData.reset_time
        <pypillometry.EyeData.reset_time>` and :meth:`EyeData.remove_intervals
        <pypillometry.EyeData.remove_intervals>`): shifted, or, if gaps were
        closed, interpolated at the times of `prep`."""
        import numpy as np
        from ..eyedata import EyeData
        if not prep.params.get("removed_shifts") and not d.params.get("removed_shifts"):
            zero = prep.params.get("time_zero", 0.0) - d.params.get("time_zero", 0.0)
            return d.reset_time(zero, inplace=False) if zero else d
        t = prep._recording_time(prep.tx)
        td = d._recording_time(d.tx)
        data = {k: np.interp(t, td, d.data[k], left=np.nan, right=np.nan)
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
             annotate=True, annotations=True, checkpoint: Optional[str] = None,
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
        :meth:`annotations`), and the stored ones are shown too; notes can be
        added and annotations deleted as in :meth:`Dataset.view`.

        Reference lines (what the pupil should look like) are drawn with the
        ``I`` key, as in :meth:`Dataset.view`. The stored ones that the
        recording deviates from (see :meth:`check_lines`) are pink in the
        middle and are the marks ``lines off``: the view starts at the
        first one, ``N`` and ``P`` jump between them.

        Parameters
        ----------
        subject : str, int or EyeData
            subject ID (see :meth:`subjects`), or a recording loaded from
            this dataset and changed since (e.g., a checkpoint preprocessed
            with other parameters): it is shown instead of the stored one,
            with the raw data and the annotations of its recording (found
            with ``d.info``)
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
            with this label (e.g., who annotates), False not (the stored
            annotations can then not be changed either)
        annotations : bool, str or list
            show the stored annotations, also as marks with one lane per label
            (``annotations``, ``annotations:<label>``): True (default) all
            labels, False none, or the labels
        checkpoint : str, optional
            only the recording at this checkpoint of the preprocessing, as
            stored in the cache folder (see :meth:`load`), without the
            preprocessed recording or the raw data; the annotations are
            shown and stored on its clock
        **kwargs
            passed on to :func:`pypillometry.view` (e.g., `variables`,
            `eyes`, `marks`); more overlays in `overlay` are added to the
            raw data, `colors` can change the color of the raw data (key
            ``"raw"``), `line_check` gives the arguments of the comparison
            with the reference lines (e.g. ``dict(threshold=3)``)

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
        >>> dsp.view("002", checkpoint="blinks")  # doctest: +SKIP
        >>> d = dsp.load("002", checkpoint="blinks")  # doctest: +SKIP
        >>> dsp.view(d.pupil.blinks_interpolate(margin=(40, 40)))  # doctest: +SKIP
        """
        from ..eyedata import EyeData
        from ..viewer import view
        given = subject if isinstance(subject, EyeData) else None
        if given is not None:
            if checkpoint is not None:
                raise ValueError("checkpoint= is for a subject ID, not for a recording")
            subject, task = self._recording_of(given, task)
        else:
            subject, task = self.raw._subject_ids(subject)[0], self.raw._task(task)
        if checkpoint is not None:
            kwargs.setdefault("line_check", False)
            d = self._shown_checkpoint(subject, task, checkpoint, excluded)
            return self._view_and_annotate(subject, task, d, annotate, annotations,
                                           view, d, **kwargs)
        if given is not None:
            d, prep = self.raw._load(subject, task, excluded=True), given
        else:
            d, prep, _ = self._raw_and_preprocessed(subject, task, excluded)
        if prep is None:
            kwargs.setdefault("line_check", False)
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
             variables=None, eyes=None, checkpoint: Optional[str] = None,
             **kwargs) -> "Figure":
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
        checkpoint : str, optional
            only the recording at this checkpoint of the preprocessing, as
            stored in the cache folder (see :meth:`load`), without the
            preprocessed recording or the raw data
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
        subject, task = self.raw._subject_ids(subject)[0], self.raw._task(task)
        var_eyes = {} if variables is None else {"variables": variables}
        if eyes is not None:
            var_eyes["eyes"] = eyes
        if checkpoint is not None:
            d = self._shown_checkpoint(subject, task, checkpoint, excluded)
            kwargs.setdefault("title", d.name)
            return d.plot.plot_timeseries(**var_eyes, **kwargs)
        d, prep, title = self._raw_and_preprocessed(subject, task, excluded)
        kwargs.setdefault("title", title)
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
    # fixes and checkpoints

    def fixes(self) -> "pd.DataFrame":
        """The fixes of single recordings; see :meth:`Dataset.fixes`."""
        return self.raw.fixes()

    def try_fix(self, subject, fn, task: Optional[str] = None, at: str = "end"
                ) -> "AbstractContextManager[Dataset]":
        """Try a fix before putting it into the dataset class.

        See :meth:`Dataset.try_fix`; inside ``with dsp.try_fix(...)``,
        :meth:`load`, :meth:`view` and :meth:`plot` preprocess the recording
        again with `fn` (not stored in the cache).
        """
        return self.raw.try_fix(subject, fn, task=task, at=at)

    def stored_checkpoints(self) -> "pd.DataFrame":
        """The checkpoints stored in the cache folder (see
        :meth:`Dataset.preprocessed`, `checkpoints`).

        Returns
        -------
        pandas.DataFrame
            ``checkpoint``, ``recordings`` (number of files) and ``size``
            (bytes)
        """
        import pandas as pd
        rows = []
        folder = None if self.cache is None else os.path.join(self._folder, CHECKPOINT_DIR)
        if folder is not None and os.path.isdir(folder):
            for name in sorted(os.listdir(folder)):
                files = [os.path.join(folder, name, f)
                         for f in os.listdir(os.path.join(folder, name))
                         if f.endswith(".pypil")]
                rows.append({"checkpoint": name, "recordings": len(files),
                             "size": sum(os.path.getsize(f) for f in files)})
        return pd.DataFrame(rows, columns=["checkpoint", "recordings", "size"])

    def remove_checkpoints(self, names=None) -> int:
        """Delete the checkpoints stored in the cache folder (e.g., when the
        preprocessing is final); the preprocessed recordings stay.

        Parameters
        ----------
        names : str or list, optional
            only these checkpoints (default: all)

        Returns
        -------
        int
            the number of files deleted
        """
        if self.cache is None:
            return 0
        folder = os.path.join(self._folder, CHECKPOINT_DIR)
        if not os.path.isdir(folder):
            return 0
        names = sorted(os.listdir(folder)) if names is None else \
            [names] if isinstance(names, str) else list(names)
        fnames = [os.path.join(folder, n, f) for n in names
                  if os.path.isdir(os.path.join(folder, n))
                  for f in os.listdir(os.path.join(folder, n))]
        n = self._remove_files(fnames)
        for name in names:
            sub = os.path.join(folder, name)
            if os.path.isdir(sub) and not os.listdir(sub):
                os.rmdir(sub)
        if os.path.isdir(folder) and not os.listdir(folder):
            os.rmdir(folder)
        logger.info(f"Deleted {n} checkpoint files in {folder}")
        return n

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
