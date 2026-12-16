"""
The shared machinery of the datasets: :class:`Dataset`.

Each dataset is a subclass that describes the study (citation, tracker,
tasks), says which files are recordings and tables, and reads one recording
into an :class:`~pypillometry.EyeData` object. Listing, downloading (with
:mod:`pooch`: cached, checked against the checksums in the manifest),
loading and converting are the same for all datasets. A dataset is either
remote (on OSF or figshare, downloaded when needed) or local (a folder).
Recordings are kept as pypillometry files (``.pypil``), which load much
faster than the raw files: always for a remote dataset (the raw files are
deleted after the conversion), with a `cache` folder for a local one.
"""

import contextlib
import copy
import inspect
import os
import re
from functools import cached_property
from typing import TYPE_CHECKING, Any, Generator, Iterator, Optional, Self, overload

import numpy as np
from loguru import logger

from ..convenience import _user_cache_dir
from ._annotation_files import ANNOTATIONS_FILE
from ._annotations import AnnotationsMixin
from . import _fixes
from ._manifest import (MANIFEST_DIR, auth_headers, is_local, is_rclone,
                        local_folder, make_manifest,
                        manifest_source, rclone_fetch, read_manifest,
                        resolve_token)

if TYPE_CHECKING:
    import pandas as pd

    from ..eyedata import EyeData
    from ..intervals import Intervals
    from ..quality import QualityReports
    from ..segmented import SegmentedEyeData
    from ._preprocessed import PreprocessedDataset

DATA_DIR_ENV = "PYPILLOMETRY_DATA_DIR"

#: name of the cached file list of a remote dataset without a shipped manifest
CACHED_MANIFEST = ".pypillometry_manifest.tsv"


def default_cache_dir(name: str) -> str:
    """Where the remote dataset `name` is stored by default.

    ``$PYPILLOMETRY_DATA_DIR/<name>`` if the environment variable is set,
    else ``$XDG_CACHE_HOME/pypillometry/datasets/<name>``
    (``~/.cache/pypillometry/datasets/<name>``).
    """
    root = os.environ.get(DATA_DIR_ENV) or os.path.join(_user_cache_dir(), "datasets")
    return os.path.join(root, name)


def _as_list(x) -> Optional[list[str]]:
    """None, one value or several values -> None or a list of str."""
    if x is None:
        return None
    if isinstance(x, (str, int)):
        return [str(x)]
    return [str(v) for v in x]


_FIELDS = ("subject", "task")


def _to_regex(pattern: str) -> str:
    """A path pattern as a regular expression.

    A pattern with a named group (``(?P<``) is a regular expression already.
    Otherwise it is a template: ``{subject}`` and ``{task}`` stand for a
    part of a file or folder name (as short as possible, i.e. the first
    match from the left; a field that appears again must have the same
    value), ``*`` for any characters within a file or folder name; the rest
    is literal.
    """
    if "(?P<" in pattern:
        return pattern
    out, seen = [], set()
    for part in re.split(r"(\{[^{}]*\}|\*)", pattern):
        if part == "*":
            out.append(r"[^/]*")
        elif part.startswith("{") and part.endswith("}"):
            field = part[1:-1]
            if field not in _FIELDS:
                raise ValueError(f"Unknown field {part} in the pattern '{pattern}'; "
                                 "use {subject} and {task}")
            out.append(f"(?P={field})" if field in seen else f"(?P<{field}>[^/]+?)")
            seen.add(field)
        else:
            out.append(re.escape(part))
    return "".join(out)


def _sort_key(s) -> tuple[int, int, str]:
    """Numbers sort numerically ("2" before "10"); None first."""
    if s is None:
        return (-1, 0, "")
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


def _size_str(nbytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1000 or unit == "GB":
            return f"{nbytes:.0f} {unit}" if unit == "B" else f"{nbytes:.1f} {unit}"
        nbytes /= 1000
    return ""


def _read_table(fname: str, read: dict) -> "pd.DataFrame":
    """A CSV/TSV (or Excel, by extension) file as a DataFrame."""
    import pandas as pd
    if fname.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(fname, **read)
    return pd.read_csv(fname, **read)


def _subject_ids(col, digits: Optional[int]):
    """Subject IDs as strings (zero-padded to `digits`)."""
    col = col.astype(str)
    return col.str.zfill(digits) if digits else col


def _is_missing(x) -> bool:
    """None, NaN or an empty string (a missing value of a metadata column)."""
    return x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)) \
        or (isinstance(x, str) and x in ("", "nan", "None"))


def _with_columns(seg, cols: dict, people: dict, rec: str):
    """`seg` with the metadata columns `cols` (subject, task: replaced if the
    epochs have them with the same or missing values) and `people`
    (participant columns, must be new) in front."""
    from ..epochs import Epochs
    ep = seg.epochs
    meta = dict(ep.meta)
    for k, v in cols.items():
        if k in meta:
            if any(str(x) != str(v) for x in meta[k] if not _is_missing(x)):
                raise ValueError(f"the epochs of {rec} already have a column {k!r} with "
                                 f"other values than {v!r}")
            del meta[k]
    for k in people:
        if k in meta:
            raise ValueError(f"the epochs of {rec} already have a column {k!r} "
                             f"(also a column of the participants)")
    n = len(ep)
    meta = {**{k: np.full(n, v) for k, v in {**cols, **people}.items()}, **meta}
    new = seg._copy()
    new.epochs = Epochs(ep.onsets, ep.window, labels=ep.labels, meta=meta, label=ep.label)
    return new


class Exclude(Exception):
    """Exclude a recording while preprocessing it.

    Raised in :meth:`Dataset.preprocess` with the reason, e.g.
    ``raise Exclude("missing data > 50%")``; the recording is then left out
    of the preprocessed dataset (see :meth:`Dataset.preprocessed`).
    """


class Dataset(AnnotationsMixin):
    """A study with many recordings: download, load and convert them.

    All datasets have the same methods:

    - :meth:`subjects`, :attr:`tasks`, :meth:`recordings`: what is in it
    - :meth:`participants`, :meth:`table`, :meth:`trials`: tables of the study
      (demographics, questionnaires, behaviour, ...)
    - :meth:`load` one recording, :meth:`iterload` or :meth:`load_all` many,
      as :class:`~pypillometry.EyeData`, raw (not preprocessed)
    - :meth:`exclude`, :meth:`select`, :meth:`excluded`: leave out
      subjects or recordings (with a reason)
    - :meth:`preprocess`: suggested preprocessing of one recording, if the
      dataset has one; :meth:`preprocessed`: the dataset with all recordings
      preprocessed (and cached); fixes of single recordings at checkpoints
      of the preprocessing (:func:`~pypillometry.datasets.fix`,
      :meth:`checkpoint`, :meth:`fixes`, :meth:`try_fix`)
    - :meth:`view`: look at a recording; the regions selected there are
      kept on disk, with a label if given (:meth:`annotations`)
    - :meth:`download`: download and convert the recordings,
      :meth:`convert`: write pypillometry files
    - :meth:`cite`, :meth:`info`

    The datasets that come with pypillometry are listed by
    :func:`~pypillometry.datasets.list_datasets`. For your own study, write
    a small subclass: a pattern for the recordings and a method that reads
    one::

        class MyStudy(pp.Dataset):
            path = "/data/mystudy"
            pattern = "sub-{subject}/{task}.edf"

            def read(self, fname):
                return pp.EyeData.from_eyelink(fname)

        ds = MyStudy()

    A dataset is **local** (`source` is None or ``"local:[<folder>]"``: the
    files are in the folder `path`, read in place) or **remote** (`source` is ``"osf:<project>"``,
    ``"figshare:<item>"`` or ``"rclone:<remote>:<folder>"``: the files are
    downloaded into `path` when they are first needed, and checked against
    their checksums). The list of the
    remote files (manifest) comes with pypillometry for its datasets
    (``pypillometry/datasets/manifests/<name>.tsv``); otherwise it is
    fetched from the repository once and cached in `path` (see
    :meth:`refresh`).

    **Private data.** A private OSF project or figshare item (e.g., data
    that are not published yet) is read with a personal token: give the
    `source` and the `token` when creating the dataset, e.g.
    ``MyStudy(source="osf:abcde", token=...)``, or keep the token in a
    file and set the attribute `token_file` (in the class, so that
    ``MyStudy()`` needs no argument), or set the environment variable
    ``PYPILLOMETRY_OSF_TOKEN`` or ``PYPILLOMETRY_FIGSHARE_TOKEN``. The
    token is used for listing and downloading the files and is not written
    anywhere (keep it out of your code).
    Without a version (``"figshare:<item>"``), a figshare item is listed as
    it is in your account, including changes that are not published.

    **Local source.** ``source="local:<folder>"`` makes any dataset local,
    also one whose class has a remote source (e.g. a copy of the files on a
    lab drive): the files are in `<folder>`, or in `path` relative to it
    (an absolute `path` is used as it is; the attribute `path` of the class
    is then not used). ``source="local:"`` is a local dataset with the
    files in `path`, as with ``source=None``.

    **rclone.** Data on other storage, e.g. MS Teams (SharePoint) or
    OneDrive, are read with `rclone <https://rclone.org>`_: configure a
    remote once (``rclone config``, which also does the login) and give a
    folder on it as source, e.g. ``"rclone:teams:General/data"`` (remote
    ``teams``). There is no token: rclone keeps the login (after it
    expires: ``rclone config reconnect teams:``), so everyone needs access
    to the data and a remote of the same name. Files are listed with
    ``rclone lsjson`` and downloaded with ``rclone copyto``, which checks
    them against the checksum of the storage.

    **Two readers.** :meth:`read` (or :meth:`read_recording`) reads the raw
    files of a recording. When a recording is read from its raw files for
    the first time, it is written as a pypillometry file (``.pypil``) into
    the folder `cache`, and from then on loaded from there (much faster).
    For a remote dataset, this is ``<path>/pypil`` and the raw files are
    deleted after the conversion (unless `keep_raw`); the dataset then
    needs only the pypillometry files and downloads the raw files again
    only on ``download(overwrite=True)`` (or ``convert(overwrite=True)``).
    For a local dataset, there is no cache unless `cache` is given (the
    raw files are never deleted); :meth:`convert` fills it at once.
    Recordings that are a single ``.pypil`` file are not converted, nor are
    those of a dataset with ``cache_recordings = False``. The pypillometry
    files are used as they are: after a change of :meth:`read` (or of the
    raw files of a local dataset), convert them again with
    ``overwrite=True``.

    Parameters
    ----------
    path : str, optional
        local dataset: the folder with the files (required, here or as the
        attribute `path`, unless `source` is ``"local:<folder>"``; then
        relative to `<folder>`); remote dataset: the folder for the downloaded
        files (they keep their paths in the repository), default
        ``$PYPILLOMETRY_DATA_DIR/<name>`` or
        ``~/.cache/pypillometry/datasets/<name>`` (see
        :func:`~pypillometry.datasets.default_cache_dir`)
    cache : str, optional
        folder for the recordings as pypillometry files (created when
        needed); default ``<path>/pypil`` for a remote dataset, none for a
        local one
    keep_raw : bool, optional
        remote dataset: keep the raw files after converting a recording
        (default: delete them); no effect on a local dataset
    source : str, optional
        ``"osf:<project id>"``, ``"figshare:<item id>[/<version>]"``,
        ``"rclone:<remote>:<folder>"`` or ``"local:[<folder>]"``, instead of
        the attribute `source` (e.g., for a study that is not published yet,
        a local study whose files are also on OSF, or a local copy of a
        remote study)
    token : str, optional
        personal token of OSF or figshare, for a private `source`; default
        the token in `token_file` (attribute), else the environment
        variable ``PYPILLOMETRY_OSF_TOKEN`` or ``PYPILLOMETRY_FIGSHARE_TOKEN``
        (if set); not for an rclone or local source

    Attributes
    ----------
    name : str
        short name (e.g., ``"robison2022"``); default the class name in
        lower case
    path : str
        the default of the parameter `path` (e.g. the folder of a local
        study, so that ``MyStudy()`` needs no argument)
    source : str or None
        None or ``"local:[<folder>]"`` (local), ``"osf:<project id>"``,
        ``"figshare:<item id>[/<version>]"`` or ``"rclone:<remote>:<folder>"``
    title, description, citation, doi, url, license, tracker : str
        about the study (`url`: its repository)
    sampling_rate : float
        of the recordings (Hz)
    pattern : str or dict
        the paths of the recordings (relative to the folder or the
        repository, with ``/``), with ``{subject}`` and, optionally,
        ``{task}`` (without it, the dataset has one task, None), e.g.
        ``"sub-{subject}/{task}.edf"``. ``*`` stands for any characters
        within a file or folder name; a field that appears twice
        (``"sub-{subject}/sub-{subject}_{task}.edf"``) must have the same
        value. A field is as short as possible: in ``"{subject}_{task}"``,
        ``"01_rest_2"`` is subject ``"01"``, task ``"rest_2"``. Or a
        regular expression (recognised by its named groups) with the groups
        ``subject`` and ``task``: ``r"sub-(?P<subject>\\d+)/(?P<task>\\w+)\\.edf"``.
        For recordings made of several files, a dict ``name -> pattern``
        with the same fields in each; a recording is complete if each
        pattern has a match. :meth:`read` gets the local file;
        :meth:`read_recording` the local files as a dict (``{"recording":
        fname}`` for a single pattern).
    recording_pattern : str or dict
        the older name of `pattern`
    tasks : dict
        task -> description; default: the tasks found in the files
    tables : dict
        table name -> dict with ``path``, ``description`` and optionally
        ``read`` (keyword arguments for :func:`pandas.read_csv`, or
        :func:`pandas.read_excel` for ``.xlsx``), ``subject_column`` (if it
        is not `subject_column`) and ``subject_digits`` (subject IDs are
        zero-padded to this many digits, e.g., 1 -> ``"001"``); for more,
        implement :meth:`read_table`
    participants_table : str
        the table with one row per participant (demographics)
    subject_column : str
        the column with the subject ID in the tables (default ``"subject"``)
    trials_tables : dict
        task -> the behaviour of each trial: the name of a table, or a dict
        with ``pattern`` (one file per subject, with ``{subject}``; as in
        `pattern`) and optionally ``read`` (as in `tables`; for more,
        implement :meth:`read_trials`)
    manifest_file : str
        the manifest of a remote dataset; default
        ``pypillometry/datasets/manifests/<name>.tsv`` if it exists, else
        cached in `path`
    exclusions : dict
        recordings that are left out (e.g., from notes of the experimenter
        or because the data are unusable): subject (all tasks) or
        ``(subject, task)`` -> reason; more with :meth:`exclude`
    cache_recordings : bool
        keep the recordings as pypillometry files in `cache` (default
        True; False for raw files that load about as fast)
    token_file : str
        a file with the personal token for a private `source` (its first
        line; e.g. ``"~/.config/figshare/token"``, readable only by you);
        used if no `token` is given
    annotations_file : str
        the file with the annotations (see :meth:`annotations`); default
        ``<path>/annotations.csv``
    """

    name: str = ""
    path: Optional[str] = None
    source: Optional[str] = None
    title: str = ""
    description: str = ""
    citation: str = ""
    doi: str = ""
    url: str = ""
    license: str = ""
    tracker: str = ""
    sampling_rate: Optional[float] = None
    pattern: str | dict = ""
    recording_pattern: str | dict = ""
    tables: dict = {}
    participants_table: Optional[str] = None
    subject_column: str = "subject"
    trials_tables: dict = {}
    manifest_file: Optional[str] = None
    exclusions: dict = {}
    cache_recordings: bool = True
    token_file: Optional[str] = None
    annotations_file: Optional[str] = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # the fixes at "raw"/"end" and the checkpoints (see _fixes.py)
        if "preprocess" in cls.__dict__:
            setattr(cls, "preprocess", _fixes.with_fixes(cls.__dict__["preprocess"]))

    def __init__(self, path: Optional[str] = None, cache: Optional[str] = None,
                 keep_raw: bool = False, source: Optional[str] = None,
                 token: Optional[str] = None):
        self.name = self.name or type(self).__name__.lower()
        if source is not None:
            self.source = source
        # the class's path is the default, except for a folder given as source
        folder = local_folder(self.source) if self.is_local and self.source \
            else None
        if path is None and not (folder and source is not None):
            path = type(self).path
        path = os.path.expanduser(path) if path is not None else None
        if self.is_local:
            if token:
                raise ValueError(f"{type(self).__name__} is a local dataset, "
                                 "which needs no token")
            if folder is not None:
                path = os.path.join(folder, path) if path is not None else folder
            if path is None:
                raise ValueError(f"{type(self).__name__} is a local dataset: give "
                                 "the folder with its files as `path` (argument "
                                 "or class attribute) or source='local:<folder>'")
            if not os.path.isdir(path):
                raise ValueError(f"Folder '{path}' does not exist")
        self.path = os.path.abspath(path or default_cache_dir(self.name))
        if cache is None and not self.is_local:
            cache = os.path.join(self.path, "pypil")
        self.cache = os.path.abspath(os.path.expanduser(cache)) \
            if cache is not None else None
        self.keep_raw = keep_raw
        # personal token for a private source (not saved, not shown)
        self._token = None if self.is_local else resolve_token(
            self.source, token, self.token_file)
        self._downloader = None     # pooch downloader (None: by URL)
        self._user_exclusions = {}  # (subject, task or None) -> reason
        # subjects, tasks (None: all)
        self._selection: tuple[Optional[list[str]], Optional[list[str]]] = (None, None)
        self._extra_exclusions = {}  # key -> (reason, source), from preprocessing
        self._trial_fixes = {}       # (subject, task or None, at) -> fn (try_fix)

    @property
    def is_local(self) -> bool:
        """True if the files are in a local folder (no download)."""
        return is_local(self.source)

    # ------------------------------------------------------------------
    # to be implemented by each dataset

    def read(self, fname: str) -> "EyeData":
        """Read one recording (one file) into an EyeData object.

        Implemented by each dataset whose recordings are single files, e.g.
        ``return pp.EyeData.from_eyelink(fname)``. For recordings made of
        several files, or to read them differently by subject or task,
        implement :meth:`read_recording` instead. The subject and task are
        added to ``d.info`` afterwards (see :meth:`load`).

        Parameters
        ----------
        fname : str
            the local file (already downloaded)

        Returns
        -------
        EyeData
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement "
                                  "read(self, fname)")

    def read_recording(self, files: dict, subject: str,
                       task: Optional[str]) -> "EyeData":
        """Read one recording into an EyeData object.

        By default :meth:`read` of the file; implemented by datasets with
        several files per recording or that need the subject or task to
        read a recording.

        Parameters
        ----------
        files : dict
            name -> local file (already downloaded); ``{"recording": fname}``
            if `pattern` is a single pattern, else one entry per
            pattern
        subject : str
            the subject ID
        task : str or None
            the task (None if the dataset has no tasks)

        Returns
        -------
        EyeData
        """
        if len(files) > 1:
            raise NotImplementedError(
                f"{type(self).__name__} has several files per recording "
                f"({', '.join(files)}): implement read_recording(self, files, "
                "subject, task)")
        return self.read(next(iter(files.values())))

    def read_table(self, name: str, fname: str) -> "pd.DataFrame":
        """Read a table of the study (see :attr:`tables`).

        By default with :func:`pandas.read_csv` (or :func:`pandas.read_excel`
        for ``.xlsx``) and the ``read`` arguments of the table; implemented
        by datasets whose tables need more, e.g. subject IDs written
        differently than in the file names of the recordings::

            def read_table(self, name, fname):
                df = super().read_table(name, fname)
                if name == "sessions":     # "sub-001" -> "001"
                    df["subject"] = df["subject"].str.removeprefix("sub-")
                return df

        :meth:`table` then makes the subject IDs strings (zero-padded to
        ``subject_digits``) and leaves out excluded subjects.

        Parameters
        ----------
        name : str
            the name of the table
        fname : str
            the local file (already downloaded)

        Returns
        -------
        pandas.DataFrame
        """
        return _read_table(fname, self.tables[name].get("read", {}))

    def read_trials(self, task: str, subject: str, fname: str) -> "pd.DataFrame":
        """Read the trials of one subject (see :attr:`trials_tables`).

        By default like :meth:`read_table`, with the ``read`` arguments of
        the trials table of `task`; implemented by datasets whose trial
        files need more. :meth:`trials` then adds the subject column. (Trials
        in a table of the study are read with :meth:`read_table`.)

        Parameters
        ----------
        task : str
            the task
        subject : str
            the subject ID
        fname : str
            the local file (already downloaded)

        Returns
        -------
        pandas.DataFrame
        """
        return _read_table(fname, self.trials_tables[task].get("read", {}))

    def preprocess(self, d, **kwargs) -> "EyeData":
        """Preprocess one recording.

        Implemented by datasets that have a suggested preprocessing; used by
        :meth:`preprocessed` (not by :meth:`load`, which gives the raw
        data). It can differ between subjects (e.g., other parameters for
        a difficult recording) and can exclude a recording with
        ``raise Exclude("reason")`` (e.g., too much missing data after
        preprocessing); thresholds for this are best given as keyword
        arguments, which :meth:`preprocessed` passes on. The subject and
        task are in ``d.info`` (set by :meth:`load`). To preprocess a single
        recording: ``ds.preprocess(ds.load("003", "pvt"), max_missing=30)``.
        Parameters to keep (e.g. tuned ones) go into the dict
        ``d.info["preprocess"]``; they are collected for all recordings by
        :meth:`PreprocessedDataset.preprocess_info`.

        Single recordings that need something else can have fixes (see
        :func:`~pypillometry.datasets.fix`) at checkpoints of the
        preprocessing (``d = self.checkpoint("name", d)``, see
        :meth:`checkpoint`), instead of a branch for them in ``preprocess()``.

        Parameters
        ----------
        d : EyeData
            the raw recording (from :meth:`load`); ``d.info["subject"]``
            is the subject ID, ``d.info.get("task")`` the task (missing if
            the dataset has no tasks)
        **kwargs
            the keyword arguments of :meth:`preprocessed`

        Returns
        -------
        EyeData
            the preprocessed recording

        Raises
        ------
        Exclude
            to leave the recording out, with the reason

        Examples
        --------
        ::

            def preprocess(self, d, max_missing=50):
                d = d | pp.pupil.blinks_detect() | pp.pupil.blinks_interpolate()
                q = d.quality_report()["pupil"]["left"]["missing_pct"].value
                if q > max_missing:
                    raise pp.Exclude(f"{q:.0f}% missing (> {max_missing}%)")
                return d
        """
        raise NotImplementedError(f"no preprocessing for '{self.name}'")

    def preprocessed(self, cache: Optional[str] = None, overwrite: bool = False,
                     n_jobs: int = 1, on_error: str = "raise", checkpoints=None,
                     **kwargs) -> "PreprocessedDataset":
        """The dataset with all recordings preprocessed (see :meth:`preprocess`).

        All recordings (without the excluded ones) are preprocessed now, so
        that the exclusions made while preprocessing are known (see
        :meth:`~PreprocessedDataset.excluded`). With a `cache` folder, the
        preprocessed recordings are written there and :meth:`load` reads
        them; without, they are preprocessed again at each :meth:`load`.

        The cache folder is used as it is: recordings that are already
        there (or were excluded before) are not preprocessed again, even if
        the arguments, :meth:`preprocess` or the fixes (see
        :func:`~pypillometry.datasets.fix`) changed. A warning says so if
        the arguments differ from those the folder was made with. Use a new
        folder or ``overwrite=True`` after changes.

        Parameters
        ----------
        cache : str, optional
            folder for the preprocessed recordings (created if needed):
            ``sub-<subject>_task-<task>.pypil`` (or ``sub-<subject>.pypil``),
            ``exclusions.csv`` (the recordings excluded while preprocessing)
            and ``settings.json`` (the arguments)
        overwrite : bool, optional
            delete the preprocessed recordings in `cache` and preprocess
            them again; with a selection (see :meth:`select`), only the
            selected recordings (the rest of the folder is kept)
        n_jobs : int, optional
            number of recordings preprocessed at the same time (in separate
            processes; also with a dataset class defined in a notebook, but
            the dataset must not hold objects that cannot be copied, such as
            open files); negative as in joblib (-1: all cores), None: all
            cores but one. Each process gets an equal share of the cores;
            `n_jobs` of what runs in :meth:`preprocess` (e.g. fits with
            threads) uses that share.
        on_error : str, optional
            ``"raise"`` (default) or ``"skip"``: a recording that cannot be
            read or preprocessed is excluded (reason ``"error: ..."``)
        checkpoints : bool, str or list, optional
            store the recordings at these checkpoints of the preprocessing
            (see :meth:`checkpoint`; True: all; ``"end"``, the result of
            ``preprocess()`` before the fix there, only if named) in
            ``<cache>/checkpoints/<name>/``, for
            :meth:`PreprocessedDataset.load(checkpoint=...)
            <PreprocessedDataset.load>` (which reads them only from there);
            needs `cache`. Only recordings
            preprocessed now are stored. Default: none (those stored
            earlier stay until :meth:`PreprocessedDataset.remove_checkpoints`)
        **kwargs
            passed on to :meth:`preprocess` (e.g., exclusion thresholds)

        Returns
        -------
        PreprocessedDataset

        Examples
        --------
        >>> dsp = ds.preprocessed(cache="prep", max_missing=30)  # doctest: +SKIP
        >>> dsp.excluded()                                       # doctest: +SKIP
        >>> d = dsp.load("002")                                  # doctest: +SKIP
        """
        from ._preprocessed import PreprocessedDataset
        return PreprocessedDataset(self, cache=cache, overwrite=overwrite,
                                   n_jobs=n_jobs, on_error=on_error,
                                   checkpoints=checkpoints, **kwargs)

    # ------------------------------------------------------------------
    # fixes of single recordings and checkpoints

    def checkpoint(self, name: str, d: "EyeData", keep=None) -> "EyeData":
        """A checkpoint in :meth:`preprocess`: ``d = self.checkpoint(name, d)``.

        At a checkpoint, the recording can be stored (see
        :meth:`preprocessed`, `checkpoints`) and loaded later
        (:meth:`PreprocessedDataset.load(checkpoint=name)
        <PreprocessedDataset.load>`, e.g. the recording before blinks are
        interpolated), and a fix of the recording is applied (see
        :func:`~pypillometry.datasets.fix`): the preprocessing goes on
        with what the fix returns. Without a fix, `d` is returned as it is.
        ``"raw"`` (or ``"start"``: the raw recording) and ``"end"`` (the
        result of ``preprocess()``) are checkpoints without calling this.

        Outside :meth:`preprocess` (e.g., when running its code step by
        step in a notebook), the fix is applied too (``d.info`` gives the
        subject and task), but nothing is stored.

        Parameters
        ----------
        name : str
            name of the checkpoint (letters, digits, ``_``, ``-``, ``.``;
            not ``"raw"`` or ``"end"``); each name once in ``preprocess()``
        d : EyeData
            the recording at this point
        keep : str or list, optional
            store only these variables (e.g. ``"pupil"``, to keep the
            files small); the fix gets all of them

        Returns
        -------
        EyeData
            `d`, or what the fix of the recording at this checkpoint returns

        Examples
        --------
        ::

            def preprocess(self, d):
                d = d | pp.pupil.blinks_detect()
                d = self.checkpoint("blinks", d, keep="pupil")
                return d | pp.pupil.blinks_interpolate()
        """
        return _fixes.checkpoint(self, name, d, keep)

    def _class_fixes(self) -> dict[tuple[str, Optional[str], str], tuple[str, Any]]:
        fixes = _fixes.class_fixes(type(self))
        for s, t, at in fixes:
            if t is not None and t not in self.tasks:
                raise ValueError(f"The fix '{fixes[(s, t, at)][0]}' is for task "
                                 f"'{t}', which '{self.name}' does not have "
                                 f"(tasks: {list(self.tasks)})")
        return fixes

    def _fix_for(self, subject: str, task: Optional[str], at: str
                 ) -> Optional[tuple[str, Any]]:
        """The fix of a recording at the checkpoint `at`: (name, function of
        d) or None; one tried with try_fix() first."""
        for t in (task, None):
            fn = self._trial_fixes.get((subject, t, at))
            if fn is not None:
                return f"{getattr(fn, '__name__', 'fix')} (try_fix)", fn
        fixes = self._class_fixes()
        for t in (task, None):
            hit = fixes.get((subject, t, at))
            if hit is not None:
                return hit[0], getattr(self, hit[0])
        return None

    def _fixes_of(self, subject: str, task: Optional[str]
                  ) -> dict[str, tuple[str, Any]]:
        """The fixes of a recording: at -> (name, function), with those of
        try_fix()."""
        ats = {at for s, t, at in [*self._class_fixes(), *self._trial_fixes]
               if s == subject and t in (task, None)}
        out = {}
        for at in sorted(ats):
            hit = self._fix_for(subject, task, at)
            if hit is not None:
                out[at] = hit
        return out

    def fixes(self) -> "pd.DataFrame":
        """The fixes of single recordings (see :func:`~pypillometry.datasets.fix`).

        Returns
        -------
        pandas.DataFrame
            ``subject``, ``task`` (None: all tasks of the subject), ``at``
            (the checkpoint), ``fix`` (the method) and ``description``
            (the first line of its docstring); one row per subject and fix
        """
        import pandas as pd
        rows = []
        for (s, t, at), (name, func) in self._class_fixes().items():
            doc = (inspect.getdoc(func) or "").strip().split("\n")[0]
            rows.append({"subject": s, "task": t, "at": at, "fix": name,
                         "description": doc})
        rows.sort(key=lambda r: (_sort_key(r["subject"]), r["task"] or "", r["at"]))
        return pd.DataFrame(rows, columns=["subject", "task", "at", "fix", "description"])

    @contextlib.contextmanager
    def try_fix(self, subject, fn, task: Optional[str] = None, at: str = "end"
                ) -> Generator[Self, None, None]:
        """Try a fix before putting it into the dataset class.

        Inside ``with ds.try_fix(...)``, the preprocessing of the subject
        (:meth:`preprocess`; :meth:`PreprocessedDataset.load`,
        :meth:`~PreprocessedDataset.view` and
        :meth:`~PreprocessedDataset.plot`, which then preprocess the
        recording again and do not store it) uses `fn` at the checkpoint
        `at`, in place of a fix of the class there. When it works, it
        becomes a method of the class with :func:`~pypillometry.datasets.fix`.

        Parameters
        ----------
        subject : str or int
            the subject
        fn : callable
            ``fn(d)`` -> EyeData (as a fix, but a function, not a method)
        task : str, optional
            only the recording of this task (default: all tasks of the subject)
        at : str
            the checkpoint (see :meth:`checkpoint`; default ``"end"``)

        Examples
        --------
        >>> d = dsp.load("E001", checkpoint="blinks")       # doctest: +SKIP
        >>> def more_blinks(d):                             # doctest: +SKIP
        ...     return d.mask_intervals([(120, 130)], units="sec")
        >>> with dsp.try_fix("E001", more_blinks, at="blinks"):  # doctest: +SKIP
        ...     dsp.view("E001")
        """
        if not callable(fn):
            raise TypeError("fn must be a function fn(d) -> EyeData")
        subject = self._subject_ids(subject)[0]
        task = None if task is None else str(task)
        if task is not None and task not in self.tasks:
            raise ValueError(f"Unknown task '{task}' in '{self.name}'; "
                             f"available: {list(self.tasks)}")
        at = _fixes.check_name(at)
        old = self._trial_fixes
        self._trial_fixes = {**old, (subject, task, at): fn}
        try:
            yield self
        finally:
            self._trial_fixes = old

    # ------------------------------------------------------------------
    # files

    def _manifest_path(self) -> str:
        if self.manifest_file:
            return self.manifest_file
        shipped = os.path.join(MANIFEST_DIR, f"{self.name}.tsv")
        # the shipped manifest is that of the class's source
        if os.path.exists(shipped) and self.source == type(self).source:
            return shipped
        return os.path.join(self.path, CACHED_MANIFEST)

    @cached_property
    def manifest(self) -> dict[str, dict[str, Any]]:
        """The files: path -> dict with ``size``, ``hash`` and ``url``.

        For a local dataset, the files in the folder (no hash or URL).
        """
        if self.is_local:
            files = {}
            for root, dirs, names in os.walk(self.path):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for n in sorted(names):
                    if n.startswith("."):
                        continue
                    full = os.path.join(root, n)
                    rel = os.path.relpath(full, self.path).replace(os.sep, "/")
                    files[rel] = {"size": os.path.getsize(full), "hash": None, "url": ""}
            return files
        fname = self._manifest_path()
        cached = os.path.join(self.path, CACHED_MANIFEST)
        if fname == cached and os.path.exists(fname) \
                and manifest_source(fname) != self.source:
            os.remove(fname)        # listed from another source
        if not os.path.exists(fname):
            logger.info(f"Listing the files of '{self.name}' ({self.source})")
            os.makedirs(os.path.dirname(fname), exist_ok=True)
            try:
                make_manifest(self.source, fname, token=self._token)
            except ValueError as exc:
                if self._token:
                    raise
                raise ValueError(f"{exc}; if '{self.source}' is private, give "
                                 "a personal token (token=, see Dataset)") from exc
        return read_manifest(fname)

    def refresh(self) -> None:
        """List the files again.

        Local dataset: scan the folder again (e.g., after adding files).
        Remote dataset without a shipped manifest: fetch the list of files
        from the repository (or rclone remote) again (e.g., after files were added there).
        """
        if not self.is_local and self._manifest_path() == os.path.join(
                self.path, CACHED_MANIFEST):
            try:
                os.remove(self._manifest_path())
            except FileNotFoundError:
                pass
        for attr in ("manifest", "_recording_index"):
            self.__dict__.pop(attr, None)

    def local_path(self, path: str) -> str:
        """Local path of the file `path` (downloaded or not)."""
        return os.path.join(self.path, *path.split("/"))

    def _is_cached(self, path: str) -> bool:
        local = self.local_path(path)
        return os.path.isfile(local) and os.path.getsize(local) == self.manifest[path]["size"]

    def files(self, pattern: Optional[str] = None) -> "pd.DataFrame":
        """The files of the dataset.

        Parameters
        ----------
        pattern : str, optional
            regular expression; only files whose path contains a match

        Returns
        -------
        pandas.DataFrame
            ``path``, ``size`` (bytes), ``url`` and ``cached`` (already
            downloaded; always True for a local dataset)
        """
        import pandas as pd
        rx = re.compile(pattern) if pattern else None
        rows = [{"path": p, "size": f["size"], "url": f["url"],
                 "cached": self._is_cached(p)}
                for p, f in self.manifest.items() if rx is None or rx.search(p)]
        return pd.DataFrame(rows, columns=["path", "size", "url", "cached"])

    def _pooch(self):
        import pooch
        pooch.get_logger().setLevel("WARNING")   # we log ourselves
        return pooch.create(
            path=self.path, base_url="",
            registry={p: f["hash"] for p, f in self.manifest.items()},
            urls={p: f["url"] for p, f in self.manifest.items()},
            retry_if_failed=3)

    def fetch(self, path: str, progressbar: Optional[bool] = None) -> str:
        """The local file of `path` (downloaded if needed).

        A downloaded file is checked against its checksum and downloaded
        again if it does not match (rclone source: checked when it is
        downloaded, and downloaded again if its size does not match).

        Parameters
        ----------
        path : str
            path of the file (see :meth:`files`)
        progressbar : bool, optional
            show a progress bar; default: if progress bars are enabled
            (see :func:`~pypillometry.logging_set_level`)

        Returns
        -------
        str
            local path of the file
        """
        if path not in self.manifest:
            raise ValueError(f"'{path}' is not a file of dataset '{self.name}' "
                             "(see files())")
        if self.is_local:
            return self.local_path(path)
        if progressbar is None:
            from ..logging import _show_progress
            progressbar = _show_progress()
        if not self._is_cached(path):
            logger.info(f"Downloading '{path}' of '{self.name}' to {self.path}")
        if is_rclone(self.source):
            if not self._is_cached(path):
                rclone_fetch(self.source, self.manifest[path]["url"],
                             self.local_path(path))
            return self.local_path(path)
        downloader = self._downloader
        if downloader is None:
            import pooch
            downloader = pooch.HTTPDownloader(
                progressbar=progressbar, timeout=60,
                headers=auth_headers(self.source, self._token))
        return self._pooch().fetch(path, downloader=downloader)

    def download(self, subjects=None, tasks=None, tables: bool = True,
                 n_jobs: int = 4, overwrite: bool = False) -> list[str]:
        """Download the recordings (and tables) of a remote dataset.

        Each recording is converted to a pypillometry file in `cache` as
        soon as it is downloaded, and its raw files are deleted (unless
        `keep_raw`; see :class:`Dataset`). Recordings that are already
        converted are not downloaded again unless `overwrite`; tables that
        are already downloaded are skipped. With the default arguments,
        everything is downloaded (see :meth:`info` for the size). For a
        local dataset, nothing is downloaded (see :meth:`convert`).

        Parameters
        ----------
        subjects : str or list, optional
            only these subjects; default all
        tasks : str or list, optional
            only these tasks; default all
        tables : bool, optional
            also download all tables and the files of the trial tables
            (of these subjects)
        n_jobs : int, optional
            number of files downloaded at the same time
        overwrite : bool, optional
            download and convert the recordings again, also those that are
            already converted

        Returns
        -------
        list of str
            local paths of the files: the pypillometry file of each
            converted recording, else its raw files; the tables
        """
        sel = self._select(subjects, tasks)
        recs = list(zip(sel["subject"], sel["task"], sel["files"]))
        if self.is_local:
            out = [self.local_path(p) for _, _, f in recs for p in f.values()]
        else:
            out = self._fetch_and_convert(recs, n_jobs, overwrite, "raise")
        paths = []
        if tables:
            paths += [t["path"] for t in self.tables.values()]
            for task in self.trials_tables:
                paths += [p for _, p in self._trial_files(task, subjects)]
        self._download_files(paths, n_jobs)
        return out + [self.local_path(p) for p in dict.fromkeys(paths)]

    def _cache_file(self, subject: str, task: Optional[str],
                    files: dict[str, str]) -> Optional[str]:
        """The pypillometry file of a recording in `cache`; None if it is
        not converted (no cache, `cache_recordings` False or a single
        ``.pypil`` file)."""
        if self.cache is None or not self.cache_recordings:
            return None
        if len(files) == 1 and next(iter(files.values())).lower().endswith(".pypil"):
            return None
        return os.path.join(self.cache, self._recording_name(subject, task) + ".pypil")

    def _is_available(self, subject: str, task: Optional[str],
                      files: dict[str, str]) -> bool:
        """The recording is converted or all its raw files are here."""
        fname = self._cache_file(subject, task, files)
        return (fname is not None and os.path.isfile(fname)) \
            or all(self._is_cached(p) for p in files.values())

    def _store(self, d: "EyeData", fname: str, files: dict[str, str]) -> None:
        """Write a recording read from its raw `files` to `fname`; delete the
        raw files of a remote dataset (unless `keep_raw`)."""
        os.makedirs(os.path.dirname(fname), exist_ok=True)
        tmp = fname + ".part"           # no half-written file if interrupted
        d.write_file(tmp)
        os.replace(tmp, fname)
        if self.is_local or self.keep_raw:
            return
        for p in files.values():
            try:
                os.remove(self.local_path(p))
            except FileNotFoundError:
                pass
            folder = os.path.dirname(self.local_path(p))
            while folder != self.path and folder.startswith(self.path):
                try:
                    os.rmdir(folder)            # only if empty
                except OSError:
                    break
                folder = os.path.dirname(folder)

    def _fetch_and_convert(self, recs: list, n_jobs: int, overwrite: bool,
                           on_error: str) -> list[str]:
        """Download the raw files of the recordings `recs` (subject, task,
        files) and convert each into `cache` once its files are here.

        Returns the pypillometry file of each converted recording, else the
        local paths of its raw files (in the order of `recs`)."""
        from concurrent.futures import as_completed
        from concurrent.futures.thread import ThreadPoolExecutor   # see _parallel.process_map
        from tqdm import tqdm
        from ..logging import _show_progress
        results, todo, n_done = {}, [], 0
        for i, (s, t, files) in enumerate(recs):
            fname = self._cache_file(s, t, files)
            if fname is not None and os.path.isfile(fname) and not overwrite:
                results[i] = [fname]
                n_done += 1
            elif fname is None and all(self._is_cached(p) for p in files.values()):
                results[i] = [self.local_path(p) for p in files.values()]
            else:
                todo.append((i, s, t, files, fname))
        if n_done:
            logger.info(f"{n_done} recordings of '{self.name}' are already converted "
                        f"(in {self.cache}): used as they are (overwrite=True to "
                        "convert them again)")
        if todo:
            missing = {p for _, _, _, f, _ in todo for p in f.values()
                       if not self._is_cached(p)}
            if missing:
                size = sum(self.manifest[p]["size"] for p in missing)
                logger.info(f"Downloading {len(missing)} files ({_size_str(size)}) of "
                            f"'{self.name}' to {self.path}")
            for d in {os.path.dirname(self.local_path(p)) for p in missing}:
                os.makedirs(d, exist_ok=True)    # see _download_files
            desc = f"{'Downloading' if missing else 'Converting'} {self.name}"
            with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as pool, \
                 tqdm(total=len(todo), desc=desc, unit="recording",
                      disable=not _show_progress()) as pbar:
                futures = {pool.submit(lambda f: [self.fetch(p, False) for p in f.values()],
                                       files): (i, s, t, files, fname)
                           for i, s, t, files, fname in todo}
                try:
                    for fut in as_completed(futures):
                        i, s, t, files, fname = futures[fut]
                        try:
                            local = fut.result()
                            if fname is not None:   # in the main thread
                                self._load(s, t, from_raw=True)
                                local = [fname]
                        except Exception as e:
                            if on_error == "raise":
                                raise
                            logger.warning(f"Skipping {self._recording_name(s, t)} of "
                                           f"'{self.name}': {e}")
                            continue
                        finally:
                            pbar.update(1)
                        results[i] = local
                except BaseException:
                    pool.shutdown(cancel_futures=True)
                    raise
        return [f for i in sorted(results) for f in results[i]]

    def _download_files(self, paths: list, n_jobs: int = 4) -> None:
        """Download the files that are not here yet (progress bar)."""
        from concurrent.futures import as_completed
        from concurrent.futures.thread import ThreadPoolExecutor   # see _parallel.process_map
        from tqdm import tqdm
        from ..logging import _show_progress
        todo = [p for p in dict.fromkeys(paths) if not self._is_cached(p)]
        if not todo or self.is_local:
            return
        size = sum(self.manifest[p]["size"] for p in todo)
        logger.info(f"Downloading {len(todo)} files ({_size_str(size)}) of "
                    f"'{self.name}' to {self.path}")
        with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as pool, \
             tqdm(total=len(todo), desc=f"Downloading {self.name}", unit="file",
                  disable=not _show_progress()) as pbar:
            # the folders first: pooch creates them without exist_ok, which
            # fails when two threads download into the same new folder
            for d in {os.path.dirname(self.local_path(p)) for p in todo}:
                os.makedirs(d, exist_ok=True)
            futures = [pool.submit(self.fetch, p, False) for p in todo]
            for fut in as_completed(futures):
                fut.result()
                pbar.update(1)

    # ------------------------------------------------------------------
    # recordings

    @property
    def _patterns(self) -> dict[str, str]:
        """name -> regular expression of the recordings."""
        if self.pattern and self.recording_pattern:
            raise ValueError(f"{type(self).__name__} has both `pattern` and "
                             "`recording_pattern`; give only `pattern`")
        pat = self.pattern or self.recording_pattern
        if not pat:
            return {}
        pats = {"recording": pat} if isinstance(pat, str) else dict(pat)
        out = {k: _to_regex(p) for k, p in pats.items()}
        for k, p in out.items():
            if "(?P<subject>" not in p:
                raise ValueError(f"The pattern '{pats[k]}' of {type(self).__name__} "
                                 "has no subject ({subject})")
        return out

    @property
    def has_tasks(self) -> bool:
        """True if the recordings have tasks (the pattern has a ``task`` group)."""
        return any("(?P<task>" in p for p in self._patterns.values())

    @cached_property
    def _recording_index(self) -> list[tuple[str, str | None, dict[str, str]]]:
        """(subject, task, files) of each complete recording."""
        patterns = {k: re.compile(p) for k, p in self._patterns.items()}
        found = {}
        for path in self.manifest:
            for key, rx in patterns.items():
                m = rx.fullmatch(path)
                if m is None:
                    continue
                g = m.groupdict()
                rec = found.setdefault((g["subject"], g.get("task")), {})
                if key in rec:
                    raise ValueError(f"Two files of subject '{g['subject']}', "
                                     f"task '{g.get('task')}' match '{key}' in "
                                     f"'{self.name}': '{rec[key]}' and '{path}'")
                rec[key] = path
        rows = []
        for (subject, task), files in found.items():
            if len(files) < len(patterns):
                missing = sorted(set(patterns) - set(files))
                logger.debug(f"Incomplete recording of subject '{subject}', task "
                             f"'{task}' in '{self.name}' (no {missing}): skipped")
                continue
            rows.append((subject, task, {k: files[k] for k in patterns}))
        order = list(type(self).tasks) if isinstance(type(self).tasks, dict) else []
        rows.sort(key=lambda r: (_sort_key(r[0]),
                                 order.index(r[1]) if r[1] in order else len(order),
                                 _sort_key(r[1])))
        return rows

    # ------------------------------------------------------------------
    # selection and exclusions

    def _check_tasks(self, tasks) -> Optional[list[str]]:
        tasks = _as_list(tasks)
        if tasks is not None:
            if not self.has_tasks:
                raise ValueError(f"'{self.name}' has no tasks")
            unknown = sorted(set(tasks) - set(self.tasks))
            if unknown:
                raise ValueError(f"Unknown task(s) {unknown} in '{self.name}'; "
                                 f"available: {list(self.tasks)}")
        return tasks

    def _exclusion_key(self, item) -> tuple[str, str | None]:
        """subject or (subject, task) -> (subject ID, task or None)."""
        if isinstance(item, tuple):
            if len(item) != 2:
                raise ValueError(f"Exclusion {item!r}: give a subject or "
                                 "(subject, task)")
            subject, task = item
            task = None if task is None or (isinstance(task, float) and np.isnan(task)) \
                else str(task)
        else:
            subject, task = item, None
        return self._subject_ids(subject)[0], task

    @property
    def _exclusions(self) -> dict[tuple[str, str | None], tuple[str, str]]:
        """(subject, task or None) -> (reason, source) of all exclusions."""
        out = {self._exclusion_key(k): (str(v), "dataset")
               for k, v in type(self).exclusions.items()}
        out.update({k: (v, "user") for k, v in self._user_exclusions.items()})
        out.update(self._extra_exclusions)
        return out

    def _exclusion(self, subject, task, exclusions=None) -> Optional[tuple[str, str]]:
        """(reason, source) if the recording is excluded, else None."""
        exclusions = self._exclusions if exclusions is None else exclusions
        return exclusions.get((subject, None)) or exclusions.get((subject, task))

    def _is_selected(self, subject, task) -> bool:
        subjects, tasks = self._selection
        return (subjects is None or subject in subjects) and \
            (tasks is None or task in tasks)

    @property
    def _index(self) -> list[tuple[str, str | None, dict[str, str]]]:
        """The recording index without excluded or unselected recordings."""
        excl = self._exclusions
        return [(s, t, f) for s, t, f in self._recording_index
                if self._is_selected(s, t) and self._exclusion(s, t, excl) is None]

    def _keep_subject(self, subject) -> bool:
        """False if all recordings of `subject` are excluded or unselected
        (for tables; subjects without recordings are kept)."""
        subjects, _ = self._selection
        if subjects is not None and subject not in subjects:
            return False
        has = [s for s, _, _ in self._recording_index if s == subject]
        return not has or subject in {s for s, _, _ in self._index}

    def exclude(self, items, reason: str = "") -> Self:
        """The dataset without some subjects or recordings.

        Returns a new dataset; this one is not changed. Excluded recordings
        are not listed, loaded, downloaded or converted; the tables leave
        out subjects without remaining recordings. :meth:`excluded` lists
        them with the reason.

        Parameters
        ----------
        items : str, int, tuple, list, dict or pandas.DataFrame
            a subject (all its tasks), ``(subject, task)`` (one recording),
            a list of these, a dict item -> reason, or a table with the
            columns ``subject`` and optionally ``task`` and ``reason``
            (e.g., from :meth:`excluded` of another dataset)
        reason : str, optional
            why (for the items without a reason)

        Returns
        -------
        Dataset

        Examples
        --------
        >>> ds2 = ds.exclude(["012", "039"], reason="eyetracker failed")  # doctest: +SKIP
        >>> ds2 = ds.exclude({("002", "pvt"): "fell asleep"})  # doctest: +SKIP
        """
        import pandas as pd
        if isinstance(items, pd.DataFrame):
            if "subject" not in items.columns:
                raise ValueError("The table of exclusions needs a 'subject' column")
            tasks = items["task"] if "task" in items.columns else [None] * len(items)
            reasons = items["reason"] if "reason" in items.columns else [reason] * len(items)
            items = {(s, t): (r if isinstance(r, str) and r else reason)
                     for s, t, r in zip(items["subject"], tasks, reasons)}
        elif not isinstance(items, dict):
            if isinstance(items, (str, int, np.integer, tuple)):
                items = [items]
            items = {i: reason for i in items}
        known = {s for s, _, _ in self._recording_index}
        new = {}
        for item, why in items.items():
            key = self._exclusion_key(item)
            if key[0] not in known:
                raise ValueError(f"Unknown subject '{key[0]}' in '{self.name}' "
                                 "(see subjects())")
            if key[1] is not None:
                self._check_tasks(key[1])
            new[key] = str(why)
        out = copy.copy(self)
        out._user_exclusions = {**self._user_exclusions, **new}
        return out

    def select(self, subjects=None, tasks=None) -> Self:
        """The dataset with only some subjects and/or tasks.

        Returns a new dataset; this one is not changed. Selecting again
        narrows the selection further.

        Parameters
        ----------
        subjects : str or list, optional
            only these subjects; default all
        tasks : str or list, optional
            only these tasks; default all

        Returns
        -------
        Dataset
        """
        subjects, tasks = self._subject_ids(subjects), self._check_tasks(tasks)
        old_s, old_t = self._selection
        if subjects is not None and old_s is not None:
            subjects = [s for s in subjects if s in old_s]
        if tasks is not None and old_t is not None:
            tasks = [t for t in tasks if t in old_t]
        out = copy.copy(self)
        out._selection = (subjects if subjects is not None else old_s,
                          tasks if tasks is not None else old_t)
        return out

    def excluded(self) -> "pd.DataFrame":
        """The excluded recordings, with the reason.

        Returns
        -------
        pandas.DataFrame
            ``subject``, ``task``, ``reason`` and ``source`` (``"dataset"``:
            :attr:`exclusions` of the dataset, ``"user"``: :meth:`exclude`,
            ``"preprocess"``: excluded by :meth:`preprocess`, ``"fix"``: by
            a fix (see :func:`~pypillometry.datasets.fix`), ``"error"``:
            preprocessing failed); one row per recording (of the selected
            subjects and tasks)
        """
        import pandas as pd
        excl = self._exclusions
        rows = []
        for s, t, _ in self._recording_index:
            hit = self._exclusion(s, t, excl) if self._is_selected(s, t) else None
            if hit is not None:
                rows.append({"subject": s, "task": t, "reason": hit[0],
                             "source": hit[1]})
        return pd.DataFrame(rows, columns=["subject", "task", "reason", "source"])

    @property
    def tasks(self) -> dict[str, str]:
        """task -> description (the tasks found in the files, if not given)."""
        tasks = {}
        for _, t, _ in self._recording_index:
            if t is not None:
                tasks.setdefault(t, "")
        return dict(sorted(tasks.items(), key=lambda kv: _sort_key(kv[0])))

    @overload
    def _subject_ids(self, subjects: None) -> None: ...
    @overload
    def _subject_ids(self, subjects: Any) -> list[str]: ...

    def _subject_ids(self, subjects) -> Optional[list[str]]:
        """Subject IDs as strings; a number matches the subject with that
        number (2 -> "002")."""
        if subjects is None:
            return None
        if isinstance(subjects, (str, int, np.integer)):
            subjects = [subjects]
        by_number = {int(s): s for s, _, _ in self._recording_index if s.isdigit()}
        return [by_number.get(int(s), str(s)) if isinstance(s, (int, np.integer))
                else str(s) for s in subjects]

    def _select(self, subjects=None, tasks=None) -> "pd.DataFrame":
        """The rows of the recording index for `subjects` and `tasks`."""
        import pandas as pd
        subjects, tasks = self._subject_ids(subjects), self._check_tasks(tasks)
        rows = [{"subject": s, "task": t, "files": f}
                for s, t, f in self._index
                if (subjects is None or s in subjects) and (tasks is None or t in tasks)]
        return pd.DataFrame(rows, columns=["subject", "task", "files"])

    def recordings(self, subjects=None, tasks=None) -> "pd.DataFrame":
        """The recordings: one per subject (and task).

        Parameters
        ----------
        subjects : str or list, optional
            only these subjects; default all
        tasks : str or list, optional
            only these tasks; default all

        Returns
        -------
        pandas.DataFrame
            ``subject``, ``task`` (if the dataset has tasks), the path of
            each file (one column per pattern in `pattern`),
            ``size`` (bytes, all raw files) and ``cached`` (converted or
            all raw files downloaded)
        """
        df = self._select(subjects, tasks)
        for key in self._patterns:
            df[key] = [f[key] for f in df["files"]]
        df["size"] = [sum(self.manifest[p]["size"] for p in f.values()) for f in df["files"]]
        df["cached"] = [self._is_available(s, t, f)
                        for s, t, f in zip(df["subject"], df["task"], df["files"])]
        df = df.drop(columns="files")
        return df if self.has_tasks else df.drop(columns="task")

    def subjects(self, task: Optional[str] = None) -> list[str]:
        """The subjects with a recording (of `task`, if given).

        Parameters
        ----------
        task : str, optional
            only subjects with a recording of this task

        Returns
        -------
        list of str
            subject IDs
        """
        subs = {s for s, t, _ in self._index if task is None or t == str(task)}
        return sorted(subs, key=_sort_key)

    def _task(self, task) -> Optional[str]:
        """The task for :meth:`load` (None if the dataset has no tasks)."""
        if not self.has_tasks:
            if task is not None:
                raise ValueError(f"'{self.name}' has no tasks")
            return None
        if task is None:
            if len(self.tasks) == 1:
                return next(iter(self.tasks))
            raise ValueError(f"Give the task; '{self.name}' has the tasks "
                             f"{list(self.tasks)}")
        task = str(task)
        if task not in self.tasks:
            raise ValueError(f"Unknown task '{task}' in '{self.name}'; "
                             f"available: {list(self.tasks)}")
        return task

    def _recording_of(self, d: "EyeData", task=None) -> tuple[str, Optional[str]]:
        """(subject ID, task) of a recording loaded from this dataset (or
        its preprocessed version), from ``d.info``; an error if it is from
        somewhere else (or not of `task`, if given)."""
        info = d.info or {}
        if info.get("dataset") != self.name or "subject" not in info:
            raise ValueError(f"{d.name} is not a recording of '{self.name}': d.info has "
                             f"dataset={info.get('dataset')!r}, "
                             f"subject={info.get('subject')!r}")
        found = self._task(info.get("task"))
        if task is not None and self._task(task) != found:
            raise ValueError(f"{d.name} is a recording of task '{found}', not '{task}'")
        return self._subject_ids(info["subject"])[0], found

    def _recording_files(self, subject: str, task: Optional[str],
                         excluded: bool = False) -> dict[str, str]:
        """The files of a recording; an error if it is excluded (unless
        `excluded`), not selected or unknown."""
        which = self._recording_name(subject, task)
        hit = self._exclusion(subject, task)
        if hit is not None and not excluded:
            raise ValueError(f"{which} of '{self.name}' is excluded: {hit[0]}")
        if not self._is_selected(subject, task):
            raise ValueError(f"{which} of '{self.name}' is not selected")
        for s, t, f in self._recording_index:
            if s == subject and t == task:
                return f
        which = f" in task '{task}'" if task is not None else ""
        raise ValueError(f"No recording of subject '{subject}'{which} of "
                         f"'{self.name}' (see subjects())")

    def _recording_name(self, subject, task) -> str:
        return f"sub-{subject}" + (f"_task-{task}" if task is not None else "")

    def load(self, subject, task: Optional[str] = None,
             annotations=False) -> "EyeData":
        """Load one recording (raw, not preprocessed).

        Loaded from its pypillometry file in `cache` if it is converted;
        else read from the raw files (downloaded if needed) and converted
        (see :class:`Dataset`). ``d.info`` holds the dataset, subject and
        task.

        Parameters
        ----------
        subject : str or int
            subject ID (see :meth:`subjects`); a number matches the subject
            with that number (e.g., 2 -> ``"002"``)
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
            named ``<dataset>_sub-<subject>_task-<task>``
            (``<dataset>_sub-<subject>`` without tasks)
        """
        subject, task = self._subject_ids(subject)[0], self._task(task)
        return self._mask_annotated(subject, task, self._load(subject, task),
                                    annotations)

    def view(self, subject, task: Optional[str] = None, excluded: bool = False,
             annotate=True, annotations=True,
             **kwargs) -> Optional[dict[str, "Intervals"]]:
        """Show a recording in the viewer (:func:`pypillometry.view`).

        The regions selected in the viewer (``S`` key, then drag) are
        stored as annotations of the recording (see :meth:`annotations`),
        and the stored annotations are shown like the selected regions and
        as marks, one lane per label (``annotations``,
        ``annotations:<label>``).

        A double click on a region adds or edits its note; ``D`` deletes
        the region under the mouse. This also works for the stored
        annotations (it asks before it deletes them; start and end cannot be
        changed); the changes are stored when the viewer is closed.

        ``I`` starts drawing reference lines: what the pupil should look
        like, by hand (drag; going back draws this part again) or as straight
        lines (hold Shift and click, finished when Shift is released). A
        line is for the eye that is closest to its start (``E``: the other
        eye); the other eye is dimmed meanwhile. The lines are annotations
        too, with notes and ``D`` as for the regions (see
        :meth:`annotations` and :meth:`check_lines`).

        Parameters
        ----------
        subject : str, int or EyeData
            subject ID (see :meth:`subjects`), or a recording loaded from
            this dataset and changed since: it is shown as it is, with the
            annotations of its recording (found with ``d.info``)
        task : str, optional
            task (see :attr:`tasks`); can be left out if the dataset has
            only one task (or none)
        excluded : bool
            also show an excluded recording (else an error)
        annotate : bool or str
            store the selected regions, in addition to those stored already:
            True (default) without a label, a str with this label (e.g.,
            who annotates), False not (the stored annotations can then not
            be changed either)
        annotations : bool, str or list
            show the stored annotations: True (default) all labels, False
            none, or the labels
        **kwargs
            passed on to :func:`pypillometry.view` (e.g., `variables`,
            `eyes`, `marks`)

        Returns
        -------
        dict or None
            the selections made in the viewer (see :func:`pypillometry.view`)

        Examples
        --------
        >>> ds.view("002", variables="pupil")  # doctest: +SKIP
        >>> ds.view("002", annotate="rater2", annotations="rater2")  # doctest: +SKIP
        """
        from ..viewer import view
        from ..eyedata import EyeData
        if isinstance(subject, EyeData):
            d = subject
            subject, task = self._recording_of(d, task)
        else:
            subject, task = self._subject_ids(subject)[0], self._task(task)
            d = self._load(subject, task, excluded=excluded)
            kwargs.setdefault("line_check", False)  # the lines are for preprocessed data
        return self._view_and_annotate(subject, task, d, annotate, annotations,
                                       view, d, **kwargs)

    @property
    def _annotations_path(self) -> str:
        if self.annotations_file is not None:
            return os.path.abspath(os.path.expanduser(self.annotations_file))
        return os.path.join(self.path, ANNOTATIONS_FILE)

    def _annotation_key(self, subject, task) -> tuple[str, Optional[str]]:
        return self._subject_ids(subject)[0], self._task(task)

    def _annotation_clock(self, subject: str, task: Optional[str]) -> "EyeData":
        return self._load(subject, task, excluded=True)

    def _load(self, subject: str, task: Optional[str], excluded: bool = False,
              from_raw: bool = False) -> "EyeData":
        """:meth:`load` with the subject ID and task; `excluded`: also an
        excluded recording; `from_raw`: read the raw files (and convert the
        recording again) even if it is converted already."""
        paths = self._recording_files(subject, task, excluded)
        fname = self._cache_file(subject, task, paths)
        if fname is not None and os.path.isfile(fname) and not from_raw:
            from ..io import read_file
            d = read_file(fname)
        else:
            files = {k: self.fetch(p) for k, p in paths.items()}
            d = self.read_recording(files, subject, task)
        d.name = f"{self.name}_{self._recording_name(subject, task)}"
        info = dict(dataset=self.name, subject=subject)
        if task is not None:
            info.update(task=task, task_name=self.tasks.get(task, ""))
        info.update({k: v for k, v in dict(study=self.citation, url=self.url,
                                           tracker=self.tracker).items() if v})
        d.info.update(info)
        if fname is not None and (from_raw or not os.path.isfile(fname)):
            self._store(d, fname, paths)
        return d

    def iterload(self, subjects=None, tasks=None, on_error: str = "raise"
                 ) -> Iterator[tuple[str, str | None, "EyeData"]]:
        """Load many recordings, one at a time.

        Parameters
        ----------
        subjects : str or list, optional
            only these subjects; default all
        tasks : str or list, optional
            only these tasks; default all
        on_error : str, optional
            ``"raise"`` (default) or ``"skip"`` (log a warning and go on) if
            a recording cannot be read

        Yields
        ------
        tuple
            ``(subject, task, d)`` with `d` an EyeData object (`task` is
            None if the dataset has no tasks)

        Examples
        --------
        >>> ds = pp.datasets.get("robison2022")  # doctest: +SKIP
        >>> for subject, task, d in ds.iterload(tasks="pvt"):  # doctest: +SKIP
        ...     print(subject, d.data["left_pupil"].mean())
        """
        if on_error not in ("raise", "skip"):
            raise ValueError(f"on_error must be 'raise' or 'skip', not '{on_error}'")
        sel = self._select(subjects, tasks)
        for subject, task in zip(sel["subject"], sel["task"]):
            try:
                d = self.load(subject, task)
            except Exception as e:
                if on_error == "raise":
                    raise
                logger.warning(f"Skipping {self._recording_name(subject, task)} of "
                               f"'{self.name}': {e}")
                continue
            yield subject, task, d

    def load_all(self, subjects=None, tasks=None, on_error: str = "raise"
                 ) -> dict[str | tuple[str, str | None], "EyeData"]:
        """Load many recordings (all by default; see :meth:`iterload`).

        All recordings are kept in memory; use :meth:`iterload` to work on
        one at a time.

        Parameters
        ----------
        subjects, tasks, on_error
            see :meth:`iterload`

        Returns
        -------
        dict
            ``(subject, task)`` -> EyeData; ``subject`` -> EyeData if the
            dataset has no tasks
        """
        return {((s, t) if self.has_tasks else s): d
                for s, t, d in self.iterload(subjects, tasks, on_error)}

    def quality_report(self, subjects=None, tasks=None, on_error: str = "raise",
                       **kwargs) -> "QualityReports":
        """Quality reports of the recordings.

        :meth:`EyeData.quality_report <pypillometry.EyeData.quality_report>`
        of each recording (loaded one at a time); of a
        :class:`PreprocessedDataset`, of the preprocessed recordings.

        Parameters
        ----------
        subjects, tasks, on_error
            see :meth:`iterload`
        **kwargs
            passed on to :meth:`EyeData.quality_report
            <pypillometry.EyeData.quality_report>` (``thresholds``,
            ``eyes``, ``policy``)

        Returns
        -------
        QualityReports
            ``(subject, task)`` -> QualityReport (``subject`` -> QualityReport
            if the dataset has no tasks); shown as a summary table

        Examples
        --------
        >>> q = ds.quality_report(tasks="pvt")   # doctest: +SKIP
        >>> q.to_pandas()                        # doctest: +SKIP
        """
        from tqdm import tqdm
        from ..logging import _show_progress
        from ..quality import QualityReports
        n = len(self._select(subjects, tasks))
        out = QualityReports()
        for s, t, d in tqdm(self.iterload(subjects, tasks, on_error), total=n,
                            desc=f"Quality {self.name}", unit="recording",
                            disable=not _show_progress()):
            out[(s, t) if self.has_tasks else s] = d.quality_report(**kwargs)
        return out

    def segments(self, event=None, window=None, *, fn=None, subjects=None, tasks=None,
                 participants=None, exact: bool = False, on_error: str = "raise",
                 **kwargs) -> "SegmentedEyeData":
        """Segments of all recordings, stacked into one object.

        Cuts each recording (loaded one at a time; of a
        :class:`PreprocessedDataset`, preprocessed) into segments around
        events and stacks them with :func:`~pypillometry.concat_segments`.
        The epochs of the result have the metadata columns ``"subject"``
        and ``"task"`` (if the dataset has tasks), so it can be selected and
        averaged like the segments of one recording, e.g.,
        ``seg.average(by=["subject", "cond"]).average(by="cond")`` for the
        group mean per condition.

        Either `event` and `window` (the same events in all recordings) or
        `fn` (anything else: trial tables, selecting or rejecting trials,
        segments of your own) say how a recording is cut.

        Parameters
        ----------
        event : str or function, optional
            the events (see :meth:`EyeData.get_epochs
            <pypillometry.EyeData.get_epochs>`, `event_select`)
        window : tuple or Quantity, optional
            the window around each event (required with `event`), e.g.,
            ``(-500, 2500) * u.ms``
        fn : callable, optional
            called as ``fn(d)`` with each recording (``d.info`` holds the
            subject and the task); returns :class:`~pypillometry.Epochs` or
            :class:`~pypillometry.Intervals` (cut with
            :meth:`EyeData.get_segments
            <pypillometry.EyeData.get_segments>`), a
            :class:`~pypillometry.SegmentedEyeData` (used as it is), or None
            (the recording is left out)
        subjects, tasks : str or list, optional
            only these subjects and tasks; default all
        participants : bool, str or list of str, optional
            columns of :meth:`participants` to add to the metadata (True: all
            of them), e.g., a group or the age; NaN for subjects that are
            not in the table
        exact : bool, optional
            passed on to :meth:`EyeData.get_epochs
            <pypillometry.EyeData.get_epochs>` with `event`
        on_error : str, optional
            ``"raise"`` (default) or ``"skip"`` (log a warning and go on) if
            a recording cannot be read or cut
        **kwargs
            passed on to :meth:`EyeData.get_segments
            <pypillometry.EyeData.get_segments>` (e.g., ``variables="pupil"``,
            ``channels``, ``policy``, ``name``)

        Returns
        -------
        SegmentedEyeData
            the segments of all recordings (single trials, or what `fn`
            returned)

        Raises
        ------
        ValueError
            if both or none of `event` and `fn` are given, `window` is
            missing, the time axes of the recordings differ (e.g., other
            sampling rates), the metadata already have a column with
            another subject or task, or there are no segments

        Examples
        --------
        >>> seg = dsp.segments("S_", (-500, 2500) * u.ms, variables="pupil")  # doctest: +SKIP
        >>> group = seg.pupil.baseline_correct((-200, 0)).average(by="subject")  # doctest: +SKIP

        With a trial table (one row per event, in the order of the events):

        >>> def cue(d):  # doctest: +SKIP
        ...     ep = d.get_epochs("cue", (-500, 2500) * u.ms)
        ...     ep = ep.parse_labels(r"cue_(?P<trial>\\d+)")
        ...     return ep.merge_table(ds.trials("a", subject=d.info["subject"]),
        ...                           on="trial")
        >>> seg = dsp.segments(fn=cue, participants="group")  # doctest: +SKIP
        """
        from tqdm import tqdm

        from ..epochs import Epochs
        from ..intervals import Intervals
        from ..logging import _show_progress
        from ..segmented import SegmentedEyeData, concat_segments

        if (event is None) == (fn is None):
            raise ValueError("give either event (with window) or fn")
        if event is not None and window is None:
            raise ValueError("segments(event) needs a window, e.g., (-500, 2500) * u.ms")
        if fn is not None and (window is not None or exact):
            raise ValueError("window and exact are only used with event, not with fn")
        if on_error not in ("raise", "skip"):
            raise ValueError(f"on_error must be 'raise' or 'skip', not '{on_error}'")
        if fn is None:
            def fn(d):
                return d.get_epochs(event, window, exact=exact)
        people = self._participant_columns(participants)

        segs = []
        n = len(self._select(subjects, tasks))
        for s, t, d in tqdm(self.iterload(subjects, tasks, on_error), total=n,
                            desc=f"Segments {self.name}", unit="recording",
                            disable=not _show_progress()):
            rec = self._recording_name(s, t)
            try:
                out = fn(d)
                cut = isinstance(out, (Epochs, Intervals))
                if cut:
                    out = d.get_segments(out, **kwargs)
            except Exception as e:
                if on_error == "raise":
                    raise
                logger.warning(f"Skipping {rec} of '{self.name}': {e}")
                continue
            if out is None:
                logger.info(f"{rec} of '{self.name}': no segments (left out)")
                continue
            if not isinstance(out, SegmentedEyeData):
                raise TypeError(f"fn must return Epochs, Intervals, SegmentedEyeData "
                                f"or None, got {type(out).__name__}")
            if kwargs and not cut:
                raise ValueError(f"fn returned segments, so the arguments for "
                                 f"get_segments() ({', '.join(kwargs)}) are not used")
            cols = {"subject": s, **({"task": t} if self.has_tasks else {})}
            out = _with_columns(out, cols, {k: v.get(s, np.nan)
                                            for k, v in people.items()}, rec)
            if segs and (out.n_timepoints != segs[0][1].n_timepoints
                         or not np.allclose(out.tx, segs[0][1].tx)):
                raise ValueError(
                    f"the time axis of {rec} ({out.n_timepoints} points, "
                    f"{out.sampling_rate} Hz) differs from that of {segs[0][0]} "
                    f"({segs[0][1].n_timepoints} points, {segs[0][1].sampling_rate} "
                    f"Hz); resample the recordings to the same rate (e.g., in "
                    f"preprocess())")
            segs.append((rec, out))
        if not segs:
            raise ValueError(f"no segments in '{self.name}'")
        return concat_segments([seg for _, seg in segs], key=None)

    def _participant_columns(self, participants) -> dict[str, dict]:
        """Columns of the participants table: name -> {subject: value}."""
        if participants is None or participants is False:
            return {}
        table = self.participants()
        columns = list(table.columns) if participants is True else _as_list(participants)
        missing = [c for c in columns if c not in table.columns]
        if missing:
            raise KeyError(f"no column(s) {', '.join(map(repr, missing))} in the "
                           f"participants of '{self.name}' (available: "
                           f"{', '.join(map(str, table.columns))})")
        return {c: table[c].to_dict() for c in columns}

    def convert(self, out_dir: Optional[str] = None, subjects=None, tasks=None,
                overwrite: bool = False, on_error: str = "raise") -> list[str]:
        """Write recordings as pypillometry files (raw, not preprocessed).

        Without `out_dir`: convert the recordings into `cache` (see
        :class:`Dataset`), so that they load quickly from then on; a remote
        dataset downloads them first (as :meth:`download` without the
        tables). With `out_dir`: write copies there. Files are named
        ``sub-<subject>_task-<task>.pypil`` (or ``sub-<subject>.pypil``);
        existing files are kept unless `overwrite` is True. Read them with
        :meth:`EyeData.from_file <pypillometry.EyeData.from_file>`.

        Parameters
        ----------
        out_dir : str, optional
            output directory (created if needed); default `cache`
        subjects, tasks, on_error
            see :meth:`iterload`
        overwrite : bool, optional
            replace existing files (in `cache`: convert from the raw files
            again, downloading them if needed)

        Returns
        -------
        list of str
            the files (written now or before; without `out_dir`, the raw
            file of recordings that are a single ``.pypil`` file)
        """
        if out_dir is None:
            if self.cache is None or not self.cache_recordings:
                raise ValueError(f"'{self.name}' has no folder for converted recordings: "
                                 "give out_dir, or the dataset a cache folder "
                                 f"({type(self).__name__}(path, cache=...))")
            if on_error not in ("raise", "skip"):
                raise ValueError(f"on_error must be 'raise' or 'skip', not '{on_error}'")
            sel = self._select(subjects, tasks)
            return self._fetch_and_convert(
                list(zip(sel["subject"], sel["task"], sel["files"])), 4, overwrite,
                on_error)
        os.makedirs(out_dir, exist_ok=True)
        out = []
        sel = self._select(subjects, tasks)
        for subject, task in zip(sel["subject"], sel["task"]):
            fname = os.path.join(out_dir, self._recording_name(subject, task) + ".pypil")
            if os.path.exists(fname) and not overwrite:
                out.append(fname)
                continue
            for _, _, d in self.iterload(subject, task if self.has_tasks else None,
                                         on_error):
                d.write_file(fname)
                out.append(fname)
        return out

    # ------------------------------------------------------------------
    # tables

    def table(self, name: str) -> "pd.DataFrame":
        """Load a table of the study (see :attr:`tables`).

        Parameters
        ----------
        name : str
            name of the table

        Returns
        -------
        pandas.DataFrame
            the subject column (if any) holds strings, like :meth:`subjects`;
            without subjects whose recordings are all excluded (see
            :meth:`exclude`) or not selected (see :meth:`select`)
        """
        if name not in self.tables:
            raise ValueError(f"Unknown table '{name}' in '{self.name}'; "
                             f"available: {list(self.tables)}")
        spec = self.tables[name]
        col = spec.get("subject_column", self.subject_column)
        df = self.read_table(name, self.fetch(spec["path"]))
        if col in df.columns:
            df[col] = _subject_ids(df[col], spec.get("subject_digits"))
            recorded = {s for s, _, _ in self._recording_index}
            if recorded and len(df) and recorded.isdisjoint(df[col]):
                logger.warning(
                    f"Table '{name}' of '{self.name}': no subject in column "
                    f"'{col}' (e.g. '{df[col].iloc[0]}') has recordings (e.g. "
                    f"'{next(iter(sorted(recorded)))}'); adapt the IDs in "
                    "read_table() or set subject_digits")
            keep = df[col].map(self._keep_subject)
            if not keep.all():
                df = df[keep].reset_index(drop=True)
        return df

    def participants(self) -> "pd.DataFrame":
        """The participants (demographics), one row per subject.

        Returns
        -------
        pandas.DataFrame
            indexed by subject ID
        """
        if self.participants_table is None:
            raise NotImplementedError(f"no participants table for '{self.name}'")
        spec = self.tables[self.participants_table]
        return self.table(self.participants_table).set_index(
            spec.get("subject_column", self.subject_column))

    def _trial_files(self, task, subjects=None) -> list[tuple[str, str]]:
        """(subject, path) of the per-subject trial files of `task`."""
        spec = self.trials_tables[task]
        if isinstance(spec, str):
            return []
        rx, subjects = re.compile(_to_regex(spec["pattern"])), self._subject_ids(subjects)
        out = []
        for path in self.manifest:
            m = rx.fullmatch(path)
            if m and (subjects is None or m.group("subject") in subjects) \
                    and self._keep_subject(m.group("subject")):
                out.append((m.group("subject"), path))
        return sorted(out, key=lambda sp: _sort_key(sp[0]))

    def trials(self, task: Optional[str] = None, subject=None) -> "pd.DataFrame":
        """The behaviour in `task`, one row per trial.

        Parameters
        ----------
        task : str, optional
            the task (see :attr:`trials_tables`); can be left out if only
            one task has trials
        subject : str or list, optional
            only these subjects

        Returns
        -------
        pandas.DataFrame
            with the subject ID (as string) in `subject_column`
        """
        import pandas as pd
        if task is None and len(self.trials_tables) == 1:
            task = next(iter(self.trials_tables))
        if task not in self.trials_tables:
            raise ValueError(f"No trial table for task '{task}' in '{self.name}'; "
                             f"available: {list(self.trials_tables)}")
        spec = self.trials_tables[task]
        subjects = self._subject_ids(subject)
        if isinstance(spec, str):     # a table of the study
            df = self.table(spec)
            if subjects is not None:
                col = self.tables[spec].get("subject_column", self.subject_column)
                df = df[df[col].isin(subjects)].reset_index(drop=True)
            return df
        parts = []
        for s, path in self._trial_files(task, subjects):
            df = self.read_trials(task, s, self.fetch(path))
            df.insert(0, self.subject_column, s)
            parts.append(df)
        if not parts:
            return pd.DataFrame(columns=[self.subject_column])
        return pd.concat(parts, ignore_index=True)

    # ------------------------------------------------------------------
    # description

    def cite(self) -> str:
        """The reference of the study (please cite it when you use the data)."""
        return self.citation + (f" https://doi.org/{self.doi}" if self.doi else "")

    def info(self) -> dict[str, Any]:
        """A summary of the dataset.

        Returns
        -------
        dict
            name, title, citation, url, license, tracker, sampling rate,
            source, tasks, number of subjects and recordings (without the
            excluded ones), number of excluded recordings, size (of the raw
            files), number of recordings that are here (converted or
            downloaded), tables, the local folder and `cache`
        """
        recs = self._index
        return {
            "name": self.name, "title": self.title, "description": self.description,
            "citation": self.cite(), "url": self.url, "license": self.license,
            "tracker": self.tracker, "sampling_rate": self.sampling_rate,
            "source": self.source or "local", "tasks": dict(self.tasks),
            "subjects": len(self.subjects()), "recordings": len(recs),
            "excluded": len(self.excluded()),
            "size": sum(self.manifest[p]["size"] for _, _, f in recs for p in f.values()),
            "downloaded": sum(self._is_available(s, t, f) for s, t, f in recs),
            "tables": list(self.tables), "path": self.path, "cache": self.cache,
        }

    #: excluded recordings listed in the HTML display (all in excluded())
    _HTML_MAX_EXCLUDED = 50

    def _html_context(self) -> dict[str, Any]:
        """Context for templates/dataset_repr.html."""
        i = self.info()
        size = _size_str(i["size"])
        recordings = [("subjects", i["subjects"]), ("recordings", i["recordings"]),
                      ("size", size)]
        if not self.is_local:
            recordings.append(("downloaded", f"{i['downloaded']} of {i['recordings']}"))
        if i["excluded"]:
            recordings.append(("excluded", f"{i['excluded']} recordings"))
        study = [(k, v) for k, v in (("tracker", self.tracker),
                                     ("sampling rate", f"{self.sampling_rate:g} Hz"
                                      if self.sampling_rate else ""),
                                     ("license", self.license)) if v]
        storage = [("source", self.source or "local folder"), ("path", self.path)]
        if self.cache is not None:
            storage.append(("pypil files", self.cache))
        excluded = self.excluded()
        return dict(
            class_name=type(self).__name__, name=self.name, title=self.title,
            description=self.description, url=self.url, citation=i["citation"],
            badges=["local" if self.is_local else "remote"],
            overview=[("Recordings", recordings), ("Study", study), ("Storage", storage)],
            tasks=[dict(task=t, description=desc, subjects=len(self.subjects(t)))
                   for t, desc in self.tasks.items()],
            tables=[(n, spec.get("description", "")) for n, spec in self.tables.items()],
            has_tasks=self.has_tasks, n_excluded=len(excluded),
            excluded=[dict(subject=r.subject, task=r.task if r.task is not None else "",
                           reason=r.reason, source=r.source)
                      for r in excluded.head(self._HTML_MAX_EXCLUDED).itertuples()],
        )

    def _repr_html_(self) -> str:
        """HTML display in notebooks."""
        from ..templates import render
        return render("dataset_repr.html", **self._html_context())

    def __repr__(self) -> str:
        i = self.info()
        lines = [f"{type(self).__name__} ('{self.name}')"
                 + (f": {self.title}" if self.title else "")]
        if self.tracker:
            lines.append(f"  tracker:    {self.tracker}")
        if i["tasks"]:
            lines.append("  tasks:      " + ", ".join(
                f"{t} ({desc})" if desc else t for t, desc in i["tasks"].items()))
        rec = f"  subjects:   {i['subjects']}, recordings: {i['recordings']} "
        rec += (f"({_size_str(i['size'])})" if self.is_local else
                f"({_size_str(i['size'])}, {i['downloaded']} downloaded)")
        lines.append(rec)
        if i["excluded"]:
            lines.append(f"  excluded:   {i['excluded']} recordings (see excluded())")
        if i["tables"]:
            lines.append(f"  tables:     {', '.join(i['tables'])}")
        if self.license:
            lines.append(f"  license:    {self.license}")
        lines.append(f"  source:     {self.url or self.source or 'local'}")
        if i["citation"]:
            lines.append(f"  cite:       {i['citation']}")
        lines.append(f"  path:       {self.path}")
        if self.cache is not None:
            lines.append(f"  pypil:      {self.cache}")
        return "\n".join(lines)
