"""
The shared machinery of the open datasets: :class:`OpenDataset`.

Each dataset is a subclass that describes the study (citation, tracker,
tasks), says which files are recordings and tables, and reads one recording
into an :class:`~pypillometry.EyeData` object. Listing, downloading
(with :mod:`pooch`: cached, checked against the checksums in the manifest),
loading and converting are the same for all datasets.
"""

import os
import re
from functools import cached_property
from typing import Iterator, Optional

from loguru import logger

from ..convenience import _user_cache_dir
from ._manifest import MANIFEST_DIR, read_manifest

_REGISTRY = {}

DATA_DIR_ENV = "PYPILLOMETRY_DATA_DIR"


def default_cache_dir(name: str) -> str:
    """Where dataset `name` is stored by default.

    ``$PYPILLOMETRY_DATA_DIR/<name>`` if the environment variable is set,
    else ``$XDG_CACHE_HOME/pypillometry/datasets/<name>``
    (``~/.cache/pypillometry/datasets/<name>``).
    """
    root = os.environ.get(DATA_DIR_ENV) or os.path.join(_user_cache_dir(), "datasets")
    return os.path.join(root, name)


def _as_list(x) -> Optional[list]:
    """None, one value or several values -> None or a list of str."""
    if x is None:
        return None
    if isinstance(x, (str, int)):
        return [str(x)]
    return [str(v) for v in x]


def _sort_key(s: str):
    """Numbers sort numerically ("2" before "10")."""
    return (0, int(s), "") if s.isdigit() else (1, 0, s)


def _size_str(nbytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1000 or unit == "GB":
            return f"{nbytes:.0f} {unit}" if unit == "B" else f"{nbytes:.1f} {unit}"
        nbytes /= 1000
    return ""


class OpenDataset:
    """An openly available dataset: download, load and convert its recordings.

    Get a dataset with :func:`pypillometry.datasets.get` (or its class,
    e.g., :class:`~pypillometry.datasets.RobisonBrewer2022`); all datasets
    have the same methods:

    - :meth:`subjects`, :attr:`tasks`, :meth:`recordings`: what is in it
    - :meth:`participants`, :meth:`table`, :meth:`trials`: tables of the study
      (demographics, behaviour, ...)
    - :meth:`load` one recording, :meth:`iterload` or :meth:`load_all` many,
      as :class:`~pypillometry.EyeData`, raw (not preprocessed)
    - :meth:`preprocessing`: suggested preprocessing, if the dataset has
      one (a :class:`~pypillometry.Pipeline`, applied with ``d | pipeline``)
    - :meth:`download`: the raw files, :meth:`convert`: write pypillometry
      files
    - :meth:`cite`, :meth:`info`

    The data are not part of pypillometry: they are downloaded from the
    repository of the study (OSF, figshare, ...) into `cache_dir` when they
    are first needed and reused later. Each file is checked against the
    checksum in the dataset's manifest (see
    :func:`~pypillometry.datasets.make_manifest`). Please cite the study
    (:meth:`cite`) when you use its data.

    Parameters
    ----------
    cache_dir : str, optional
        directory for the downloaded files (they keep their paths in the
        repository); default ``$PYPILLOMETRY_DATA_DIR/<name>`` or
        ``~/.cache/pypillometry/datasets/<name>``
        (see :func:`~pypillometry.datasets.default_cache_dir`)

    Notes
    -----
    A new dataset is a subclass (one module in ``pypillometry/datasets``)
    that sets the class attributes below and implements :meth:`_read` (and,
    optionally, :meth:`preprocessing`); its manifest is in
    ``pypillometry/datasets/manifests/<name>.tsv``.

    Attributes
    ----------
    name : str
        key of the dataset (e.g., ``"robison2022"``)
    title, description, citation, doi, url, license, tracker : str
        about the study (`url`: its repository)
    sampling_rate : float
        of the recordings (Hz)
    tasks : dict
        task -> description
    recording_pattern : str
        regular expression for the paths (in the manifest) of the recordings,
        with the groups ``subject`` and ``task``
    tables : dict
        table name -> dict with ``path`` (in the manifest), ``description``
        and ``read`` (keyword arguments for :func:`pandas.read_csv`)
    participants_table : str
        the table with one row per participant (demographics)
    subject_column : str
        the column with the subject ID in the tables (default ``"subject"``);
        a table can give its own as ``subject_column`` in `tables`
    trials_tables : dict
        task -> the table with one row per trial
    manifest_file : str
        the manifest; default ``pypillometry/datasets/manifests/<name>.tsv``
    """

    name: str = ""
    title: str = ""
    description: str = ""
    citation: str = ""
    doi: str = ""
    url: str = ""
    license: str = ""
    tracker: str = ""
    sampling_rate: Optional[float] = None
    tasks: dict = {}
    recording_pattern: str = ""
    tables: dict = {}
    participants_table: Optional[str] = None
    subject_column: str = "subject"
    trials_tables: dict = {}
    manifest_file: Optional[str] = None

    def __init_subclass__(cls, register: bool = True, **kwargs):
        # `register=False`: not listed by list_datasets() (e.g., in tests)
        super().__init_subclass__(**kwargs)
        if cls.name and register:
            _REGISTRY[cls.name] = cls

    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = os.path.abspath(cache_dir or default_cache_dir(self.name))
        self._downloader = None     # pooch downloader (None: by URL)

    # ------------------------------------------------------------------
    # to be implemented by each dataset

    def _read(self, fname: str, subject: str, task: str):
        """Read one (downloaded) recording into an EyeData object."""
        raise NotImplementedError(f"{type(self).__name__} does not implement _read()")

    def preprocessing(self, task: Optional[str] = None):
        """Suggested preprocessing of the recordings.

        A :class:`~pypillometry.Pipeline` that is applied with
        ``d | pipeline``. It is a starting point (see its steps with
        ``print(pipeline)``), not part of loading: :meth:`load` gives the
        raw data.

        Parameters
        ----------
        task : str, optional
            the task (if the suggestion differs between tasks)

        Returns
        -------
        Pipeline
        """
        raise NotImplementedError(f"no suggested preprocessing for '{self.name}'")

    # ------------------------------------------------------------------
    # files

    @cached_property
    def manifest(self) -> dict:
        """The remote files: path -> dict with ``size``, ``hash`` and ``url``."""
        return read_manifest(self.manifest_file
                             or os.path.join(MANIFEST_DIR, f"{self.name}.tsv"))

    def local_path(self, path: str) -> str:
        """Local path of the file `path` (in the manifest), downloaded or not."""
        return os.path.join(self.cache_dir, *path.split("/"))

    def _is_cached(self, path: str) -> bool:
        local = self.local_path(path)
        return os.path.isfile(local) and os.path.getsize(local) == self.manifest[path]["size"]

    def files(self, pattern: Optional[str] = None):
        """The remote files of the dataset.

        Parameters
        ----------
        pattern : str, optional
            regular expression; only files whose path contains a match

        Returns
        -------
        pandas.DataFrame
            ``path``, ``size`` (bytes), ``url`` and ``cached`` (already
            downloaded)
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
            path=self.cache_dir, base_url="",
            registry={p: f["hash"] for p, f in self.manifest.items()},
            urls={p: f["url"] for p, f in self.manifest.items()},
            retry_if_failed=3)

    def fetch(self, path: str, progressbar: Optional[bool] = None) -> str:
        """Download one file of the dataset (or use the cached copy).

        The file is checked against its checksum and downloaded again if it
        does not match.

        Parameters
        ----------
        path : str
            path of the file in the repository (see :meth:`files`)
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
        if progressbar is None:
            from ..logging import _show_progress
            progressbar = _show_progress()
        if not self._is_cached(path):
            logger.info(f"Downloading '{path}' of '{self.name}' to {self.cache_dir}")
        downloader = self._downloader
        if downloader is None:
            import pooch
            downloader = pooch.HTTPDownloader(progressbar=progressbar, timeout=60)
        return self._pooch().fetch(path, downloader=downloader)

    def download(self, subjects=None, tasks=None, tables: bool = True,
                 n_jobs: int = 4) -> list:
        """Download the recordings (and tables) of the dataset.

        Files that are already downloaded are skipped; with the default
        arguments, everything is downloaded (see :meth:`info` for the size).

        Parameters
        ----------
        subjects : str or list, optional
            only these subjects; default all
        tasks : str or list, optional
            only these tasks; default all
        tables : bool, optional
            also download all tables (:attr:`tables`)
        n_jobs : int, optional
            number of files downloaded at the same time

        Returns
        -------
        list of str
            local paths of the files
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from tqdm import tqdm
        from ..logging import _show_progress
        paths = list(self.recordings(subjects, tasks)["path"])
        if tables:
            paths += [t["path"] for t in self.tables.values()]
        todo = [p for p in paths if not self._is_cached(p)]
        if todo:
            size = sum(self.manifest[p]["size"] for p in todo)
            logger.info(f"Downloading {len(todo)} files ({_size_str(size)}) of "
                        f"'{self.name}' to {self.cache_dir}")
            with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as pool, \
                 tqdm(total=len(todo), desc=f"Downloading {self.name}", unit="file",
                      disable=not _show_progress()) as pbar:
                futures = [pool.submit(self.fetch, p, False) for p in todo]
                for fut in as_completed(futures):
                    fut.result()
                    pbar.update(1)
        return [self.local_path(p) for p in paths]

    # ------------------------------------------------------------------
    # recordings

    @cached_property
    def _recording_index(self) -> list:
        """(subject, task, path) of each recording in the manifest."""
        if not self.recording_pattern:
            return []
        rx = re.compile(self.recording_pattern)
        rows = []
        for path in self.manifest:
            m = rx.fullmatch(path)
            if m:
                rows.append((m.group("subject"), m.group("task"), path))
        rows.sort(key=lambda r: (_sort_key(r[0]), list(self.tasks).index(r[1])
                                 if r[1] in self.tasks else len(self.tasks), r[1]))
        return rows

    def recordings(self, subjects=None, tasks=None):
        """The recordings: one per subject and task.

        Parameters
        ----------
        subjects : str or list, optional
            only these subjects; default all
        tasks : str or list, optional
            only these tasks; default all

        Returns
        -------
        pandas.DataFrame
            ``subject``, ``task``, ``path`` (in the repository), ``size``
            (bytes) and ``cached`` (already downloaded)
        """
        import pandas as pd
        subjects, tasks = _as_list(subjects), _as_list(tasks)
        if tasks is not None:
            unknown = sorted(set(tasks) - {t for _, t, _ in self._recording_index})
            if unknown:
                raise ValueError(f"Unknown task(s) {unknown} in '{self.name}'; "
                                 f"available: {list(self.tasks)}")
        rows = [{"subject": s, "task": t, "path": p, "size": self.manifest[p]["size"],
                 "cached": self._is_cached(p)}
                for s, t, p in self._recording_index
                if (subjects is None or s in subjects) and (tasks is None or t in tasks)]
        return pd.DataFrame(rows, columns=["subject", "task", "path", "size", "cached"])

    def subjects(self, task: Optional[str] = None) -> list:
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
        subs = {s for s, t, _ in self._recording_index if task is None or t == str(task)}
        return sorted(subs, key=_sort_key)

    def _recording_path(self, subject, task) -> str:
        subject, task = str(subject), str(task)
        for s, t, p in self._recording_index:
            if s == subject and t == task:
                return p
        if task not in self.tasks:
            raise ValueError(f"Unknown task '{task}' in '{self.name}'; "
                             f"available: {list(self.tasks)}")
        raise ValueError(f"No recording of subject '{subject}' in task '{task}' "
                         f"of '{self.name}' (see subjects('{task}'))")

    def load(self, subject, task: str):
        """Load one recording (raw, not preprocessed).

        The file is downloaded if needed. ``d.info`` holds the dataset,
        subject and task.

        Parameters
        ----------
        subject : str or int
            subject ID (see :meth:`subjects`)
        task : str
            task (see :attr:`tasks`)

        Returns
        -------
        EyeData
            named ``<dataset>_sub-<subject>_task-<task>``
        """
        subject, task = str(subject), str(task)
        fname = self.fetch(self._recording_path(subject, task))
        d = self._read(fname, subject, task)
        d.name = f"{self.name}_sub-{subject}_task-{task}"
        d.info.update(dataset=self.name, study=self.citation, url=self.url,
                      subject=subject, task=task,
                      task_name=self.tasks.get(task, ""), tracker=self.tracker)
        return d

    def iterload(self, subjects=None, tasks=None, on_error: str = "raise") -> Iterator:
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
            ``(subject, task, d)`` with `d` an EyeData object

        Examples
        --------
        >>> ds = pp.datasets.get("robison2022")  # doctest: +SKIP
        >>> for subject, task, d in ds.iterload(tasks="pvt"):  # doctest: +SKIP
        ...     print(subject, d.data["left_pupil"].mean())
        """
        if on_error not in ("raise", "skip"):
            raise ValueError(f"on_error must be 'raise' or 'skip', not '{on_error}'")
        for subject, task in self.recordings(subjects, tasks)[["subject", "task"]].itertuples(index=False):
            try:
                d = self.load(subject, task)
            except Exception as e:
                if on_error == "raise":
                    raise
                logger.warning(f"Skipping subject '{subject}', task '{task}' of "
                               f"'{self.name}': {e}")
                continue
            yield subject, task, d

    def load_all(self, subjects=None, tasks=None, on_error: str = "raise") -> dict:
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
            ``(subject, task)`` -> EyeData
        """
        return {(s, t): d for s, t, d in self.iterload(subjects, tasks, on_error)}

    def convert(self, out_dir: str, subjects=None, tasks=None, overwrite: bool = False,
                on_error: str = "raise") -> list:
        """Write recordings as pypillometry files (raw, not preprocessed).

        Files are named ``sub-<subject>_task-<task>.pypil``; existing files
        are skipped unless `overwrite` is True. Read them with
        :meth:`EyeData.from_file <pypillometry.EyeData.from_file>`.

        Parameters
        ----------
        out_dir : str
            output directory (created if needed)
        subjects, tasks, on_error
            see :meth:`iterload`
        overwrite : bool, optional
            replace existing files

        Returns
        -------
        list of str
            the files (written now or before)
        """
        os.makedirs(out_dir, exist_ok=True)
        out = []
        for subject, task in self.recordings(subjects, tasks)[["subject", "task"]].itertuples(index=False):
            fname = os.path.join(out_dir, f"sub-{subject}_task-{task}.pypil")
            if os.path.exists(fname) and not overwrite:
                out.append(fname)
                continue
            for _, _, d in self.iterload(subject, task, on_error):
                d.write_file(fname)
                out.append(fname)
        return out

    # ------------------------------------------------------------------
    # tables

    def table(self, name: str):
        """Load a table of the study (see :attr:`tables`).

        Parameters
        ----------
        name : str
            name of the table

        Returns
        -------
        pandas.DataFrame
            the subject column (if any) holds strings, like :meth:`subjects`
        """
        import pandas as pd
        if name not in self.tables:
            raise ValueError(f"Unknown table '{name}' in '{self.name}'; "
                             f"available: {list(self.tables)}")
        spec = self.tables[name]
        col = spec.get("subject_column", self.subject_column)
        df = pd.read_csv(self.fetch(spec["path"]), **spec.get("read", {}))
        if col in df.columns:
            df[col] = df[col].astype(str)
        return df

    def participants(self):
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

    def trials(self, task: str, subject=None):
        """The behaviour in `task`, one row per trial.

        Parameters
        ----------
        task : str
            the task (see :attr:`trials_tables` for the tasks with trials)
        subject : str or list, optional
            only these subjects

        Returns
        -------
        pandas.DataFrame
        """
        if task not in self.trials_tables:
            raise ValueError(f"No trial table for task '{task}' in '{self.name}'; "
                             f"available: {list(self.trials_tables)}")
        name = self.trials_tables[task]
        df = self.table(name)
        subjects = _as_list(subject)
        if subjects is not None:
            col = self.tables[name].get("subject_column", self.subject_column)
            df = df[df[col].isin(subjects)].reset_index(drop=True)
        return df

    # ------------------------------------------------------------------
    # description

    def cite(self) -> str:
        """The reference of the study (please cite it when you use the data)."""
        return self.citation + (f" https://doi.org/{self.doi}" if self.doi else "")

    def info(self) -> dict:
        """A summary of the dataset.

        Returns
        -------
        dict
            name, title, citation, url, license, tracker, sampling rate,
            tasks, number of subjects and recordings, size and how much of it
            is downloaded, tables and cache directory
        """
        recs = self._recording_index
        return {
            "name": self.name, "title": self.title, "description": self.description,
            "citation": self.cite(), "url": self.url, "license": self.license,
            "tracker": self.tracker, "sampling_rate": self.sampling_rate,
            "tasks": dict(self.tasks), "subjects": len(self.subjects()),
            "recordings": len(recs),
            "size": sum(self.manifest[p]["size"] for _, _, p in recs),
            "downloaded": sum(self._is_cached(p) for _, _, p in recs),
            "tables": list(self.tables), "cache_dir": self.cache_dir,
        }

    def __repr__(self) -> str:
        i = self.info()
        tasks = ", ".join(f"{t} ({desc})" for t, desc in i["tasks"].items())
        lines = [
            f"{type(self).__name__} ('{self.name}'): {self.title}",
            f"  tracker:    {self.tracker}",
            f"  tasks:      {tasks}",
            f"  subjects:   {i['subjects']}, recordings: {i['recordings']} "
            f"({_size_str(i['size'])}, {i['downloaded']} downloaded)",
            f"  tables:     {', '.join(i['tables'])}",
            f"  license:    {self.license}",
            f"  source:     {self.url}",
            f"  cite:       {i['citation']}",
            f"  cache_dir:  {self.cache_dir}",
        ]
        return "\n".join(lines)
