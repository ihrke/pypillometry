"""
Openly available datasets: download, load and convert whole studies.

Each dataset is a :class:`Dataset` with the same methods (subjects,
tasks, tables, loading, downloading, converting), so that one set of
functions works for all studies::

    import pypillometry as pp

    pp.datasets.list_datasets()               # the available datasets
    ds = pp.datasets.get("robison2022")
    ds                                        # summary: tasks, subjects, size
    ds.participants()                         # demographics
    d = ds.load("1727", "pvt")                # one recording (raw)
    ds.download(tasks="pxb")                  # all recordings of a task
    ds.convert("pypil_files", tasks="pxb")    # copies as pypillometry files
    ds2 = ds.exclude(["1727"], reason="...")  # leave out subjects/recordings
    dsp = ds.preprocessed(cache="prep")       # all recordings preprocessed
    # fixes of single recordings: see fix() and Dataset.checkpoint()

The data are not part of pypillometry: they are downloaded from the
repository of each study (OSF, figshare, ...) when they are needed and
kept in a cache as pypillometry files (see :func:`default_cache_dir` and
:class:`Dataset`). Please cite the study
(``ds.cite()``) when you use its data.

Adding a dataset
----------------
A new dataset is a module in ``pypillometry/datasets`` with a subclass of
:class:`Dataset` (see :mod:`pypillometry.datasets.robison2022`), plus
its manifest in ``pypillometry/datasets/manifests/<name>.tsv`` made with
:func:`make_manifest`; the class is added to the list below. For your own
study, a subclass in your own code is enough (see :class:`Dataset`).
"""

from typing import TYPE_CHECKING

from ._base import Dataset, Exclude, default_cache_dir
from ._fixes import fix
from ._preprocessed import PreprocessedDataset
from ._manifest import make_manifest, read_manifest

# the datasets that come with pypillometry
from .robison2022 import RobisonBrewer2022
from .rlmw import RLMW

if TYPE_CHECKING:
    from ..table import RecordDict

_REGISTRY = {cls.name: cls for cls in (RobisonBrewer2022, RLMW)}

__all__ = [
    "list_datasets", "get", "Dataset", "PreprocessedDataset", "Exclude", "fix",
    "default_cache_dir",
    "make_manifest", "read_manifest",
    "RobisonBrewer2022", "RLMW",
]


def list_datasets() -> "RecordDict":
    """The available datasets.

    Returns
    -------
    RecordDict
        name -> title, tracker, tasks, number of subjects, size and license;
        displayed as a table

    Examples
    --------
    >>> import pypillometry as pp
    >>> "robison2022" in pp.datasets.list_datasets()
    True
    """
    from ..table import RecordDict
    from ._base import _size_str
    rows = {}
    for name, cls in _REGISTRY.items():
        i = cls().info()
        rows[name] = {"title": i["title"], "tracker": i["tracker"],
                      "tasks": ", ".join(i["tasks"]), "subjects": i["subjects"],
                      "size": _size_str(i["size"]), "license": i["license"]}
    return RecordDict(rows, index_names=("dataset",))


def get(name: str, path=None, keep_raw: bool = False) -> Dataset:
    """A dataset by name (see :func:`list_datasets`).

    Parameters
    ----------
    name : str
        name of the dataset (e.g., ``"robison2022"``)
    path : str, optional
        folder for the downloaded files; default
        :func:`default_cache_dir`
    keep_raw : bool, optional
        keep the raw files after converting the recordings (see
        :class:`Dataset`)

    Returns
    -------
    Dataset

    Examples
    --------
    >>> import pypillometry as pp
    >>> ds = pp.datasets.get("robison2022")
    >>> ds.tasks["pvt"]
    'psychomotor vigilance task'
    """
    if name not in _REGISTRY:
        raise ValueError(f"Unknown dataset '{name}'; available: {list(_REGISTRY)}")
    return _REGISTRY[name](path=path, keep_raw=keep_raw)
