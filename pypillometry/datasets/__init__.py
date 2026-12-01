"""
Openly available datasets: download, load and convert whole studies.

Each dataset is an :class:`OpenDataset` with the same methods (subjects,
tasks, tables, loading, downloading, converting), so that one set of
functions works for all studies::

    import pypillometry as pp

    pp.datasets.list_datasets()               # the available datasets
    ds = pp.datasets.get("robison2022")
    ds                                        # summary: tasks, subjects, size
    ds.participants()                         # demographics
    d = ds.load("1727", "pvt")                # one recording (raw)
    d = d | ds.preprocessing()                # suggested preprocessing
    ds.download(tasks="pxb")                  # all files of a task
    ds.convert("pypil_files", tasks="pxb")    # as pypillometry files

The data are not part of pypillometry: they are downloaded from the
repository of each study (OSF, figshare, ...) when they are needed and
kept in a cache (see :func:`default_cache_dir`). Please cite the study
(``ds.cite()``) when you use its data.

Adding a dataset
----------------
A new dataset is a module in ``pypillometry/datasets`` with a subclass of
:class:`OpenDataset` (see :mod:`pypillometry.datasets.robison2022`), plus
its manifest in ``pypillometry/datasets/manifests/<name>.tsv`` made with
:func:`make_manifest`; the module is imported below.
"""

from ._base import OpenDataset, default_cache_dir, _REGISTRY
from ._manifest import make_manifest, read_manifest

# the datasets (each module registers its class)
from .robison2022 import RobisonBrewer2022

__all__ = [
    "list_datasets", "get", "OpenDataset", "default_cache_dir",
    "make_manifest", "read_manifest",
    "RobisonBrewer2022",
]


def list_datasets():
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


def get(name: str, cache_dir=None) -> OpenDataset:
    """A dataset by name (see :func:`list_datasets`).

    Parameters
    ----------
    name : str
        name of the dataset (e.g., ``"robison2022"``)
    cache_dir : str, optional
        directory for the downloaded files; default
        :func:`default_cache_dir`

    Returns
    -------
    OpenDataset

    Examples
    --------
    >>> import pypillometry as pp
    >>> ds = pp.datasets.get("robison2022")
    >>> ds.tasks["pvt"]
    'psychomotor vigilance task'
    """
    if name not in _REGISTRY:
        raise ValueError(f"Unknown dataset '{name}'; available: {list(_REGISTRY)}")
    return _REGISTRY[name](cache_dir=cache_dir)
