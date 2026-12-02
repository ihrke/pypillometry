"""
Manifests of the open datasets.

A manifest lists the remote files of a dataset: their path in the
repository, size, checksum and download URL. It is a tab-separated file in
``pypillometry/datasets/manifests/<name>.tsv``, made once with
:func:`make_manifest` and shipped with the package, so that the subjects and
files of a dataset are known without contacting the repository and each
download is checked against its checksum.
"""

import csv
import datetime
import os
from typing import Any

MANIFEST_DIR = os.path.join(os.path.dirname(__file__), "manifests")

_COLUMNS = ("path", "size", "hash", "url")


def _osf_rows(project: str) -> list[tuple[str, int, str, str]]:
    from ..io import get_osf_project_files
    rows = []
    for path, f in get_osf_project_files(project).items():
        file_id = f["id"].rsplit("/", 1)[-1]
        if f.get("sha256"):
            h = f"sha256:{f['sha256']}"
        elif f.get("md5"):
            h = f"md5:{f['md5']}"
        else:
            h = ""
        rows.append((path.replace(os.sep, "/"), f["size"], h,
                     f"https://osf.io/download/{file_id}/"))
    return rows


def _figshare_rows(item: str) -> list[tuple[str, int, str, str]]:
    from ..io import get_figshare_files
    article, _, version = item.partition("/")
    files = get_figshare_files(article, int(version) if version else None)
    return [(name, f["size"], f"md5:{f['md5']}" if f["md5"] else "", f["download_url"])
            for name, f in files.items()]


def make_manifest(source: str, fname: str) -> str:
    """Write the manifest of a dataset (for adding a new dataset).

    Lists all files of an OSF project or a figshare item, with their size,
    checksum and download URL, and writes them to `fname` (a TSV file).
    Datasets in pypillometry keep their manifest in
    ``pypillometry/datasets/manifests/<name>.tsv``.

    Parameters
    ----------
    source : str
        ``"osf:<project id>"`` (e.g., ``"osf:db8qh"``) or
        ``"figshare:<item id>[/<version>]"`` (e.g., ``"figshare:28776617/1"``)
    fname : str
        the TSV file to write

    Returns
    -------
    str
        `fname`

    Examples
    --------
    >>> make_manifest("osf:db8qh", "robison2022.tsv")  # doctest: +SKIP
    'robison2022.tsv'
    """
    kind, _, ident = source.partition(":")
    if kind == "osf" and ident:
        rows = _osf_rows(ident)
    elif kind == "figshare" and ident:
        rows = _figshare_rows(ident)
    else:
        raise ValueError(f"source must be 'osf:<project id>' or "
                         f"'figshare:<item id>[/<version>]', not '{source}'")
    rows.sort()
    with open(fname, "w", newline="", encoding="utf-8") as f:
        f.write("# pypillometry dataset manifest\n")
        f.write(f"# source: {source}\n")
        f.write(f"# created: {datetime.date.today().isoformat()}\n")
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(_COLUMNS)
        w.writerows(rows)
    return fname


def read_manifest(fname: str) -> dict[str, dict[str, Any]]:
    """The files in a manifest (see :func:`make_manifest`).

    Parameters
    ----------
    fname : str
        the manifest (TSV file)

    Returns
    -------
    dict
        path -> dict with ``size`` (bytes), ``hash`` (``"sha256:..."`` or
        ``"md5:..."``; None if unknown) and ``url``
    """
    files = {}
    with open(fname, newline="", encoding="utf-8") as f:
        lines = (line for line in f if not line.startswith("#"))
        for row in csv.DictReader(lines, delimiter="\t"):
            files[row["path"]] = {"size": int(row["size"] or 0),
                                  "hash": row["hash"] or None,
                                  "url": row["url"]}
    return files
