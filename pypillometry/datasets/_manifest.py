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
from typing import Any, Optional

MANIFEST_DIR = os.path.join(os.path.dirname(__file__), "manifests")

_COLUMNS = ("path", "size", "hash", "url")


#: environment variables with the personal tokens (for private sources)
TOKEN_ENV = {"osf": "PYPILLOMETRY_OSF_TOKEN", "figshare": "PYPILLOMETRY_FIGSHARE_TOKEN"}


def _source_kind(source: str) -> str:
    kind, _, ident = source.partition(":")
    if kind not in TOKEN_ENV or not ident:
        raise ValueError(f"source must be 'osf:<project id>' or "
                         f"'figshare:<item id>[/<version>]', not '{source}'")
    return kind


def read_token_file(fname: str) -> str:
    """The token in a file (its first line; ``~`` is expanded).

    A warning is logged if the file can be read by other users.
    """
    from loguru import logger
    fname = os.path.expanduser(fname)
    if not os.path.isfile(fname):
        raise FileNotFoundError(f"Token file '{fname}' does not exist")
    if os.name == "posix" and os.stat(fname).st_mode & 0o077:
        logger.warning(f"Token file '{fname}' can be read by other users "
                       f"(chmod 600 '{fname}')")
    with open(fname, encoding="utf-8") as f:
        token = f.readline().strip()
    if not token:
        raise ValueError(f"Token file '{fname}' is empty")
    return token


def resolve_token(source: str, token: Optional[str] = None,
                  token_file: Optional[str] = None) -> Optional[str]:
    """The token for `source`.

    In this order: `token`, the first line of `token_file`, the environment
    variable (``PYPILLOMETRY_OSF_TOKEN`` for OSF,
    ``PYPILLOMETRY_FIGSHARE_TOKEN`` for figshare); None if there is none.
    """
    if not token and token_file:
        return read_token_file(token_file)
    token = token or os.environ.get(TOKEN_ENV[_source_kind(source)]) or None
    return token.strip() if token else None


def auth_headers(source: str, token: Optional[str]) -> dict[str, str]:
    """HTTP headers that authenticate with `token` at the repository of `source`."""
    if not token:
        return {}
    if _source_kind(source) == "osf":
        return {"Authorization": f"Bearer {token}"}
    return {"Authorization": f"token {token}"}


def _osf_rows(project: str, token: Optional[str] = None
              ) -> list[tuple[str, int, str, str]]:
    from ..io import get_osf_project_files, osf_authenticate
    rows = []
    if token:
        with osf_authenticate(token, validate=False) as session:
            listing = get_osf_project_files(project, session=session)
    else:
        listing = get_osf_project_files(project)
    for path, f in listing.items():
        file_id = f["id"].rsplit("/", 1)[-1]
        if f.get("sha256"):
            h = f"sha256:{f['sha256']}"
        elif f.get("md5"):
            h = f"md5:{f['md5']}"
        else:
            h = ""
        # with a token: the storage URL, which takes the token directly
        # (osf.io/download/ redirects to another host, which drops it)
        url = (f"https://files.osf.io/v1/resources/{project}/providers/"
               f"osfstorage/{file_id}" if token else
               f"https://osf.io/download/{file_id}/")
        rows.append((path.replace(os.sep, "/"), f["size"], h, url))
    return rows


def _figshare_rows(item: str, token: Optional[str] = None
                   ) -> list[tuple[str, int, str, str]]:
    from ..io import get_figshare_files
    article, _, version = item.partition("/")
    version = int(version) if version else None
    files = (get_figshare_files(article, version, token=token) if token else
             get_figshare_files(article, version))
    return [(name, f["size"], f"md5:{f['md5']}" if f["md5"] else "", f["download_url"])
            for name, f in files.items()]


def make_manifest(source: str, fname: str, token: Optional[str] = None) -> str:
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
    token : str, optional
        personal token for a private OSF project or figshare item (not
        written to the manifest); default: none (public)

    Returns
    -------
    str
        `fname`

    Examples
    --------
    >>> make_manifest("osf:db8qh", "robison2022.tsv")  # doctest: +SKIP
    'robison2022.tsv'
    """
    kind = _source_kind(source)
    ident = source.partition(":")[2]
    rows = (_osf_rows if kind == "osf" else _figshare_rows)(ident, token)
    rows.sort()
    with open(fname, "w", newline="", encoding="utf-8") as f:
        f.write("# pypillometry dataset manifest\n")
        f.write(f"# source: {source}\n")
        f.write(f"# created: {datetime.date.today().isoformat()}\n")
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(_COLUMNS)
        w.writerows(rows)
    return fname


def manifest_source(fname: str) -> Optional[str]:
    """The source in the header of a manifest (None if it has none)."""
    with open(fname, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                return None
            if line.startswith("# source:"):
                return line.partition(":")[2].strip()
    return None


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
