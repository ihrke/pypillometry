"""
Manifests of the open datasets.

A manifest lists the remote files of a dataset: their path in the
repository, size, checksum and download URL (for an rclone source: the
rclone path of the file). It is a tab-separated file in
``pypillometry/datasets/manifests/<name>.tsv``, made once with
:func:`make_manifest` and shipped with the package, so that the subjects and
files of a dataset are known without contacting the repository and each
download is checked against its checksum.
"""

import csv
import datetime
import json
import os
import shutil
import subprocess
from typing import Any, Optional

MANIFEST_DIR = os.path.join(os.path.dirname(__file__), "manifests")

_COLUMNS = ("path", "size", "hash", "url")


#: environment variables with the personal tokens (for private sources)
TOKEN_ENV = {"osf": "PYPILLOMETRY_OSF_TOKEN", "figshare": "PYPILLOMETRY_FIGSHARE_TOKEN"}


#: hash types of rclone listings, in order of preference
_RCLONE_HASHES = ("sha256", "sha1", "md5", "quickxor")


def _source_kind(source: str) -> str:
    kind, sep, ident = source.partition(":")
    if kind == "local" and sep:
        return kind
    if kind not in (*TOKEN_ENV, "rclone") or not ident \
            or (kind == "rclone" and ":" not in ident):
        raise ValueError(f"source must be 'osf:<project id>', "
                         f"'figshare:<item id>[/<version>]', "
                         f"'rclone:<remote>:<folder>' or 'local:[<folder>]', "
                         f"not '{source}'")
    return kind


def is_local(source: Optional[str]) -> bool:
    """`source` is a local folder (None or ``"local:[<folder>]"``)."""
    return source is None or _source_kind(source) == "local"


def local_folder(source: str) -> Optional[str]:
    """The folder of a ``"local:<folder>"`` source (``~`` expanded; None for
    ``"local:"``)."""
    folder = source.partition(":")[2]
    return os.path.expanduser(folder) if folder else None


def is_rclone(source: Optional[str]) -> bool:
    """`source` is an rclone remote (``"rclone:<remote>:<folder>"``)."""
    return bool(source) and _source_kind(source) == "rclone"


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
    An rclone source has no token (rclone logs in with the remote's
    configuration); a `token` is an error and `token_file` is ignored.
    """
    if _source_kind(source) == "rclone":
        if token:
            raise ValueError(f"'{source}' uses the login of the rclone remote "
                             "(rclone config), not a token")
        return None
    if _source_kind(source) == "local":
        if token:
            raise ValueError(f"'{source}' is a local folder and needs no token")
        return None
    if not token and token_file:
        return read_token_file(token_file)
    token = token or os.environ.get(TOKEN_ENV[_source_kind(source)]) or None
    return token.strip() if token else None


def auth_headers(source: str, token: Optional[str]) -> dict[str, str]:
    """HTTP headers that authenticate with `token` at the repository of `source`."""
    if not token or _source_kind(source) == "rclone":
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


def _rclone(args: list[str], source: str) -> str:
    """Run rclone with `args`; its output (error with rclone's message)."""
    exe = shutil.which("rclone")
    if exe is None:
        raise RuntimeError(f"Source '{source}' needs rclone, which is not "
                           "installed (https://rclone.org/install/)")
    res = subprocess.run([exe, *args], capture_output=True, text=True)
    if res.returncode != 0:
        remote = source.partition(":")[2].partition(":")[0]
        raise RuntimeError(
            f"rclone failed for '{source}': {res.stderr.strip()}\n"
            f"Is the remote '{remote}' configured (rclone config)? After an "
            f"expired login: rclone config reconnect {remote}:")
    return res.stdout


def _rclone_join(folder: str, path: str) -> str:
    return folder + path if folder.endswith((":", "/")) else f"{folder}/{path}"


def _rclone_rows(folder: str) -> list[tuple[str, int, str, str]]:
    listing = json.loads(_rclone(["lsjson", "-R", "--files-only", "--hash",
                                  folder], f"rclone:{folder}"))
    rows = []
    for f in listing:
        hashes = f.get("Hashes") or {}
        kind = next((k for k in _RCLONE_HASHES if hashes.get(k)), None)
        h = f"{kind}:{hashes[kind]}" if kind else ""
        rows.append((f["Path"], f["Size"], h, _rclone_join(folder, f["Path"])))
    return rows


def rclone_fetch(source: str, url: str, fname: str) -> str:
    """Copy the file `url` (an rclone path, see :func:`make_manifest`) of an
    rclone `source` to `fname`.

    rclone writes it under another name until it is complete and checks it
    against the checksum of the remote (if both sides have one in common).
    """
    os.makedirs(os.path.dirname(fname) or ".", exist_ok=True)
    _rclone(["copyto", "--retries", "3", url, fname], source)
    return fname


def make_manifest(source: str, fname: str, token: Optional[str] = None) -> str:
    """Write the manifest of a dataset (for adding a new dataset).

    Lists all files of an OSF project, a figshare item or a folder of an
    rclone remote, with their size, checksum and download URL (rclone: the
    rclone path), and writes them to `fname` (a TSV file).
    Datasets in pypillometry keep their manifest in
    ``pypillometry/datasets/manifests/<name>.tsv``.

    Parameters
    ----------
    source : str
        ``"osf:<project id>"`` (e.g., ``"osf:db8qh"``) or
        ``"figshare:<item id>[/<version>]"`` (e.g., ``"figshare:28776617/1"``)
        or ``"rclone:<remote>:<folder>"`` (e.g., ``"rclone:teams:General/data"``;
        any storage that rclone can read, such as MS Teams/SharePoint, with
        the login of the remote; needs `rclone <https://rclone.org>`_)
    fname : str
        the TSV file to write
    token : str, optional
        personal token for a private OSF project or figshare item (not
        written to the manifest); default: none (public); not for rclone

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
    if kind == "local":
        raise ValueError(f"'{source}' is a local folder, which has no manifest")
    if kind == "rclone":
        resolve_token(source, token)        # no token
        rows = _rclone_rows(ident)
    else:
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
        path -> dict with ``size`` (bytes), ``hash`` (``"sha256:..."``,
        ``"md5:..."``, rclone also ``"sha1:..."`` or ``"quickxor:..."``; None
        if unknown) and ``url``
    """
    files = {}
    with open(fname, newline="", encoding="utf-8") as f:
        lines = (line for line in f if not line.startswith("#"))
        for row in csv.DictReader(lines, delimiter="\t"):
            files[row["path"]] = {"size": int(row["size"] or 0),
                                  "hash": row["hash"] or None,
                                  "url": row["url"]}
    return files
