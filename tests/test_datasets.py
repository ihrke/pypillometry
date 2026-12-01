"""The open datasets (pp.datasets): shared machinery and the datasets."""
import hashlib
import os
import shutil
from unittest import mock

import numpy as np
import pytest

import pypillometry as pp
from pypillometry.datasets import OpenDataset, _base
from pypillometry.datasets._manifest import make_manifest, read_manifest


def _sha256(fname):
    with open(fname, "rb") as f:
        return "sha256:" + hashlib.sha256(f.read()).hexdigest()


class Dummy(OpenDataset, register=False):
    """Two tasks, three subjects (subject 10 has no task b), one table."""
    name = "dummy"
    title = "Dummy"
    citation = "Doe (2020)."
    doi = "10.1/x"
    tracker = "none"
    tasks = {"a": "task A", "b": "task B"}
    recording_pattern = r"rec/(?P<task>a|b)/sub-(?P<subject>\d+)\.pypil"
    tables = {"people": {"path": "people.tsv", "description": "people",
                         "read": {"sep": "\t"}, "subject_column": "Subject"},
              "trials_a": {"path": "trials_a.tsv", "description": "trials",
                           "read": {"sep": "\t"}}}
    participants_table = "people"
    trials_tables = {"a": "trials_a"}

    def _read(self, fname, subject, task):
        return pp.EyeData.from_file(fname)


@pytest.fixture
def remote(tmp_path):
    """The 'repository' (a folder), its manifest and a dataset served from it."""
    repo = tmp_path / "repo"
    files = {}
    for task, subjects in (("a", ["2", "10", "1"]), ("b", ["1", "2"])):
        for s in subjects:
            p = repo / "rec" / task / f"sub-{s}.pypil"
            p.parent.mkdir(parents=True, exist_ok=True)
            d = pp.EyeData(sampling_rate=10, left_pupil=np.full(20, float(s)),
                           name="raw", inplace=False)
            d.write_file(str(p))
            files[f"rec/{task}/sub-{s}.pypil"] = p
    (repo / "people.tsv").write_text("Subject\tage\n1\t20\n2\t30\n10\t40\n")
    (repo / "trials_a.tsv").write_text("subject\ttrial\trt\n1\t1\t.3\n1\t2\t.4\n2\t1\t.5\n")
    (repo / "other.txt").write_text("not a recording")
    for name in ("people.tsv", "trials_a.tsv", "other.txt"):
        files[name] = repo / name

    manifest = tmp_path / "dummy.tsv"
    with open(manifest, "w") as f:
        f.write("# test\npath\tsize\thash\turl\n")
        for path, p in sorted(files.items()):
            f.write(f"{path}\t{os.path.getsize(p)}\t{_sha256(p)}\t"
                    f"https://example.org/{path}\n")

    downloaded = []

    def downloader(url, output_file, pooch, check_only=False):
        path = url.removeprefix("https://example.org/")
        downloaded.append(path)
        shutil.copy(repo / path, output_file)

    def make(cache=None):
        ds = Dummy(cache_dir=str(cache or tmp_path / "cache"))
        ds.manifest_file = str(manifest)
        ds._downloader = downloader
        return ds

    return make, repo, downloaded


class TestRecordings:
    def test_subjects_and_recordings(self, remote):
        ds = remote[0]()
        assert ds.subjects() == ["1", "2", "10"]          # numeric order
        assert ds.subjects("b") == ["1", "2"]
        rec = ds.recordings()
        assert list(zip(rec.subject, rec.task)) == [
            ("1", "a"), ("1", "b"), ("2", "a"), ("2", "b"), ("10", "a")]
        assert not rec.cached.any()
        rec = ds.recordings(subjects=[2, 10], tasks="a")
        assert list(rec.subject) == ["2", "10"]
        with pytest.raises(ValueError, match="Unknown task"):
            ds.recordings(tasks="c")

    def test_load(self, remote):
        make, _, downloaded = remote
        ds = make()
        d = ds.load(2, "a")
        assert d.name == "dummy_sub-2_task-a"
        assert d.info["subject"] == "2" and d.info["task"] == "a"
        assert d.info["task_name"] == "task A" and d.info["dataset"] == "dummy"
        assert np.all(d.data["left_pupil"] == 2)
        ds.load("2", "a")
        assert downloaded == ["rec/a/sub-2.pypil"]     # second time: cached
        assert ds.recordings(2, "a").cached.all()
        with pytest.raises(ValueError, match="No recording"):
            ds.load(10, "b")
        with pytest.raises(ValueError, match="Unknown task"):
            ds.load(1, "c")

    def test_checksum(self, remote):
        make, repo, downloaded = remote
        ds = make()
        (repo / "rec" / "a" / "sub-1.pypil").write_bytes(b"corrupted")
        with pytest.raises(ValueError, match="(?i)hash"):
            ds.fetch("rec/a/sub-1.pypil")
        with pytest.raises(ValueError, match="not a file"):
            ds.fetch("missing.txt")

    def test_iterload_and_load_all(self, remote):
        make, repo, _ = remote
        ds = make()
        assert list(ds.load_all(tasks="b")) == [("1", "b"), ("2", "b")]
        (repo / "rec" / "a" / "sub-10.pypil").write_bytes(b"corrupted")
        with pytest.raises(ValueError):
            ds.load_all(tasks="a")
        got = [(s, t) for s, t, _ in ds.iterload(tasks="a", on_error="skip")]
        assert got == [("1", "a"), ("2", "a")]
        with pytest.raises(ValueError, match="on_error"):
            next(ds.iterload(on_error="ignore"))

    def test_download(self, remote):
        make, _, downloaded = remote
        ds = make()
        paths = ds.download(subjects="1", n_jobs=2)
        assert sorted(downloaded) == ["people.tsv", "rec/a/sub-1.pypil",
                                      "rec/b/sub-1.pypil", "trials_a.tsv"]
        assert all(os.path.isfile(p) for p in paths) and len(paths) == 4
        ds.download(subjects="1")
        assert len(downloaded) == 4                    # nothing new
        ds.download(tables=False)
        assert len(downloaded) == 7
        assert ds.files().cached.sum() == 7            # not other.txt
        assert list(ds.files("other").path) == ["other.txt"]

    def test_convert(self, remote, tmp_path):
        ds = remote[0]()
        out = tmp_path / "out"
        files = ds.convert(str(out), tasks="b")
        assert [os.path.basename(f) for f in files] == ["sub-1_task-b.pypil",
                                                        "sub-2_task-b.pypil"]
        d = pp.EyeData.from_file(files[0])
        assert d.name == "dummy_sub-1_task-b"
        mtime = os.path.getmtime(files[0])
        ds.convert(str(out), tasks="b")                # existing: skipped
        assert os.path.getmtime(files[0]) == mtime


class TestTables:
    def test_tables(self, remote):
        ds = remote[0]()
        people = ds.participants()
        assert list(people.index) == ["1", "2", "10"]   # subject IDs as str
        assert people.loc["10", "age"] == 40
        assert list(ds.trials("a", subject=1).rt) == [.3, .4]
        assert len(ds.trials("a")) == 3
        with pytest.raises(ValueError, match="No trial table"):
            ds.trials("b")
        with pytest.raises(ValueError, match="Unknown table"):
            ds.table("nothing")


class TestDescription:
    def test_info_and_repr(self, remote):
        ds = remote[0]()
        info = ds.info()
        assert (info["subjects"], info["recordings"], info["downloaded"]) == (3, 5, 0)
        assert ds.cite() == "Doe (2020). https://doi.org/10.1/x"
        assert "Dummy ('dummy')" in repr(ds)
        with pytest.raises(NotImplementedError):
            ds.preprocessing()

    def test_registry(self):
        assert "dummy" not in pp.datasets.list_datasets()   # register=False
        assert isinstance(pp.datasets.get("robison2022"), pp.datasets.RobisonBrewer2022)
        with pytest.raises(ValueError, match="Unknown dataset"):
            pp.datasets.get("nothing")

    def test_default_cache_dir(self):
        with mock.patch.dict("os.environ", {"XDG_CACHE_HOME": "/c"}):
            os.environ.pop(_base.DATA_DIR_ENV, None)
            assert pp.datasets.default_cache_dir("x") == os.path.join(
                "/c", "pypillometry", "datasets", "x")
        with mock.patch.dict("os.environ", {_base.DATA_DIR_ENV: "/data"}):
            assert pp.datasets.default_cache_dir("x") == os.path.join("/data", "x")
            assert pp.datasets.get("robison2022").cache_dir == os.path.join(
                "/data", "robison2022")


class TestManifest:
    def test_osf(self, tmp_path):
        listing = {
            os.path.join("Data", "a.tsv"): {"id": "osfstorage/abc", "size": 5,
                                            "md5": "m", "sha256": "s"},
            "b.txt": {"id": "osfstorage/def", "size": 3, "md5": "m2", "sha256": ""},
            "c.txt": {"id": "osfstorage/ghi", "size": 0, "md5": "", "sha256": ""},
        }
        fname = str(tmp_path / "m.tsv")
        with mock.patch("pypillometry.study.get_osf_project_files",
                        return_value=listing) as get:
            make_manifest("osf:xyz", fname)
        get.assert_called_once_with("xyz")
        m = read_manifest(fname)
        assert list(m) == ["Data/a.tsv", "b.txt", "c.txt"]
        assert m["Data/a.tsv"] == {"size": 5, "hash": "sha256:s",
                                   "url": "https://osf.io/download/abc/"}
        assert m["b.txt"]["hash"] == "md5:m2" and m["c.txt"]["hash"] is None

    def test_figshare(self, tmp_path):
        listing = {"x.pypil": {"id": 1, "download_url": "https://f/1", "size": 9,
                               "md5": "abc"}}
        fname = str(tmp_path / "m.tsv")
        with mock.patch("pypillometry.io.get_figshare_files",
                        return_value=listing) as get:
            make_manifest("figshare:123/2", fname)
        get.assert_called_once_with("123", 2)
        assert read_manifest(fname)["x.pypil"]["hash"] == "md5:abc"
        with pytest.raises(ValueError, match="source must be"):
            make_manifest("zenodo:1", fname)


class TestRobisonBrewer2022:
    """From the shipped manifest (no download)."""

    def test_recordings(self):
        ds = pp.datasets.RobisonBrewer2022()
        assert {t: len(ds.subjects(t)) for t in ds.tasks} == {"pxb": 260, "pvt": 257, "cd": 255}
        assert list(ds.recordings("1727").path) == [
            "Data/Eye data/pxb/raw/pxb_1727.tsv",
            "Data/Eye data/pvt/raw/pvt_eye_1727.tsv",
            "Data/Eye data/cd/raw/cd_eye_1727.tsv"]
        assert all(ds.manifest[p]["hash"] for p in ds.manifest)

    def test_tables_in_manifest(self):
        ds = pp.datasets.RobisonBrewer2022()
        for name, spec in ds.tables.items():
            assert spec["path"] in ds.manifest, name
        assert set(ds.trials_tables.values()) <= set(ds.tables)

    def test_preprocessing(self):
        p = pp.datasets.RobisonBrewer2022().preprocessing()
        assert isinstance(p, pp.Pipeline) and len(p) == 5
