"""The datasets (pp.datasets): shared machinery and the datasets."""
import hashlib
import json
import os
import re
import shutil
from unittest import mock

import numpy as np
import pytest

import pypillometry as pp
from pypillometry.datasets import Dataset, _base, _manifest
from pypillometry.datasets._manifest import make_manifest, read_manifest
from pypillometry.viewer._reference import ReferenceLine


def _sha256(fname):
    with open(fname, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _write_recording(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    pp.EyeData(sampling_rate=10, left_pupil=np.full(20, float(value)),
               name="raw", inplace=False).write_file(str(p))


def _make_repo(repo):
    """Two tasks, three subjects (subject 10 has no task b), tables, trials."""
    for task, subjects in (("a", ["2", "10", "1"]), ("b", ["1", "2"])):
        for s in subjects:
            _write_recording(repo / "rec" / task / f"sub-{s}.pypil", s)
    (repo / "people.tsv").write_text("Subject\tage\n1\t20\n2\t30\n10\t40\n")
    (repo / "trials_a.tsv").write_text("subject\ttrial\trt\n1\t1\t.3\n1\t2\t.4\n2\t1\t.5\n")
    (repo / "beh").mkdir()
    (repo / "beh" / "b_1.csv").write_text("# header\ntrial,rt\n1,.1\n2,.2\n")
    (repo / "beh" / "b_2.csv").write_text("# header\ntrial,rt\n1,.3\n")
    (repo / "other.txt").write_text("not a recording")


class Dummy(Dataset):
    name = "dummy"
    source = "osf:test"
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
    trials_tables = {"a": "trials_a",
                     "b": {"pattern": r"beh/b_(?P<subject>\d+)\.csv",
                           "read": {"comment": "#"}}}

    def read_recording(self, files, subject, task):
        return pp.EyeData.from_file(files["recording"])


@pytest.fixture
def remote(tmp_path):
    """A remote dataset, served from a folder (the 'repository')."""
    repo = tmp_path / "repo"
    _make_repo(repo)
    files = {str(p.relative_to(repo)).replace(os.sep, "/"): p
             for p in repo.rglob("*") if p.is_file()}
    manifest = tmp_path / "dummy.tsv"
    with open(manifest, "w") as f:
        f.write("# test\npath\tsize\thash\turl\n")
        for path, p in sorted(files.items()):
            f.write(f"{path}\t{os.path.getsize(p)}\tsha256:{_sha256(p)}\t"
                    f"https://example.org/{path}\n")

    downloaded = []

    def downloader(url, output_file, pooch, check_only=False):
        path = url.removeprefix("https://example.org/")
        downloaded.append(path)
        shutil.copy(repo / path, output_file)

    def make(path=None):
        ds = Dummy(path=str(path or tmp_path / "cache"))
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
        assert list(rec.columns) == ["subject", "task", "recording", "size", "cached"]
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
        with pytest.raises(ValueError, match="Give the task"):
            ds.load(1)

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
        assert sorted(downloaded) == ["beh/b_1.csv", "people.tsv", "rec/a/sub-1.pypil",
                                      "rec/b/sub-1.pypil", "trials_a.tsv"]
        assert all(os.path.isfile(p) for p in paths) and len(paths) == 5
        ds.download(subjects="1")
        assert len(downloaded) == 5                    # nothing new
        ds.download(tables=False)
        assert len(downloaded) == 8
        assert ds.files().cached.sum() == 8            # not beh/b_2.csv, other.txt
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


class DummyRaw(Dummy):
    """Raw files that are not pypillometry files (converted)."""
    recording_pattern = r"rec/(?P<task>a|b)/sub-(?P<subject>\d+)\.dat"


@pytest.fixture
def remote_raw(remote):
    """`remote` with the recordings as ``.dat`` files."""
    make, repo, downloaded = remote
    for p in list(repo.rglob("*.pypil")):
        p.rename(p.with_suffix(".dat"))
    manifest = make().manifest_file
    with open(manifest) as f:
        text = f.read().replace(".pypil", ".dat")
    with open(manifest, "w") as f:
        f.write(text)

    def make_raw(path=None, **kwargs):
        ds = make(path)
        new = DummyRaw(path=ds.path, **kwargs)
        new.manifest_file, new._downloader = ds.manifest_file, ds._downloader
        return new

    return make_raw, repo, downloaded


class TestConverted:
    """Recordings kept as pypillometry files (the second reader)."""

    def test_load_converts(self, remote_raw):
        make, _, downloaded = remote_raw
        ds = make()
        d = ds.load(2, "a")
        fname = os.path.join(ds.path, "pypil", "sub-2_task-a.pypil")
        assert os.path.isfile(fname)
        assert not os.path.exists(ds.local_path("rec/a/sub-2.dat"))   # raw deleted
        assert not os.path.exists(ds.local_path("rec"))             # empty folders too
        assert not ds.files("sub-2.dat").cached.any()
        assert ds.recordings(2, "a").cached.all() and ds.info()["downloaded"] == 1
        with mock.patch.object(ds, "read_recording", side_effect=AssertionError):
            d2 = ds.load(2, "a")                       # from the pypil file
        assert downloaded == ["rec/a/sub-2.dat"]
        assert d2.name == d.name and d2.info["task_name"] == "task A"
        assert np.all(d2.data["left_pupil"] == 2)
        # a new dataset object with the same folder needs no raw files
        assert np.all(make().load(2, "a").data["left_pupil"] == 2)
        assert downloaded == ["rec/a/sub-2.dat"]
        assert "pypil:" in repr(ds) and ds.info()["cache"] == os.path.dirname(fname)

    def test_keep_raw(self, remote_raw):
        ds = remote_raw[0](keep_raw=True)
        ds.load(2, "a")
        assert os.path.isfile(ds.local_path("rec/a/sub-2.dat"))
        assert os.path.isfile(os.path.join(ds.cache, "sub-2_task-a.pypil"))

    def test_read_error_keeps_raw(self, remote_raw):
        ds = remote_raw[0]()
        with mock.patch.object(ds, "read_recording", side_effect=OSError("bad")):
            with pytest.raises(OSError, match="bad"):
                ds.load(2, "a")
        assert os.path.isfile(ds.local_path("rec/a/sub-2.dat"))
        assert not os.path.exists(os.path.join(ds.cache, "sub-2_task-a.pypil"))

    def test_download(self, remote_raw):
        make, _, downloaded = remote_raw
        ds = make()
        paths = ds.download(subjects="1", tables=False, n_jobs=2)
        assert [os.path.basename(p) for p in paths] == ["sub-1_task-a.pypil",
                                                       "sub-1_task-b.pypil"]
        assert sorted(downloaded) == ["rec/a/sub-1.dat", "rec/b/sub-1.dat"]
        assert not ds.files("dat").cached.any()
        with mock.patch.object(_base.logger, "info") as info:
            assert ds.download(subjects="1", tables=False) == paths
        assert len(downloaded) == 2                    # not downloaded again
        assert any("already converted" in c.args[0] for c in info.call_args_list)
        mtime = os.path.getmtime(paths[0])
        os.utime(paths[0], (mtime - 100, mtime - 100))
        ds.download(subjects="1", tables=False, overwrite=True)
        assert len(downloaded) == 4
        assert os.path.getmtime(paths[0]) > mtime - 100

    def test_convert(self, remote_raw, tmp_path):
        make, _, downloaded = remote_raw
        ds = make()
        files = ds.convert(tasks="b")                  # into the cache
        assert files == [os.path.join(ds.cache, f"sub-{s}_task-b.pypil") for s in "12"]
        assert sorted(downloaded) == ["rec/b/sub-1.dat", "rec/b/sub-2.dat"]
        out = ds.convert(str(tmp_path / "out"), tasks="b")   # copies
        assert len(downloaded) == 2
        assert pp.EyeData.from_file(out[0]).name == "dummy_sub-1_task-b"

    def test_not_converted(self, remote_raw):
        class NotConverted(DummyRaw):
            cache_recordings = False
        make, _, _ = remote_raw
        ds = make()
        ds2 = NotConverted(path=ds.path)
        ds2.manifest_file, ds2._downloader = ds.manifest_file, ds._downloader
        ds2.load(2, "a")
        assert os.path.isfile(ds2.local_path("rec/a/sub-2.dat"))
        assert not os.path.exists(ds2.cache)
        with pytest.raises(ValueError, match="no folder for converted"):
            ds2.convert()

    def test_pypil_recordings_not_converted(self, remote):
        ds = remote[0]()
        ds.load(2, "a")
        assert os.path.isfile(ds.local_path("rec/a/sub-2.pypil"))
        assert not os.path.exists(ds.cache)

    def test_local(self, tmp_path):
        for s in ("1", "2"):
            _write_recording(tmp_path / "data" / f"sub-{s}.dat", s)

        class Local(Dataset):
            pattern = "sub-{subject}.dat"

            def read(self, fname):
                return pp.EyeData.from_file(fname)

        ds = Local(str(tmp_path / "data"))                 # no cache
        assert ds.cache is None and "pypil:" not in repr(ds)
        ds.load(1)
        assert sorted(os.listdir(tmp_path / "data")) == ["sub-1.dat", "sub-2.dat"]
        with pytest.raises(ValueError, match="cache=..."):
            ds.convert()
        ds = Local(str(tmp_path / "data"), cache=str(tmp_path / "pypil"))
        ds.load(1)
        assert sorted(os.listdir(tmp_path / "pypil")) == ["sub-1.pypil"]
        assert os.path.isfile(tmp_path / "data" / "sub-1.dat")   # never deleted
        files = ds.convert()
        assert [os.path.basename(f) for f in files] == ["sub-1.pypil", "sub-2.pypil"]
        with mock.patch.object(ds, "read", side_effect=AssertionError):
            assert np.all(ds.load(2).data["left_pupil"] == 2)
        assert ds.download() == [str(tmp_path / "data" / f"sub-{s}.dat") for s in "12"]


class TestExclusions:
    def test_exclude(self, remote):
        make, _, downloaded = remote
        ds = make()
        ds2 = ds.exclude(10, reason="bad").exclude({("1", "b"): "asleep"})
        assert ds.subjects() == ["1", "2", "10"]          # not changed
        assert ds2.subjects() == ["1", "2"]
        rec = ds2.recordings()
        assert list(zip(rec.subject, rec.task)) == [("1", "a"), ("2", "a"), ("2", "b")]
        ex = ds2.excluded()
        assert list(zip(ex.subject, ex.task, ex.reason, ex.source)) == [
            ("1", "b", "asleep", "user"), ("10", "a", "bad", "user")]
        with pytest.raises(ValueError, match="excluded: asleep"):
            ds2.load(1, "b")
        assert [(s, t) for s, t, _ in ds2.iterload()] == rec[["subject", "task"]] \
            .apply(tuple, axis=1).tolist()
        assert ds2.info()["excluded"] == 2 and "excluded:   2" in repr(ds2)
        assert "rec/b/sub-1.pypil" not in downloaded
        # tables: subject 10 has no recording left
        assert list(ds2.participants().index) == ["1", "2"]
        assert list(ds.participants().index) == ["1", "2", "10"]
        # a table of exclusions (e.g. from another dataset)
        ds3 = ds.exclude(ex)
        assert ds3.excluded()[["subject", "task", "reason"]].equals(
            ex[["subject", "task", "reason"]])
        with pytest.raises(ValueError, match="Unknown subject"):
            ds.exclude("99")
        with pytest.raises(ValueError, match="Unknown task"):
            ds.exclude(("1", "c"))

    def test_dataset_exclusions(self, remote):
        make = remote[0]

        class WithExclusions(Dummy):
            exclusions = {"2": "noisy", ("1", "a"): "glasses"}

        ds = make()
        ds.__class__ = WithExclusions
        assert ds.subjects() == ["1", "10"]
        ex = ds.excluded()
        assert list(zip(ex.subject, ex.task, ex.source)) == [
            ("1", "a", "dataset"), ("2", "a", "dataset"), ("2", "b", "dataset")]
        # per-subject trial files: subject 2 left out
        assert set(ds.trials("b").subject) == {"1"}

    def test_select(self, remote):
        ds = remote[0]()
        sel = ds.select(subjects=[1, 2]).select(tasks="a")
        assert list(sel.recordings().subject) == ["1", "2"]
        assert sel.subjects() == ["1", "2"]
        assert list(sel.participants().index) == ["1", "2"]
        with pytest.raises(ValueError, match="not selected"):
            sel.load(1, "b")
        assert sel.excluded().empty
        assert sel.exclude(2).subjects() == ["1"]
        with pytest.raises(ValueError, match="Unknown task"):
            ds.select(tasks="c")


class Prep(Dummy):
    """Dummy with a preprocessing: adds `add`; excludes subjects >= `limit`;
    counts the calls."""
    calls = []

    def preprocess(self, d, add=100, limit=10, fail=None, info_array=False):
        subject, task = d.info["subject"], d.info.get("task")
        Prep.calls.append((subject, task))
        if subject == fail:
            raise RuntimeError("broken")
        if int(subject) >= limit:
            raise pp.datasets.Exclude(f"subject >= {limit}")
        d.data["left_pupil"] = d.data["left_pupil"] + add
        d.info["preprocess"] = {"add": np.float64(add), "id": int(subject),
                                "blink": {"winsize": 10 + int(subject)}}
        if info_array:
            d.info["preprocess"]["arr"] = np.zeros(5000)
        return d


class PrepRaw(Prep, DummyRaw):
    """Prep with raw files that are converted (see remote_raw)."""


class LocalPrep(Dataset):
    """A local dataset with a preprocessing (picklable: for n_jobs > 1)."""
    recording_pattern = r"rec/(?P<task>a|b)/sub-(?P<subject>\d+)\.pypil"

    def read_recording(self, files, subject, task):
        return pp.EyeData.from_file(files["recording"])

    def preprocess(self, d, limit=10):
        if int(d.info["subject"]) >= limit:
            raise pp.datasets.Exclude("too high")
        d.data["left_pupil"] = d.data["left_pupil"] + 100
        return d


@pytest.fixture
def prep(remote):
    make = remote[0]

    def make_prep(path=None):
        ds = make(path)
        ds.__class__ = Prep
        Prep.calls.clear()
        return ds
    return make_prep


class TestPreprocessed:
    def test_no_preprocessing(self, remote):
        with pytest.raises(NotImplementedError, match="no preprocessing"):
            remote[0]().preprocessed()

    def test_single_recording(self, prep):
        ds = prep()
        d = ds.preprocess(ds.load(2, "a"), add=5)
        assert np.all(d.data["left_pupil"] == 7)
        assert Prep.calls == [("2", "a")]
        with pytest.raises(pp.datasets.Exclude, match="subject >= 10"):
            ds.preprocess(ds.load(10, "a"))

    def test_preprocess_info(self, prep, tmp_path):
        ds = prep().select(tasks="a")
        dsp = ds.preprocessed()
        df = dsp.preprocess_info()
        assert list(df.index) == [("1", "a"), ("2", "a")]   # 10: excluded
        assert list(df["add"]) == [100.0, 100.0]
        assert list(df["blink.winsize"]) == [11, 12]
        # with a cache: kept in the folder, read again without preprocessing
        cache = str(tmp_path / "c")
        with mock.patch.object(pp.datasets._preprocessed.logger, "warning") as warn:
            dsp = ds.preprocessed(cache=cache, info_array=True)
        assert any("not a parameter" in c.args[0] for c in warn.call_args_list)
        assert os.path.exists(os.path.join(cache, "preprocess_info.json"))
        Prep.calls.clear()
        df = ds.preprocessed(cache=cache, info_array=True).preprocess_info()
        assert Prep.calls == []
        assert list(df["id"]) == [1, 2]
        assert df["arr"].iloc[0] == "<array (5000,) float64>"
        # the recording keeps the array
        assert dsp.load(1, "a").info["preprocess"]["arr"].shape == (5000,)

    def test_no_cache(self, prep):
        ds = prep()
        with mock.patch.object(pp.datasets._preprocessed.logger, "warning") as warn:
            dsp = ds.preprocessed()
        assert "No cache folder" in warn.call_args_list[0].args[0]
        assert len(Prep.calls) == 5                   # all, once
        assert dsp.subjects() == ["1", "2"]
        ex = dsp.excluded()
        assert list(zip(ex.subject, ex.task, ex.reason, ex.source)) == [
            ("10", "a", "subject >= 10", "preprocess")]
        d = dsp.load(2, "a")
        assert np.all(d.data["left_pupil"] == 102)
        assert d.info["preprocess_args"] == "no arguments"
        assert len(Prep.calls) == 6                   # preprocessed again
        with pytest.raises(ValueError, match="excluded: subject >= 10"):
            dsp.load(10, "a")
        assert len(Prep.calls) == 6
        assert [(s, t) for s, t, _ in dsp.iterload()] == [
            ("1", "a"), ("1", "b"), ("2", "a"), ("2", "b")]
        assert list(dsp.participants().index) == ["1", "2"]
        assert "Preprocessed Prep" in repr(dsp) and "excluded:   1" in repr(dsp)
        with pytest.raises(TypeError, match="already preprocessed"):
            dsp.preprocessed()
        # raw: same subset, raw data
        assert np.all(dsp.raw.load(2, "a").data["left_pupil"] == 2)

    def test_kwargs_and_fixed_exclusions(self, prep):
        ds = prep().exclude(("1", "b"), reason="asleep").select(tasks="a")
        dsp = ds.preprocessed(add=1, limit=2)
        assert Prep.calls == [("1", "a"), ("2", "a"), ("10", "a")]   # not 1/b
        assert dsp.subjects() == ["1"]
        assert np.all(dsp.load(1, "a").data["left_pupil"] == 2)
        assert dict(zip(dsp.excluded().subject, dsp.excluded().source)) == {
            "2": "preprocess", "10": "preprocess"}
        # exclude() afterwards: nothing preprocessed again
        n = len(Prep.calls)
        assert dsp.exclude(1).subjects() == []
        assert len(Prep.calls) == n

    def test_converted_not_downloaded(self, remote_raw, tmp_path):
        # recordings converted already (in the dataset cache): preprocessed
        # from the converted file, their raw files are not downloaded
        make, _, downloaded = remote_raw
        ds = make()
        ds.convert(tasks="a")
        assert len(downloaded) == 3
        ds.__class__ = PrepRaw
        Prep.calls.clear()
        dsp = ds.preprocessed(cache=str(tmp_path / "prep"))
        assert len(Prep.calls) == 5
        assert sorted(downloaded[3:]) == ["rec/b/sub-1.dat", "rec/b/sub-2.dat"]
        assert not ds.files("dat").cached.any()
        assert np.all(dsp.load(2, "a").data["left_pupil"] == 102)

    def test_cache(self, prep, tmp_path):
        cache = tmp_path / "prep"
        dsp = prep().preprocessed(cache=str(cache), add=5)
        assert sorted(os.listdir(cache)) == [
            "exclusions.csv", "preprocess_info.json", "settings.json", "sub-1_task-a.pypil",
            "sub-1_task-b.pypil", "sub-2_task-a.pypil", "sub-2_task-b.pypil"]
        assert len(Prep.calls) == 5
        assert np.all(dsp.load(1, "b").data["left_pupil"] == 6)
        assert len(Prep.calls) == 5                   # from the cache
        assert dsp.recordings().preprocessed.str.endswith(".pypil").all()
        # again, same arguments: nothing preprocessed, no warning
        with mock.patch.object(pp.datasets._preprocessed.logger, "warning") as warn:
            dsp = prep().preprocessed(cache=str(cache), add=5)
        assert not warn.called and Prep.calls == []
        assert dsp.subjects() == ["1", "2"]
        assert dsp.excluded().reason.tolist() == ["subject >= 10"]
        # other arguments: cache used, warning
        with mock.patch.object(pp.datasets._preprocessed.logger, "warning") as warn:
            dsp = prep().preprocessed(cache=str(cache), add=7)
        assert "do not apply" in warn.call_args.args[0] and "add=5" in warn.call_args.args[0]
        assert Prep.calls == []
        assert np.all(dsp.load(1, "a").data["left_pupil"] == 6)
        # a fixed exclusion wins over the cached file
        assert prep().exclude(1).preprocessed(cache=str(cache), add=5).subjects() == ["2"]
        # overwrite
        dsp = prep().preprocessed(cache=str(cache), overwrite=True, add=7)
        assert len(Prep.calls) == 5
        assert np.all(dsp.load(1, "a").data["left_pupil"] == 8)

    def test_partly_cached(self, prep, tmp_path):
        cache = str(tmp_path / "prep")
        prep().select(subjects=1).preprocessed(cache=cache)
        with mock.patch.object(pp.datasets._preprocessed.logger, "warning") as warn:
            prep().preprocessed(cache=cache)
        assert not warn.called                        # same arguments
        assert Prep.calls == [("2", "a"), ("2", "b"), ("10", "a")]
        with mock.patch.object(pp.datasets._preprocessed.logger, "warning") as warn:
            prep().select(subjects=1).preprocessed(cache=cache, overwrite=True, add=1)
        assert "mixes settings" in warn.call_args.args[0]

    def test_overwrite_selected(self, prep, tmp_path):
        cache = tmp_path / "prep"
        prep().preprocessed(cache=str(cache))
        mtime = os.path.getmtime(cache / "sub-2_task-a.pypil")
        # only subject 1 again; the rest of the folder is kept
        dsp = prep().select(subjects=1).preprocessed(cache=str(cache), overwrite=True,
                                                     add=5)
        assert Prep.calls == [("1", "a"), ("1", "b")]
        assert np.all(dsp.load(1, "a").data["left_pupil"] == 6)
        assert os.path.getmtime(cache / "sub-2_task-a.pypil") == mtime
        with open(cache / "preprocess_info.json") as f:
            info = {(r["subject"], r["task"]): r["info"]["add"] for r in json.load(f)}
        assert info == {("1", "a"): 5, ("1", "b"): 5, ("2", "a"): 100, ("2", "b"): 100}
        with open(cache / "settings.json") as f:
            assert json.load(f)["kwargs"] == {}           # kept with a selection
        dsp = prep().preprocessed(cache=str(cache), add=5)
        assert Prep.calls == []
        assert dsp.excluded().reason.tolist() == ["subject >= 10"]
        # an exclusion of the selection is removed if it no longer applies
        prep().select(subjects=10).preprocessed(cache=str(cache), overwrite=True,
                                                limit=20)
        assert Prep.calls == [("10", "a")]
        dsp = prep().preprocessed(cache=str(cache))
        assert Prep.calls == [] and dsp.excluded().empty
        # all recordings: the settings are those given now
        prep().preprocessed(cache=str(cache), overwrite=True, add=7)
        with open(cache / "settings.json") as f:
            assert json.load(f)["kwargs"] == {"add": 7}

    def test_errors(self, prep, tmp_path):
        with pytest.raises(RuntimeError, match="broken"):
            prep().preprocessed(fail="2")
        cache = str(tmp_path / "prep")
        dsp = prep().preprocessed(cache=cache, fail="2", on_error="skip")
        ex = dsp.excluded()
        assert ex[ex.source == "error"].reason.tolist() == ["error: broken"] * 2
        assert dsp.subjects() == ["1"]
        assert prep().preprocessed(cache=cache, fail="2").subjects() == ["1"]

    def test_n_jobs(self, tmp_path):
        _make_repo(tmp_path / "data")
        cache = tmp_path / "prep"
        dsp = LocalPrep(str(tmp_path / "data")).preprocessed(cache=str(cache), n_jobs=2)
        assert dsp.subjects() == ["1", "2"]
        assert len(list(cache.glob("*.pypil"))) == 4
        assert np.all(dsp.load(2, "b").data["left_pupil"] == 102)


# a notebook cell: the class is defined in __main__, which the worker
# processes cannot import (run with `python -c`); the lines of the cell are
# in linecache (as IPython does), so the traceback of a worker can show them
CELL = '''
OFFSET = 100
def helper(d):
    if d.info["subject"] == FAIL:
        raise ValueError("boom")  # marker-line
    d.data["left_pupil"] = d.data["left_pupil"] + OFFSET
    return d

class Cell(pp.Dataset):
    pattern = "rec/{task}/sub-{subject}.pypil"
    def read(self, fname):
        return pp.EyeData.from_file(fname)
    def preprocess(self, d):
        return helper(d)

dsp = Cell(PATH).preprocessed(n_jobs=2)
print("result", dsp.subjects(), dsp.load(2, "b").data["left_pupil"][0])
'''

NOTEBOOK = '''
import linecache, sys
sys.path.insert(0, ROOT)
import pypillometry as pp
linecache.cache["<cell-1>"] = (len(CELL), None, CELL.splitlines(True), "<cell-1>")
exec(compile(CELL, "<cell-1>", "exec"), globals())
'''


class TestParallel:
    """preprocessed(n_jobs > 1) with a dataset class defined in a notebook."""

    def _run(self, tmp_path, fail):
        import subprocess
        import sys
        _make_repo(tmp_path / "data")
        root = os.path.dirname(os.path.dirname(os.path.abspath(pp.__file__)))
        code = (f"ROOT, PATH, FAIL = {root!r}, {str(tmp_path / 'data')!r}, {fail!r}\n"
                f"CELL = {CELL!r}\n" + NOTEBOOK)
        return subprocess.run([sys.executable, "-c", code], capture_output=True,
                              text=True, cwd=tmp_path, timeout=300)

    def test_class_in_notebook(self, tmp_path):
        out = self._run(tmp_path, None)
        assert out.returncode == 0, out.stderr
        assert "result ['1', '2', '10'] 102.0" in out.stdout

    def test_traceback_of_worker(self, tmp_path):
        out = self._run(tmp_path, "2")
        assert out.returncode != 0
        assert "Traceback in the worker process" in out.stderr
        assert 'raise ValueError("boom")  # marker-line' in out.stderr
        assert out.stderr.rstrip().endswith("ValueError: boom")

    def test_cannot_be_sent(self, tmp_path):
        import threading
        _make_repo(tmp_path / "data")
        ds = LocalPrep(str(tmp_path / "data"))
        ds.lock = threading.Lock()
        with pytest.raises(TypeError, match="cannot be sent to the worker"):
            ds.preprocessed(n_jobs=2)


class TestRawAndPreprocessed:
    """dsp.view(), dsp.plot(): the preprocessed recording with the raw data"""

    def view(self, dsp, *args, **kwargs):
        with mock.patch("pypillometry.viewer.view", return_value=None) as view:
            dsp.view(*args, **kwargs)
        return view.call_args

    def test_view(self, prep):
        dsp = prep().preprocessed()
        call = self.view(dsp, 2, "a", variables="pupil", colors={"x": "red"})
        prep_d, = call.args
        assert np.all(prep_d.data["left_pupil"] == 102)
        raw, = call.kwargs["overlay"]
        assert raw.name == "raw" and np.all(raw.data["left_pupil"] == 2)
        assert set(call.kwargs["colors"]) == {"raw", "x"}
        assert call.kwargs["variables"] == "pupil"
        assert call.kwargs["overlay_behind"] == ["raw"]
        # more overlays, another color of the raw data
        other = prep_d.copy(new_name="other")
        call = self.view(dsp, 2, "a", overlay=other, colors={"raw": "red"})
        assert [o.name for o in call.kwargs["overlay"]] == ["raw", "other"]
        assert call.kwargs["colors"] == {"raw": "red"}

    def test_excluded(self, prep):
        dsp = prep().exclude(("1", "a"), reason="asleep").preprocessed(fail="2",
                                                                       on_error="skip")
        for subject, reason in ((10, "subject >= 10"), (1, "asleep"), (2, "broken")):
            with pytest.raises(ValueError, match=f"excluded: .*{reason}.*excluded=True"):
                dsp.view(subject, "a")
        # excluded by the user: preprocessed
        prep_d, = self.view(dsp, 1, "a", excluded=True).args
        assert np.all(prep_d.data["left_pupil"] == 101)
        # excluded or failed while preprocessing: only the raw data
        for subject, msg in ((10, "excludes it"), (2, "fails")):
            with mock.patch.object(pp.datasets._preprocessed.logger, "warning") as warn:
                call = self.view(dsp, subject, "a", excluded=True)
            assert msg in warn.call_args.args[0]
            assert "overlay" not in call.kwargs
            assert np.all(call.args[0].data["left_pupil"] == subject)
        fig = dsp.plot(10, "a", excluded=True)
        assert "excluded: subject >= 10" in fig._suptitle.get_text()

    def test_aligned_raw(self):
        from pypillometry.datasets import PreprocessedDataset
        raw = pp.EyeData(left_pupil=np.arange(100.), time=1000 + np.arange(100) * 10.,
                         sampling_rate=100, name="r")
        raw["left_other"] = np.arange(100.)
        # cropped, time reset: shifted, all samples
        prep = raw.crop(1200, 1800, inplace=False).reset_time(inplace=False)
        al = PreprocessedDataset._aligned_raw(raw, prep)
        assert len(al.tx) == 100 and al.tx[20] == 0
        # and a closed gap: at the times of prep
        prep = prep.remove_intervals([(100, 200)], inplace=False)
        al = PreprocessedDataset._aligned_raw(raw, prep)
        np.testing.assert_array_equal(al.tx, prep.tx)
        np.testing.assert_array_equal(al.data["left_pupil"], prep.data["left_pupil"])
        np.testing.assert_array_equal(al.data["left_other"], prep.data["left_pupil"])

    def test_plot(self, prep):
        import matplotlib
        matplotlib.use("Agg")
        dsp = prep().preprocessed()
        fig = dsp.plot(2, "a", plot_range=(0, 1), units="sec")
        ax, = fig.axes
        lines = {line.get_label(): line for line in ax.get_lines()}
        assert set(lines) == {"left", "raw (left)"}
        assert np.all(lines["raw (left)"].get_ydata() == 2)
        assert np.all(lines["left"].get_ydata() == 102)
        assert lines["raw (left)"].get_zorder() < lines["left"].get_zorder()
        assert ax.get_xlabel() == "sec"
        assert fig._suptitle.get_text() == "dummy_sub-2_task-a"


class Shifted(Dummy):
    """Preprocessing on another clock: time reset, a gap closed."""

    def preprocess(self, d):
        # raw 500 ms -> 0; raw 500-700 ms removed
        return d.reset_time(500, inplace=False).remove_intervals([(0, 200)],
                                                                 inplace=False)


class TestAnnotations:
    """ds.view() stores the selected regions (with a label if given);
    annotate(), annotations(), ...: stored on the clock of the raw recording"""

    def view(self, ds, *args, selections=None, **kwargs):
        with mock.patch("pypillometry.viewer.view", return_value=selections) as view:
            out = ds.view(*args, **kwargs)
        return view.call_args, out

    @staticmethod
    def spans(df):
        return list(df[["start", "end"]].itertuples(index=False, name=None))

    def test_annotate(self, remote):
        ds = remote[0]()
        assert ds._annotations_path == os.path.join(ds.path, "annotations.csv")
        assert len(ds.annotations()) == 0
        assert len(ds.annotation_intervals(2, "a")) == 0
        ds.annotate(2, [(100, 300)], "a")
        # overlapping and the same again (stored once)
        ds.annotate("2", pp.Intervals([(0.2, 0.5), (0.1, 0.3)], units="sec"), "a")
        ds.annotate(1, [(0, 100)], "b")
        df = ds.annotations()
        assert list(df.columns) == ["subject", "task", "label", "kind", "eye", "start", "end",
                                    "plot", "note", "added"]
        assert set(df["label"]) == {""}
        assert len(df) == 3
        assert self.spans(ds.annotations(subjects=2)) == [(100, 300), (200, 500)]
        assert list(ds.annotations(tasks="b")["subject"]) == ["1"]
        # given merged, on the clock of the recording
        assert ds.annotation_intervals(2, "a").intervals == [(100, 500)]
        assert ds.annotation_intervals(2, "b").intervals == []

    def test_labels(self, remote):
        ds = remote[0]()
        ds.annotate(2, [(100, 300)], "a")
        ds.annotate(2, [(100, 300), (250, 400)], "a", label="rater2")
        ds.annotate(1, [(0, 100)], "b", label="agent")
        # the same region with another label is stored again
        assert len(ds.annotations()) == 4
        assert self.spans(ds.annotations(labels="rater2")) == [(100, 300), (250, 400)]
        assert self.spans(ds.annotations(labels="")) == [(100, 300)]
        assert list(ds.annotations(labels=["agent", ""])["label"]) == ["agent", ""]
        iv = ds.annotation_intervals(2, "a", labels="rater2")
        assert iv.intervals == [(100, 400)] and iv.label == "annotations:rater2"
        assert ds.annotation_intervals(2, "a", labels="agent").intervals == []
        # merged per label
        assert ds.merge_annotations() == 1
        assert self.spans(ds.annotations(2)) == [(100, 300), (100, 400)]
        # removed by label, of all subjects
        with pytest.raises(ValueError, match="subject or the labels"):
            ds.remove_annotations()
        with pytest.raises(ValueError, match="needs the subject"):
            ds.remove_annotations(labels="agent", within=(0, 1))
        assert ds.remove_annotations(2, "a", labels="rater2", within=(0, 200)) == 1
        assert self.spans(ds.annotations(labels="rater2")) == [(200, 400)]
        assert ds.remove_annotations(labels=["agent", "rater2"]) == 2
        assert list(ds.annotations()["label"]) == [""]

    def test_file_without_labels(self, remote):
        ds = remote[0]()
        os.makedirs(ds.path, exist_ok=True)
        with open(ds._annotations_path, "w") as f:
            f.write("subject,task,start,end,plot,added\n"
                    "002,a,100.0,300.0,pupil,2026-12-08T10:00:00\n")
        df = ds.annotations()
        assert list(df["label"]) == [""]
        ds.annotate(2, [(500, 600)], "a", label="rater2")
        assert list(ds.annotations()["label"]) == ["", "rater2"]

    def test_merge_and_remove(self, remote):
        ds = remote[0]()
        ds.annotate(2, {"pupil": [(100, 300)], "x": [(300, 400), (800, 900)]}, "a")
        ds.annotate(1, [(100, 300)], "a")
        assert ds.merge_annotations(subjects=2) == 1
        df = ds.annotations(subjects=2)
        assert list(df[["start", "end", "plot"]].itertuples(index=False, name=None)) \
            == [(100, 400, "pupil,x"), (800, 900, "x")]
        # an eraser: cut, split
        assert ds.remove_annotations(2, "a", within=(200, 250)) == 1
        assert self.spans(ds.annotations(subjects=2)) == [(100, 200), (250, 400),
                                                          (800, 900)]
        assert ds.remove_annotations(2, "b") == 0
        assert ds.remove_annotations(2) == 3
        assert self.spans(ds.annotations()) == [(100, 300)]

    def test_notes(self, remote):
        ds = remote[0]()
        ds.annotate(2, [(100, 300)], "a", note="blink, slow")
        ds.annotate(2, {"x": pp.Intervals([(0.2, 0.4), (0.8, 0.9)], units="sec",
                                          event_meta={"note": ["odd", ""]})}, "a")
        assert list(ds.annotations()["note"]) == ["blink, slow", "odd", ""]
        iv = ds.annotation_intervals(2, "a")
        assert iv.intervals == [(100, 400), (800, 900)]
        assert list(iv.event_meta["note"]) == ["blink, slow; odd", ""]
        assert len(ds.annotation_intervals(2, "a", merge=False)) == 3
        assert len(ds.annotation_intervals(1, "a").event_meta["note"]) == 0
        # the same region again: a new note replaces the old one, none keeps it
        ds.annotate(2, [(100, 300)], "a", note="slow")
        ds.annotate(2, [(100, 300)], "a")
        assert list(ds.annotations()["note"]) == ["slow", "odd", ""]
        # kept when cut, joined when merged
        assert ds.remove_annotations(2, "a", within=(120, 150)) == 1
        assert list(ds.annotations()["note"]) == ["slow", "slow", "odd", ""]
        assert ds.merge_annotations() == 1
        assert list(ds.annotations()["note"]) == ["slow", "slow; odd", ""]

    def test_change_in_viewer(self, remote):
        """notes of stored annotations changed and annotations deleted in the
        viewer"""
        ds = remote[0]()
        ds.__class__ = Shifted
        dsp = ds.preprocessed(cache=str(ds.path) + "/prep")
        ds.annotate(2, {"pupil,x": [(400, 800)]}, "a", label="r", note="old")
        ds.annotate(2, [(550, 650), (900, 950)], "a")   # the first in a removed gap
        ds.annotate(1, [(400, 800)], "a")
        before = ds.annotations()

        def viewer(edit):
            def view(*args, _regions=(), **kwargs):
                edit(_regions)
            return mock.patch("pypillometry.viewer.view", side_effect=view)

        def look(regions):
            assert [(r.spans, r.note, r.plots) for r in regions] == [
                ([(200, 250)], "", ()), ([(-100, 0), (0, 100)], "old", ("pupil", "x"))]
            assert all(r.stored and not r.locked for r in regions)
        with viewer(look):
            dsp.view(2, "a")
        with viewer(lambda regions: [None for r in regions if not r.locked] and 1 / 0):
            dsp.view(2, "a", annotate=False)
        assert ds.annotations().equals(before)

        def edit(regions):
            regions[0].deleted = True
            regions[1].note = "new"
            ds.annotate(1, [(0, 10)], "b")      # meanwhile
        with viewer(edit):
            assert dsp.view(2, "a") is None
        df = ds.annotations()
        assert self.spans(df[df.subject == df.subject.iloc[-1]]) == [(550, 650), (400, 800)]
        assert list(df["note"]) == ["", "", "", "new"]
        assert df["added"].iloc[-1] == before["added"].iloc[-1]

    def test_preprocessed(self, remote):
        ds = remote[0]()
        ds.__class__ = Shifted
        dsp = ds.preprocessed(cache=str(ds.path) + "/prep")
        # on the clock of the preprocessed recording: across the gap
        dsp.annotate(2, [(-100, 100)], "a")
        assert self.spans(ds.annotations()) == [(400, 500), (700, 800)]
        assert dsp.annotation_intervals(2, "a").intervals == [(-100, 100)]
        assert ds.annotation_intervals(2, "a").intervals == [(400, 500), (700, 800)]
        # a region in the removed gap is not shown in the preprocessed one
        ds.annotate(2, [(550, 650)], "a")
        assert dsp.annotation_intervals(2, "a").intervals == [(-100, 100)]
        # kept when preprocessing again
        dsp = ds.preprocessed(cache=str(ds.path) + "/prep", overwrite=True)
        assert len(dsp.annotations()) == 3

    def test_preprocessed_no_raw_load(self, remote):
        ds = remote[0]()
        ds.__class__ = Shifted
        dsp = ds.preprocessed(cache=str(ds.path) + "/prep")
        ds.annotate(2, [(400, 500)], "a")
        # the clock is that of the preprocessed recording: the raw one is not read
        with mock.patch.object(type(ds), "_load", side_effect=AssertionError):
            assert dsp.annotation_intervals(2, "a").intervals == [(-100, 0)]
            dsp.annotate(2, [(0, 100)], "a")
        assert self.spans(ds.annotations()) == [(400, 500), (700, 800)]

    def test_view(self, remote):
        ds = remote[0]()
        ds.__class__ = Shifted
        dsp = ds.preprocessed(cache=str(ds.path) + "/prep")
        call, out = self.view(dsp, 2, "a")
        assert "marks" not in call.kwargs and out is None
        sel = {"pupil": pp.Intervals([(0.0, 0.1)], units="sec")}
        call, out = self.view(dsp, 2, "a", selections=sel)
        assert out is sel
        df = ds.annotations()
        assert list(df[["start", "end", "plot"]].itertuples(index=False, name=None)) \
            == [(700, 800, "pupil")]
        # shown as marks, next to other marks
        call, _ = self.view(dsp, 2, "a", marks="blink")
        marks = call.kwargs["marks"]
        assert set(marks) == {"blink", "annotations"}
        assert marks["annotations"].intervals == [(0, 100)]
        assert "marks" not in self.view(dsp, 2, "a", annotations=False)[0].kwargs
        # not stored
        self.view(dsp, 2, "a", annotate=False,
                  selections={"pupil": pp.Intervals([(0.3, 0.4)], units="sec")})
        assert len(ds.annotations()) == 1
        # the raw dataset: on its clock
        call, _ = self.view(ds, 2, "a",
                            selections={"x": pp.Intervals([(1.0, 1.2)], units="sec")})
        assert call.kwargs["marks"]["annotations"].intervals == [(700, 800)]
        assert self.spans(ds.annotations()) == [(700, 800), (1000, 1200)]
        # with a label: a lane per label; only some labels shown
        call, _ = self.view(ds, 2, "a", annotate="rater2",
                            selections={"x": pp.Intervals([(1.5, 1.6)], units="sec")})
        assert ds.annotations(labels="rater2")["start"].tolist() == [1500]
        call, _ = self.view(ds, 2, "a")
        assert set(call.kwargs["marks"]) == {"annotations", "annotations:rater2"}
        assert call.kwargs["marks"]["annotations:rater2"].intervals == [(1500, 1600)]
        call, _ = self.view(ds, 2, "a", annotations="rater2")
        assert set(call.kwargs["marks"]) == {"annotations:rater2"}
        assert "marks" not in self.view(ds, 2, "a", annotations="other")[0].kwargs
        with pytest.raises(TypeError, match="label"):
            self.view(ds, 2, "a", annotate=1)

    def test_view_changed_recording(self, remote):
        """view(d) with a recording that was loaded and changed"""
        ds = remote[0]()
        ds.__class__ = Shifted
        dsp = ds.preprocessed(cache=str(ds.path) + "/prep")
        ds.annotate(2, [(700, 800)], "a")
        d = dsp.load(2, "a")
        d["left", "pupil"] = np.full(len(d), 7.)
        d = d.crop(0, 1000, units="ms", inplace=False)
        sel = {"pupil": pp.Intervals([(0.3, 0.4)], units="sec")}
        call, _ = self.view(dsp, d, selections=sel)
        assert call.args[0] is d
        raw, = call.kwargs["overlay"]
        assert raw.name == "raw" and np.nanmax(raw["left", "pupil"]) == 2
        assert call.kwargs["marks"]["annotations"].intervals == [(0, 100)]
        assert self.spans(ds.annotations()) == [(700, 800), (1000, 1100)]
        # with another clock, in the raw dataset; its preprocessing excludes it
        d = ds.load(2, "a").reset_time(300, inplace=False)
        call, _ = self.view(ds, d)
        assert call.args[0] is d and "overlay" not in call.kwargs
        assert call.kwargs["marks"]["annotations"].intervals == [(400, 500), (700, 800)]
        call, _ = self.view(dsp.exclude({("2", "a"): "bad"}), d)
        assert call.args[0] is d and len(call.kwargs["overlay"]) == 1
        # not of this dataset or task
        with pytest.raises(ValueError, match="task 'a', not 'b'"):
            self.view(dsp, d, "b")
        with pytest.raises(ValueError, match="checkpoint="):
            self.view(dsp, d, checkpoint="raw")
        with pytest.raises(ValueError, match="not a recording of 'dummy'"):
            self.view(dsp, pp.EyeData(sampling_rate=10, left_pupil=np.ones(20)))

    def test_load(self, remote):
        ds = remote[0]()
        ds.annotate(2, [(100, 300), (1000, 1200)], "a")
        assert "annotated" not in ds.load(2, "a").data.layer_names
        d = ds.load(2, "a", annotations=True)
        assert np.flatnonzero(d.mask("left", "pupil")).tolist() == [1, 2, 10, 11]
        ds.annotate(2, [(500, 600)], "a", label="rater2")
        d = ds.load(2, "a", annotations="rater2")
        assert np.flatnonzero(d.mask("left", "pupil")).tolist() == [5]

    def test_periods_from_original_time(self):
        d = pp.EyeData(left_pupil=np.arange(100.), time=np.arange(100) * 10.,
                       sampling_rate=100, name="r", inplace=False)
        d = d.remove_intervals([(100, 200)])
        periods = [(50, 150), (250, 300)]
        orig = d._periods_to_original_time(periods)
        assert orig == [(50, 100), (200, 250), (350, 400)]
        assert d._periods_from_original_time(orig) == [(50, 100), (100, 150), (250, 300)]
        assert d._periods_from_original_time([(120, 180)]) == []


class TestTables:
    def test_tables(self, remote):
        ds = remote[0]()
        people = ds.participants()
        assert list(people.index) == ["1", "2", "10"]   # subject IDs as str
        assert people.loc["10", "age"] == 40
        assert list(ds.trials("a", subject=1).rt) == [.3, .4]
        assert len(ds.trials("a")) == 3
        with pytest.raises(ValueError, match="No trial table"):
            ds.trials("c")
        with pytest.raises(ValueError, match="Unknown table"):
            ds.table("nothing")

    def test_trials_per_subject_files(self, remote):
        ds = remote[0]()
        df = ds.trials("b")
        assert list(df.columns) == ["subject", "trial", "rt"]
        assert list(df.subject) == ["1", "1", "2"] and list(df.rt) == [.1, .2, .3]
        assert list(ds.trials("b", subject=2).rt) == [.3]
        assert len(ds.trials("b", subject="7")) == 0

    def test_readers(self, tmp_path):
        """read_table() and read_trials() can be overridden; the subject IDs
        are normalised and excluded subjects dropped afterwards."""
        _make_repo(tmp_path)
        (tmp_path / "sessions.csv").write_text("subject,x\nsub-1,a\nsub-2,b\n")

        class Study(Dataset):
            recording_pattern = r"rec/(?P<task>\w)/sub-(?P<subject>\d+)\.pypil"
            tables = {"sessions": {"path": "sessions.csv", "description": ""}}
            trials_tables = Dummy.trials_tables | {"a": {
                "pattern": r"beh/b_(?P<subject>\d+)\.csv", "read": {"comment": "#"}}}

            def read_table(self, name, fname):
                df = super().read_table(name, fname)
                df["subject"] = df["subject"].str.removeprefix("sub-")
                return df

            def read_trials(self, task, subject, fname):
                df = super().read_trials(task, subject, fname)
                df["task"] = task
                return df

        ds = Study(str(tmp_path)).exclude("2")
        assert list(ds.table("sessions").subject) == ["1"]
        df = ds.trials("a")
        assert list(df.subject) == ["1", "1"] and set(df.task) == {"a"}

    def test_table_ids_mismatch_warns(self, tmp_path):
        _make_repo(tmp_path)
        (tmp_path / "sessions.csv").write_text("subject,x\nsub-1,a\n")

        class Study(Dataset):
            recording_pattern = r"rec/(?P<task>\w)/sub-(?P<subject>\d+)\.pypil"
            tables = {"sessions": {"path": "sessions.csv", "description": ""}}

        messages = []
        handler = _base.logger.add(messages.append, level="WARNING")
        try:
            Study(str(tmp_path)).table("sessions")
        finally:
            _base.logger.remove(handler)
        assert any("no subject in column 'subject'" in m for m in messages)


class TestLocal:
    """A local study: a folder, a minimal subclass."""

    def test_minimal_subclass(self, tmp_path):
        _make_repo(tmp_path)

        class MyStudy(Dataset):
            recording_pattern = r"rec/(?P<task>\w)/sub-(?P<subject>\d+)\.pypil"

            def read_recording(self, files, subject, task):
                return pp.EyeData.from_file(files["recording"])

        ds = MyStudy(str(tmp_path))
        assert ds.name == "mystudy" and ds.is_local
        assert ds.tasks == {"a": "", "b": ""}           # found in the files
        assert ds.subjects("b") == ["1", "2"]
        assert ds.recordings().cached.all()
        d = ds.load(10, "a")
        assert d.name == "mystudy_sub-10_task-a"
        assert ds.fetch("other.txt") == str(tmp_path / "other.txt")
        assert all(os.path.isfile(p) for p in ds.download())   # nothing to download
        assert "source:     local" in repr(ds)
        # new files are found after refresh()
        _write_recording(tmp_path / "rec" / "b" / "sub-10.pypil", 10)
        assert ds.subjects("b") == ["1", "2"]
        ds.refresh()
        assert ds.subjects("b") == ["1", "2", "10"]

    def test_needs_folder(self, tmp_path):
        class MyStudy(Dataset):
            recording_pattern = r"(?P<subject>\d+)\.pypil"
        with pytest.raises(ValueError, match="local dataset"):
            MyStudy()
        with pytest.raises(ValueError, match="does not exist"):
            MyStudy(str(tmp_path / "missing"))

    def test_several_files_no_tasks(self, tmp_path):
        """A recording made of two files; one task (None); zero-padded IDs."""
        for s in ("001", "002", "010"):
            (tmp_path / f"{s}_samples.txt").write_text(s)
            if s != "010":                              # incomplete: skipped
                (tmp_path / f"{s}_events.txt").write_text(f"events {s}")
        (tmp_path / "q.tsv").write_text("Username\tscore\n1\t5\n2\t7\n")

        class TwoFiles(Dataset):
            recording_pattern = {"samples": r"(?P<subject>\d+)_samples\.txt",
                                 "events": r"(?P<subject>\d+)_events\.txt"}
            tables = {"q": {"path": "q.tsv", "read": {"sep": "\t"},
                            "subject_column": "Username", "subject_digits": 3}}

            def read_recording(self, files, subject, task):
                assert task is None
                with open(files["events"]) as f:
                    events = f.read()
                return pp.EyeData(sampling_rate=10, left_pupil=np.ones(5),
                                  name=events, inplace=False)

        ds = TwoFiles(str(tmp_path))
        assert not ds.has_tasks and ds.tasks == {}
        assert ds.subjects() == ["001", "002"]
        rec = ds.recordings()
        assert list(rec.columns) == ["subject", "samples", "events", "size", "cached"]
        d = ds.load(2)                                  # 2 -> "002"
        assert d.name == "twofiles_sub-002" and "task" not in d.info
        assert list(ds.load_all()) == ["001", "002"]
        files = ds.convert(str(tmp_path / "out"))
        assert [os.path.basename(f) for f in files] == ["sub-001.pypil", "sub-002.pypil"]
        assert list(ds.table("q").Username) == ["001", "002"]
        with pytest.raises(ValueError, match="no tasks"):
            ds.load(1, "a")

    def test_ambiguous_files(self, tmp_path):
        (tmp_path / "1_a.txt").write_text("")
        (tmp_path / "1_b.txt").write_text("")

        class Ambiguous(Dataset):
            recording_pattern = r"(?P<subject>\d+)_\w\.txt"

        with pytest.raises(ValueError, match="Two files"):
            Ambiguous(str(tmp_path)).subjects()

    def test_template_pattern(self, tmp_path):
        _make_repo(tmp_path)

        class Templated(Dataset):
            pattern = "rec/{task}/sub-{subject}.pypil"
            trials_tables = {"b": {"pattern": "beh/b_{subject}.csv",
                                   "read": {"comment": "#"}}}

            def read(self, fname):
                return pp.EyeData.from_file(fname)

        ds = Templated(str(tmp_path))
        assert ds.has_tasks and list(ds.tasks) == ["a", "b"]
        assert ds.subjects("a") == ["1", "2", "10"]
        assert list(ds.trials("b").subject) == ["1", "1", "2"]
        assert ds.load(10, "a").info["subject"] == "10"

    def test_to_regex(self):
        def match(pattern, path):
            m = re.fullmatch(_base._to_regex(pattern), path)
            return m and m.groupdict()

        assert match("{subject}_{task}.edf", "01_rest_2.edf") == \
            {"subject": "01", "task": "rest_2"}
        assert match("sub-{subject}/sub-{subject}_{task}.edf",
                     "sub-01/sub-01_rl.edf") == {"subject": "01", "task": "rl"}
        assert not match("sub-{subject}/sub-{subject}_{task}.edf", "sub-01/sub-02_rl.edf")
        assert not match("{subject}.edf", "a/1.edf")             # within a name
        assert match("*/{subject}*.edf", "x/12_y.edf") == {"subject": "1"}
        assert not match("{subject}.edf", "1xedf")               # literal "."
        assert _base._to_regex(r"(?P<subject>\d{3})") == r"(?P<subject>\d{3})"
        with pytest.raises(ValueError, match="Unknown field"):
            _base._to_regex("{session}/{subject}.edf")

    def test_path_attribute(self, tmp_path, monkeypatch):
        _make_repo(tmp_path / "study")
        monkeypatch.setenv("HOME", str(tmp_path))

        class AtHome(Dataset):
            path = "~/study"
            pattern = "rec/{task}/sub-{subject}.pypil"

        assert AtHome().path == str(tmp_path / "study")
        assert AtHome().subjects("b") == ["1", "2"]
        assert AtHome(str(tmp_path / "study" / "rec")).subjects() == []  # argument wins
        assert AtHome.path == "~/study"

    def test_read_several_files(self, tmp_path):
        (tmp_path / "1_samples.txt").write_text("")
        (tmp_path / "1_events.txt").write_text("")

        class TwoFiles(Dataset):
            pattern = {"samples": "{subject}_samples.txt",
                       "events": "{subject}_events.txt"}

            def read(self, fname):
                return pp.EyeData(sampling_rate=10, left_pupil=np.ones(5))

        class NoRead(Dataset):
            pattern = "{subject}_samples.txt"

        with pytest.raises(NotImplementedError, match="implement read_recording"):
            TwoFiles(str(tmp_path)).load(1)
        with pytest.raises(NotImplementedError, match=r"implement read\(self"):
            NoRead(str(tmp_path)).load(1)

    def test_pattern_errors(self, tmp_path):
        class NoSubject(Dataset):
            pattern = "{task}.edf"

        class Both(Dataset):
            pattern = "{subject}.edf"
            recording_pattern = r"(?P<subject>\d+)\.edf"

        with pytest.raises(ValueError, match="no subject"):
            NoSubject(str(tmp_path)).subjects()
        with pytest.raises(ValueError, match="only `pattern`"):
            Both(str(tmp_path)).subjects()


class Evented(Dummy):
    """Dummy whose recordings (10 Hz, pupil = subject ID) have two events,
    at 0.5 s and 1.2 s."""

    def read_recording(self, files, subject, task):
        d = pp.EyeData.from_file(files["recording"])
        return pp.EyeData(sampling_rate=10, left_pupil=d.data["left_pupil"],
                          event_onsets=[500, 1200], event_labels=["S_1", "S_2"],
                          name="raw", inplace=False)


@pytest.fixture
def evented(remote):
    def make(cls=Evented):
        ds = remote[0]()
        ds.__class__ = cls
        return ds
    return make


class TestSegments:
    def test_event_and_window(self, evented):
        ds = evented().exclude(10)
        seg = ds.segments("S_", (-200, 300), variables="pupil")
        assert isinstance(seg, pp.SegmentedEyeData)
        assert seg.channels == ["left_pupil"] and seg.n_timepoints == 5
        meta = seg.epochs.meta
        assert list(meta) == ["subject", "task"]
        # recordings in the order of recordings(): 1/a, 1/b, 2/a, 2/b
        assert list(meta["subject"]) == ["1"] * 4 + ["2"] * 4
        assert list(meta["task"]) == ["a", "a", "b", "b"] * 2
        assert list(seg.epochs.labels) == ["S_1", "S_2"] * 4
        assert np.all(seg["left_pupil"][0] == [1] * 4 + [2] * 4)
        group = seg.filter(task="a").average(by="subject")
        assert list(group.epochs.meta["n_trials"]) == [2, 2]

    def test_fn_trials_and_participants(self, evented):
        ds = evented()

        def fn(d):
            if d.info["subject"] == "10":
                return None                             # left out
            ep = d.get_epochs("S_", (0, 200)).parse_labels(r"S_(?P<trial>\d+)")
            trials = ds.trials("a", subject=d.info["subject"])
            return ep.merge_table(trials, on="trial")   # has a subject column

        seg = ds.segments(fn=fn, tasks="a", participants="age")
        meta = seg.epochs.meta
        assert list(meta)[:3] == ["subject", "task", "age"]
        assert list(meta["age"]) == [20, 20, 30, 30]
        assert list(meta["rt"][:3]) == [.3, .4, .5] and np.isnan(meta["rt"][3])
        assert list(ds.segments(fn=fn, tasks="a", participants=True).epochs.meta)[2] \
            == "age"

    def test_fn_returns_segments(self, evented):
        ds = evented().select(subjects=[1, 2], tasks="a")
        seg = ds.segments(fn=lambda d: d.get_segments(
            d.get_epochs("S_", (0, 200))).average())
        assert list(seg.epochs.meta["subject"]) == ["1", "2"]
        assert list(seg.epochs.meta["n_trials"]) == [2, 2]
        with pytest.raises(ValueError, match="not used"):
            ds.segments(fn=lambda d: d.get_segments(d.get_epochs("S_", (0, 200))),
                        variables="pupil")

    def test_preprocessed(self, evented):
        class EventedPrep(Evented, Prep):
            pass
        dsp = evented(EventedPrep).preprocessed(add=1000)
        seg = dsp.segments("S_", (0, 200), tasks="b", participants="age")
        assert np.all(seg["left_pupil"][0] == [1001, 1001, 1002, 1002])
        assert list(seg.epochs.meta["age"]) == [20, 20, 30, 30]

    def test_errors(self, evented):
        ds = evented()
        with pytest.raises(ValueError, match="either event"):
            ds.segments()
        with pytest.raises(ValueError, match="either event"):
            ds.segments("S_", (0, 200), fn=lambda d: None)
        with pytest.raises(ValueError, match="needs a window"):
            ds.segments("S_")
        with pytest.raises(ValueError, match="only used with event"):
            ds.segments(fn=lambda d: None, window=(0, 200))
        with pytest.raises(KeyError, match="no column"):
            ds.segments("S_", (0, 200), participants="height")
        with pytest.raises(TypeError, match="must return"):
            ds.segments(fn=lambda d: 1)
        with pytest.raises(ValueError, match="no segments"):
            ds.segments(fn=lambda d: None)
        # a column subject with other values
        with pytest.raises(ValueError, match="already have a column 'subject'"):
            ds.segments(fn=lambda d: d.get_epochs("S_", (0, 200)).set_meta("subject", "x"))
        # an error in one recording: raised or skipped
        def fn(d):
            if d.info["subject"] == "2":
                raise RuntimeError("broken")
            return d.get_epochs("S_", (0, 200))
        with pytest.raises(RuntimeError, match="broken"):
            ds.segments(fn=fn)
        seg = ds.segments(fn=fn, on_error="skip")
        assert "2" not in set(seg.epochs.meta["subject"])

    def test_different_sampling_rates(self, evented):
        class Mixed(Evented):
            def read_recording(self, files, subject, task):
                d = super().read_recording(files, subject, task)
                return d.downsample(5) if subject == "2" else d
        with pytest.raises(ValueError, match="resample"):
            evented(Mixed).segments("S_", (0, 400), tasks="a")


class TestRemoteManifest:
    """A remote dataset without a shipped manifest: listed and cached."""

    def test_listing_is_cached(self, tmp_path):
        class OSFStudy(Dataset):
            source = "osf:abcde"
            recording_pattern = r"(?P<subject>\d+)\.txt"

        listing = {"1.txt": {"id": "osfstorage/a", "size": 1, "md5": "", "sha256": "x"},
                   "2.txt": {"id": "osfstorage/b", "size": 1, "md5": "", "sha256": "y"}}
        with mock.patch("pypillometry.io.get_osf_project_files",
                        side_effect=lambda _: dict(listing)) as get:
            ds = OSFStudy(str(tmp_path))
            assert ds.subjects() == ["1", "2"]
            assert OSFStudy(str(tmp_path)).subjects() == ["1", "2"]   # cached
            assert get.call_count == 1
            assert os.path.exists(tmp_path / _base.CACHED_MANIFEST)
            assert ds.files().url[0] == "https://osf.io/download/a/"
            listing["3.txt"] = {"id": "osfstorage/c", "size": 1, "md5": "", "sha256": "z"}
            ds.refresh()
            assert ds.subjects() == ["1", "2", "3"] and get.call_count == 2


class TestPrivateSource:
    """source= and token= when creating a dataset."""

    class Study(Dataset):
        recording_pattern = r"(?P<subject>\d+)\.txt"

    LISTING = {"1.txt": {"id": 1, "download_url": "https://f/1", "size": 1, "md5": ""}}

    def test_source_and_token(self, tmp_path, monkeypatch):
        monkeypatch.delenv("PYPILLOMETRY_FIGSHARE_TOKEN", raising=False)
        with mock.patch("pypillometry.io.get_figshare_files",
                        return_value=dict(self.LISTING)) as get:
            ds = self.Study(str(tmp_path), source="figshare:123", token="secret")
            assert not ds.is_local and ds.subjects() == ["1"]
        get.assert_called_once_with("123", None, token="secret")
        # the token is not saved or shown
        assert "secret" not in open(tmp_path / _base.CACHED_MANIFEST).read()
        assert "secret" not in repr(ds) + ds._repr_html_() + str(ds.info())
        # downloads send it
        with mock.patch("pooch.HTTPDownloader") as dl, \
                mock.patch.object(Dataset, "_pooch"):
            ds.fetch("1.txt")
        assert dl.call_args.kwargs["headers"] == {"Authorization": "token secret"}

    def test_token_from_environment(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PYPILLOMETRY_OSF_TOKEN", "envtoken")
        ds = self.Study(str(tmp_path), source="osf:abcde")
        assert ds._token == "envtoken"
        assert self.Study(str(tmp_path), source="osf:abcde", token="t")._token == "t"
        local = tmp_path / "local"
        local.mkdir()
        assert self.Study(str(local))._token is None

    def test_token_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PYPILLOMETRY_FIGSHARE_TOKEN", "envtoken")
        fname = tmp_path / "token"
        fname.write_text("filetoken\n")
        fname.chmod(0o600)

        class Private(self.Study):
            source = "figshare:123"
            token_file = str(fname)

        assert Private(str(tmp_path))._token == "filetoken"     # before env
        assert Private(str(tmp_path), token="t")._token == "t"  # argument first
        Private.token_file = str(tmp_path / "missing")
        with pytest.raises(FileNotFoundError, match="missing"):
            Private(str(tmp_path))

    def test_token_file_permissions(self, tmp_path):
        fname = tmp_path / "token"
        fname.write_text("abc")
        fname.chmod(0o644)
        messages = []
        handler = _base.logger.add(messages.append, level="WARNING")
        try:
            assert _manifest.read_token_file(str(fname)) == "abc"
        finally:
            _base.logger.remove(handler)
        assert any("other users" in m for m in messages)
        fname.write_text("\n")
        with pytest.raises(ValueError, match="empty"):
            _manifest.read_token_file(str(fname))

    def test_other_source_lists_again(self, tmp_path, monkeypatch):
        """A cached listing of another source is not used."""
        monkeypatch.delenv("PYPILLOMETRY_FIGSHARE_TOKEN", raising=False)
        with mock.patch("pypillometry.io.get_figshare_files",
                        return_value=dict(self.LISTING)) as get:
            self.Study(str(tmp_path), source="figshare:123").subjects()
            self.Study(str(tmp_path), source="figshare:123").subjects()
            assert get.call_count == 1
            self.Study(str(tmp_path), source="figshare:123/2").subjects()
            assert get.call_count == 2

    def test_shipped_manifest_only_for_class_source(self, tmp_path, monkeypatch):
        monkeypatch.delenv("PYPILLOMETRY_FIGSHARE_TOKEN", raising=False)
        ds = pp.datasets.RobisonBrewer2022(str(tmp_path))
        assert ds._manifest_path().startswith(_manifest.MANIFEST_DIR)
        ds = pp.datasets.RobisonBrewer2022(str(tmp_path), source="figshare:1")
        assert ds._manifest_path() == os.path.join(str(tmp_path), _base.CACHED_MANIFEST)

    def test_private_hint(self, tmp_path, monkeypatch):
        monkeypatch.delenv("PYPILLOMETRY_OSF_TOKEN", raising=False)
        with mock.patch("pypillometry.io.get_osf_project_files",
                        side_effect=ValueError("Could not access project files: 401")):
            with pytest.raises(ValueError, match="token="):
                self.Study(str(tmp_path), source="osf:abcde").subjects()


@pytest.mark.skipif(shutil.which("rclone") is None, reason="needs rclone")
class TestRclone:
    """source="rclone:<remote>:<folder>", with rclone's local backend."""

    def _source(self, repo):
        return f"rclone::local:{repo}"

    def test_manifest(self, tmp_path):
        repo = tmp_path / "repo"
        _make_repo(repo)
        source = self._source(repo)
        fname = str(tmp_path / "m.tsv")
        make_manifest(source, fname)
        m = read_manifest(fname)
        p = "rec/a/sub-1.pypil"
        assert m[p]["size"] == os.path.getsize(repo / p)
        assert m[p]["hash"] == f"sha256:{_sha256(repo / p)}"
        assert m[p]["url"] == f":local:{repo}/{p}"
        assert _manifest.manifest_source(fname) == source
        with pytest.raises(ValueError, match="not a token"):
            make_manifest(source, fname, token="t")

    def test_dataset(self, tmp_path):
        repo = tmp_path / "repo"
        _make_repo(repo)
        for p in list(repo.rglob("*.pypil")):
            p.rename(p.with_suffix(".dat"))
        ds = DummyRaw(str(tmp_path / "cache"), source=self._source(repo))
        assert ds._token is None and not ds.is_local
        assert ds.subjects("a") == ["1", "2", "10"]
        assert ds.files().url[0].startswith(":local:")
        local = ds.fetch("other.txt")
        assert open(local).read() == "not a recording"
        assert np.all(ds.load("2", "a").data["left_pupil"] == 2)
        assert os.path.isfile(ds._cache_file("2", "a", {"recording": "x"}))
        assert not os.path.exists(ds.local_path("rec/a/sub-2.dat"))   # deleted
        assert len(ds.trials("b")) == 3
        with pytest.raises(ValueError, match="not a token"):
            DummyRaw(str(tmp_path / "cache"), source=self._source(repo), token="t")

    def test_errors(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="rclone:<remote>:<folder>"):
            Dummy(str(tmp_path), source="rclone:nocolon")
        ds = Dummy(str(tmp_path), source="rclone:pypil-no-such-remote:x")
        with pytest.raises(RuntimeError, match="reconnect pypil-no-such-remote:"):
            ds.subjects()
        monkeypatch.setattr(_manifest.shutil, "which", lambda _: None)
        with pytest.raises(RuntimeError, match="not installed"):
            make_manifest("rclone:teams:x", str(tmp_path / "m.tsv"))


class TestLocalSource:
    """source="local:[<folder>]": a local dataset, also of a remote class."""

    def test_folder(self, tmp_path):
        repo = tmp_path / "repo"
        _make_repo(repo)
        ds = Dummy(source=f"local:{repo}")
        assert ds.is_local and ds.path == str(repo) and ds.cache is None
        assert ds._token is None
        assert ds.subjects("a") == ["1", "2", "10"]
        assert np.all(ds.load("2", "a").data["left_pupil"] == 2)
        assert len(ds.trials("b")) == 3

    def test_path_relative_to_folder(self, tmp_path, monkeypatch):
        repo = tmp_path / "repo"
        _make_repo(repo)
        assert Dummy("repo", source=f"local:{tmp_path}").path == str(repo)
        assert Dummy(str(repo), source="local:/elsewhere").path == str(repo)
        monkeypatch.setenv("HOME", str(tmp_path))
        assert Dummy(source="local:~/repo").path == str(repo)
        monkeypatch.chdir(tmp_path)
        assert Dummy(source="local:repo").path == str(repo)

    def test_class_path(self, tmp_path):
        repo = tmp_path / "repo"
        _make_repo(repo)

        class Elsewhere(Dummy):
            path = str(tmp_path / "missing")

        # a folder given as source replaces the class's path
        assert Elsewhere(source=f"local:{repo}").path == str(repo)

        class InClass(Dummy):
            source = f"local:{tmp_path}"
            path = "repo"

        assert InClass().path == str(repo)

    def test_path_only(self, tmp_path):
        repo = tmp_path / "repo"
        _make_repo(repo)
        ds = Dummy(str(repo), source="local:")
        assert ds.is_local and ds.path == str(repo)
        with pytest.raises(ValueError, match="local dataset"):
            Dummy(source="local:")

    def test_errors(self, tmp_path):
        repo = tmp_path / "repo"
        _make_repo(repo)
        with pytest.raises(ValueError, match="does not exist"):
            Dummy(source=f"local:{tmp_path / 'missing'}")
        with pytest.raises(ValueError, match="needs no token"):
            Dummy(source=f"local:{repo}", token="t")
        with pytest.raises(ValueError, match="no manifest"):
            make_manifest(f"local:{repo}", str(tmp_path / "m.tsv"))
        with pytest.raises(ValueError, match="local:"):
            Dummy(source="lokal:x")


class TestDescription:
    def test_info_and_repr(self, remote):
        ds = remote[0]()
        info = ds.info()
        assert (info["subjects"], info["recordings"], info["downloaded"]) == (3, 5, 0)
        assert ds.cite() == "Doe (2020). https://doi.org/10.1/x"
        assert "Dummy ('dummy')" in repr(ds)
        with pytest.raises(NotImplementedError):
            ds.preprocess(None)

    def test_quality_report(self, remote, prep):
        ds = remote[0]().exclude(10)
        q = ds.quality_report(tasks="a")
        assert isinstance(q, pp.QualityReports)
        assert list(q) == [("1", "a"), ("2", "a")]
        assert isinstance(q[("1", "a")], pp.QualityReport)
        assert "1/a" in repr(q) and "1/a" in q._repr_html_()
        assert "Summary of 2 recordings" in repr(q) and "Recording" in q._repr_html_()
        df = q.to_pandas()
        assert list(df.index) == [("1", "a"), ("2", "a")]
        assert "pupil.left.missing_pct" in df.columns
        long = q.to_pandas(long=True)
        assert list(long.columns) == ["subject", "task", "section", "group",
                                      "measure", "value", "unit", "label"]
        row = long.query("subject == '1' and section == 'pupil' and group == 'left' "
                         "and measure == 'missing_pct'")
        assert len(row) == 1
        assert row["value"].iloc[0] == df.loc[("1", "a"), "pupil.left.missing_pct"]
        assert len(long) == sum(len(list(r.metrics())) for r in q.values())
        # of the preprocessed recordings
        assert list(prep().preprocessed().quality_report(tasks="b")) == [
            ("1", "b"), ("2", "b")]

    def test_repr_html(self, remote, prep):
        ds = remote[0]().exclude({("1", "b"): "asleep <zzz>"})
        html = ds._repr_html_()
        assert "Dummy" in html and "REMOTE" in html.upper()
        assert "task A" in html and "people" in html
        assert "Excluded recordings (1)" in html and "asleep &lt;zzz&gt;" in html
        dsp = prep().preprocessed(add=3)
        html = dsp._repr_html_()
        assert "Preprocessed Prep" in html and "add=3" in html
        assert "Excluded recordings (1)" in html     # subject 10, by preprocess()

    def test_registry(self):
        assert list(pp.datasets.list_datasets()) == ["robison2022", "rlmw"]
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
            assert pp.datasets.get("robison2022").path == os.path.join(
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
        with mock.patch("pypillometry.io.get_osf_project_files",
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

    def test_figshare_token(self, tmp_path):
        listing = {"x.pypil": {"id": 1, "download_url": "https://f/1", "size": 9,
                               "md5": "abc"}}
        fname = str(tmp_path / "m.tsv")
        with mock.patch("pypillometry.io.get_figshare_files",
                        return_value=listing) as get:
            make_manifest("figshare:123", fname, token="secret")
        get.assert_called_once_with("123", None, token="secret")
        assert "secret" not in open(fname).read()
        assert _manifest.manifest_source(fname) == "figshare:123"

    def test_osf_token(self, tmp_path):
        listing = {"a.txt": {"id": "osfstorage/abc", "size": 5, "md5": "m", "sha256": ""}}
        fname = str(tmp_path / "m.tsv")
        with mock.patch("pypillometry.io.get_osf_project_files",
                        return_value=listing) as get:
            make_manifest("osf:xyz", fname, token="secret")
        session = get.call_args.kwargs["session"]
        assert session.headers["Authorization"] == "Bearer secret"
        assert read_manifest(fname)["a.txt"]["url"] == \
            "https://files.osf.io/v1/resources/xyz/providers/osfstorage/abc"
        assert "secret" not in open(fname).read()

    def test_tokens(self, monkeypatch):
        monkeypatch.delenv("PYPILLOMETRY_OSF_TOKEN", raising=False)
        monkeypatch.setenv("PYPILLOMETRY_FIGSHARE_TOKEN", " env ")
        assert _manifest.resolve_token("osf:x") is None
        assert _manifest.resolve_token("osf:x", "t") == "t"
        assert _manifest.resolve_token("figshare:1") == "env"
        assert _manifest.auth_headers("osf:x", "t") == {"Authorization": "Bearer t"}
        assert _manifest.auth_headers("figshare:1", "t") == {"Authorization": "token t"}
        assert _manifest.auth_headers("figshare:1", None) == {}
        assert _manifest.resolve_token("rclone:teams:x", token_file="f") is None


class TestShippedDatasets:
    """From the shipped manifests (no download)."""

    @pytest.mark.parametrize("name", ["robison2022", "rlmw"])
    def test_manifest(self, name):
        ds = pp.datasets.get(name)
        assert all(ds.manifest[p]["hash"] for p in ds.manifest)
        for spec in ds.tables.values():
            assert spec["path"] in ds.manifest
        for task, spec in ds.trials_tables.items():
            assert spec in ds.tables if isinstance(spec, str) else ds._trial_files(task)
        with pytest.raises(NotImplementedError):          # not yet
            ds.preprocess(None)

    def test_robison(self):
        ds = pp.datasets.RobisonBrewer2022()
        assert {t: len(ds.subjects(t)) for t in ds.tasks} == {"pxb": 260, "pvt": 257, "cd": 255}
        assert list(ds.recordings("1727").recording) == [
            "Data/Eye data/pxb/raw/pxb_1727.tsv",
            "Data/Eye data/pvt/raw/pvt_eye_1727.tsv",
            "Data/Eye data/cd/raw/cd_eye_1727.tsv"]

    def test_rlmw(self):
        ds = pp.datasets.RLMW()
        subjects = ds.subjects()
        assert len(subjects) == 50 and "000" not in subjects
        assert subjects[0] == "001" and subjects[-1] == "050"
        assert not ds.has_tasks
        rec = ds.recordings(2)
        assert list(rec.samples) == ["data/eyedata/asc/002_rlmw_samples.asc"]
        assert list(rec.events) == ["data/eyedata/asc/002_rlmw_events.asc"]
        assert len(ds._trial_files(None, 2)) == 1
        assert set(pp.datasets.rlmw.QUALITY_NOTES) == set(subjects)


class Checked(Dummy):
    """Preprocessing with a checkpoint and fixes: +add, checkpoint "added",
    *2. Subject 2: +1 at "added"; subject 1, task b: negated at the end;
    subject 10: excluded at the start. Counts the calls."""
    calls = []

    def preprocess(self, d, add=100):
        Checked.calls.append((d.info["subject"], d.info.get("task")))
        d.data["left_pupil"] = d.data["left_pupil"] + add
        d = self.checkpoint("added", d)
        d.data["left_pupil"] = d.data["left_pupil"] * 2
        return d

    @pp.datasets.fix("2", at="added")
    def plus_one(self, d):
        """One more."""
        d.data["left_pupil"] = d.data["left_pupil"] + 1
        return d

    @pp.datasets.fix("1", task="b")
    def negate(self, d):
        d.data["left_pupil"] = -d.data["left_pupil"]
        return d

    @pp.datasets.fix("10", at="raw")
    def bad_eye(self, d):
        raise pp.datasets.Exclude("bad eye")


class CheckedShifted(Checked):
    """Checked with a checkpoint "shifted" after a time reset (raw 500 ms -> 0)."""

    def preprocess(self, d, add=100):
        d = self.checkpoint("shifted", d.reset_time(500, inplace=False))
        return super().preprocess(d, add)


class CheckedChanged(Checked):
    """Checked with another fix for subject 2."""

    @pp.datasets.fix("2", at="added")
    def plus_one(self, d):
        d.data["left_pupil"] = d.data["left_pupil"] + 2   # changed
        return d


class CheckedFewer(Checked):
    """Checked without the fix of subject 1 (task b)."""
    negate = None


@pytest.fixture
def checked(remote):
    make = remote[0]

    def make_checked(cls=Checked):
        ds = make()
        ds.__class__ = cls
        Checked.calls.clear()
        return ds
    return make_checked


def _value(d):
    return float(d.data["left_pupil"][0])


class TestFixes:
    def test_pad_layer_at_checkpoint(self, checked):
        class SlowReopening(Dummy):
            def preprocess(self, d):
                d.set_layer_intervals("partial_blink", pp.Intervals([(2, 4), (5, 7)], "samples"))
                return self.checkpoint("artifacts", d)

            @pp.datasets.fix("2", at="artifacts")
            def extend(self, d):
                runs = d.get_layer_intervals("partial_blink", variables="pupil")
                return d.set_layer_intervals("partial_blink", {
                    key: iv.pad(right=100) for key, iv in runs.items()})

        ds = checked(SlowReopening)
        fixed = ds.preprocess(ds.load(2, "a"))
        assert fixed.get_layer_intervals("partial_blink")["left_pupil"].intervals == [(200, 800)]

    def test_fix_decorator(self):
        with pytest.raises(ValueError, match="needs the subjects"):
            pp.datasets.fix()
        with pytest.raises(ValueError, match="Checkpoint name"):
            pp.datasets.fix("1", at="a b")
        f = pp.datasets.fix(["1", 2], task="a")(lambda self, d: d)
        assert f._pp_fixes == [(("1", "2"), "a", "end")]
        assert pp.datasets.fix("1", at="start")(f)._pp_fixes[-1] == (("1",), None, "raw")

    def test_fixes_table(self, checked):
        df = checked().fixes()
        assert list(df["subject"]) == ["1", "2", "10"]
        assert df["task"].iloc[0] == "b" and df["task"].iloc[1:].isna().all()
        assert list(df["at"]) == ["end", "added", "raw"]
        assert list(df["fix"]) == ["negate", "plus_one", "bad_eye"]
        assert list(df["description"]) == ["", "One more.", ""]
        assert len(checked(CheckedFewer).fixes()) == 2

    def test_conflicts(self, checked):
        class Twice(Checked):
            @pp.datasets.fix("2", task="a", at="added")
            def other(self, d):
                return d

        with pytest.raises(ValueError, match="'other' and 'plus_one'|'plus_one' and 'other'"):
            checked(Twice).fixes()

        class BadTask(Checked):
            @pp.datasets.fix("2", task="c")
            def other(self, d):
                return d

        with pytest.raises(ValueError, match="task 'c'"):
            checked(BadTask).fixes()

    def test_preprocess(self, checked):
        ds = checked()
        assert _value(ds.preprocess(ds.load(1, "a"))) == 202
        assert _value(ds.preprocess(ds.load(2, "a"))) == 206
        assert _value(ds.preprocess(ds.load(1, "b"))) == -202
        with pytest.raises(pp.datasets.Exclude, match="bad eye"):
            ds.preprocess(ds.load(10, "a"))
        assert ("10", "a") not in Checked.calls         # excluded at the start
        # outside preprocess(): the fix at a checkpoint is applied too
        d = ds.load(2, "a")
        assert _value(ds.checkpoint("added", d)) == 3

    def test_preprocessed(self, checked):
        dsp = checked().preprocessed()
        assert dsp.excluded().to_dict("records") == [
            {"subject": "10", "task": "a", "reason": "bad eye", "source": "fix"}]
        assert _value(dsp.load(2, "b")) == 206
        assert _value(dsp.load(1, "b")) == -202

    def test_checkpoint_errors(self, checked):
        class Unreached(Checked):
            @pp.datasets.fix("1", at="nowhere")
            def lost(self, d):
                return d

        ds = checked(Unreached)
        with pytest.raises(ValueError, match="'lost'.*'nowhere'.*did not reach"):
            ds.preprocess(ds.load(1, "a"))

        class Twice(Dummy):
            def preprocess(self, d):
                return self.checkpoint("x", self.checkpoint("x", d))

        ds = checked(Twice)
        with pytest.raises(ValueError, match="'x' is reached twice"):
            ds.preprocess(ds.load(1, "a"))
        with pytest.raises(ValueError, match="built-in"):
            ds.checkpoint("end", ds.load(1, "a"))
        with pytest.raises(ValueError, match="'start' is a built-in"):
            ds.checkpoint("start", ds.load(1, "a"))

        class NoData(Checked):
            @pp.datasets.fix("1", task="a")
            def nothing(self, d):
                return None

        ds = checked(NoData)
        with pytest.raises(TypeError, match="'nothing'.*must return the EyeData"):
            ds.preprocess(ds.load(1, "a"))

    def test_super(self, checked):
        class Sub(Checked):
            def preprocess(self, d):
                return super().preprocess(d, add=0)

        ds = checked(Sub)
        assert _value(ds.preprocess(ds.load(2, "a"))) == 6   # fix applied once
        assert _value(ds.preprocess(ds.load(1, "b"))) == -2

    def test_load_checkpoint(self, checked, tmp_path):
        # without a cache: only "raw"; preprocess() is not run
        dsp = checked().preprocessed()
        Checked.calls.clear()
        assert _value(dsp.load(2, "a", checkpoint="raw")) == 2
        assert _value(dsp.load(2, "a", checkpoint="start")) == 2    # alias
        with pytest.raises(ValueError, match="No checkpoint 'added' stored.*none stored"):
            dsp.load(2, "a", checkpoint="added")
        assert Checked.calls == []
        with pytest.raises(ValueError, match="needs a cache"):
            checked().preprocessed(checkpoints=True)
        with pytest.raises(ValueError, match="raw recording"):
            checked().preprocessed(cache=str(tmp_path / "x"), checkpoints="raw")
        # with a cache and checkpoints: read from there
        cache = tmp_path / "prep"
        dsp = checked().preprocessed(cache=str(cache), checkpoints=["added", "end"])
        fname = cache / "checkpoints" / "added" / "sub-2_task-a.pypil"
        assert _value(pp.EyeData.from_file(str(fname))) == 102
        assert len(os.listdir(cache / "checkpoints" / "added")) == 4   # not 10 (excluded)
        Checked.calls.clear()
        assert _value(dsp.load(2, "a", checkpoint="added")) == 102   # before the fix
        assert _value(dsp.load(1, "b", checkpoint="end")) == 202     # before the fix
        with pytest.raises(ValueError, match="No checkpoint 'other'.*stored: added, end"):
            dsp.load(2, "a", checkpoint="other")
        with pytest.raises(ValueError, match="excluded"):
            dsp.load(10, "a", checkpoint="added")
        with dsp.try_fix(2, lambda d: d, at="added"):
            with pytest.raises(ValueError, match="inside try_fix"):
                dsp.load(2, "a", checkpoint="added")
        assert Checked.calls == []
        assert dsp.stored_checkpoints().to_dict("records")[0]["recordings"] == 4
        # True: all but "end"
        cache = tmp_path / "all"
        checked().preprocessed(cache=str(cache), checkpoints=True)
        assert os.listdir(cache / "checkpoints") == ["added"]

    def test_keep(self, checked, tmp_path):
        class Kept(Dummy):
            def preprocess(self, d):
                d["left_other"] = d.data["left_pupil"] * 0
                return self.checkpoint("cp", d, keep="pupil")

        cache = tmp_path / "prep"
        dsp = checked(Kept).preprocessed(cache=str(cache), checkpoints=True)
        assert set(dsp.load(1, "a").variables) == {"pupil", "other"}
        assert dsp.load(1, "a", checkpoint="cp").variables == ["pupil"]

    def test_fixes_changed(self, checked, tmp_path):
        cache = str(tmp_path / "prep")
        checked().preprocessed(cache=cache, checkpoints=True)
        assert len(Checked.calls) == 4
        assert "fixes.json" not in os.listdir(cache)
        # a changed fix: the cache is used as it is
        dsp = checked(CheckedChanged).preprocessed(cache=cache)
        assert Checked.calls == []
        assert _value(dsp.load(2, "a")) == 206
        # until overwrite=True, e.g. for the subject of the fix only
        dsp = checked(CheckedChanged).select(subjects=2).preprocessed(
            cache=cache, overwrite=True)
        assert sorted(Checked.calls) == [("2", "a"), ("2", "b")]
        assert _value(dsp.load(2, "a")) == 208
        # their checkpoints were deleted (not stored this time), the others kept
        assert sorted(os.listdir(os.path.join(cache, "checkpoints", "added"))) == [
            "sub-1_task-a.pypil", "sub-1_task-b.pypil"]

    def test_remove_checkpoints(self, checked, tmp_path):
        cache = tmp_path / "prep"
        dsp = checked().preprocessed(cache=str(cache), checkpoints=True)
        assert dsp.remove_checkpoints("other") == 0
        assert dsp.remove_checkpoints() == 4
        assert not (cache / "checkpoints").exists()
        assert dsp.stored_checkpoints().empty
        # overwrite=True deletes them too
        checked().preprocessed(cache=str(cache), checkpoints=True)
        checked().preprocessed(cache=str(cache), overwrite=True)
        assert not (cache / "checkpoints").exists()

    def test_try_fix(self, checked, tmp_path):
        cache = tmp_path / "prep"
        dsp = checked().preprocessed(cache=str(cache))

        def plus_ten(d):
            d.data["left_pupil"] = d.data["left_pupil"] + 10
            return d

        with dsp.try_fix(2, plus_ten, at="added"):        # in place of plus_one
            assert _value(dsp.load(2, "a")) == 224
            with pytest.raises(ValueError, match="inside try_fix"):
                dsp.raw.preprocessed()
        assert _value(dsp.load(2, "a")) == 206            # cache unchanged
        with dsp.try_fix(1, plus_ten, task="a"):
            assert _value(dsp.load(1, "a")) == 212
            assert _value(dsp.load(1, "b")) == -202
        ds = checked()
        with ds.try_fix(1, plus_ten, at="raw"):
            assert _value(ds.preprocess(ds.load(1, "a"))) == 222
        with ds.try_fix(1, plus_ten, at="start"):                  # alias
            assert _value(ds.preprocess(ds.load(1, "a"))) == 222
        with pytest.raises(ValueError, match="Unknown task"):
            with ds.try_fix(1, plus_ten, task="c"):
                pass

    def test_view_checkpoint(self, checked, tmp_path):
        dsp = checked(CheckedShifted).preprocessed(cache=str(tmp_path / "prep"),
                                                   checkpoints=True)
        Checked.calls.clear()

        def view(*args, selections=None, **kwargs):
            with mock.patch("pypillometry.viewer.view", return_value=selections) as v:
                dsp.view(2, "a", *args, **kwargs)
            return v.call_args

        # only the checkpoint, no overlay
        call = view(checkpoint="added")
        shown, = call.args
        assert _value(shown) == 102 and "overlay" not in call.kwargs
        assert shown.name == "sub-2_task-a (checkpoint 'added')"
        # annotations stored and shown on the clock of the checkpoint
        view(checkpoint="shifted",
             selections={"pupil": pp.Intervals([(0.0, 0.1)], units="sec")})
        assert list(dsp.annotations()[["start", "end"]].itertuples(
            index=False, name=None)) == [(500, 600)]
        marks = view(checkpoint="shifted").kwargs["marks"]
        assert marks["annotations"].intervals == [(0, 100)]
        marks = view(checkpoint="raw").kwargs["marks"]
        assert marks["annotations"].intervals == [(500, 600)]
        with pytest.raises(ValueError, match="No checkpoint 'other' stored"):
            view(checkpoint="other")
        assert Checked.calls == []
        import matplotlib
        matplotlib.use("Agg")
        fig = dsp.plot(2, "a", checkpoint="added")
        assert {line.get_label() for line in fig.axes[0].get_lines()} == {"left"}
        assert fig._suptitle.get_text() == "sub-2_task-a (checkpoint 'added')"
        assert Checked.calls == []

    def test_aligned_checkpoint(self):
        from pypillometry.datasets import PreprocessedDataset
        raw = pp.EyeData(left_pupil=np.arange(100.), time=1000 + np.arange(100) * 10.,
                         sampling_rate=100, name="r")
        cp = raw.reset_time(inplace=False)                       # time_zero 1000
        prep = cp.crop(200, 800, inplace=False).reset_time(inplace=False)
        al = PreprocessedDataset._aligned_raw(cp, prep)
        assert al.tx[20] == 0
        prep = prep.remove_intervals([(100, 200)], inplace=False)
        cp2 = cp.remove_intervals([(500, 550)], inplace=False)  # its own gap
        al = PreprocessedDataset._aligned_raw(cp2, prep)
        np.testing.assert_array_equal(al.tx, prep.tx)
        np.testing.assert_allclose(al.data["left_pupil"], prep.data["left_pupil"])

    def test_unknown_subject(self, checked):
        class Unknown(Checked):
            @pp.datasets.fix("99")
            def nobody(self, d):
                return d

        with mock.patch.object(pp.datasets._preprocessed.logger, "warning") as warn:
            checked(Unknown).preprocessed()
        assert any("unknown subjects: 99" in c.args[0] for c in warn.call_args_list)


class FixedLocal(LocalPrep):
    """LocalPrep with a fix (picklable: for n_jobs > 1)."""

    @pp.datasets.fix("2", at="raw")
    def double(self, d):
        d.data["left_pupil"] = d.data["left_pupil"] * 2
        return d


def test_fix_parallel(tmp_path):
    _make_repo(tmp_path / "data")
    dsp = FixedLocal(str(tmp_path / "data")).preprocessed(n_jobs=2, cache=str(tmp_path / "p"))
    assert _value(dsp.load(2, "a")) == 104
    assert _value(dsp.load(1, "a")) == 101


class Scaled(Shifted):
    def preprocess(self, d, factor=1.):
        d = super().preprocess(d)
        d["left", "pupil"] = np.asarray(d["left", "pupil"]) * factor
        return d


class TestReferenceLines:
    """reference lines: drawn in view(), stored on the clock of the raw
    recording, compared with the preprocessed recordings"""

    @staticmethod
    def line(x, y, eye="left", **kwargs):
        return ReferenceLine(x, y, eye=eye, **kwargs)

    def make(self, remote, **kwargs):
        ds = remote[0]()
        ds.__class__ = Scaled
        return ds, ds.preprocessed(cache=str(ds.path) + "/prep", **kwargs)

    def view(self, data, edit, *args, **kwargs):
        """data.view(*args), where the user changes the lines with `edit`"""
        def fake(d, *args, _lines, **kw):
            edit(_lines)
        with mock.patch("pypillometry.viewer.view", side_effect=fake) as m:
            data.view(*args, **kwargs)
        return m.call_args.kwargs

    def draw(self, data, line, *args, **kwargs):
        self.view(data, lambda lines: lines.append(line), *args, **kwargs)

    def test_stored(self, remote):
        ds, dsp = self.make(remote)
        assert ds._lines_path == os.path.join(ds.path, "reference_lines.csv")
        # across the removed gap (raw 500-700): cut there
        self.draw(dsp, self.line([-100, 100], [2, 4], note="n"), 2, "a", annotate="r")
        row = ds._read_lines().iloc[0]
        assert row[["subject", "task", "label", "eye", "variable", "start", "end",
                    "note"]].tolist() == ["2", "a", "r", "left", "pupil", 400, 800, "n"]
        assert json.loads(row.points) == [[400, 2], [500, 3], [700, 3], [800, 4]]
        (_, line), = dsp._lines_of(ds._read_lines(), dsp.load(2, "a"))
        np.testing.assert_allclose(line.values([-100, 50, 100]), [2, 3.5, 4])
        assert line.stored and line.note == "n"
        # in the gap: not in the preprocessed recording
        self.draw(ds, self.line([550, 650], [2, 2]), 2, "a")
        assert len(dsp.check_lines()) == 1 and len(ds.check_lines()) == 2

    def test_own_annotations_file(self, remote, tmp_path):
        ds = remote[0]()
        ds.annotations_file = str(tmp_path / "study.csv")
        assert ds._lines_path == str(tmp_path / "study_reference_lines.csv")

    def test_with_regions(self, remote):
        """one set of methods for both, in two files; lines are no regions"""
        ds = remote[0]()
        ds.annotate(2, [(100, 300), (200, 400)], "a")
        with open(ds._annotations_path) as f:
            assert f.readline() == "subject,task,label,start,end,plot,note,added\n"
            before = f.read()
        self.draw(ds, self.line([100, 300], [2, 2]), 2, "a")
        self.draw(ds, self.line([1000, 1500], [2, 2], "right"), 2, "a", annotate="r")
        self.draw(ds, self.line([1000, 1500], [1, 1]), 1, "a")
        with open(ds._annotations_path) as f:
            assert f.read().endswith(before)
        df = ds.annotations(2)
        assert df[["kind", "eye", "start", "plot", "label"]].values.tolist() == [
            ["region", "", 100, "", ""], ["region", "", 200, "", ""],
            ["line", "left", 100, "pupil", ""], ["line", "right", 1000, "pupil", "r"]]
        assert len(ds.annotations(kind="line")) == 3 and len(ds.annotations(kind="region")) == 2
        with pytest.raises(ValueError, match="kind must be"):
            ds.annotations(kind="curve")
        # only the regions
        assert ds.annotation_intervals(2, "a").intervals == [(100, 400)]
        assert np.flatnonzero(ds.load(2, "a", annotations=True).mask("left", "pupil")).tolist() \
            == [1, 2, 3]
        assert ds.merge_annotations() == 1 and len(ds.annotations(kind="line")) == 3
        # regions are cut, lines removed
        assert ds.remove_annotations(2, "a", within=(0, 200)) == 2
        assert ds.annotations(2)[["kind", "start"]].values.tolist() == [
            ["region", 200], ["line", 1000]]
        assert ds.remove_annotations(2, kind="region") == 1
        assert ds.remove_annotations(labels="r") == 1
        assert ds.annotations()["subject"].tolist() == ["1"]
        assert ds.remove_annotations(1) == 1 and len(ds.annotations()) == 0

    def test_check(self, remote):
        ds, dsp = self.make(remote)
        assert len(dsp.check_lines()) == 0
        self.draw(dsp, self.line([0, 500], [2, 2]), 2, "a")
        self.draw(dsp, self.line([0, 500], [2.5, 2.5]), 2, "b")
        self.draw(dsp, self.line([0, 500], [3, 3]), 1, "a")
        df = dsp.check_lines()
        assert df[["subject", "task", "status"]].values.tolist() == [
            ["1", "a", "off"], ["2", "b", "off"], ["2", "a", "ok"]]
        assert dsp.check_lines(tasks="b").status.tolist() == ["off"]
        assert dsp.check_lines(threshold=70).status.tolist() == ["ok"] * 3
        assert len(dsp.exclude({("2", "a"): "bad"}).check_lines()) == 2
        # after preprocessing again, and only then: the summary
        cache = str(ds.path) + "/prep"
        with mock.patch("pypillometry.datasets._lines.logger") as log:
            ds.preprocessed(cache=cache)
            log.warning.assert_not_called()
            dsp = ds.preprocessed(cache=cache, overwrite=True, factor=1.25)
            assert "2 of 3 reference lines are not ok (off: 2; recordings: 2)" in log.warning.call_args.args[0]
        assert dsp.check_lines().status.tolist() == ["off", "off", "ok"]

    def test_changed_recording(self, remote):
        """check_lines(d), view(d) with a recording loaded and changed"""
        ds, dsp = self.make(remote)
        self.draw(dsp, self.line([200, 500], [3, 3]), 2, "a")
        self.draw(dsp, self.line([200, 500], [9, 9]), 2, "b")
        d = dsp.load(2, "a")
        assert dsp.check_lines(d).status.tolist() == ["off"]
        d["left", "pupil"] = np.full(len(d), 3.)
        # on another clock
        d = d.crop(100, 1000, units="ms", inplace=False).reset_time(100, inplace=False)
        df = dsp.check_lines(d)
        assert df[["subject", "task", "start", "status"]].values.tolist() == [
            ["2", "a", 100, "ok"]]
        assert len(dsp.check_lines(d, labels="other")) == 0
        # the same in the raw dataset, and for an excluded recording
        assert ds.check_lines(d).status.tolist() == ["ok"]
        assert dsp.exclude("2").check_lines(d).status.tolist() == ["ok"]
        seen = []
        kw = self.view(dsp, lambda lines: seen.extend(lines), d, line_check=dict(threshold=1))
        assert [ln.start for ln in seen] == [100] and kw["_line_check"] == dict(threshold=1)
        assert self.view(ds, lambda lines: None, d)["_line_check"] is None
        self.draw(dsp, self.line([400, 600], [3, 3]), d)
        assert len(ds.annotations(2, "a")) == 2
        with pytest.raises(ValueError, match="either data or"):
            dsp.check_lines(d, subjects=2)
        with pytest.raises(TypeError, match="subjects="):
            dsp.check_lines("2")
        with pytest.raises(ValueError, match="not a recording of"):
            dsp.check_lines(pp.EyeData(sampling_rate=10, left_pupil=np.ones(20)))

    def test_intervals_and_values(self, remote):
        """the lines for other functions: where they are, and their values"""
        ds, dsp = self.make(remote)
        assert len(dsp.annotation_intervals(2, "a", kind="line")) == 0
        assert dsp.reference_lines(2, "a") == {}
        self.draw(dsp, self.line([300, 500], [3, 5], "right", note="n"), 2, "a", annotate="r")
        self.draw(dsp, self.line([0, 200], [2, 4]), 2, "a")
        self.draw(dsp, self.line([100, 300], [9, 9]), 2, "a")
        ds.annotate(2, [(100, 300)], "a")
        iv = dsp.annotation_intervals(2, "a", kind="line")
        assert iv.units == "ms" and iv.intervals == [(0, 200), (100, 300), (300, 500)]
        assert {k: list(v) for k, v in iv.event_meta.items()} == {
            "eye": ["left", "left", "right"], "variable": ["pupil"] * 3,
            "note": ["", "", "n"]}
        assert iv.event_labels == ["", "", "r"]
        assert len(dsp.annotation_intervals(2, "a", labels="r", kind="line")) == 1
        with pytest.raises(ValueError, match="kind must be"):
            dsp.annotation_intervals(2, "a", kind=None)
        # where they overlap: the last one
        d = dsp.load(2, "a")
        out = dsp.reference_lines(2, "a")
        assert sorted(out) == ["left_pupil", "right_pupil"]
        left = dict(zip(d.tx.tolist(), out["left_pupil"].tolist()))
        assert [left[t] for t in (0, 100, 200, 300)] == [2, 9, 9, 9]
        assert len(out["left_pupil"]) == len(d) and np.isnan(left[400])
        # a part of the recording, on another clock
        part = d.crop(*iv.pad(100, 100)[2], inplace=False).reset_time(300, inplace=False)
        assert dsp.annotation_intervals(part, kind="line").intervals[2] == (0, 200)
        assert dsp.annotation_intervals(part).intervals == \
            [(a - 300, b - 300) for a, b in dsp.annotation_intervals(2, "a")]
        right = dict(zip(part.tx.tolist(), dsp.reference_lines(part)["right_pupil"].tolist()))
        assert [right[t] for t in (0, 100, 200)] == [3, 4, 5] and np.isnan(right[-100])
        assert list(dsp.reference_lines(d.crop(400, 600, inplace=False))) == ["right_pupil"]

    def test_changed_in_viewer(self, remote):
        ds, dsp = self.make(remote)
        self.draw(dsp, self.line([0, 100], [2, 2]), 2, "a", annotate="me")
        self.draw(dsp, self.line([200, 300], [3, 3]), 2, "a", annotate="me")
        before = ds.annotations()
        assert before[["start", "end", "label"]].values.tolist() == [
            [700, 800, "me"], [900, 1000, "me"]]
        assert self.view(dsp, lambda lines: None, 2, "a")["_line_check"] is None
        assert self.view(ds, lambda lines: None, 2, "a")["_line_check"] is False
        assert ds.annotations().equals(before)

        def edit(lines):
            assert [ln.locked for ln in lines] == [False, False]
            del lines[0]
            lines[0].note = "slow"
        self.view(dsp, edit, 2, "a")
        assert ds.annotations()[["start", "note"]].values.tolist() == [[900, "slow"]]
        # not stored / not shown

        def clear(lines):
            assert [ln.locked for ln in lines] == [True]
            lines.clear()
        self.view(dsp, clear, 2, "a", annotate=False)

        def none(lines):
            assert lines == []
        self.view(dsp, none, 2, "a", annotations="other")
        self.view(dsp, none, 2, "a", annotations=False)
        assert len(ds.annotations()) == 1
