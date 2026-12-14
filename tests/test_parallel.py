"""Parallel jobs (pypillometry._parallel): n_jobs and the CPUs of workers."""
import pytest

from pypillometry import _parallel
from pypillometry._parallel import n_workers, process_map


def _cpus_in_worker(shared, job):
    return job, _parallel.available_cpus(), n_workers(None), n_workers(-1)


def test_n_workers(monkeypatch):
    monkeypatch.setattr(_parallel, "_CPUS", 8)
    assert n_workers(None) == 7
    assert n_workers(-1) == 8 and n_workers(-2) == 7 and n_workers(-20) == 1
    assert n_workers(3) == 3 and n_workers(20) == 20     # as given
    assert n_workers(None, n_tasks=2) == 2 and n_workers(-1, 1) == 1
    with pytest.raises(ValueError, match="must not be 0"):
        n_workers(0)
    monkeypatch.setattr(_parallel, "_CPUS", 1)
    assert n_workers(None) == 1


def test_share_of_cpus_in_workers(monkeypatch):
    monkeypatch.setattr(_parallel, "_CPUS", 8)
    out = list(process_map(_cpus_in_worker, None, [0, 1, 2, 3], n_jobs=4, ordered=True))
    # 4 workers with 2 CPUs each: None -> 1 (no nested parallelism), -1 -> 2
    assert out == [(i, 2, 1, 2) for i in range(4)]
    serial = list(process_map(_cpus_in_worker, None, [0, 1], n_jobs=1))
    assert serial == [(0, 8, 7, 8), (1, 8, 7, 8)]


def _blas_threads(shared, job):
    from threadpoolctl import threadpool_info
    return max((p["num_threads"] for p in threadpool_info()), default=1)


def test_blas_threads_in_workers(monkeypatch):
    # the thread pools of numpy/scipy in a worker are limited to its share
    import numpy  # noqa: F401  (loads BLAS)
    monkeypatch.setattr(_parallel, "_CPUS", 8)
    out = list(process_map(_blas_threads, None, [0, 1, 2, 3], n_jobs=4))
    assert out == [2, 2, 2, 2]
