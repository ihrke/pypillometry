"""
Jobs in worker processes, also with code defined in a notebook.

The standard pickle sends a class or function by its name, which the worker
processes cannot find if it was defined in a notebook (or another
``__main__`` without a file). Here, the function and the data shared by
all jobs are sent with :mod:`cloudpickle`, which sends such classes and
functions by value; once per worker, not with each job. Errors in a worker
are raised in the parent with the traceback of the worker, with the source
lines looked up in the parent (where the notebook cells are known).
cloudpickle (from 3.1.3) sends code without its file name
(``<dynamic-code>``), so the file names are recorded while pickling and
put back in the traceback.

The number of workers or threads (`n_jobs`) is resolved by :func:`n_workers`
everywhere. Each worker process gets a share of the CPUs; `n_jobs` inside
it (e.g. a fit with threads in a preprocessing that runs in parallel) is
resolved against that share, so that nested parallel jobs do not start
more threads than there are CPUs. The thread pools of numpy and scipy (BLAS,
OpenMP) in a worker are limited to its share as well (with
:mod:`threadpoolctl`): without that, each worker starts as many BLAS threads
as there are CPUs, and small linear algebra (e.g. many Cholesky
decompositions) gets many times slower than in one process.
"""

import io
import os
import traceback
import types
from typing import Any, Callable, Iterator

_SHARED: Any = None     # in a worker: (fct, shared) or the error of unpickling
_CPUS: int | None = None   # in a worker: its share of the CPUs
_LIMITS: Any = None        # in a worker: the limits of its thread pools


def available_cpus() -> int:
    """The number of CPUs: in a worker process of :func:`process_map`, its
    share of the CPUs of the parent."""
    return _CPUS or os.cpu_count() or 1


def n_workers(n_jobs: int | None, n_tasks: int | None = None) -> int:
    """The number of workers (processes or threads) for `n_jobs`.

    Parameters
    ----------
    n_jobs : int or None
        a positive number: that many; negative as in joblib (-1: all CPUs,
        -2: all but one, ...); None: all CPUs but one. "All CPUs" are those
        of :func:`available_cpus` (in a worker process, its share).
    n_tasks : int, optional
        at most this many (one per task)

    Returns
    -------
    int
        at least 1
    """
    cpus = available_cpus()
    if n_jobs is None:
        n = cpus - 1
    elif n_jobs == 0:
        raise ValueError("n_jobs must not be 0 (1: no parallel jobs, -1: all CPUs, "
                         "None: all CPUs but one)")
    elif n_jobs < 0:
        n = cpus + 1 + int(n_jobs)
    else:
        n = int(n_jobs)
    if n_tasks is not None:
        n = min(n, n_tasks)
    return max(n, 1)


class WorkerTraceback(Exception):
    """The traceback of an error in a worker process (the cause of the error)."""

    def __init__(self, text: str):
        super().__init__(text)
        self.text = text

    def __str__(self) -> str:
        return f'\n"""\n{self.text}"""'


def _init(blob: bytes, cpus: int) -> None:
    global _SHARED, _CPUS, _LIMITS
    _CPUS = cpus
    from threadpoolctl import threadpool_limits
    _LIMITS = threadpool_limits(limits=cpus)     # kept: the limit holds while it lives
    try:
        import cloudpickle
        _SHARED = cloudpickle.loads(blob)
    except Exception as e:     # raised with each job, not a broken pool
        _SHARED = e


def _dumps(obj) -> tuple[bytes, dict[tuple[str, int], str]]:
    """`obj` pickled with cloudpickle, and the file names of the code in it
    by (name, first line)"""
    import cloudpickle

    class Pickler(cloudpickle.Pickler):
        def reducer_override(self, obj):
            if isinstance(obj, types.CodeType):
                files[(obj.co_name, obj.co_firstlineno)] = obj.co_filename
            return super().reducer_override(obj)

    files: dict[tuple[str, int], str] = {}
    buf = io.BytesIO()
    Pickler(buf).dump(obj)
    return buf.getvalue(), files


def _run(job):
    if isinstance(_SHARED, Exception):
        raise RuntimeError(f"the worker process could not load the job: "
                           f"{_SHARED!r}") from _SHARED
    fct, shared = _SHARED
    try:
        return fct(shared, job)
    except BaseException as e:
        # file, line, function and its first line of each frame; the lines
        # are looked up in the parent (see _with_worker_traceback)
        e._worker_frames = [(f.f_code.co_filename, lineno, f.f_code.co_name,
                             f.f_code.co_firstlineno)
                            for f, lineno in traceback.walk_tb(e.__traceback__)][1:]
        raise


def _with_worker_traceback(e: BaseException,
                           files: dict[tuple[str, int], str]) -> BaseException:
    """`e` with the traceback of the worker as its cause; `files`: the file
    names of code that was sent without them (see :func:`_dumps`)"""
    frames = getattr(e, "_worker_frames", None)
    if frames:
        summary = traceback.StackSummary.from_list(
            [traceback.FrameSummary(files.get((name, first), f), lineno, name)
             for f, lineno, name, first in frames])
        text = ("Traceback in the worker process (most recent call last):\n"
                + "".join(summary.format())
                + "".join(traceback.format_exception_only(e)))
        e.__cause__ = WorkerTraceback(text)
    return e


def process_map(fct: Callable[[Any, Any], Any], shared: Any, jobs: list,
                n_jobs: int | None, what: str = "the jobs",
                ordered: bool = False) -> Iterator[Any]:
    """``fct(shared, job)`` for each job, in worker processes.

    With one worker (see :func:`n_workers`), the jobs run here, one after
    the other. Each worker gets an equal share of the CPUs (see
    :func:`available_cpus`).

    Parameters
    ----------
    fct : callable
        ``fct(shared, job)``
    shared : object
        what all jobs need (e.g., the dataset); sent once per worker
    jobs : list
        the arguments of each job (sent with the standard pickle)
    n_jobs : int or None
        number of worker processes (see :func:`n_workers`; at most one per
        job)
    what : str
        what is sent, for the error message if it cannot be
    ordered : bool
        yield the results in the order of the jobs (default: in the order
        in which they are done)

    Yields
    ------
    object
        the results
    """
    workers = n_workers(n_jobs, len(jobs))
    if workers == 1:
        for j in jobs:
            yield fct(shared, j)
        return
    import cloudpickle
    from concurrent.futures import as_completed
    # from .process, not from concurrent.futures itself: the executor is a
    # lazy import there, which PySide6's import hook leaves unresolved
    # (Python 3.15)
    from concurrent.futures.process import ProcessPoolExecutor
    try:
        blob, files = _dumps((fct, shared))
    except Exception as e:
        raise TypeError(f"{what} cannot be sent to the worker processes "
                        f"(n_jobs > 1): {e}. Use n_jobs=1, or keep objects that "
                        "cannot be copied (open files, connections, ...) out of "
                        "it") from e
    cpus = max(available_cpus() // workers, 1)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(blob, cpus)) as pool:
        futures = [pool.submit(_run, j) for j in jobs]
        try:
            for fut in (futures if ordered else as_completed(futures)):
                try:
                    result = fut.result()
                except BaseException as e:
                    raise _with_worker_traceback(e, files)
                yield result
        finally:
            for fut in futures:
                fut.cancel()
