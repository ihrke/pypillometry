"""
Jobs in worker processes, also with code defined in a notebook.

The standard pickle sends a class or function by its name, which the worker
processes cannot find if it was defined in a notebook (or another
``__main__`` without a file). Here, the function and the data shared by
all jobs are sent with :mod:`cloudpickle`, which sends such classes and
functions by value; once per worker, not with each job. Errors in a worker
are raised in the parent with the traceback of the worker, with the source
lines looked up in the parent (where the notebook cells are known).
"""

import os
import traceback
from typing import Any, Callable, Iterator

_SHARED: Any = None     # in a worker: (fct, shared) or the error of unpickling


class WorkerTraceback(Exception):
    """The traceback of an error in a worker process (the cause of the error)."""

    def __init__(self, text: str):
        super().__init__(text)
        self.text = text

    def __str__(self) -> str:
        return f'\n"""\n{self.text}"""'


def _init(blob: bytes) -> None:
    global _SHARED
    try:
        import cloudpickle
        _SHARED = cloudpickle.loads(blob)
    except Exception as e:     # raised with each job, not a broken pool
        _SHARED = e


def _run(job):
    if isinstance(_SHARED, Exception):
        raise RuntimeError(f"the worker process could not load the job: "
                           f"{_SHARED!r}") from _SHARED
    fct, shared = _SHARED
    try:
        return fct(shared, job)
    except BaseException as e:
        # file, line, function of each frame; the lines are looked up in
        # the parent (see _with_worker_traceback)
        e._worker_frames = [(f.f_code.co_filename, lineno, f.f_code.co_name)
                            for f, lineno in traceback.walk_tb(e.__traceback__)][1:]
        raise


def _with_worker_traceback(e: BaseException) -> BaseException:
    """`e` with the traceback of the worker as its cause."""
    frames = getattr(e, "_worker_frames", None)
    if frames:
        summary = traceback.StackSummary.from_list(
            [traceback.FrameSummary(f, lineno, name) for f, lineno, name in frames])
        text = ("Traceback in the worker process (most recent call last):\n"
                + "".join(summary.format())
                + "".join(traceback.format_exception_only(e)))
        e.__cause__ = WorkerTraceback(text)
    return e


def process_map(fct: Callable[[Any, Any], Any], shared: Any, jobs: list,
                n_jobs: int, what: str = "the jobs",
                ordered: bool = False) -> Iterator[Any]:
    """``fct(shared, job)`` for each job, in worker processes.

    Parameters
    ----------
    fct : callable
        ``fct(shared, job)``
    shared : object
        what all jobs need (e.g., the dataset); sent once per worker
    jobs : list
        the arguments of each job (sent with the standard pickle)
    n_jobs : int
        number of worker processes (at most one per job); 0 or less: one
        per CPU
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
    import cloudpickle
    from concurrent.futures import as_completed
    # not `from concurrent.futures import ProcessPoolExecutor`: a lazy
    # import there, which PySide6's import hook leaves unresolved (Python 3.15)
    from concurrent.futures.process import ProcessPoolExecutor
    try:
        blob = cloudpickle.dumps((fct, shared))
    except Exception as e:
        raise TypeError(f"{what} cannot be sent to the worker processes "
                        f"(n_jobs > 1): {e}. Use n_jobs=1, or keep objects that "
                        "cannot be copied (open files, connections, ...) out of "
                        "it") from e
    workers = min(n_jobs if n_jobs > 0 else (os.cpu_count() or 1), len(jobs))
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(blob,)) as pool:
        futures = [pool.submit(_run, j) for j in jobs]
        try:
            for fut in (futures if ordered else as_completed(futures)):
                try:
                    result = fut.result()
                except BaseException as e:
                    raise _with_worker_traceback(e)
                yield result
        finally:
            for fut in futures:
                fut.cancel()
