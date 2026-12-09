"""
Fixes of single recordings and checkpoints of the preprocessing.

A dataset's :meth:`~pypillometry.datasets.Dataset.preprocess` is one
pipeline for all recordings. A fix changes it for some subjects only: a
method of the dataset class, marked with :func:`fix`, that changes the
recording at a checkpoint of the preprocessing (``self.checkpoint(name,
d)`` in ``preprocess()``; ``"start"`` and ``"end"`` are always there);
after it, the preprocessing goes on as for all recordings.

While a recording is preprocessed, a :class:`_Run` (in a context variable)
knows the recording, applies the fixes, stores checkpoints (with a cache
folder, see :meth:`~pypillometry.datasets.Dataset.preprocessed`) and can
stop at a checkpoint to give the recording there
(:meth:`PreprocessedDataset.load(checkpoint=...)
<pypillometry.datasets.PreprocessedDataset.load>`).
"""

import contextvars
import functools
import hashlib
import inspect
import marshal
import os
import re
import textwrap
import types
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional


if TYPE_CHECKING:
    from ..eyedata import EyeData
    from ._base import Dataset

START, END = "start", "end"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
FIX_ATTR = "_pp_fixes"


def check_name(name, builtin: bool = True) -> str:
    """`name` as a checkpoint name (a str usable as a folder name); `builtin`:
    also ``"start"`` and ``"end"``."""
    if not isinstance(name, str) or not _NAME.match(name):
        raise ValueError(f"Checkpoint name {name!r}: letters, digits, '_', '-' "
                         "and '.' only (not starting with '_', '-' or '.')")
    if not builtin and name in (START, END):
        raise ValueError(f"'{name}' is a built-in checkpoint (the recording "
                         "before/after preprocess()); use another name")
    return name


def fix(*subjects, task: Optional[str] = None, at: str = END) -> Callable:
    """Mark a method of a dataset class as a fix of some recordings.

    A fix changes the preprocessing (:meth:`Dataset.preprocess`) of some
    subjects only: at the checkpoint `at`, the recording is given to the
    fix, and the preprocessing goes on with what it returns. Checkpoints
    are set in ``preprocess()`` with :meth:`Dataset.checkpoint`; ``"start"``
    (the raw recording, before ``preprocess()``) and ``"end"`` (its result)
    are always there. The fix is a method ``fix(self, d)`` that returns the
    recording; it can exclude it with ``raise Exclude("reason")``.

    One fix per recording and checkpoint; a recording can have fixes at
    several checkpoints. :meth:`Dataset.preprocessed` preprocesses a
    recording again when its fixes change (see there).

    Parameters
    ----------
    *subjects : str
        the subjects (IDs as in :meth:`Dataset.subjects`)
    task : str, optional
        only the recordings of this task (default: all tasks of the subjects)
    at : str
        the checkpoint (default ``"end"``: after ``preprocess()``)

    Examples
    --------
    ::

        class MyStudy(pp.Dataset):
            def preprocess(self, d):
                d = d | pp.pupil.blinks_detect()
                d = self.checkpoint("blinks", d)
                return d | pp.pupil.blinks_interpolate()

            @pp.datasets.fix("E001", at="blinks")
            def more_blinks(self, d):
                \"\"\"Blinks missed at 120-130 s.\"\"\"
                return d.mask_intervals([(120, 130)], units="sec")

            @pp.datasets.fix("E014", "E022", task="rest")
            def drop_end(self, d):
                return d.sub_slice(0, 600, units="sec")
    """
    if not subjects:
        raise ValueError("fix() needs the subjects it is for")
    if len(subjects) == 1 and isinstance(subjects[0], (list, tuple)):
        subjects = tuple(subjects[0])
    subjects = tuple(str(s) for s in subjects)
    task = None if task is None else str(task)
    check_name(at)

    def mark(func):
        if not callable(func):
            raise TypeError("fix() marks a method of a dataset class")
        setattr(func, FIX_ATTR, list(getattr(func, FIX_ATTR, [])) + [(subjects, task, at)])
        return func
    return mark


def class_fixes(cls) -> dict[tuple[str, Optional[str], str], tuple[str, Callable]]:
    """The fixes of a dataset class: (subject, task or None, at) -> (method
    name, function); an error if two apply to the same recording and
    checkpoint."""
    out: dict[tuple[str, Optional[str], str], tuple[str, Callable]] = {}
    for name in dir(cls):
        obj = inspect.getattr_static(cls, name, None)
        for subjects, task, at in getattr(obj, FIX_ATTR, None) or []:
            for s in subjects:
                key = (s, task, at)
                others = [k for k in out if k[0] == s and k[2] == at
                          and (k[1] == task or k[1] is None or task is None)]
                if others:
                    other = out[others[0]][0]
                    raise ValueError(
                        f"The fixes '{other}' and '{name}' of {cls.__name__} both "
                        f"apply to subject '{s}'"
                        + (f" (task '{task or others[0][1]}')" if task or others[0][1] else "")
                        + f" at '{at}': one fix per recording and checkpoint")
                out[key] = (name, obj)
    return out


def fix_hash(func: Callable) -> str:
    """A short hash of the source of `func` (of its code, if the source is
    not available)."""
    try:
        data = textwrap.dedent(inspect.getsource(func)).encode()
    except (OSError, TypeError):
        data = marshal.dumps(getattr(func, "__code__"))
    return hashlib.sha1(data).hexdigest()[:12]


@dataclass
class Options:
    """How :class:`_Run` handles the checkpoints of one recording: where to
    store them (folder; None: not stored), which (True: all) and where to
    stop (`capture`)."""
    folder: Optional[str] = None
    names: Any = None
    capture: Optional[str] = None


class Captured(BaseException):
    """Raised at the checkpoint ``Options.capture``, with the recording there
    (a BaseException: not caught by ``except Exception`` in ``preprocess()``)."""

    def __init__(self, d):
        super().__init__("captured")
        self.d = d


_OPTIONS: contextvars.ContextVar[Optional[Options]] = \
    contextvars.ContextVar("pp_checkpoint_options", default=None)
_RUN: contextvars.ContextVar[Optional["_Run"]] = \
    contextvars.ContextVar("pp_preprocess_run", default=None)


def with_options(func, options: Options, *args, **kwargs) -> Any:
    """`func(*args, **kwargs)` with the checkpoint `options`."""
    token = _OPTIONS.set(options)
    try:
        return func(*args, **kwargs)
    finally:
        _OPTIONS.reset(token)


@dataclass
class _Run:
    """One preprocessing of one recording (see :func:`with_fixes`)."""
    ds: "Dataset"
    subject: Optional[str]
    task: Optional[str]
    options: Options
    reached: list[str] = field(default_factory=list)

    @classmethod
    def of(cls, ds, d) -> "_Run":
        return cls(ds, d.info.get("subject"), d.info.get("task"),
                   _OPTIONS.get() or Options())

    @property
    def which(self) -> str:
        return self.ds._recording_name(self.subject, self.task)

    def at(self, name: str, d, keep=None, track: bool = True):
        """The recording `d` at the checkpoint `name`: stored (if asked
        for), then given to the fix (if there is one)."""
        if track:
            if name in self.reached:
                raise ValueError(f"Checkpoint '{name}' is reached twice while "
                                 f"preprocessing {self.which}: names must differ")
            self.reached.append(name)
        if self.options.capture == name:
            raise Captured(d if keep is None else _kept(d, keep))
        names = self.options.names
        if (self.options.folder is not None and name not in (START, END)
                and names is not None and (names is True or name in names)):
            self._store(name, d, keep)
        if self.subject is None:
            return d
        hit = self.ds._fix_for(self.subject, self.task, name)
        if hit is None:
            return d
        from ._base import Exclude
        label, func = hit
        try:
            out = func(d)
        except Exclude as e:
            setattr(e, "_pp_source", "fix")
            raise
        from ..eyedata import EyeData
        if not isinstance(out, EyeData):
            raise TypeError(f"The fix '{label}' of {self.which} must return the "
                            f"EyeData object, not {type(out).__name__}")
        return out

    def _store(self, name: str, d, keep) -> None:
        assert self.options.folder is not None
        folder = os.path.join(self.options.folder, name)
        os.makedirs(folder, exist_ok=True)
        fname = os.path.join(folder, self.which + ".pypil")
        _kept(d, keep).write_file(fname + ".part")
        os.replace(fname + ".part", fname)

    def check_reached(self) -> None:
        """An error if a fix of the recording is at a checkpoint that
        preprocess() did not reach (it would not be applied)."""
        if self.subject is None:
            return
        missed = {at: label for at, (label, _) in
                  self.ds._fixes_of(self.subject, self.task).items()
                  if at not in self.reached}
        if missed:
            at, label = next(iter(missed.items()))
            raise ValueError(
                f"The fix '{label}' of {self.which} is at the checkpoint '{at}', "
                "which preprocess() did not reach (checkpoints: "
                f"{', '.join(self.reached)}); see Dataset.checkpoint()")


def _kept(d: "EyeData", keep) -> "EyeData":
    """`d` with only the variables `keep` (all if None)."""
    if keep is None:
        return d
    keep = [keep] if isinstance(keep, str) else list(keep)
    unknown = [v for v in keep if v not in d.variables]
    if unknown:
        raise ValueError(f"keep: no variable {unknown} (variables: {d.variables})")
    drop = [v for v in d.variables if v not in keep]
    return d.drop_data(variables=drop, inplace=False) if drop else d


class _WithFixes:
    """The ``preprocess()`` of a dataset class with the fixes at ``"start"``
    and ``"end"`` and the checkpoints of the recording (see :class:`_Run`).
    A ``preprocess()`` called inside another (e.g., ``super().preprocess()``)
    runs as it is. A class (not a closure), so that a dataset class defined in
    a notebook can be sent to worker processes (see :mod:`.._parallel`)."""

    _pp_with_fixes = True

    def __init__(self, func: Callable):
        self.func = func
        functools.update_wrapper(self, func)

    def __get__(self, obj, objtype=None):
        return self if obj is None else types.MethodType(self, obj)

    def __call__(self, ds, d, *args, **kwargs):
        if _RUN.get() is not None:
            return self.func(ds, d, *args, **kwargs)
        run = _Run.of(ds, d)
        token = _RUN.set(run)
        try:
            d = run.at(START, d)
            d = self.func(ds, d, *args, **kwargs)
            d = run.at(END, d)
            run.check_reached()
            return d
        finally:
            _RUN.reset(token)


def with_fixes(preprocess: Callable) -> Callable:
    """``preprocess()`` of a dataset class with fixes (see :class:`_WithFixes`)."""
    if getattr(preprocess, "_pp_with_fixes", False):
        return preprocess
    return _WithFixes(preprocess)


def checkpoint(ds: "Dataset", name: str, d, keep=None) -> "EyeData":
    """See :meth:`Dataset.checkpoint`."""
    check_name(name, builtin=False)
    run = _RUN.get()
    if run is None:     # outside preprocess() (e.g. stepping through it)
        return _Run.of(ds, d).at(name, d, keep, track=False)
    return run.at(name, d, keep)
