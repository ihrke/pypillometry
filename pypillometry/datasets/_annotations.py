"""
Annotations of the recordings of a dataset: regions selected in the viewer
(or given in code), kept in a table on disk.

The table is shared by a dataset and its preprocessed versions. The times
in it are on the clock of the recording (before
:meth:`~pypillometry.EyeData.reset_time` and
:meth:`~pypillometry.EyeData.remove_intervals`), so that they stay valid
when the preprocessing changes; the methods take and give them on the clock
of the recordings as :meth:`load` gives them.
"""

import datetime
import os
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from loguru import logger

if TYPE_CHECKING:
    import pandas as pd

    from ..eyedata import EyeData
    from ..intervals import Intervals

ANNOTATIONS_FILE = "annotations.csv"
COLUMNS = ["subject", "task", "start", "end", "plot", "added"]
#: the mask layer of :meth:`load` with `annotations`
LAYER = "annotated"
#: the marks lane of the annotations in the viewer
LANE = "annotations"


def _to_recording(d: "EyeData", periods) -> list[tuple[float, float]]:
    """Periods (ms) on the clock of `d` -> recording time."""
    zero = d.params.get("time_zero", 0.0)
    return [(a + zero, b + zero) for a, b in d._periods_to_original_time(periods)]


def _from_recording(d: "EyeData", periods) -> list[tuple[float, float]]:
    """Periods (ms) in recording time -> clock of `d` (parts in removed
    gaps are dropped)."""
    zero = d.params.get("time_zero", 0.0)
    return d._periods_from_original_time([(a - zero, b - zero) for a, b in periods])


def _ms(d: "EyeData", intervals) -> list[tuple[float, float]]:
    """Intervals, Epochs or ``(start, end)`` pairs (ms or with units) on the
    clock of `d` -> list of (start, end) in ms."""
    return [(float(a), float(b)) for a, b in
            d._as_spans(intervals).to_units("ms", d).intervals]


def _subtract(a: float, b: float, cuts) -> list[tuple[float, float]]:
    """The parts of (a, b) outside all periods in `cuts`."""
    parts = [(a, b)]
    for x, y in cuts:
        parts = [p for s, e in parts
                 for p in ((s, min(e, x)), (max(s, y), e)) if p[0] < p[1]] \
            if x < y else parts
    return parts


class AnnotationsMixin:
    """Methods for the annotations of :class:`Dataset` and
    :class:`PreprocessedDataset`. These provide

    - ``_annotations_path``: the file
    - ``_annotation_key(subject, task)``: (subject ID, task or None) of a
      recording, as for :meth:`load`
    - ``_annotation_clock(subject, task)``: the recording as :meth:`load`
      gives it (also an excluded one), for its clock
    - ``_subject_ids(subjects)`` and ``_recording_name(subject, task)``
    """

    # ------------------------------------------------------------------
    # the file

    def _read_annotations(self) -> "pd.DataFrame":
        import pandas as pd
        fname = self._annotations_path
        if not os.path.exists(fname):
            return pd.DataFrame({c: pd.Series(dtype=float if c in ("start", "end")
                                              else str) for c in COLUMNS})
        df = pd.read_csv(fname, dtype=str, keep_default_na=False)
        df[["start", "end"]] = df[["start", "end"]].astype(float)
        return df[COLUMNS]

    def _write_annotations(self, df: "pd.DataFrame") -> None:
        fname = self._annotations_path
        os.makedirs(os.path.dirname(fname), exist_ok=True)
        df = df.sort_values(["subject", "task", "start", "end"], kind="stable")
        df[COLUMNS].to_csv(fname + ".part", index=False)
        os.replace(fname + ".part", fname)

    def _rows(self, df: "pd.DataFrame", subjects=None, tasks=None) -> np.ndarray:
        """Which rows of `df` match (None: all)."""
        keep = np.ones(len(df), dtype=bool)
        if subjects is not None:
            keep &= df["subject"].isin(self._subject_ids(subjects)).to_numpy()
        if tasks is not None:
            tasks = [tasks] if isinstance(tasks, str) else list(tasks)
            keep &= df["task"].isin(tasks).to_numpy()
        return keep

    def _rows_of(self, df: "pd.DataFrame", subject: str, task: Optional[str]
                 ) -> "pd.DataFrame":
        """The rows of `df` of one recording."""
        return df[(df["subject"] == subject) & (df["task"] == (task or ""))]

    # ------------------------------------------------------------------
    # public methods

    def annotations(self, subjects=None, tasks=None) -> "pd.DataFrame":
        """The stored annotations: regions of the recordings.

        The regions selected in :meth:`view` are stored (and those given to
        :meth:`annotate`), in the file ``annotations.csv`` in the folder of
        the dataset (`path`; or the file `annotations_file` of the dataset
        class). A dataset and its preprocessed versions
        (:meth:`Dataset.preprocessed`) share them.

        Parameters
        ----------
        subjects, tasks : str, int or list, optional
            only these subjects and tasks (default all)

        Returns
        -------
        pandas.DataFrame
            one row per stored region: ``subject``, ``task`` (empty without
            tasks), ``start`` and ``end`` (ms, on the clock of the
            recording: before :meth:`~pypillometry.EyeData.reset_time` and
            :meth:`~pypillometry.EyeData.remove_intervals`; see
            :meth:`annotation_intervals` for the clock of the loaded
            recording), ``plot`` (the plot of the viewer it was selected
            in) and ``added`` (date and time). Overlapping regions are
            separate rows until :meth:`merge_annotations`.
        """
        df = self._read_annotations()
        return df[self._rows(df, subjects, tasks)].reset_index(drop=True)

    def annotation_intervals(self, subject, task: Optional[str] = None,
                             merge: bool = True) -> "Intervals":
        """The annotations of one recording as Intervals.

        On the clock of the recording as :meth:`load` gives it (parts that
        the preprocessing removed are left out).

        Parameters
        ----------
        subject : str or int
            subject ID
        task : str, optional
            task; can be left out if the dataset has only one task (or none)
        merge : bool
            merge overlapping regions (default True)

        Returns
        -------
        Intervals
            in ms (empty if there are none)
        """
        from ..intervals import Intervals
        subject, task = self._annotation_key(subject, task)
        df = self._rows_of(self._read_annotations(), subject, task)
        if not len(df):
            return Intervals([], units="ms", label=LANE)
        return self._intervals_of(df, self._annotation_clock(subject, task), merge)

    def annotate(self, subject, intervals, task: Optional[str] = None,
                 plot: str = "") -> None:
        """Store regions of a recording as annotations.

        They are added to the stored annotations (also if they overlap with
        these; see :meth:`merge_annotations` and
        :meth:`remove_annotations`); the same region again is stored once.

        Parameters
        ----------
        subject : str or int
            subject ID
        intervals : Intervals, list of (start, end) or dict
            the regions, on the clock of the recording as :meth:`load` gives
            it: :class:`~pypillometry.Intervals` (with units), ``(start,
            end)`` pairs (ms, or with units), or a dict plot -> Intervals
            as returned by :func:`pypillometry.view`
        task : str, optional
            task; can be left out if the dataset has only one task (or none)
        plot : str
            the plot they were selected in (for a dict: its keys)

        Examples
        --------
        >>> ds.annotate("002", [(10_000, 12_500)])  # doctest: +SKIP
        """
        subject, task = self._annotation_key(subject, task)
        d = self._annotation_clock(subject, task)
        self._add_annotations(subject, task, d, intervals, plot)

    def remove_annotations(self, subject, task: Optional[str] = None,
                           within=None) -> int:
        """Remove stored annotations of a subject.

        Parameters
        ----------
        subject : str or int
            subject ID
        task : str, optional
            only of this task (default all tasks; with `within`, it can be
            left out only if the dataset has one task or none)
        within : tuple, optional
            ``(start, end)`` on the clock of the recording as :meth:`load`
            gives it (ms or with units): remove only what is in it (regions
            that reach out of it are cut)

        Returns
        -------
        int
            the number of regions removed or cut
        """
        df = self._read_annotations()
        if within is None:
            hit = self._rows(df, subject, None if task is None else [str(task)])
            if hit.any():
                self._write_annotations(df[~hit])
            return int(hit.sum())
        subject, task = self._annotation_key(subject, task)
        d = self._annotation_clock(subject, task)
        cuts = _to_recording(d, _ms(d, [within]))
        hit = self._rows(df, subject, [task or ""])
        rows, n = [], 0
        for (_, row), h in zip(df.iterrows(), hit):
            parts = [(row["start"], row["end"])] if not h else \
                _subtract(row["start"], row["end"], cuts)
            if parts != [(row["start"], row["end"])]:
                n += 1
            rows += [{**row, "start": a, "end": b} for a, b in parts]
        if n:
            import pandas as pd
            self._write_annotations(pd.DataFrame(rows, columns=COLUMNS))
        return n

    def merge_annotations(self, subjects=None, tasks=None) -> int:
        """Merge the overlapping (or touching) stored regions of each
        recording into one.

        The merged region keeps the plots of all (``"pupil,x"``) and the
        time of the last one that was added.

        Parameters
        ----------
        subjects, tasks : str, int or list, optional
            only these subjects and tasks (default all)

        Returns
        -------
        int
            how many regions fewer there are
        """
        import pandas as pd
        df = self._read_annotations()
        hit = self._rows(df, subjects, tasks)
        rows = []
        for _, group in df[hit].groupby(["subject", "task"], sort=False):
            first = len(rows)
            for _, row in group.sort_values(["start", "end"]).iterrows():
                last = rows[-1] if len(rows) > first else None
                if last is not None and row["start"] <= last["end"]:
                    last["end"] = max(last["end"], row["end"])
                    plots = set(filter(None, last["plot"].split(","))) | \
                        set(filter(None, row["plot"].split(",")))
                    last["plot"] = ",".join(sorted(plots))
                    last["added"] = max(last["added"], row["added"])
                else:
                    rows.append(dict(row))
        n = int(hit.sum()) - len(rows)
        if n:
            self._write_annotations(pd.concat([df[~hit], pd.DataFrame(rows, columns=COLUMNS)]))
        return n

    # ------------------------------------------------------------------
    # for view() and load()

    def _intervals_of(self, df: "pd.DataFrame", d: "EyeData", merge: bool
                      ) -> "Intervals":
        """The rows `df` (of one recording) as Intervals on the clock of `d`."""
        from ..intervals import Intervals
        periods = _from_recording(d, zip(df["start"], df["end"]))
        iv = Intervals(periods, units="ms", label=LANE)
        return iv.merge() if merge and periods else iv

    def _add_annotations(self, subject: str, task: Optional[str], d: "EyeData",
                         intervals, plot: str = "") -> int:
        """Add the regions `intervals` (on the clock of `d`; a dict: plot ->
        regions) to the file; the number of regions added."""
        import pandas as pd
        per_plot = intervals if isinstance(intervals, dict) else {plot: intervals}
        added = datetime.datetime.now().isoformat(timespec="seconds")
        rows = [{"subject": subject, "task": task or "", "start": round(a, 3),
                 "end": round(b, 3), "plot": str(key), "added": added}
                for key, iv in per_plot.items()
                for a, b in _to_recording(d, _ms(d, iv))]
        if not rows:
            return 0
        df = self._read_annotations()
        new = pd.DataFrame(rows, columns=COLUMNS)
        # the same region again (same plot): stored once
        mine = self._rows_of(df, subject, task)
        old = set(zip(mine["start"], mine["end"], mine["plot"]))
        new = new[[k not in old for k in zip(new["start"], new["end"], new["plot"])]]
        new = new.drop_duplicates(["start", "end", "plot"])
        if len(new):
            self._write_annotations(pd.concat([df, new]) if len(df) else new)
        logger.info(f"Stored {len(new)} annotations of "
                    f"{self._recording_name(subject, task)} in {self._annotations_path}")
        return len(new)

    def _marks_with_annotations(self, subject: str, task: Optional[str], d: "EyeData",
                                marks) -> Any:
        """`marks` for the viewer with a lane for the stored annotations."""
        df = self._rows_of(self._read_annotations(), subject, task)
        if not len(df):
            return marks
        lane = self._intervals_of(df, d, merge=True)
        if not len(lane):
            return marks
        if marks is None:
            return {LANE: lane}
        if isinstance(marks, dict):
            return {**marks, LANE: lane}
        from ..intervals import Intervals
        name = marks if isinstance(marks, str) else \
            (marks.label or "marks") if isinstance(marks, Intervals) else "marks"
        return {name: marks, LANE: lane}

    def _view_and_annotate(self, subject: str, task: Optional[str], d: "EyeData",
                           annotate: bool, annotations: bool, view_fn, *args, **kwargs):
        """Open the viewer (``view_fn(*args, **kwargs)``), with the stored
        annotations as marks if `annotations`; store the selections if
        `annotate`."""
        if annotations:
            marks = self._marks_with_annotations(subject, task, d, kwargs.get("marks"))
            if marks is not None:
                kwargs["marks"] = marks
        sel = view_fn(*args, **kwargs)
        if annotate and sel:
            self._add_annotations(subject, task, d, sel)
        return sel

    def _mask_annotated(self, subject: str, task: Optional[str], d: "EyeData",
                        annotations: bool) -> "EyeData":
        """Mask the annotated regions of `d` (all channels) in the layer
        ``"annotated"`` if `annotations`."""
        if not annotations:
            return d
        df = self._rows_of(self._read_annotations(), subject, task)
        n = len(d.tx)
        mask = np.zeros(n, dtype=bool)
        for a, b in self._intervals_of(df, d, merge=True).to_units("samples", d).intervals:
            mask[min(max(int(a), 0), n):min(max(int(b), 0), n)] = True
        for key in d.data.keys():
            d.data.set_layer(key, LAYER, mask)
        return d
