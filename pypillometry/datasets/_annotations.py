"""
Annotations of the recordings of a dataset: regions selected in the viewer
(or given in code), with a label (e.g., who made them), kept in a table on
disk, with optional notes; and reference lines drawn there (see
:mod:`._lines`), in a table of their own.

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

from ._annotation_files import _from_recording, _read_table, _to_recording, _write_table
from ._lines import ReferenceLinesMixin

if TYPE_CHECKING:
    import pandas as pd

    from ..eyedata import EyeData
    from ..intervals import Intervals
    from ..viewer._regions import Region

COLUMNS = ["subject", "task", "label", "start", "end", "plot", "note", "added"]
#: the mask layer of :meth:`load` with `annotations`
LAYER = "annotated"
#: the marks lane of the annotations in the viewer (``annotations:<label>``
#: for those with a label)
LANE = "annotations"
#: the kinds of annotations (see :meth:`annotations`)
REGION, LINE = "region", "line"


def _kinds(kind: Optional[str]) -> tuple[str, ...]:
    """The kinds of annotations meant by the argument `kind`."""
    if kind is None:
        return REGION, LINE
    if kind not in (REGION, LINE):
        raise ValueError(f"kind must be '{REGION}', '{LINE}' or None, not {kind!r}")
    return (kind,)


def _lane(label: str) -> str:
    """The name of the marks lane of a label in the viewer."""
    return f"{LANE}:{label}" if label else LANE


def _labels(labels) -> Optional[list[str]]:
    """`labels` as a list (None: all)."""
    if labels is None:
        return None
    return [labels] if isinstance(labels, str) else [str(x) for x in labels]


def _ms(d: "EyeData", intervals) -> list[tuple[float, float]]:
    """Intervals, Epochs or ``(start, end)`` pairs (ms or with units) on the
    clock of `d` -> list of (start, end) in ms."""
    return [(float(a), float(b)) for a, b in
            d._as_spans(intervals).to_units("ms", d).intervals]


def _join_notes(notes) -> str:
    """Several notes as one (each different one once)."""
    return "; ".join(dict.fromkeys(n for n in notes if n))


def _subtract(a: float, b: float, cuts) -> list[tuple[float, float]]:
    """The parts of (a, b) outside all periods in `cuts`."""
    parts = [(a, b)]
    for x, y in cuts:
        parts = [p for s, e in parts
                 for p in ((s, min(e, x)), (max(s, y), e)) if p[0] < p[1]] \
            if x < y else parts
    return parts


class AnnotationsMixin(ReferenceLinesMixin):
    """Methods for the annotations of :class:`Dataset` and
    :class:`PreprocessedDataset`. These provide

    - ``_annotations_path``: the file
    - ``_annotation_key(subject, task)``: (subject ID, task or None) of a
      recording, as for :meth:`load`
    - ``_annotation_clock(subject, task)``: the recording as :meth:`load`
      gives it (also an excluded one), for its clock
    - ``_subject_ids(subjects)`` and ``_recording_name(subject, task)``
    """

    if TYPE_CHECKING:   # provided by the subclasses
        @property
        def _annotations_path(self) -> str: ...
        def _annotation_key(self, subject, task) -> tuple[str, Optional[str]]: ...
        def _annotation_clock(self, subject: str, task: Optional[str]) -> "EyeData": ...
        def _subject_ids(self, subjects) -> Optional[list[str]]: ...
        def _recording_name(self, subject, task) -> str: ...

    # ------------------------------------------------------------------
    # the file

    def _read_annotations(self) -> "pd.DataFrame":
        return _read_table(self._annotations_path, COLUMNS)

    def _write_annotations(self, df: "pd.DataFrame") -> None:
        _write_table(self._annotations_path, df, COLUMNS,
                     ["subject", "task", "label", "start", "end"])

    def _rows(self, df: "pd.DataFrame", subjects=None, tasks=None, labels=None
              ) -> np.ndarray:
        """Which rows of `df` match (None: all)."""
        keep = np.ones(len(df), dtype=bool)
        if subjects is not None:
            keep &= df["subject"].isin(self._subject_ids(subjects)).to_numpy()
        if tasks is not None:
            tasks = [tasks] if isinstance(tasks, str) else list(tasks)
            keep &= df["task"].isin(tasks).to_numpy()
        if labels is not None:
            keep &= df["label"].isin(_labels(labels)).to_numpy()
        return keep

    def _given_recording(self, subject, task
                         ) -> tuple[str, Optional[str], Optional["EyeData"]]:
        """(subject ID, task, recording) for a `subject` that is an ID (the
        recording is None then) or a recording loaded from this dataset."""
        from ..eyedata import EyeData
        if isinstance(subject, EyeData):
            return (*self._recording_of(subject, task), subject)
        return (*self._annotation_key(subject, task), None)

    def _rows_of(self, df: "pd.DataFrame", subject: str, task: Optional[str],
                 labels=None) -> "pd.DataFrame":
        """The rows of `df` of one recording (and these labels; None: all)."""
        keep = (df["subject"] == subject) & (df["task"] == (task or ""))
        if labels is not None:
            keep &= df["label"].isin(_labels(labels))
        return df[keep]

    # ------------------------------------------------------------------
    # public methods

    def annotations(self, subjects=None, tasks=None, labels=None,
                    kind: Optional[str] = None) -> "pd.DataFrame":
        """The stored annotations: regions of the recordings and reference
        lines, with a label.

        The regions selected in :meth:`view` are stored (and those given to
        :meth:`annotate`), in the file ``annotations.csv`` in the folder of
        the dataset (`path`; or the file `annotations_file` of the dataset
        class). A dataset and its preprocessed versions
        (:meth:`Dataset.preprocessed`) share them. The label (empty by
        default) tells annotations apart, e.g. those of different raters
        (people or an AI agent) or of different kinds (``"artifact"``).

        Reference lines, drawn in :meth:`view` with the ``I`` key, show what
        the pupil should look like in a stretch, e.g. where a blink or a
        period of bad data was interpolated badly; :meth:`check_lines`
        compares the preprocessed recordings with them. They are in a file
        of their own (``reference_lines.csv``) and are never used as
        regions (to mask data; :meth:`annotation_intervals` gives their
        periods with ``kind="line"``, :meth:`reference_lines` their values). Their
        values are those of the data they were drawn on: if the
        preprocessing changes the units or the scale of the pupil, they
        have to be drawn again.

        Parameters
        ----------
        subjects, tasks : str, int or list, optional
            only these subjects and tasks (default all)
        labels : str or list, optional
            only these labels (default all; ``""``: those without a label)
        kind : str, optional
            only ``"region"`` or ``"line"`` (default both)

        Returns
        -------
        pandas.DataFrame
            one row per stored region or line: ``subject``, ``task`` (empty
            without tasks), ``label``, ``kind`` (``"region"`` or
            ``"line"``), ``eye`` (of a line), ``start`` and ``end`` (ms, on the clock of the
            recording: before :meth:`~pypillometry.EyeData.reset_time` and
            :meth:`~pypillometry.EyeData.remove_intervals`; see
            :meth:`annotation_intervals` for the clock of the loaded
            recording), ``plot`` (the plot of the viewer it was selected
            in), ``note`` (text, see :meth:`view`) and ``added`` (date and
            time). Overlapping regions are
            separate rows until :meth:`merge_annotations`.
        """
        import pandas as pd
        tables = []
        for name in _kinds(kind):
            df = self._read_annotations().assign(eye="") if name == REGION else \
                self._read_lines().rename(columns={"variable": "plot"})
            tables.append(df.assign(kind=name)[self._rows(df, subjects, tasks, labels)])
        columns = COLUMNS[:3] + ["kind", "eye"] + COLUMNS[3:]
        some = [t for t in tables if len(t)] or tables[:1]
        return pd.concat(some)[columns].sort_values(
            ["subject", "task"], kind="stable").reset_index(drop=True)

    def annotation_intervals(self, subject, task: Optional[str] = None, labels=None,
                             merge: bool = True, kind: str = REGION) -> "Intervals":
        """The annotated regions of one recording as Intervals, or the
        periods of its reference lines.

        On the clock of the recording as :meth:`load` gives it, or of the
        given recording (parts that the preprocessing removed are left out).

        Parameters
        ----------
        subject : str, int or EyeData
            subject ID, or a recording loaded from this dataset (e.g. a
            checkpoint, or changed since), for the intervals on its clock
        task : str, optional
            task; can be left out if the dataset has only one task (or none)
        labels : str or list, optional
            only these labels (default all, together; ``""``: those without
            a label)
        merge : bool
            merge overlapping regions (default True); reference lines are
            never merged
        kind : str
            ``"region"`` (default) or ``"line"``: one interval per reference
            line, from its first to its last point (see
            :meth:`reference_lines` for their values)

        Returns
        -------
        Intervals
            in ms (empty if there are none), with the notes in
            ``event_meta["note"]`` (``""`` without a note; those of merged
            regions are joined with ``"; "``); for the lines also with
            ``"eye"`` and ``"variable"``, and their labels in
            ``event_labels``

        Examples
        --------
        The part of a recording around its first reference line:

        >>> d = dsp.load("002", checkpoint="blinks")  # doctest: +SKIP
        >>> lines = dsp.annotation_intervals(d, kind="line")  # doctest: +SKIP
        >>> part = d.crop(*lines.pad(3000, 3000)[0])  # doctest: +SKIP
        """
        from ..intervals import Intervals
        if kind not in (REGION, LINE):
            raise ValueError(f"kind must be '{REGION}' or '{LINE}', not {kind!r}")
        if kind == LINE:
            return self._line_intervals(subject, task, labels)
        subject, task, d = self._given_recording(subject, task)
        df = self._rows_of(self._read_annotations(), subject, task, labels)
        name = _lane(labels) if isinstance(labels, str) else LANE
        if not len(df):
            return Intervals([], units="ms", label=name, event_meta={"note": []})
        if d is None:
            d = self._annotation_clock(subject, task)
        return self._intervals_of(df, d, merge, name)

    def annotate(self, subject, intervals, task: Optional[str] = None, label: str = "",
                 plot: str = "", note: str = "") -> None:
        """Store regions of a recording as annotations.

        They are added to the stored annotations (also if they overlap with
        these; see :meth:`merge_annotations` and
        :meth:`remove_annotations`); the same region again (with the same
        label) is stored once, with the new note if one is given.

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
        label : str
            e.g., who made them or what they are (default none)
        plot : str
            the plot they were selected in (for a dict: its keys)
        note : str
            a note on all of the regions (default: the notes in
            ``event_meta["note"]`` of the Intervals, if there are any)

        Examples
        --------
        >>> ds.annotate("002", [(10_000, 12_500)], label="rater2")  # doctest: +SKIP
        """
        subject, task = self._annotation_key(subject, task)
        d = self._annotation_clock(subject, task)
        self._add_annotations(subject, task, d, intervals, label, plot, note)

    def remove_annotations(self, subject=None, task: Optional[str] = None, labels=None,
                           within=None, kind: Optional[str] = None) -> int:
        """Remove stored annotations (regions and reference lines).

        Parameters
        ----------
        subject : str or int, optional
            only of this subject
        task : str, optional
            only of this task (default all tasks; with `within`, it can be
            left out only if the dataset has one task or none)
        labels : str or list, optional
            only with these labels (``""``: those without a label); `subject`
            or `labels` is needed
        within : tuple, optional
            ``(start, end)`` on the clock of the recording as :meth:`load`
            gives it (ms or with units): remove only what is in it (regions
            that reach out of it are cut, reference lines removed as a
            whole); needs `subject`
        kind : str, optional
            only ``"region"`` or ``"line"`` (default both)

        Returns
        -------
        int
            the number of regions and lines removed or cut
        """
        if subject is None and labels is None:
            raise ValueError("Give the subject or the labels of the annotations "
                             "to remove")
        if within is not None and subject is None:
            raise ValueError("within= needs the subject (one recording)")
        n = 0
        if LINE in _kinds(kind):
            n += self._remove_lines(subject, task, labels, within)
        if REGION not in _kinds(kind):
            return n
        return n + self._remove_regions(subject, task, labels, within)

    def _remove_regions(self, subject, task, labels, within) -> int:
        """:meth:`remove_annotations` for the regions."""
        df = self._read_annotations()
        if within is None:
            hit = self._rows(df, subject, None if task is None else [str(task)], labels)
            if hit.any():
                self._write_annotations(df[~hit])
            return int(hit.sum())
        subject, task = self._annotation_key(subject, task)
        d = self._annotation_clock(subject, task)
        cuts = _to_recording(d, _ms(d, [within]))
        hit = self._rows(df, subject, [task or ""], labels)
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

    def merge_annotations(self, subjects=None, tasks=None, labels=None) -> int:
        """Merge the overlapping (or touching) stored regions of each
        recording and label into one.

        The merged region keeps the plots of all (``"pupil,x"``), their
        notes (joined with ``"; "``) and the time of the last one that was
        added.

        Parameters
        ----------
        subjects, tasks : str, int or list, optional
            only these subjects and tasks (default all)
        labels : str or list, optional
            only these labels (default all)

        Returns
        -------
        int
            how many regions fewer there are
        """
        import pandas as pd
        df = self._read_annotations()
        hit = self._rows(df, subjects, tasks, labels)
        rows = []
        for _, group in df[hit].groupby(["subject", "task", "label"], sort=False):
            first = len(rows)
            for _, row in group.sort_values(["start", "end"]).iterrows():
                last = rows[-1] if len(rows) > first else None
                if last is not None and row["start"] <= last["end"]:
                    last["end"] = max(last["end"], row["end"])
                    plots = set(filter(None, last["plot"].split(","))) | \
                        set(filter(None, row["plot"].split(",")))
                    last["plot"] = ",".join(sorted(plots))
                    last["note"] = _join_notes([last["note"], row["note"]])
                    last["added"] = max(last["added"], row["added"])
                else:
                    rows.append(dict(row))
        n = int(hit.sum()) - len(rows)
        if n:
            self._write_annotations(pd.concat([df[~hit], pd.DataFrame(rows, columns=COLUMNS)]))
        return n

    # ------------------------------------------------------------------
    # for view() and load()

    def _intervals_of(self, df: "pd.DataFrame", d: "EyeData", merge: bool,
                      name: str = LANE) -> "Intervals":
        """The rows `df` (of one recording) as Intervals on the clock of `d`,
        with the notes in ``event_meta["note"]``."""
        from ..intervals import Intervals
        parts = [(span, note) for a, b, note in zip(df["start"], df["end"], df["note"])
                 for span in _from_recording(d, [(a, b)])]
        iv = Intervals([span for span, _ in parts], units="ms", label=name,
                       event_meta={"note": [note for _, note in parts]})
        if not merge or not parts:
            return iv
        merged = iv.merge()
        notes = [_join_notes(note for (a, b), note in parts if start <= a and b <= end)
                 for start, end in merged.intervals]
        return Intervals(merged.intervals, units="ms", label=name, event_meta={"note": notes})

    def _add_annotations(self, subject: str, task: Optional[str], d: "EyeData",
                         intervals, label: str = "", plot: str = "", note: str = "") -> int:
        """Add the regions `intervals` (on the clock of `d`; a dict: plot ->
        regions) to the file, with the note `note` or else their own ones;
        the number of regions added."""
        import pandas as pd
        per_plot = intervals if isinstance(intervals, dict) else {plot: intervals}
        added = datetime.datetime.now().isoformat(timespec="seconds")
        df = self._read_annotations()
        # the same region again (same plot and label): stored once
        key = ["label", "start", "end", "plot"]
        mine = self._rows_of(df, subject, task)
        old = dict(zip(mine[key].itertuples(index=False, name=None), mine.index))
        new, changed = {}, False
        for name, regions in per_plot.items():
            meta = getattr(regions, "event_meta", None) or {}
            spans = _ms(d, regions)
            notes = [note] * len(spans) if note or "note" not in meta else meta["note"]
            for span, text in zip(spans, notes):
                for a, b in _to_recording(d, [span]):
                    row = {"subject": subject, "task": task or "", "label": str(label),
                           "start": round(a, 3), "end": round(b, 3), "plot": str(name),
                           "note": str(text), "added": added}
                    k = tuple(row[c] for c in key)
                    if k not in old:
                        if k not in new or row["note"]:
                            new[k] = row
                    elif row["note"] and df.at[old[k], "note"] != row["note"]:
                        df.at[old[k], "note"] = row["note"]
                        changed = True
        if new:
            rows = pd.DataFrame(list(new.values()), columns=COLUMNS)
            df = pd.concat([df, rows]) if len(df) else rows
        if new or changed:
            self._write_annotations(df)
        if any(len(regions) for regions in per_plot.values()):
            logger.info(f"Stored {len(new)} annotations"
                        + (f" '{label}'" if label else "") + " of "
                        f"{self._recording_name(subject, task)} in {self._annotations_path}")
        return len(new)

    def _stored_regions(self, df: "pd.DataFrame", d: "EyeData", locked: bool
                        ) -> list[tuple["pd.Series", "Region"]]:
        """The rows `df` (of one recording) as regions for the viewer (in ms
        on the clock of `d`; `locked`: not to be changed), each with its
        row; those in removed gaps are left out."""
        from ..viewer._regions import Region
        out = []
        for _, row in df.iterrows():
            spans = _from_recording(d, [(row["start"], row["end"])])
            if spans:
                out.append((row, Region(
                    spans, note=row["note"], stored=True, locked=locked,
                    plots=tuple(filter(None, row["plot"].split(","))))))
        return out

    def _save_changed_regions(self, regions) -> None:
        """Write the notes changed and the annotations deleted in the viewer
        (`regions` from :meth:`_stored_regions`) to the file; its other rows
        stay as they are now."""
        changed = [(row, r) for row, r in regions if r.deleted or r.note != row["note"]]
        if not changed:
            return
        df = self._read_annotations()
        key = [c for c in COLUMNS if c != "note"]
        for row, region in changed:
            hit = (df[key] == row[key]).all(axis=1)
            if region.deleted:
                df = df[~hit]
            else:
                df.loc[hit, "note"] = region.note
        self._write_annotations(df)
        deleted = sum(r.deleted for _, r in changed)
        logger.info(f"Deleted {deleted} annotations and changed {len(changed) - deleted} "
                    f"notes in {self._annotations_path}")

    def _marks_with_annotations(self, subject: str, task: Optional[str], d: "EyeData",
                                labels, marks) -> Any:
        """`marks` for the viewer with a lane per label of the stored
        annotations (`labels`: these labels, None: all)."""
        df = self._rows_of(self._read_annotations(), subject, task, labels)
        lanes = {}
        for label, group in df.groupby("label", sort=True):
            lane = self._intervals_of(group, d, merge=True, name=_lane(str(label)))
            if len(lane):
                lanes[_lane(str(label))] = lane
        if not lanes:
            return marks
        if marks is None:
            return lanes
        if isinstance(marks, dict):
            return {**marks, **lanes}
        from ..intervals import Intervals
        name = marks if isinstance(marks, str) else \
            (marks.label or "marks") if isinstance(marks, Intervals) else "marks"
        return {name: marks, **lanes}

    def _view_and_annotate(self, subject: str, task: Optional[str], d: "EyeData",
                           annotate, annotations, view_fn, *args, line_check=None,
                           **kwargs):
        """Open the viewer (``view_fn(*args, **kwargs)``), with the stored
        annotations as regions and marks (`annotations`: True for all
        labels, False for none, or labels); store the selections and the
        changes of the stored annotations if `annotate` (True: without a
        label, or the label). The same for the reference lines; `line_check`:
        arguments of their comparison with `d` (False: none)."""
        if not isinstance(annotate, (bool, str)):
            raise TypeError(f"annotate must be True, False or a label (str), "
                            f"not {annotate!r}")
        stored = []
        if annotations is not False:
            labels = None if annotations is True else annotations
            marks = self._marks_with_annotations(subject, task, d, labels,
                                                 kwargs.get("marks"))
            if marks is not None:
                kwargs["marks"] = marks
            stored = self._stored_regions(
                self._rows_of(self._read_annotations(), subject, task, labels), d,
                locked=annotate is False)
            if stored:
                kwargs["_regions"] = [region for _, region in stored]
        stored_lines = self._shown_lines(subject, task, d, annotate, annotations)
        lines = [line for _, line in stored_lines]
        sel = view_fn(*args, _lines=lines, _line_check=line_check, **kwargs)
        self._save_changed_regions(stored)
        if annotate is not False:
            self._save_lines(subject, task, d, "" if annotate is True else annotate,
                             stored_lines, lines)
        if annotate is not False and sel:
            self._add_annotations(subject, task, d, sel,
                                  "" if annotate is True else annotate)
        return sel

    def _mask_annotated(self, subject: str, task: Optional[str], d: "EyeData",
                        annotations) -> "EyeData":
        """Mask the annotated regions of `d` (all channels) in the layer
        ``"annotated"`` (`annotations`: True for all labels, False for none,
        or labels)."""
        if annotations is False or annotations is None:
            return d
        df = self._rows_of(self._read_annotations(), subject, task,
                           None if annotations is True else annotations)
        n = len(d.tx)
        mask = np.zeros(n, dtype=bool)
        for a, b in self._intervals_of(df, d, merge=True).to_units("samples", d).intervals:
            mask[min(max(int(a), 0), n):min(max(int(b), 0), n)] = True
        for key in d.data.keys():
            d.data.set_layer(key, LAYER, mask)
        return d
