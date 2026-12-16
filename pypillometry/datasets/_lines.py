"""
Reference lines of the recordings of a dataset: what the signal should look
like in a stretch, drawn in the viewer (or given in code), kept in a table on
disk next to the annotations (see :mod:`._annotations`), on the same clock.
"""

import datetime
import json
import os
from dataclasses import replace
from typing import TYPE_CHECKING, Optional

import numpy as np
from loguru import logger

from ..viewer._reference import N_SD, NOT_INTERPOLATED, OFF, OK, THRESHOLD, ReferenceLine
from ._annotations import (ANNOTATIONS_FILE, AnnotationsMixin, _from_recording, _read_table,
                           _to_recording, _write_table)

if TYPE_CHECKING:
    import pandas as pd

    from ..eyedata import EyeData

LINES_FILE = "reference_lines.csv"
COLUMNS = ["subject", "task", "label", "eye", "variable", "start", "end", "note", "added",
           "points"]


def _moved(line: ReferenceLine, d: "EyeData", to, back) -> Optional[ReferenceLine]:
    """The line on another clock: `to` moves periods there, `back` is its
    inverse (`_to_recording` and `_from_recording`, or the other way round).
    It is cut where gaps were removed; None if it is in a gap."""
    xs, ys = [], []
    for a, b in to(d, [(line.start, line.end)]):
        (a0, b0), = back(d, [(a, b)])
        x = np.concatenate([[a0], line.x[(line.x > a0) & (line.x < b0)], [b0]])
        xs.append(x - a0 + a)
        ys.append(line.values(np.clip(x, line.start, line.end)))
    if not xs:
        return None
    return replace(line, x=np.concatenate(xs), y=np.concatenate(ys))


class ReferenceLinesMixin(AnnotationsMixin):
    """Methods for the reference lines of :class:`Dataset` and
    :class:`PreprocessedDataset` (they need the same methods as
    :class:`AnnotationsMixin`, and ``_select()`` and ``load()``)."""

    @property
    def _lines_path(self) -> str:
        """The file: next to that of the annotations, named after it if it
        has its own name."""
        folder, name = os.path.split(self._annotations_path)
        if name == ANNOTATIONS_FILE:
            return os.path.join(folder, LINES_FILE)
        return os.path.join(folder, f"{os.path.splitext(name)[0]}_{LINES_FILE}")

    def _read_lines(self) -> "pd.DataFrame":
        return _read_table(self._lines_path, COLUMNS)

    def _write_lines(self, df: "pd.DataFrame") -> None:
        _write_table(self._lines_path, df, COLUMNS,
                     ["subject", "task", "label", "eye", "variable", "start", "end"])

    def _lines_of(self, df: "pd.DataFrame", d: "EyeData"
                  ) -> list[tuple["pd.Series", ReferenceLine]]:
        """The rows `df` (of one recording) as lines on the clock of `d`,
        each with its row; those in removed gaps are left out."""
        out = []
        for _, row in df.iterrows():
            x, y = np.array(json.loads(row["points"]), dtype=float).T
            line = _moved(ReferenceLine(x, y, row["eye"], row["variable"], row["label"],
                                        row["note"], stored=True),
                          d, _from_recording, _to_recording)
            if line is not None:
                out.append((row, line))
        return out

    def _store_lines(self, subject: str, task: Optional[str], d: "EyeData", lines) -> None:
        """Add `lines` (on the clock of `d`) to the file."""
        import pandas as pd
        if not lines:
            return
        added = datetime.datetime.now().isoformat(timespec="seconds")
        rows = []
        for line in lines:
            moved = _moved(line, d, _to_recording, _from_recording)
            x = np.round(moved.x, 3)
            points = [[float(a), float(f"{b:.6g}")] for a, b in zip(x, moved.y)]
            rows.append({"subject": subject, "task": task or "", "label": line.label,
                         "eye": line.eye, "variable": line.variable, "start": x[0],
                         "end": x[-1], "note": line.note, "added": added,
                         "points": json.dumps(points)})
        df, new = self._read_lines(), pd.DataFrame(rows, columns=COLUMNS)
        self._write_lines(pd.concat([df, new]) if len(df) else new)
        logger.info(f"Stored {len(rows)} reference lines of "
                    f"{self._recording_name(subject, task)} in {self._lines_path}")

    # ------------------------------------------------------------------
    # public methods

    def reference_lines(self, subjects=None, tasks=None, labels=None) -> "pd.DataFrame":
        """The stored reference lines: what the signal should look like in a
        stretch of a recording.

        They are drawn in :meth:`view` (``I`` key), e.g. where a blink or a
        period of bad data was interpolated badly, and compared with the
        preprocessed recordings by :meth:`check_lines`. They are stored in
        the file ``reference_lines.csv`` next to the annotations (see
        :meth:`annotations`) and shared by a dataset and its preprocessed
        versions. The values are those of the data they were drawn on: if
        the preprocessing changes the units or the scale of the signal, the
        lines have to be drawn again.

        Parameters
        ----------
        subjects, tasks : str, int or list, optional
            only these subjects and tasks (default all)
        labels : str or list, optional
            only these labels (default all; ``""``: those without a label)

        Returns
        -------
        pandas.DataFrame
            one row per line: ``subject``, ``task`` (empty without tasks),
            ``label``, ``eye``, ``variable``, ``start`` and ``end`` (ms, on
            the clock of the recording, as for :meth:`annotations`),
            ``note``, ``added`` (date and time) and ``points`` (JSON: list of
            ``[time, value]``)
        """
        df = self._read_lines()
        return df[self._rows(df, subjects, tasks, labels)].reset_index(drop=True)

    def add_reference_line(self, subject, line: ReferenceLine,
                           task: Optional[str] = None) -> None:
        """Store a reference line of a recording (see :meth:`reference_lines`).

        Parameters
        ----------
        subject : str or int
            subject ID
        line : ReferenceLine
            the line, on the clock of the recording as :meth:`load` gives it
        task : str, optional
            task; can be left out if the dataset has only one task (or none)

        Examples
        --------
        >>> line = pp.viewer.ReferenceLine([10_000, 10_400], [812, 805], eye="left")  # doctest: +SKIP
        >>> dsp.add_reference_line("002", line)  # doctest: +SKIP
        """
        subject, task = self._annotation_key(subject, task)
        self._store_lines(subject, task, self._annotation_clock(subject, task), [line])

    def remove_reference_lines(self, subjects=None, tasks=None, labels=None) -> int:
        """Remove stored reference lines (single ones: ``D`` in :meth:`view`).

        Parameters
        ----------
        subjects, tasks : str, int or list, optional
            only of these subjects and tasks
        labels : str or list, optional
            only with these labels (``""``: those without a label);
            `subjects` or `labels` is needed

        Returns
        -------
        int
            the number of lines removed
        """
        if subjects is None and labels is None:
            raise ValueError("Give the subjects or the labels of the reference lines "
                             "to remove")
        df = self._read_lines()
        hit = self._rows(df, subjects, tasks, labels)
        if hit.any():
            self._write_lines(df[~hit])
        return int(hit.sum())

    def check_lines(self, subjects=None, tasks=None, labels=None,
                    threshold: float = THRESHOLD, n_sd: float = N_SD,
                    smooth=50) -> "pd.DataFrame":
        """Compare the recordings with their stored reference lines.

        :meth:`EyeData.check_lines <pypillometry.EyeData.check_lines>` of
        each recording with reference lines (see :meth:`reference_lines`),
        loaded one at a time; of a :class:`PreprocessedDataset`, of the
        preprocessed recordings: whether the preprocessing now gives what
        was drawn. There is a warning if it does not. Excluded recordings
        are left out.

        Parameters
        ----------
        subjects, tasks : str, int or list, optional
            only these subjects and tasks (default all)
        labels : str or list, optional
            only lines with these labels (default all)
        threshold, n_sd, smooth
            see :meth:`EyeData.check_lines <pypillometry.EyeData.check_lines>`

        Returns
        -------
        pandas.DataFrame
            one row per line, the worst first: ``subject``, ``task`` and the
            columns of :meth:`EyeData.check_lines
            <pypillometry.EyeData.check_lines>` (``start`` and ``end`` on
            the clock of the recording as :meth:`load` gives it)

        Examples
        --------
        >>> dsp = ds.preprocessed(cache="prep")  # doctest: +SKIP
        >>> dsp.view("002")     # draw lines (I key)  # doctest: +SKIP
        >>> dsp = ds.preprocessed(cache="prep", overwrite=True, margin=40)  # doctest: +SKIP
        >>> dsp.check_lines()  # doctest: +SKIP
        """
        import pandas as pd

        from ..viewer._reference import COLUMNS as CHECKED
        df = self._read_lines()
        df = df[self._rows(df, subjects, tasks, labels)]
        keys = set(zip(df["subject"], df["task"]))
        found = self._select(subjects, tasks) if keys else pd.DataFrame(
            {"subject": [], "task": []})
        tables = []
        for subject, task in zip(found["subject"], found["task"]):
            if (subject, task or "") not in keys:
                continue
            d = self.load(subject, task)
            lines = [line for _, line in self._lines_of(self._rows_of(df, subject, task), d)]
            out = d.check_lines(lines, threshold, n_sd, smooth)
            out.insert(0, "subject", subject)
            out.insert(1, "task", task or "")
            tables.append(out)
        tables = [t for t in tables if len(t)]
        if not tables:
            return pd.DataFrame(columns=["subject", "task"] + CHECKED)
        out = pd.concat(tables)
        order = out["status"].map({OFF: 0, NOT_INTERPOLATED: 1, OK: 2})
        out = out.assign(_order=order).sort_values(
            ["_order", "deviation"], ascending=[True, False], kind="stable")
        out = out.drop(columns="_order").reset_index(drop=True)
        self._report_lines(out)
        return out

    def _report_lines(self, df: "pd.DataFrame") -> None:
        """Log how many of the lines in `df` (from :meth:`check_lines`) are
        not ok."""
        n = {s: int((df["status"] == s).sum()) for s in (OFF, NOT_INTERPOLATED)}
        if not any(n.values()):
            logger.info(f"'{self.name}': all {len(df)} reference lines are ok")
            return
        bad = df[df["status"] != OK]
        logger.warning(
            f"'{self.name}': of {len(df)} reference lines, "
            + " and ".join(f"{k} are {s}" for s, k in n.items() if k)
            + f", in {len(bad.drop_duplicates(['subject', 'task']))} recordings "
            "(see check_lines() and view())")

    # ------------------------------------------------------------------
    # for view()

    def _view_and_annotate(self, subject: str, task: Optional[str], d: "EyeData",
                           annotate, annotations, view_fn, *args, **kwargs):
        """As :meth:`AnnotationsMixin._view_and_annotate`, also for the
        reference lines: the stored ones are shown, and those drawn, changed
        or deleted in the viewer are stored."""
        if "lines" in kwargs:
            raise TypeError("lines= is used for the stored reference lines; add others "
                            "with add_reference_line()")
        stored = []
        if annotations is not False:
            labels = None if annotations is True else annotations
            stored = self._lines_of(
                self._rows_of(self._read_lines(), subject, task, labels), d)
        for _, line in stored:
            line.locked = annotate is False
        lines = [line for _, line in stored]
        sel = super()._view_and_annotate(subject, task, d, annotate, annotations, view_fn,
                                         *args, lines=lines, **kwargs)
        if annotate is False:
            return sel
        self._save_changed_lines(stored, lines)
        known = [line for _, line in stored]
        new = [line for line in lines if line not in known]
        for line in new:
            line.label = "" if annotate is True else annotate
        self._store_lines(subject, task, d, new)
        return sel

    def _save_changed_lines(self, stored, lines) -> None:
        """Write the notes changed and the lines deleted in the viewer to the
        file (`stored` from :meth:`_lines_of`, `lines`: those left); its
        other rows stay as they are now."""
        changed = [(row, line) for row, line in stored
                   if line not in lines or line.note != row["note"]]
        if not changed:
            return
        df = self._read_lines()
        key = [c for c in COLUMNS if c != "note"]
        for row, line in changed:
            hit = (df[key] == row[key]).all(axis=1)
            if line not in lines:
                df = df[~hit]
            else:
                df.loc[hit, "note"] = line.note
        self._write_lines(df)
