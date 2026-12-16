"""
Reference lines of the recordings of a dataset: what the pupil should look
like in a stretch, drawn in the viewer, kept in a table on disk next to that of
the annotated regions (see :mod:`._annotations`), on the same clock.
"""

import datetime
import json
import os
from dataclasses import replace
from typing import TYPE_CHECKING, Optional

import numpy as np
from loguru import logger

from ..viewer._reference import N_SD, NOT_INTERPOLATED, OFF, OK, THRESHOLD, ReferenceLine
from ._annotation_files import (ANNOTATIONS_FILE, LINES_FILE, _from_recording, _read_table,
                                _to_recording, _write_table)

if TYPE_CHECKING:
    import pandas as pd

    from ..eyedata import EyeData
    from ..intervals import Intervals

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


class ReferenceLinesMixin:
    """The part of :class:`AnnotationsMixin` for the reference lines. It uses
    the methods of that class, and ``load()``, ``_select()`` and
    ``_recording_of()`` of the datasets."""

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

    def _lines_and_recording(self, subject, task, labels
                             ) -> tuple[list[ReferenceLine], Optional["EyeData"]]:
        """The lines of a recording, in the order they were drawn, on its
        clock, and the recording (`subject`: ID or recording). Without
        lines, it is not loaded (None, if not given)."""
        subject, task, d = self._given_recording(subject, task)
        rows = self._rows_of(self._read_lines(), subject, task, labels)
        if not len(rows):
            return [], d
        if d is None:
            d = self._annotation_clock(subject, task)
        rows = rows.sort_values("added", kind="stable")
        return [line for _, line in self._lines_of(rows, d)], d

    def _line_intervals(self, subject, task, labels) -> "Intervals":
        """:meth:`annotation_intervals` for the lines, sorted by time."""
        from ..intervals import Intervals
        lines, _ = self._lines_and_recording(subject, task, labels)
        lines = sorted(lines, key=lambda line: (line.start, line.end))
        return Intervals([(line.start, line.end) for line in lines], units="ms",
                         label="reference lines",
                         event_labels=[line.label for line in lines],
                         event_meta={name: [getattr(line, name) for line in lines]
                                     for name in ("eye", "variable", "note")})

    def reference_lines(self, subject, task: Optional[str] = None, labels=None
                        ) -> dict[str, np.ndarray]:
        """The values of the reference lines of one recording.

        For `overlay` of :func:`pypillometry.view` and
        :func:`pypillometry.tweak`, or to compare them with the data in
        your own code (see also :meth:`check_lines`).

        Parameters
        ----------
        subject : str, int or EyeData
            subject ID, or a recording loaded from this dataset (e.g. a
            checkpoint, or a part of it from
            :meth:`~pypillometry.EyeData.crop`), for the values at its
            samples
        task : str, optional
            task; can be left out if the dataset has only one task (or none)
        labels : str or list, optional
            only lines with these labels (default all)

        Returns
        -------
        dict
            channel (e.g. ``"left_pupil"``) -> array with one value per
            sample of the recording, NaN where there is no line; only the
            channels with lines in the recording. Where lines overlap, it
            is the one drawn last.

        Examples
        --------
        Tweak a parameter around the first line, with the line as the target:

        >>> d = dsp.load("002", checkpoint="blinks")  # doctest: +SKIP
        >>> lines = dsp.annotation_intervals(d, kind="line")  # doctest: +SKIP
        >>> part = d.crop(*lines.pad(3000, 3000)[0])  # doctest: +SKIP
        >>> def interpolate(d, margin):  # doctest: +SKIP
        ...     return d.pupil.blinks_interpolate(margin=(margin, margin), inplace=False)
        >>> pp.tweak(part, interpolate, {"margin": 40}, variable="left_pupil",
        ...          marks=lines, overlay=dsp.reference_lines(part))  # doctest: +SKIP
        """
        lines, d = self._lines_and_recording(subject, task, labels)
        out = {}
        for line in lines:
            values = line.values(d.tx)
            there = np.isfinite(values)
            if there.any():
                out.setdefault(line.channel, np.full(len(d.tx), np.nan))[there] = values[there]
        return out

    def check_lines(self, data: Optional["EyeData"] = None, subjects=None, tasks=None,
                    labels=None, threshold: float = THRESHOLD, n_sd: float = N_SD,
                    smooth=50) -> "pd.DataFrame":
        """Compare recordings with their reference lines.

        Reference lines, drawn in :meth:`view` (``I`` key), show what the
        pupil should look like in a stretch (see :meth:`annotations`).
        This tells whether the preprocessing gives that now, with a warning
        if not: for all stored recordings with lines (of a
        :class:`PreprocessedDataset`, the preprocessed ones; loaded one at a
        time, without the excluded ones), or for `data`.

        The pupil is compared with the line, whatever made its values
        (interpolated with any method, or recorded). It is smoothed a little
        first (`smooth`), so that noise does not count. If the standard
        deviation of its values is known (``pupil_sd``, e.g. from
        :meth:`TimescaleModel.interpolate(sd=True)
        <pypillometry.TimescaleModel.interpolate>`), only the part of the
        difference beyond `n_sd` standard deviations counts: where the
        model is uncertain, the line may differ more.

        Parameters
        ----------
        data : EyeData, optional
            only this recording, loaded from this dataset and changed since
            (e.g., a checkpoint preprocessed with other parameters), as it
            is; its subject and task are found with ``d.info``
        subjects, tasks : str, int or list, optional
            only these subjects and tasks (default all)
        labels : str or list, optional
            only lines with these labels (default all)
        threshold : float
            largest accepted deviation (root mean square over the line, in
            percent of the median of the line)
        n_sd : float
            how many standard deviations of the values are tolerated (0: do
            not use them)
        smooth : float, str or Quantity
            width of the moving average (ms, or with units)

        Returns
        -------
        pandas.DataFrame
            one row per line, the worst first: ``subject``, ``task``,
            ``eye``, ``variable``, ``start``, ``end`` (ms, on the clock of
            the recording as :meth:`load` gives it, or of `data`),
            ``deviation`` and ``max_deviation`` (root mean square and
            maximum, in percent of the median of the line), ``missing``
            (percent of the samples that are masked or NaN), ``status``
            (``"off"``: deviation above the `threshold`, ``"not
            interpolated"``: samples are missing, or ``"ok"``), ``label``
            and ``note``

        Examples
        --------
        >>> dsp = ds.preprocessed(cache="prep", checkpoints=True)  # doctest: +SKIP
        >>> dsp.view("002")     # draw lines (I key)  # doctest: +SKIP
        >>> d = dsp.load("002", checkpoint="blinks")  # doctest: +SKIP
        >>> d = d.pupil.blinks_interpolate(margin=(40, 40))  # doctest: +SKIP
        >>> dsp.check_lines(d)  # doctest: +SKIP
        >>> dsp.check_lines()   # all stored recordings  # doctest: +SKIP
        """
        import pandas as pd

        from ..eyedata import EyeData
        from ..viewer._reference import COLUMNS as CHECKED
        from ..viewer._reference import _check_lines
        if data is not None:
            if not isinstance(data, EyeData):
                raise TypeError("data must be an EyeData object, not "
                                f"{type(data).__name__}; select recordings with subjects= "
                                "and tasks=")
            if subjects is not None or tasks is not None:
                raise ValueError("Give either data or subjects and tasks")
            keys = [self._recording_of(data)]
        else:
            found = self._select(subjects, tasks)
            keys = list(zip(found["subject"], found["task"]))
        df, tables = self._read_lines(), []
        for subject, task in keys:
            rows = self._rows_of(df, subject, task, labels)
            if not len(rows):
                continue
            d = self.load(subject, task) if data is None else data
            out = _check_lines(d, [line for _, line in self._lines_of(rows, d)],
                               threshold, n_sd, smooth)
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
            f"'{self.name}': {len(bad)} of {len(df)} reference lines are not ok ("
            + ", ".join(f"{s}: {k}" for s, k in n.items() if k)
            + f"; recordings: {len(bad.drop_duplicates(['subject', 'task']))}), see "
            "check_lines() and view()")

    # ------------------------------------------------------------------
    # for view() and remove_annotations()

    def _shown_lines(self, subject: str, task: Optional[str], d: "EyeData", annotate,
                     annotations) -> list[tuple["pd.Series", ReferenceLine]]:
        """The stored lines for the viewer, with their rows (`annotate`,
        `annotations`: as in :meth:`view`)."""
        if annotations is False:
            return []
        labels = None if annotations is True else annotations
        stored = self._lines_of(self._rows_of(self._read_lines(), subject, task, labels), d)
        for _, line in stored:
            line.locked = annotate is False
        return stored

    def _save_lines(self, subject: str, task: Optional[str], d: "EyeData", label: str,
                    stored, lines) -> None:
        """Write what was changed in the viewer to the file: `stored` are the
        lines shown (from :meth:`_shown_lines`), `lines` those there are
        now (the new ones get the `label`). Its other rows stay as they
        are now."""
        changed = [(row, line) for row, line in stored
                   if line not in lines or line.note != row["note"]]
        if changed:
            df = self._read_lines()
            key = [c for c in COLUMNS if c != "note"]
            for row, line in changed:
                hit = (df[key] == row[key]).all(axis=1)
                if line not in lines:
                    df = df[~hit]
                else:
                    df.loc[hit, "note"] = line.note
            self._write_lines(df)
        known = [line for _, line in stored]
        new = [line for line in lines if line not in known]
        for line in new:
            line.label = label
        self._store_lines(subject, task, d, new)

    def _remove_lines(self, subject, task, labels, within=None) -> int:
        """:meth:`remove_annotations` for the lines (those that overlap with
        `within` are removed as a whole)."""
        df = self._read_lines()
        if not len(df):
            return 0
        if within is None:
            hit = self._rows(df, subject, None if task is None else [str(task)], labels)
        else:
            subject, task = self._annotation_key(subject, task)
            d = self._annotation_clock(subject, task)
            hit = self._rows(df, subject, [task or ""], labels)
            spans = _to_recording(d, d._as_spans([within]).to_units("ms", d).intervals)
            hit &= np.any([(df["start"] < b) & (df["end"] > a) for a, b in spans], axis=0)
        if hit.any():
            self._write_lines(df[~hit])
        return int(hit.sum())
