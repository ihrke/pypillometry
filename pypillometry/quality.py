"""
quality.py
==========

Data-quality report for eye-tracking data.

The report is created by :meth:`~pypillometry.EyeData.quality_report`
and is a :class:`QualityReport`. It collects quality measures (each a
:class:`QualityMetric`) in sections:

- ``info``: duration, sampling rate etc. (no labels)
- ``pupil``: missing data, dropouts, noise and jumps for each eye with pupil
  data
- ``gaze``: missing data, off-screen samples and precision for each eye with
  gaze data
- ``binocular``: agreement between the eyes (if both eyes are present)
- ``blinks``: blink rate and duration (if blinks were detected)
- ``artifacts``: masked and interpolated data (if any preprocessing was done)
- ``calibration``: validation errors (if calibration data is available)

The measures in ``pupil``, ``gaze`` and ``binocular`` use only the stored
values (missing samples are NaN) and do not assume any preprocessing. Where
it makes sense, a measure is labeled as "good", "ok", "poor" or "bad" based
on thresholds (see :data:`DEFAULT_QUALITY_THRESHOLDS`).
"""

import os
import sys
import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterator, KeysView, Optional, Union

import numpy as np

from .templates import render

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["QualityReport", "QualityMetric"]

#: Quality labels, from best to worst.
LABELS = ("good", "ok", "poor", "bad")

#: Default thresholds for the quality labels.
#:
#: Each entry maps ``"<section>.<metric>"`` to three bounds
#: ``(good, ok, poor)``. If the bounds are increasing, lower values are better
#: (``value <= good`` is "good", ``value <= ok`` is "ok", ``value <= poor`` is
#: "poor" and anything above is "bad"). If they are decreasing, higher values
#: are better (``value >= good`` is "good", etc.). `None` means that the
#: measure is reported without a label.
#:
#: The defaults are rules of thumb, not established standards; the reasoning
#: behind them is explained in the user guide (:doc:`/user_guide/quality`).
#: Change them to suit your setup and research question.
DEFAULT_QUALITY_THRESHOLDS = {
    # pupil (raw data); based on the task periods of six reference datasets
    "pupil.missing_pct": (10, 20, 40),
    "pupil.dropout_rate": (30, 60, 150),
    "pupil.longest_dropout": (2, 5, 30),
    "pupil.noise": (0.5, 1, 2),
    "pupil.noise_sd": None,
    "pupil.jump_rate": (1, 10, 100),
    # gaze (raw data)
    "gaze.missing_pct": (10, 20, 40),
    "gaze.dropout_rate": (30, 60, 150),
    "gaze.longest_dropout": (2, 5, 30),
    "gaze.offscreen_pct": (5, 15, 30),
    "gaze.precision_deg": (0.05, 0.1, 0.2),
    "gaze.precision_px": None,
    # both eyes
    "binocular.pupil_correlation": (0.9, 0.8, 0.6),
    "binocular.gaze_disparity_deg": (1, 2, 3),
    "binocular.gaze_disparity_px": None,
    # blinks (after blink detection); the rate bounds are 1, 2 and 3 SD above
    # the median of a log-normal distribution (median 10/min, SD of log 0.65)
    "blinks.n": None,
    "blinks.rate": (20, 35, 70),
    "blinks.mean_duration": None,
    "blinks.time_pct": (10, 20, 35),
    "blinks.n_long": None,
    "blinks.n_partial": None,
    "blinks.partial_time_pct": None,
    # masks and interpolation (after preprocessing)
    "artifacts.pupil_masked_pct": (10, 20, 35),
    "artifacts.gaze_masked_pct": (10, 20, 35),
    "artifacts.interpolated_pct": (10, 20, 30),
    "artifacts.transient_pct": None,
    "artifacts.island_pct": None,
    "artifacts.offscreen_pct": None,
    "artifacts.divergence_pct": None,
    "artifacts.user_pct": None,
    "artifacts.other_pct": None,
    # calibration/validation (thresholds as used by Eyelink)
    "calibration.mean_error": (0.5, 1.0, 1.5),
    "calibration.max_error": (1.0, 1.5, 2.0),
    "calibration.n_points": None,
    "calibration.model": None,
}

#: Blinks longer than this (in ms) are counted as "long blinks".
LONG_BLINK_MS = 500

#: A change from one sample to the next larger than this (in percent of the
#: median pupil size) is counted as a jump.
JUMP_PCT = 5

#: Jumps within this time (in ms) of missing data are not counted (the edges
#: of blinks).
JUMP_DROPOUT_MARGIN_MS = 50

SECTION_TITLES = {
    "info": "Recording",
    "pupil": "Pupil",
    "gaze": "Gaze",
    "binocular": "Binocular",
    "blinks": "Blinks",
    "artifacts": "Artifacts",
    "calibration": "Calibration",
}

# colors for the labels in text output (ANSI escape codes; HTML colors are
# in templates/quality_macros.html)
_ANSI_COLORS = {"good": "\033[32m", "ok": "\033[33m", "poor": "\033[38;5;208m",
                "bad": "\033[1;31m"}
_ANSI_RESET = "\033[0m"
_ANSI_DIM = "\033[2m"


def _label(value, bounds) -> Optional[str]:
    """Return the label for `value` given `bounds` (see DEFAULT_QUALITY_THRESHOLDS)."""
    if bounds is None or value is None or isinstance(value, str):
        return None
    if not np.isfinite(value):
        return None
    lower_is_better = bounds[0] <= bounds[-1]
    for lab, bound in zip(LABELS, bounds):
        if (value <= bound) if lower_is_better else (value >= bound):
            return lab
    return LABELS[-1]


def _bounds_text(bounds, unit: str = "") -> str:
    """Describe the thresholds in words (with `unit` after each number)."""
    if bounds is None:
        return "no label"
    op = "<=" if bounds[0] <= bounds[-1] else ">="
    sep = "" if unit in ("", "%") else " "
    return ", ".join(f"{lab} {op} {b:g}{sep}{unit}"
                     for lab, b in zip(LABELS, bounds)) + ", else bad"


def _worst(labels) -> Optional[str]:
    """Return the worst of `labels` (ignoring None)."""
    labels = [lab for lab in labels if lab is not None]
    if not labels:
        return None
    return max(labels, key=LABELS.index)


def _ansi_label(label, width=0, color=True) -> str:
    """Return `label` padded to `width`, colored with ANSI codes if `color`."""
    if label is None:
        return " " * width
    txt = label.ljust(width)
    return _ANSI_COLORS[label] + txt + _ANSI_RESET if color else txt


def _supports_color(stream=None) -> bool:
    """Whether colored (ANSI) output is likely to be shown correctly."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if "ipykernel" in sys.modules:  # Jupyter shows ANSI colors in outputs
        return True
    stream = sys.stdout if stream is None else stream
    try:
        return stream.isatty()
    except Exception:
        return False


@dataclass
class QualityMetric:
    """
    A single quality measure.

    Attributes
    ----------
    name : str
        short name (e.g., "missing_pct")
    title : str
        human-readable name (e.g., "missing data")
    value : float, int, str or None
        the value (NaN or None if it could not be computed)
    unit : str
        unit of `value` (e.g., "%", "s", "deg")
    label : str or None
        "good", "ok", "poor", "bad", or None if the measure has no label
    description : str
        what is measured
    thresholds : tuple or None
        the thresholds used for the label
    """
    name: str
    title: str
    value: Union[float, int, str, None]
    unit: str = ""
    label: Optional[str] = None
    description: str = ""
    thresholds: Optional[tuple] = None

    def format_value(self) -> str:
        """Return the value with unit as a short string."""
        v = self.value
        if v is None:
            return "n/a"
        if isinstance(v, str):
            return v
        if isinstance(v, (int, np.integer)):
            s = str(int(v))
        elif not np.isfinite(v):
            return "n/a"
        elif self.unit == "%":
            s = f"{v:.1f}" if abs(v) >= 1 or v == 0 else f"{v:.2g}"
        elif abs(v) >= 100:
            s = f"{v:.0f}"
        else:
            s = f"{v:.3g}"
        if not self.unit:
            return s
        sep = "" if self.unit in ("%", "°") else " "
        return s + sep + self.unit

    def to_dict(self) -> dict[str, Any]:
        """Return the metric as a dict (value, unit, label, description)."""
        v = self.value
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        return dict(value=v, unit=self.unit, label=self.label,
                    description=self.description)


class QualityReport:
    """
    Data-quality report for an eyedata object.

    Created by :meth:`~pypillometry.EyeData.quality_report`. The
    report can be

    - shown as text (``print(report)``; labels are colored if the terminal
      supports it),
    - shown as HTML in a Jupyter notebook (just display the object),
    - converted to a dict (:meth:`to_dict`), e.g., to collect the reports
      of several datasets in a :class:`pandas.DataFrame`.

    Individual measures can be accessed like a dict:
    ``report["pupil"]["left"]["missing_pct"]`` is a :class:`QualityMetric`.

    Attributes
    ----------
    name : str
        name of the dataset
    class_name : str
        class of the dataset (e.g., "EyeData")
    sections : dict
        ``{section: {group: {metric_name: QualityMetric}}}``, where the group
        is usually the eye (e.g., "left")
    thresholds : dict
        thresholds used for the labels
    overall : str or None
        worst label of all measures ("good", "ok", "poor" or "bad")
    """

    def __init__(self, name: str, class_name: str, sections: dict, thresholds: dict):
        self.name = name
        self.class_name = class_name
        self.sections = sections
        self.thresholds = thresholds

    def __getitem__(self, section) -> dict[str, dict[str, QualityMetric]]:
        return self.sections[section]

    def __contains__(self, section) -> bool:
        return section in self.sections

    def keys(self) -> KeysView[str]:
        """Return the available sections."""
        return self.sections.keys()

    def metrics(self) -> Iterator[tuple[str, str, QualityMetric]]:
        """Iterate over all measures as ``(section, group, QualityMetric)``."""
        for section, groups in self.sections.items():
            for group, metrics in groups.items():
                for metric in metrics.values():
                    yield section, group, metric

    @property
    def overall(self) -> Optional[str]:
        """Worst label of all measures (None if no measure has a label)."""
        return _worst(m.label for _, _, m in self.metrics())

    def labels(self) -> dict[str, dict[str, str]]:
        """
        Return the worst label for each section and group.

        Returns
        -------
        dict
            ``{section: {group: label}}`` (sections without labels are left out)
        """
        res = {}
        for section, groups in self.sections.items():
            labs = {g: _worst(m.label for m in metrics.values())
                    for g, metrics in groups.items()}
            labs = {g: lab for g, lab in labs.items() if lab is not None}
            if labs:
                res[section] = labs
        return res

    def issues(self, min_label: str = "poor") -> list[tuple[str, str, QualityMetric]]:
        """
        Return the measures with a label of `min_label` or worse.

        Parameters
        ----------
        min_label : str
            one of "ok", "poor" or "bad" (default "poor")

        Returns
        -------
        list of tuple
            ``(section, group, QualityMetric)``, worst first
        """
        if min_label not in LABELS:
            raise ValueError(f"min_label must be one of {LABELS}")
        imin = LABELS.index(min_label)
        res = [(s, g, m) for s, g, m in self.metrics()
               if m.label is not None and LABELS.index(m.label) >= imin]
        return sorted(res, key=lambda x: -LABELS.index(x[2].label))

    def to_dict(self, flat: bool = False) -> dict[str, Any]:
        """
        Return the report as a dictionary.

        Parameters
        ----------
        flat : bool
            If False (default), return a nested dict
            ``{"name", "class", "overall", <section>: {<group>: {<metric>: {...}}}}``,
            where each metric is a dict with value, unit, label and description.
            If True, return a flat dict with keys like ``"pupil.left.missing_pct"``
            (the value) and ``"pupil.left.missing_pct.label"`` (the label);
            convenient for creating a :class:`pandas.DataFrame` from the
            reports of several datasets.

        Returns
        -------
        dict
        """
        if flat:
            res = {"name": self.name, "overall": self.overall}
            for section, group, m in self.metrics():
                key = f"{section}.{group}.{m.name}"
                res[key] = m.to_dict()["value"]
                if m.label is not None:
                    res[key + ".label"] = m.label
            return res
        res = {"name": self.name, "class": self.class_name, "overall": self.overall}
        for section, groups in self.sections.items():
            res[section] = {g: {name: m.to_dict() for name, m in metrics.items()}
                            for g, metrics in groups.items()}
        return res

    # ------------------------------------------------------------------
    # Text representation
    # ------------------------------------------------------------------
    def to_text(self, color: Optional[bool] = None, descriptions: bool = False,
                width: int = 80) -> str:
        """
        Return the report as a (multi-line) text.

        Parameters
        ----------
        color : bool or None
            color the labels with ANSI escape codes; if None (default),
            colors are used if the output supports it (terminal or
            Jupyter; disable by setting the environment variable
            ``NO_COLOR``)
        descriptions : bool
            if True, explain each measure (and its thresholds) below its row
        width : int
            maximum line width for the descriptions (default 80)

        Returns
        -------
        str
        """
        if color is None:
            color = _supports_color()

        def lab(label, width=0) -> str:
            return _ansi_label(label, width, color)

        overall = self.overall
        lines = [f"Quality report: {self.name} ({self.class_name})"]
        if overall is None:
            lines.append("Overall: n/a")
        elif color:
            lines.append("Overall: " + _ANSI_COLORS[overall] + overall.upper() + _ANSI_RESET)
        else:
            lines.append("Overall: " + overall.upper())

        for table in self._tables():
            lines.append("")
            cols = list(zip(*[row["cells"] for row in table["rows"]]))  # one per group
            name_w = max(len(row["title"]) for row in table["rows"]) + 2
            val_w = [max([len(g)] + [len(c.format_value()) for c in col if c])
                     for g, col in zip(table["groups"], cols)]
            has_label = [any(c and c.label for c in col) for col in cols]
            col_w = [w + (5 if hl else 0) for w, hl in zip(val_w, has_label)]
            header = table["title"].ljust(name_w + 2)
            if table["section"] != "info":
                header += "  ".join(g.rjust(vw).ljust(cw) for g, vw, cw
                                    in zip(table["groups"], val_w, col_w))
            lines.append(header.rstrip())
            for row in table["rows"]:
                line = "  " + row["title"].ljust(name_w)
                for c, vw, cw, hl in zip(row["cells"], val_w, col_w, has_label):
                    if c is None:
                        line += " " * cw
                    else:
                        line += c.format_value().rjust(vw) + (" " + lab(c.label, 4) if hl else "")
                    line += "  "
                lines.append(line.rstrip())
                if descriptions and row["description"]:
                    text = textwrap.wrap(row["description"], width=width - 4)
                    if row["thresholds"] is not None:
                        text.append("labels: " + _bounds_text(row["thresholds"], row["unit"]))
                    for t in text:
                        lines.append("    " + (_ANSI_DIM + t + _ANSI_RESET if color else t))

        issues = self.issues()
        if issues:
            lines.append("")
            lines.append("Issues:")
            for section, group, m in issues:
                lines.append(f"  {lab(m.label, 4)} {section}/{group}: {m.title} = "
                             f"{m.format_value()}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_text()

    def __repr__(self) -> str:
        return self.to_text()

    # ------------------------------------------------------------------
    # HTML representation
    # ------------------------------------------------------------------
    def _tables(self) -> list[dict[str, Any]]:
        """
        Return the sections as tables (shared by the text and HTML output).

        Each table is a dict with the section name, its title, the groups
        (columns, usually the eyes) and the rows (one per measure, with
        title, description and one cell per group: a QualityMetric or None).
        """
        tables = []
        for section, groups in self.sections.items():
            if not groups:
                continue
            group_names = list(groups)
            rows = []
            for name in dict.fromkeys(n for metrics in groups.values() for n in metrics):
                cells = [groups[g].get(name) for g in group_names]
                first = next(c for c in cells if c is not None)
                rows.append(dict(title=first.title, description=first.description,
                                 thresholds=first.thresholds, unit=first.unit,
                                 cells=cells))
            tables.append(dict(section=section, title=SECTION_TITLES.get(section, section),
                               groups=group_names, rows=rows))
        return tables

    def _html_context(self) -> dict[str, Any]:
        """Context for templates/quality_report.html."""
        return dict(report=self, tables=self._tables(), issues=self.issues())

    def _repr_html_(self) -> str:
        """Rich HTML representation for Jupyter notebooks."""
        return render("quality_report.html", **self._html_context())


# ----------------------------------------------------------------------
# Summary of several reports
# ----------------------------------------------------------------------
class QualityReports(dict):
    """
    Quality reports of several recordings (e.g., of a dataset).

    A dict ``key -> QualityReport``, made by
    :meth:`Dataset.quality_report <pypillometry.datasets.Dataset.quality_report>`
    (key: ``(subject, task)``, or the subject if the dataset has no tasks).
    It is shown as a summary table, one row per recording, with the overall
    label and the worst label of each section; the individual reports are
    its values (``reports["002"]``).

    Parameters
    ----------
    data : dict, optional
        key -> QualityReport
    headers : dict, optional
        key -> header shown above the report in :meth:`to_text` and
        :meth:`to_html` (default: the name of the row)
    tooltips : dict, optional
        key -> text shown when hovering over the row in :meth:`to_html`
    item : str, optional
        what a row is, in the summary table (default ``"recording"``)
    """

    def __init__(self, data=None, headers=None, tooltips=None, item: str = "recording"):
        super().__init__(data or {})
        self.item = item
        self.headers = dict(headers or {})
        self.tooltips = dict(tooltips or {})

    def _headers(self) -> list[str]:
        return [self.headers.get(k, n) for k, n in zip(self, self._names())]

    def _names(self) -> list[str]:
        return ["/".join(str(k) for k in key if k is not None)
                if isinstance(key, tuple) else str(key) for key in self]

    def to_pandas(self, long: bool = False) -> "pd.DataFrame":
        """
        All measures as a :class:`pandas.DataFrame`.

        Parameters
        ----------
        long : bool, optional
            If False (default), one row per recording, with columns as in
            :meth:`QualityReport.to_dict` with ``flat=True`` (e.g.,
            ``"pupil.left.missing_pct"`` and its label). If True, one row
            per measure and recording, with columns ``subject`` (and
            ``task``), ``section``, ``group`` (the eye, or ``"all"``),
            ``measure``, ``value``, ``unit`` and ``label``; e.g.
            ``df.query("section == 'calibration'")``.
        """
        import pandas as pd
        keys = list(self)
        tasks = bool(keys) and all(isinstance(k, tuple) for k in keys)
        if long:
            ids = ["subject", "task"] if tasks else ["subject"]
            rows = [(*(k if tasks else (k,)), section, group, m.name,
                     m.to_dict()["value"], m.unit, m.label)
                    for k, r in self.items() for section, group, m in r.metrics()]
            return pd.DataFrame(rows, columns=ids + ["section", "group", "measure",
                                                     "value", "unit", "label"])
        rows = [r.to_dict(flat=True) for r in self.values()]
        if tasks:
            index = pd.MultiIndex.from_tuples(keys, names=["subject", "task"])
        else:
            index = pd.Index(keys, name="subject")
        return pd.DataFrame(rows, index=index)

    def to_html(self, fname: str) -> None:
        """
        Write the reports to an HTML page: the summary table, linked to the
        individual reports below it (as ``pypilinfo --html``).
        """
        tooltips = [self.tooltips.get(k) for k in self] if self.tooltips else None
        page = _html_page(list(zip(self._headers(), self.values())),
                          names=self._names(), tooltips=tooltips, item=self.item)
        with open(fname, "w", encoding="utf-8") as f:
            f.write(page)

    def to_text(self, reports: bool = True, color: Optional[bool] = None,
                descriptions: bool = False) -> str:
        """
        The summary table (for more than one report) and the reports as text.

        Parameters
        ----------
        reports : bool
            also the individual reports, each below its header (default
            True); else only the summary table
        color, descriptions
            see :meth:`QualityReport.to_text`
        """
        if not self:
            return "QualityReports (no reports)"
        parts = []
        if len(self) > 1 or not reports:
            parts.append(_summary_text(self._names(), list(self.values()), color=color,
                                       item=self.item))
        if reports:
            parts += [f"{header}\n" + r.to_text(color=color, descriptions=descriptions)
                      for header, r in zip(self._headers(), self.values())]
        return "\n\n".join(parts)

    def __repr__(self) -> str:
        return self.to_text(reports=False)

    def _repr_html_(self) -> str:
        from .templates import render
        if not self:
            return "<p>QualityReports (no reports)</p>"
        reports = list(self.values())
        sections, rows = _summary_rows(reports)
        for name, row in zip(self._names(), rows):
            row.update(name=name, anchor=None, tooltip=None,
                       labels=[row["overall"]] + [row["sections"][s] for s in sections])
        return render("quality_summary.html", rows=rows, item=self.item,
                      sections=[SECTION_TITLES[s] for s in sections])


def _summary_rows(reports) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Return the columns and rows of a summary table for several reports.

    Each row has the duration, the overall label, the worst label of each
    section and the number of issues (measures labeled poor or bad).
    """
    sections = [s for s in SECTION_TITLES if s != "info"
                and any(s in r.labels() for r in reports)]
    rows = []
    for r in reports:
        labels = r.labels()
        try:
            duration = r["info"]["all"]["duration"].format_value()
        except KeyError:
            duration = "n/a"
        rows.append(dict(duration=duration, overall=r.overall,
                         sections={s: _worst(labels.get(s, {}).values()) for s in sections},
                         issues=len(r.issues())))
    return sections, rows


def _summary_text(names, reports, color: Optional[bool] = None, item: str = "file") -> str:
    """Summary table of several reports as text (one row per report; `item`:
    what a row is, e.g. "file" or "recording")."""
    if color is None:
        color = _supports_color()
    sections, rows = _summary_rows(reports)
    titles = ["Duration", "Overall"] + [SECTION_TITLES[s] for s in sections] + ["Issues"]
    name_w = max(len(n) for n in list(names) + [item.capitalize()])
    dur_w = max(len(r["duration"]) for r in rows + [dict(duration="duration")])
    widths = [dur_w] + [max(len(t), 4) for t in titles[1:]]
    lines = [f"Summary of {len(reports)} {item}s",
             "  ".join([item.capitalize().ljust(name_w)] + [t.ljust(w) for t, w in zip(titles, widths)]).rstrip()]
    for name, row in zip(names, rows):
        labs = [row["overall"]] + [row["sections"][s] for s in sections]
        cells = [name.ljust(name_w), row["duration"].rjust(dur_w)]
        cells += [_ansi_label(lab, w, color) if lab else "-".ljust(w)
                  for lab, w in zip(labs, widths[1:-1])]
        cells.append(str(row["issues"]).rjust(widths[-1]))
        lines.append("  ".join(cells).rstrip())
    return "\n".join(lines)


def _html_page(entries, names=None, tooltips=None, item: str = "file") -> str:
    """
    Return a full HTML page with several quality reports.

    Parameters
    ----------
    entries : list of (header, QualityReport)
        the reports, each shown below its header
    names, tooltips : list of str, optional
        names (and hover texts) of the reports in the summary table, which is
        shown (and linked to the reports) if there is more than one report;
        default: the headers
    """
    multi = len(entries) > 1
    names = names or [h for h, _ in entries]
    page_entries = [dict(header=header, anchor=f"report-{i}" if multi else None,
                         **report._html_context())
                    for i, (header, report) in enumerate(entries)]
    context = dict(entries=page_entries, rows=None,
                   title="Quality report" if multi else f"Quality report: {names[0]}")
    if multi:
        reports = [r for _, r in entries]
        sections, rows = _summary_rows(reports)
        for i, row in enumerate(rows):
            row.update(name=names[i], anchor=f"report-{i}",
                       tooltip=tooltips[i] if tooltips else None,
                       labels=[row["overall"]] + [row["sections"][s] for s in sections])
        context.update(rows=rows, sections=[SECTION_TITLES[s] for s in sections],
                       item=item)
    return render("quality_page.html", **context)


# ----------------------------------------------------------------------
# Computation
# ----------------------------------------------------------------------
def _merge_thresholds(thresholds: Optional[dict]) -> dict[str, Optional[tuple]]:
    """Merge user thresholds into the defaults (and check them)."""
    res = dict(DEFAULT_QUALITY_THRESHOLDS)
    for key, bounds in (thresholds or {}).items():
        if key not in res:
            raise ValueError(f"Unknown quality measure '{key}'. "
                             f"Available: {', '.join(res)}")
        if bounds is not None:
            try:
                bounds = tuple(float(b) for b in bounds)
            except (TypeError, ValueError):
                raise ValueError(f"Thresholds for '{key}' must be 3 numbers (good, ok, poor) "
                                 f"or None, got {bounds!r}") from None
            if len(bounds) != 3:
                raise ValueError(f"Thresholds for '{key}' must have 3 values "
                                 f"(good, ok, poor), got {bounds}")
            if not (bounds[0] <= bounds[1] <= bounds[2] or bounds[0] >= bounds[1] >= bounds[2]):
                raise ValueError(f"Thresholds for '{key}' must be monotonic, got {bounds}")
        res[key] = bounds
    return res


def _run_lengths(mask: np.ndarray) -> np.ndarray:
    """Lengths of consecutive runs of True in a boolean array."""
    if mask.size == 0 or not mask.any():
        return np.array([], dtype=int)
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def _diff_noise(v: np.ndarray) -> float:
    """
    Robust estimate of the SD of high-frequency noise in `v`.

    Uses the median absolute deviation of sample-to-sample differences, which
    is insensitive to the (slow) signal, to blinks and to other jumps. For
    strongly quantized data (MAD of 0), a trimmed SD is used instead.
    """
    d = np.diff(v)
    d = d[np.isfinite(d)]
    if d.size < 10:
        return np.nan
    sd = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    if sd == 0:
        lo, hi = np.percentile(d, [5, 95])
        sd = np.std(d[(d >= lo) & (d <= hi)]) / np.sqrt(2)
    return float(sd)


def _jumps(v: np.ndarray, missing: np.ndarray, size: float, margin: int) -> int:
    """
    Number of jumps in `v`: runs of sample-to-sample changes larger than
    `size` between valid samples. Changes within `margin` samples of missing
    data are ignored.
    """
    if v.size < 2 or not np.isfinite(size):
        return 0
    near = missing.astype(bool)
    if margin > 0 and near.any():
        near = np.convolve(near, np.ones(2 * margin + 1), mode="same") > 0
    big = np.abs(np.diff(v)) > size
    big &= ~(near[:-1] | near[1:])
    return len(_run_lengths(big))


def _pct(n, total) -> float:
    return 100.0 * n / total if total > 0 else np.nan


class _Builder:
    """Collects the metrics for the report."""

    def __init__(self, thresholds):
        self.thresholds = thresholds
        self.sections = {}

    def add(self, section, group, name, title, value, unit="", description="") -> None:
        bounds = self.thresholds.get(f"{section}.{name}")
        m = QualityMetric(name=name, title=title, value=value, unit=unit,
                          label=_label(value, bounds), description=description,
                          thresholds=bounds)
        self.sections.setdefault(section, {}).setdefault(group, {})[name] = m


def _degrees(setup, x, y):
    """Convert gaze in pixels to degrees, or return None if not possible."""
    if setup is None:
        return None
    try:
        if not (setup.has_screen_info() and setup.has_eye_distance()):
            return None
        return setup.pixels_to_degrees(x, y)
    except Exception:
        return None


def _compute_quality_report(obj, thresholds: Optional[dict] = None, eyes=[],
                            policy="default") -> QualityReport:
    """
    Compute a :class:`QualityReport` for an eyedata object.

    See :meth:`~pypillometry.EyeData.quality_report`.
    """
    thresholds = _merge_thresholds(thresholds)
    b = _Builder(thresholds)
    n_total = len(obj)
    fs = float(obj.fs)
    # only the included samples count (excluded periods, e.g., breaks, are
    # left out): rates and percentages are over the included time, and
    # excluded samples are NaN so that dropouts end and sample-to-sample
    # differences stop at their boundaries
    excluded = obj._excluded_mask()
    inc = ~excluded
    n = int(inc.sum())
    dur_min = n / fs / 60.0

    def included(v) -> np.ndarray:
        return np.where(inc, v, np.nan)

    raw = {k: included(v) for k, v in obj.data.data.items()}
    masks = {k: obj.data.get_policy_mask(k, policy) & inc for k in obj.data.keys()}

    # the requested eyes (None or []: all); unknown eyes raise a KeyError
    eyes = list(dict.fromkeys(eye for eye, _ in obj.data.select(eyes))) if eyes else []
    pupil_eyes = obj.data.get_available_eyes("pupil")
    gaze_eyes = [e for e in obj.data.get_available_eyes("x") if f"{e}_y" in raw]
    if eyes:
        pupil_eyes = [e for e in pupil_eyes if e in eyes]
        gaze_eyes = [e for e in gaze_eyes if e in eyes]

    # --- recording info -------------------------------------------------
    b.add("info", "all", "duration", "duration", n_total / fs / 60.0, "min",
          "length of the recording")
    if excluded.any():
        b.add("info", "all", "included_duration", "included", dur_min, "min",
              "length of the recording without the excluded periods (e.g., breaks); "
              "all other measures refer to this part")
    b.add("info", "all", "sampling_rate", "sampling rate", fs, "Hz",
          "number of samples per second")
    b.add("info", "all", "n_samples", "samples", int(n_total),
          description="number of samples in the recording")
    b.add("info", "all", "n_events", "events", int(obj.nevents()),
          description="number of events (e.g., triggers) in the recording")
    if n_total > 1:
        gaps = int(np.sum(np.diff(obj.tx) > 1.5 * 1000.0 / fs))
        b.add("info", "all", "time_gaps", "time gaps", gaps, "",
              "number of gaps in the time vector, where the eye tracker stored no "
              "samples (filled with missing data when the data were read)")

    def dropouts(section, eye, missing) -> None:
        # `missing` is False in excluded periods, so dropouts end there
        runs = _run_lengths(missing)
        b.add(section, eye, "dropout_rate", "dropouts",
              len(runs) / dur_min if dur_min > 0 else np.nan, "/min",
              "number of periods with missing data per minute (including blinks; "
              "many short dropouts indicate unstable tracking)")
        b.add(section, eye, "longest_dropout", "longest dropout",
              runs.max() / fs if runs.size else 0.0, "s",
              "duration of the longest period with missing data (long periods "
              "cannot be interpolated)")

    # --- pupil ----------------------------------------------------------
    for eye in pupil_eyes:
        v = raw[f"{eye}_pupil"]
        missing = ~np.isfinite(v) & inc
        b.add("pupil", eye, "missing_pct", "missing data", _pct(missing.sum(), n), "%",
              "percentage of samples without valid pupil data (e.g., blinks, "
              "lost tracking)")
        dropouts("pupil", eye, missing)
        sd = _diff_noise(v)
        med = np.nanmedian(v) if np.isfinite(v).any() else np.nan
        rel = 100 * sd / abs(med) if np.isfinite(sd) and np.isfinite(med) and med != 0 else np.nan
        b.add("pupil", eye, "noise", "noise", rel, "%",
              "high-frequency noise in percent of the median pupil size, estimated "
              "robustly from sample-to-sample differences (insensitive to blinks "
              "and slow pupil changes)")
        b.add("pupil", eye, "noise_sd", "noise (SD)", sd, "",
              "high-frequency noise (SD) in the units of the pupil data")
        margin = int(round(JUMP_DROPOUT_MARGIN_MS / 1000 * fs))
        n_jumps = _jumps(v, missing, JUMP_PCT / 100 * abs(med), margin)
        b.add("pupil", eye, "jump_rate", "jumps",
              n_jumps / dur_min if dur_min > 0 else np.nan, "/min",
              f"number of changes larger than {JUMP_PCT}% of the median pupil size "
              f"from one sample to the next, per minute (ignoring "
              f"{JUMP_DROPOUT_MARGIN_MS} ms around missing data); indicates "
              "artifacts, e.g., during saccades")

    # --- gaze -----------------------------------------------------------
    setup = getattr(obj, "experimental_setup", None)
    for eye in gaze_eyes:
        x, y = raw[f"{eye}_x"], raw[f"{eye}_y"]
        missing = ~(np.isfinite(x) & np.isfinite(y)) & inc
        b.add("gaze", eye, "missing_pct", "missing data", _pct(missing.sum(), n), "%",
              "percentage of samples without valid gaze data (x or y missing)")
        if eye not in pupil_eyes:
            dropouts("gaze", eye, missing)
        valid = ~missing & inc
        if setup is not None and setup.screen_resolution is not None and valid.any():
            w, h = setup.screen_resolution
            off = valid & ((x < 0) | (x > w) | (y < 0) | (y > h))
            b.add("gaze", eye, "offscreen_pct", "off-screen", _pct(off.sum(), valid.sum()),
                  "%", "percentage of valid gaze samples outside the screen (looking away "
                  "or poor calibration)")
        deg = _degrees(setup, x, y)
        if deg is not None:
            s2s = np.hypot(np.diff(deg[0]), np.diff(deg[1]))
            s2s = s2s[np.isfinite(s2s)]
            b.add("gaze", eye, "precision_deg", "precision",
                  float(np.median(s2s)) if s2s.size else np.nan, "deg",
                  "precision of the gaze: median distance between consecutive "
                  "samples in degrees of visual angle (lower is better)")
        else:
            obj._require_gaze_pixels("the precision of the gaze in pixels")
            s2s = np.hypot(np.diff(x), np.diff(y))
            s2s = s2s[np.isfinite(s2s)]
            b.add("gaze", eye, "precision_px", "precision",
                  float(np.median(s2s)) if s2s.size else np.nan, "px",
                  "precision of the gaze: median distance between consecutive "
                  "samples in pixels (set screen size and eye distance in the "
                  "experimental setup to get degrees and a label)")

    # --- binocular ------------------------------------------------------
    if "left" in pupil_eyes and "right" in pupil_eyes:
        lp, rp = raw["left_pupil"], raw["right_pupil"]
        both = np.isfinite(lp) & np.isfinite(rp)
        r = np.nan
        if both.sum() > 10 and np.std(lp[both]) > 0 and np.std(rp[both]) > 0:
            r = float(np.corrcoef(lp[both], rp[both])[0, 1])
        b.add("binocular", "left/right", "pupil_correlation", "pupil correlation", r, "",
              "correlation of left and right pupil size (samples valid in both "
              "eyes); the pupils of both eyes should move together")
    if "left" in gaze_eyes and "right" in gaze_eyes:
        lx, ly, rx, ry = raw["left_x"], raw["left_y"], raw["right_x"], raw["right_y"]
        ldeg, rdeg = _degrees(setup, lx, ly), _degrees(setup, rx, ry)
        if ldeg is not None and rdeg is not None:
            dist = np.hypot(ldeg[0] - rdeg[0], ldeg[1] - rdeg[1])
            name, unit = "gaze_disparity_deg", "deg"
        else:
            obj._require_gaze_pixels("the gaze disparity in pixels")
            dist = np.hypot(lx - rx, ly - ry)
            name, unit = "gaze_disparity_px", "px"
        dist = dist[np.isfinite(dist)]
        b.add("binocular", "left/right", name, "gaze disparity",
              float(np.median(dist)) if dist.size else np.nan, unit,
              "median distance between the gaze positions of the left and right "
              "eye; large values indicate calibration problems for one eye")

    # --- blinks (only if blink detection was run) ------------------------
    from .intervals import Intervals
    blinks_mask = {}
    for eye in list(dict.fromkeys(pupil_eyes + gaze_eyes)):
        var = "pupil" if eye in pupil_eyes else "x"
        partial = "partial_blink" in obj.data.layer_names and var == "pupil"
        if "blink" not in obj.data.layer_names and not partial:  # no blink detection
            continue
        bl = obj.get_blinks(eye, var, units="samples")[f"{eye}_{var}"]
        blinks_mask[eye] = bl.to_mask(obj).astype(bool) & inc
        # the blinks in the included time (as the rate and time share)
        bl = Intervals.from_mask(blinks_mask[eye])
        dur_ms = np.array([(e - s) for s, e in bl.intervals], dtype=float) / fs * 1000
        b.add("blinks", eye, "n", "number", int(len(bl)), "", "number of detected blinks")
        b.add("blinks", eye, "rate", "blink rate",
              len(bl) / dur_min if dur_min > 0 else np.nan, "/min",
              "number of detected blinks per minute (median across people about 10 "
              "during screen tasks and 13 at rest; varies a lot between people)")
        b.add("blinks", eye, "mean_duration", "mean duration",
              float(dur_ms.mean()) if dur_ms.size else np.nan, "ms",
              "mean duration of the detected blinks")
        b.add("blinks", eye, "time_pct", "time in blinks", _pct(blinks_mask[eye].sum(), n),
              "%", "percentage of the recording covered by blinks (and the samples "
              "around them that were removed)")
        b.add("blinks", eye, "n_long", f"long (>{LONG_BLINK_MS} ms)",
              int(np.sum(dur_ms > LONG_BLINK_MS)), "",
              f"number of blinks longer than {LONG_BLINK_MS} ms (may be eye "
              "closures or tracking losses rather than blinks)")
        if partial:
            pmask = obj.data.get_layer(f"{eye}_pupil", "partial_blink") & inc
            n_partial = len(Intervals.from_mask(pmask))
            b.add("blinks", eye, "n_partial", "partial blinks", n_partial, "",
                  "number of partial blinks (a fast fall and rise of the pupil without "
                  "missing samples, see d.pupil.blinks_detect_partial)")
            b.add("blinks", eye, "partial_time_pct", "time in partial blinks",
                  _pct(pmask.sum(), n), "%",
                  "percentage of the recording covered by partial blinks")

    # --- artifacts (only if data was masked/interpolated) ---------------
    # percentages of the layers per channel (of the included samples), as
    # in d.layer_stats()
    stats = obj.layer_stats(policy=policy)

    def channel_pct(key, name) -> float:
        """Percentage of `key` in layer `name` (0 if the layer is not set there)."""
        if n == 0:
            return np.nan
        return stats.get(key, {}).get(name, {}).get("percent", 0.0)

    def layer(keys, name) -> np.ndarray:
        """Included samples where layer `name` is set for one of `keys`."""
        return np.logical_or.reduce([obj.data.get_layer(k, name) for k in keys]) & inc

    def missing(keys) -> np.ndarray:
        """Included samples that are NaN in one of `keys`."""
        return np.logical_or.reduce([~np.isfinite(raw[k]) for k in keys]) & inc

    for eye in list(dict.fromkeys(pupil_eyes + gaze_eyes)):
        metrics = []
        processed = eye in blinks_mask
        eye_keys = [k for k in (f"{eye}_pupil", f"{eye}_x", f"{eye}_y") if k in raw]
        if eye in pupil_eyes:
            keys = [f"{eye}_pupil"]
            m = masks[keys[0]]
            nan = missing(keys)
            processed |= bool(np.any(m != nan))
            metrics.append(("pupil_masked_pct", "pupil masked", _pct(m.sum(), n),
                            "percentage of masked pupil samples (missing data, blinks and "
                            "other artifacts; interpolated samples only with the 'strict' "
                            "mask policy)"))
            if "interpolated" in obj.data.layer_names:
                processed = True
                metrics.append(("interpolated_pct", "interpolated",
                                channel_pct(f"{eye}_pupil", "interpolated"),
                                "percentage of pupil samples that were interpolated (e.g., blinks)"))
        if eye in gaze_eyes:
            gkeys = [f"{eye}_x", f"{eye}_y"]
            gm = masks[gkeys[0]] | masks[gkeys[1]]
            gnan = missing(gkeys)
            processed |= bool(np.any(gm != gnan))
            metrics.append(("gaze_masked_pct", "gaze masked", _pct(gm.sum(), n),
                            "percentage of masked gaze samples (missing data, blinks and other "
                            "artifacts; interpolated samples only with the 'strict' mask "
                            "policy)"))
            if eye not in pupil_eyes:
                keys, m, nan = gkeys, gm, gnan
        if eye in pupil_eyes and "transient" in obj.data.layer_names:
            processed = True
            metrics.append(("transient_pct", "masked transients",
                            channel_pct(f"{eye}_pupil", "transient"),
                            "percentage of pupil samples masked as transients (fast "
                            "changes that are artifacts, see d.pupil.mask_transients)"))
        if eye in pupil_eyes and "comb" in obj.data.layer_names:
            processed = True
            metrics.append(("comb_pct", "masked comb artifacts",
                            channel_pct(f"{eye}_pupil", "comb"),
                            "percentage of pupil samples masked as comb artifacts (short "
                            "drops that come back up within a few ms, see "
                            "d.pupil.mask_comb)"))
        if eye in pupil_eyes and "island" in obj.data.layer_names:
            processed = True
            metrics.append(("island_pct", "masked islands",
                            channel_pct(f"{eye}_pupil", "island"),
                            "percentage of pupil samples masked as islands (short "
                            "stretches of data between masked ones, see d.mask_islands)"))
        # masked time split by layer (any variable of the eye)
        for name, title, desc in (
                ("offscreen", "masked off-screen", "gaze off the screen "
                 "(see d.gaze.mask_offscreen)"),
                ("divergence", "masked divergence", "gaze positions of the eyes too far "
                 "apart (see d.gaze.mask_divergences)"),
                ("user", "masked by the user", "masked with mask_intervals or by "
                 "assigning a masked array")):
            if name in obj.data.layer_names:
                processed = True
                # off-screen and divergence are set on x and y together; the
                # user layer can differ between the channels of an eye
                value = channel_pct(f"{eye}_x", name) if name != "user" and eye in gaze_eyes \
                    else _pct(layer(eye_keys, name).sum(), n)
                metrics.append((f"{name}_pct", title, value,
                                f"percentage of samples masked because of {desc}"))
        # layers of your own (e.g., from d.mask_signal)
        from .eyedata.eyedatadict import STANDARD_LAYERS
        for name in obj.data.layer_names:
            if name in STANDARD_LAYERS or name.startswith("_"):
                continue
            processed = True
            metrics.append((f"{name}_pct", f"masked: {name}",
                            _pct(layer(eye_keys, name).sum(), n),
                            f"percentage of samples masked in layer '{name}' (any "
                            "variable of the eye; e.g., from d.mask_signal)"))
        if not processed:
            continue
        for name, title, value, desc in metrics:
            b.add("artifacts", eye, name, title, value, "%", desc)
        other = (m & ~nan & ~layer(keys, "blink") & ~layer(keys, "partial_blink")
                 & ~layer(keys, "interpolated"))
        b.add("artifacts", eye, "other_pct", "other artifacts", _pct(other.sum(), n), "%",
              "percentage of samples masked for other reasons than missing data, blinks "
              "(also partial ones) or interpolation (e.g., off-screen gaze, eye "
              "divergence, user masks, "
              "layers of your own)")

    # --- calibration ----------------------------------------------------
    calibration = getattr(obj, "calibration", None)
    if calibration:
        for eye, cal in calibration.items():
            if eyes and eye not in eyes:
                continue
            try:
                stats = cal.get_stats()
            except Exception:
                continue
            b.add("calibration", eye, "model", "model", str(cal.model),
                  description="calibration model (e.g., HV9: 9 points)")
            b.add("calibration", eye, "n_points", "points", int(stats["n"]),
                  description="number of validation points")
            b.add("calibration", eye, "mean_error", "mean error", stats["mean"], "deg",
                  "mean validation error in degrees of visual angle: distance between "
                  "target and measured gaze")
            b.add("calibration", eye, "max_error", "max error", stats["max"], "deg",
                  "largest validation error of all points in degrees of visual angle")

    return QualityReport(name=obj.name, class_name=type(obj).__name__,
                         sections=b.sections, thresholds=thresholds)
