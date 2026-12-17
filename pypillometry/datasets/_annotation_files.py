"""
The tables with the annotations of a dataset (regions and reference lines):
reading and writing them, and the clock of the times in them.
"""

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

    from ..eyedata import EyeData

ANNOTATIONS_FILE = "annotations.csv"
LINES_FILE = "reference_lines.csv"


def _to_recording(d: "EyeData", periods) -> list[tuple[float, float]]:
    """Periods (ms) on the clock of `d` -> recording time."""
    zero = d.params.get("time_zero", 0.0)
    return [(a + zero, b + zero) for a, b in d._periods_to_original_time(periods)]


def _from_recording(d: "EyeData", periods) -> list[tuple[float, float]]:
    """Periods (ms) in recording time -> clock of `d` (parts in removed
    gaps are dropped)."""
    zero = d.params.get("time_zero", 0.0)
    return d._periods_from_original_time([(a - zero, b - zero) for a, b in periods])


def _read_table(fname: str, columns: list[str]) -> "pd.DataFrame":
    """The table `fname` (empty if there is no file): all columns are text
    (``""`` where the file does not have them) but ``start`` and ``end``."""
    import pandas as pd
    if not os.path.exists(fname):
        return pd.DataFrame({c: pd.Series(dtype=float if c in ("start", "end") else str)
                             for c in columns})
    df = pd.read_csv(fname, dtype=str, keep_default_na=False)
    for col in columns:     # e.g., written before there were labels or notes
        if col not in df:
            df[col] = ""
    df[["start", "end"]] = df[["start", "end"]].astype(float)
    return df[columns]


def _write_table(fname: str, df: "pd.DataFrame", columns: list[str], by: list[str]) -> None:
    """Write the table, sorted by the columns `by`."""
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    df = df.sort_values(by, kind="stable")
    df[columns].to_csv(fname + ".part", index=False)    # no half-written file
    os.replace(fname + ".part", fname)
