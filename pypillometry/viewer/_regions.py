"""Regions selected in the viewer (no vispy or Qt needed)."""

from dataclasses import dataclass


@dataclass(eq=False)
class Region:
    """A region selected in the viewer, or one stored before.

    Parameters
    ----------
    spans : list of (start, end)
        the region: one span, or the parts of a stored one that is split by
        a removed gap
    note : str
        text of the user
    plots : tuple of str
        the plots it was selected in (empty: shown in all plots)
    stored : bool
        stored before the viewer was opened: not returned as a selection;
        the caller reads the changes of `note` and `deleted`
    locked : bool
        the note cannot be changed, and it cannot be deleted
    deleted : bool
        deleted by the user
    """
    spans: list[tuple[float, float]]
    note: str = ""
    plots: tuple[str, ...] = ()
    stored: bool = False
    locked: bool = False
    deleted: bool = False

    def shown_in(self, plot: str, plots) -> bool:
        """Whether it is shown in `plot`, one of the `plots` of the viewer:
        in its plots, or in all if none of them is there."""
        return plot in self.plots or not set(self.plots) & set(plots)

    def distance(self, x: float) -> float:
        """Distance of `x` from the region (0 within)."""
        return min(max(a - x, x - b, 0.) for a, b in self.spans)
