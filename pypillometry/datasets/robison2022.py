"""
Robison & Brewer (2022): pupil size of ~260 participants in three tasks.

Raw GazePoint GP3 recordings (60 Hz) of a pre-experimental baseline, a
psychomotor vigilance task and a colour change detection task, plus
demographics, behaviour (trial-level and per subject) and the authors'
aggregated pupil measures; all on OSF (https://osf.io/db8qh/).
"""

from ..eyedata import EyeData
from ._base import OpenDataset

_TAB = {"sep": "\t"}


def _behav(path, description, **kwargs):
    return {"path": f"Data/Behavioral data/{path}", "description": description,
            "read": _TAB, **kwargs}


def _eye(path, description):
    return {"path": f"Data/Eye data/{path}", "description": description, "read": _TAB}


class RobisonBrewer2022(OpenDataset):
    """Robison & Brewer (2022): pupil size of ~260 participants in three tasks.

    Undergraduate students did a 3-minute baseline (fixation on a grey
    screen, ``pxb``), a 20-minute psychomotor vigilance task (``pvt``) and a
    colour change detection task (``cd``), among other tasks (working
    memory capacity, attention control, fluid intelligence) whose scores
    are in the tables. Pupil size of both eyes was recorded with a GazePoint
    GP3 at 60 Hz. The raw recordings, demographics, behaviour and the
    authors' aggregated pupil measures are on OSF (https://osf.io/db8qh/).

    Recordings are read with :meth:`~pypillometry.EyeData.from_gazepoint`:

    - pupil diameter of both eyes in mm; samples without a valid pupil
      (e.g., blinks) are NaN (masked)
    - no gaze: its quality is poor and the screen geometry is unknown
    - the camera measurements in ``d.aux`` for each eye (e.g.,
      ``left_camx``, ``left_camy``, ``left_pupilpx``, ``left_distance``)
    - events: every change of the label sent by the task, without the
      prefix ``"VAR "`` (e.g., ``"TRIAL 3"``, ``"CURRENTOBJECT FIXATION"``)

    The behaviour of each trial of the PVT and change detection task is in
    ``trials("pvt")`` and ``trials("cd")``; it is not merged into the
    events.

    Robison, M. K., & Brewer, G. A. (2022). Individual differences in
    working memory capacity, attention control, fluid intelligence, and
    pupillary measures of arousal. *Journal of Experimental Psychology:
    Learning, Memory, and Cognition*, 48(9), 1296-1310.
    https://doi.org/10.1037/xlm0001125

    Parameters
    ----------
    cache_dir : str, optional
        directory for the downloaded files (see
        :class:`~pypillometry.datasets.OpenDataset`)

    Examples
    --------
    >>> import pypillometry as pp
    >>> ds = pp.datasets.RobisonBrewer2022()
    >>> list(ds.tasks)
    ['pxb', 'pvt', 'cd']
    >>> d = ds.load("1727", "pvt")  # doctest: +SKIP
    >>> d = d | ds.preprocessing()  # doctest: +SKIP
    """

    name = "robison2022"
    title = "Working memory, attention control and pupillary arousal"
    description = ("Pupil size of both eyes of ~260 participants in a baseline, "
                   "a psychomotor vigilance and a change detection task, with "
                   "demographics, behaviour and cognitive ability scores.")
    citation = ("Robison, M. K., & Brewer, G. A. (2022). Individual differences "
                "in working memory capacity, attention control, fluid "
                "intelligence, and pupillary measures of arousal. Journal of "
                "Experimental Psychology: Learning, Memory, and Cognition, "
                "48(9), 1296-1310.")
    doi = "10.1037/xlm0001125"
    url = "https://osf.io/db8qh/"
    license = "not specified"
    tracker = "GazePoint GP3, 60 Hz"
    sampling_rate = 60.
    tasks = {
        "pxb": "pre-experimental baseline (3 min fixation on a grey screen)",
        "pvt": "psychomotor vigilance task",
        "cd": "colour change detection",
    }
    recording_pattern = (r"Data/Eye data/(?P<task>pxb|pvt|cd)/raw/"
                         r"(?P=task)(?:_eye)?_(?P<subject>\d+)\.tsv")
    tables = {
        "demographics": {"path": "Data/demographics.txt",
                         "description": "age, gender, height, medication, comments",
                         "read": _TAB, "subject_column": "Subject"},
        "pvt_trials": _behav("pvt/pvt_merge.txt",
                             "PVT: reaction time, wait time and thought probe of each trial"),
        "cd_trials": _behav("change detection/cd_merge.txt",
                            "change detection: set size, response, accuracy, RT of each trial"),
        "pvt": _behav("pvt/pvt_subject.txt", "PVT scores per subject"),
        "cd": _behav("cd_subject.txt", "change detection capacity (k) per subject"),
        "sart": _behav("sart_subject.txt", "SART scores per subject"),
        "antisaccade": _behav("antisaccade_subject.txt", "antisaccade accuracy"),
        "ospan": _behav("ospan/ospan.txt", "operation span"),
        "rspan": _behav("rspan/rspan.txt", "reading span"),
        "symspan": _behav("symspan/symspan.txt", "symmetry span"),
        "raven": _behav("raven.txt", "Raven's matrices"),
        "numberseries": _behav("numberseries.txt", "number series"),
        "lettersets": _behav("lettersets.txt", "letter sets"),
        "pxb_pupil": _eye("pxb/pxb_subject.tsv",
                          "baseline pupil size per subject (aggregated by the authors)"),
        "pvt_pupil": _eye("pvt/pretrial/aggregated/pvt_pretrial_agg.tsv",
                          "pretrial pupil size in the PVT (aggregated by the authors)"),
        "cd_pupil": _eye("cd/pretrial/aggregated/cd_pretrial_subject.tsv",
                         "pretrial pupil size in change detection (aggregated by the authors)"),
        "sart_pupil": _eye("sart/pretrial/aggregated/sart_pretrial_subject.tsv",
                           "pretrial pupil size in the SART (aggregated by the authors)"),
    }
    participants_table = "demographics"
    trials_tables = {"pvt": "pvt_trials", "cd": "cd_trials"}

    def _read(self, fname, subject, task):
        return EyeData.from_gazepoint(fname, gaze=False, label_prefix="VAR ")

    def preprocessing(self, task=None):
        """Suggested preprocessing: mask bad samples, interpolate blinks.

        1. mask samples where the eye is too close or too far from the
           tracker (``distance`` outside 450-750 mm, with 50 ms margin)
        2. mask outliers of the pupil position in the camera image
           (``camx``, robust z-score beyond 5)
        3. detect blinks, merge close ones and interpolate them

        This is a starting point; check the result (e.g., with
        :func:`~pypillometry.view`) and adapt the steps to your analysis.

        Parameters
        ----------
        task : str, optional
            not used (the same for all tasks)

        Returns
        -------
        Pipeline
            apply with ``d | pipeline``
        """
        from .. import mask_signal, pupil
        return (mask_signal("distance", lower=450, upper=750, margin=50)
                | mask_signal("camx", method="mad", lower=-5, upper=5)
                | pupil.blinks_detect()
                | pupil.blinks_merge_close()
                | pupil.blinks_interpolate())
