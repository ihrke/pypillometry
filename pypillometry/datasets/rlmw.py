"""
RLMW: reinforcement learning and mind wandering (EyeLink, 500 Hz).

Binocular gaze and pupil of 50 participants in a reinforcement learning task
with mind-wandering probes, with the behaviour of each trial and two
questionnaires; on OSF (https://osf.io/ca95r/).
"""

from typing import TYPE_CHECKING

import numpy as np

from ._base import Dataset

if TYPE_CHECKING:
    from ..eyedata import EyeData

# notes on the data quality of each subject (from preprocessing by hand)
QUALITY_NOTES = {
    "001": "good",
    "002": "good but many blinks",
    "003": "ok, but some segments with many blinks (min 8, 12, ...)",
    "004": "ok, beginning is crap, many 'double blinks', a few 'dip blinks' which "
           "don't go all the way to zero but filter is ok",
    "005": "ok, some pretty long blinks and some dips but recovery mostly ok",
    "006": "ok, near ideal in the beginning, more blinks later",
    "007": "ok",
    "008": "ok but problems around 8.7-14 mins",
    "009": "ok, many multi-blinks but good recovery",
    "010": "ok, very slow opening of eye, difficult to correct - used rather large margin",
    "011": "very nice and regular blinking",
    "012": "ok, there are some weird 'spikes' upwards in the data, saccades? filter seems ok",
    "013": "ok",
    "014": "nice and regular",
    "015": "ok but not great, especially later parts",
    "016": "ok but not great",
    "017": "ok",
    "018": "consider exclusion, another one with slow opening of eye, used large "
           "margin, lots of missings",
    "019": "amazing, almost no blinks. Some spikes but filtered out ok",
    "020": "ok",
    "021": "ok, somewhat more messy during second half",
    "022": "ok",
    "023": "ok",
    "024": "ok but not great, some double-blinks",
    "025": "ok",
    "026": "ok",
    "027": "ok but data quality in last part is getting worse",
    "028": "ok",
    "029": "consider exclusion, pretty bad",
    "030": "ok",
    "031": "ok but not great",
    "032": "consider exclusion, but not super bad",
    "033": "ok",
    "034": "ok",
    "035": "ok but not great",
    "036": "ok; very many but very short blinks... signal looks ok, though",
    "037": "ok",
    "038": "ok",
    "039": "exclude: ok quality but saccades are super prominent in this subject",
    "040": "ok",
    "041": "ok",
    "042": "ok",
    "043": "ok, many blinks but ok recovery",
    "044": "exclude: not great qual and saccades are prominent",
    "045": "ok",
    "046": "ok; qual not great but preproc seems to deal with it",
    "047": "exclude: getting a lot worse at the end",
    "048": "ok, slow opening of eye, used large margin, but signal looks ok",
    "049": "exclude: huge saccades",
    "050": "ok",
}


def _read_rlmw_asc(fname_samples, fname_events, name, keep_orig=True) -> "EyeData":
    """EyeData from the samples and events ASC files of the "rlmw" task.

    Events are the "MSG" lines after "experiment_start"; missing values
    ("   ." for gaze, 0 for pupil) are set to NaN; time is reset to start
    at 0; with `keep_orig`, the original data are kept.
    """
    import pandas as pd
    from ..eyedata import EyeData
    from ..eyedata.experimental_setup import ExperimentalSetup

    # the 8th column (EyeLink's status flags, ".....") is not used
    df = pd.read_table(fname_samples, index_col=False, usecols=range(7),
                       names=["time", "left_x", "left_y", "left_p",
                              "right_x", "right_y", "right_p"])

    # Eyelink puts "   ." when no gaze position is available
    def gaze(col) -> np.ndarray:
        x = df[col].values
        x[x == "   ."] = np.nan
        return x.astype(float)

    # Eyelink codes missing pupil data (e.g., blinks) as 0
    def pupil(col) -> np.ndarray:
        return np.where(df[col] == 0, np.nan, df[col])

    # events: the "MSG" lines after "experiment_start"
    with open(fname_events) as f:
        events = [ev for ev in f if ev.startswith("MSG")]
    start = np.where(["experiment_start" in ev for ev in events])[0][0]
    df_ev = pd.DataFrame([ev.split() for ev in events[start + 1:]])[[1, 2]]
    df_ev.columns = ["time", "event"]

    setup = ExperimentalSetup(
        screen_resolution=(1280, 1024),
        physical_screen_size=("30 cm", "20 cm"),
        eye_to_screen_center="60 cm",
    )
    return EyeData(time=df.time, name=name,
                   experimental_setup=setup,
                   left_x=gaze("left_x"), left_y=gaze("left_y"),
                   left_pupil=pupil("left_p"),
                   right_x=gaze("right_x"), right_y=gaze("right_y"),
                   right_pupil=pupil("right_p"),
                   event_onsets=df_ev.time, event_labels=df_ev.event,
                   keep_orig=keep_orig).reset_time()


class RLMW(Dataset):
    """RLMW: reinforcement learning and mind wandering (EyeLink, 500 Hz).

    50 participants did a 20-minute reinforcement learning task (choices
    between two stimuli on the left and right of the screen) with
    mind-wandering probes. Gaze and pupil of both eyes were recorded with
    an EyeLink at 500 Hz. The recordings (exported to ASC: samples and
    events), the behaviour of each trial and two questionnaires (need for
    cognition, deliberate and spontaneous mind wandering) are on OSF
    (https://osf.io/ca95r/). The study is not published yet; cite the OSF
    project.

    Recordings are read from the ASC files:

    - gaze (screen pixels) and pupil size (arbitrary units) of both eyes;
      missing samples (e.g., blinks) are NaN
    - events: the messages after ``experiment_start``
    - time starts at 0; the experimental setup (screen, distance) is set
    - ``d.info["quality_notes"]``: notes on the data quality from
      preprocessing the data by hand (``QUALITY_NOTES``)

    The behaviour of each trial (choice, reaction time, rewards, probes) is
    in :meth:`trials`; it is not merged into the events. Subject ``000``
    (a test run) is left out.

    Parameters
    ----------
    path : str, optional
        folder for the downloaded files (see
        :class:`~pypillometry.datasets.Dataset`)

    Examples
    --------
    >>> import pypillometry as pp
    >>> ds = pp.datasets.RLMW()
    >>> len(ds.subjects())
    50
    >>> d = ds.load("002")  # doctest: +SKIP
    """

    name = "rlmw"
    source = "osf:ca95r"
    title = "Reinforcement learning and mind wandering"
    description = ("Gaze and pupil of both eyes of 50 participants in a "
                   "reinforcement learning task with mind-wandering probes, "
                   "with the behaviour of each trial and questionnaires.")
    citation = ("Karayel, C., Cools, T., Csifcsák, G., & Mittner, M. (2023). "
                "MW and learning [Data set]. OSF. https://osf.io/ca95r/")
    url = "https://osf.io/ca95r/"
    license = "not specified"
    tracker = "EyeLink, 500 Hz"
    sampling_rate = 500.
    recording_pattern = {
        "samples": r"data/eyedata/asc/(?P<subject>(?!000)\d{3})_rlmw_samples\.asc",
        "events": r"data/eyedata/asc/(?P<subject>(?!000)\d{3})_rlmw_events\.asc",
    }
    tables = {
        "nfc": {"path": "data/questionnaires/NFC/NFC.xlsx",
                "description": "need for cognition questionnaire (items)",
                "subject_column": "Username", "subject_digits": 3},
        "bmw3": {"path": "data/questionnaires/BMW-3/BMW-3.xlsx",
                 "description": "deliberate and spontaneous mind wandering "
                                "questionnaire (BMW-3, items)",
                 "subject_column": "Username", "subject_digits": 3},
    }
    trials_tables = {
        None: {"pattern": r"data/behaviour/RLMW-eye-ceylin_(?P<subject>\d{3})_[^/]*\.csv",
               "read": {"comment": "#"}},
    }

    def read_recording(self, files, subject, task) -> "EyeData":
        d = _read_rlmw_asc(files["samples"], files["events"], name=subject,
                          keep_orig=False)
        d.info["quality_notes"] = QUALITY_NOTES.get(subject, "")
        return d
