.. currentmodule:: pypillometry.datasets


Datasets and studies
====================

:mod:`pp.datasets <pypillometry.datasets>` works with whole studies: many
recordings (subjects, tasks) together with tables such as demographics and
behaviour. Every dataset has the same methods, whether it is

- one of the **open datasets** that come with pypillometry: their data are
  on OSF or figshare and are downloaded when you need them, or
- **your own study** in a local folder (or on OSF), described by a small
  class (see :ref:`own-study`).

.. code-block:: python

    import pypillometry as pp

    pp.datasets.list_datasets()        # name, tracker, tasks, subjects, size
    ds = pp.datasets.get("robison2022")
    ds                                 # summary of the dataset

Open datasets
-------------

The data are not part of pypillometry. They are downloaded from the study's
repository when you first need them and kept in a folder (see
:ref:`datasets-storage`). Please cite the study (``ds.cite()``) when you use
its data.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - name
     - dataset
   * - ``robison2022``
     - :class:`RobisonBrewer2022`: pupil size of ~260 participants in a
       baseline, a psychomotor vigilance and a change detection task
       (GazePoint GP3, 60 Hz), with demographics, behaviour and cognitive
       ability scores (10 GB)
   * - ``rlmw``
     - :class:`RLMW`: gaze and pupil of 50 participants in a reinforcement
       learning task with mind-wandering probes (EyeLink, 500 Hz), with the
       behaviour of each trial and questionnaires (2 GB; not published yet)

What is in a dataset
--------------------

.. code-block:: python

    ds.tasks                 # task -> description ({} if there are no tasks)
    ds.subjects()            # subject IDs (strings), ds.subjects("pvt") for one task
    ds.recordings()          # one row per subject and task (files, size, downloaded?)
    ds.participants()        # demographics, one row per subject
    ds.tables                # the other tables of the study
    ds.table("raven")        # load one of them (a pandas.DataFrame)
    ds.trials("pvt")         # behaviour in a task, one row per trial
    ds.files()               # all files

Subject IDs are strings; a number matches the subject with that number
(``ds.load(2)`` loads subject ``"002"``).

Loading recordings
------------------

:meth:`~Dataset.load` downloads one recording (if needed) and reads it into
an :class:`~pypillometry.EyeData` object. The data are raw: nothing is
preprocessed. ``d.info`` holds the dataset, subject and task. The task can
be left out if a dataset has only one.

.. code-block:: python

    d = ds.load("1727", "pvt")

For preprocessed recordings, see :ref:`datasets-preprocessing`.

For many recordings, :meth:`~Dataset.iterload` loads one at a time (so that
not all of them are in memory) and :meth:`~Dataset.load_all` all at once, as
a dict ``(subject, task) -> EyeData`` (``subject -> EyeData`` if the
dataset has no tasks). With ``on_error="skip"``, recordings that cannot be
read are skipped with a warning.

.. code-block:: python

    means = {}
    for subject, task, d in ds.iterload(tasks="pxb", on_error="skip"):
        means[subject] = d.data["left_pupil"].mean()

Excluding recordings
--------------------

Some recordings are not used in an analysis: the experimenter noted a
problem, the eyetracker failed, a participant fell asleep.
:meth:`~Dataset.exclude` gives the dataset without them, each with a
reason; :meth:`~Dataset.select` keeps only some subjects or tasks (e.g., to
try something on a few subjects first). Both return a new dataset and do
not change the old one.

.. code-block:: python

    ds2 = ds.exclude(["1545", "1601"], reason="eyetracker failed")
    ds2 = ds2.exclude({("1727", "pvt"): "fell asleep"})   # one recording
    ds2.excluded()        # subject, task, reason, source
    ds2.subjects()        # without 1545 and 1601
    ds2.select(tasks="pvt", subjects=["1727", "1800"])

Excluded recordings are not listed, loaded, downloaded or converted, and the
tables (:meth:`~Dataset.participants`, :meth:`~Dataset.trials`, ...) leave
out subjects without remaining recordings. Loading an excluded recording
raises an error with the reason. A dataset can also come with exclusions of
its own (its ``exclusions``; ``source`` ``"dataset"`` in
:meth:`~Dataset.excluded`).

.. _datasets-preprocessing:

Preprocessing a dataset
-----------------------

A dataset can have a preprocessing (its method :meth:`~Dataset.preprocess`;
for your own study, see below). :meth:`~Dataset.preprocessed` preprocesses
all recordings and gives a dataset with the same methods whose
:meth:`~PreprocessedDataset.load` gives preprocessed data:

.. code-block:: python

    dsp = ds.preprocessed(cache="/data/mystudy_prep", max_missing=30)
    dsp.excluded()                 # also those excluded while preprocessing
    d = dsp.load("1727", "pvt")    # preprocessed
    for subject, task, d in dsp.iterload():
        ...
    dsp.raw.load("1727", "pvt")    # the raw data
    dsp.view("1727", "pvt")        # preprocessed with the raw data (viewer)
    dsp.plot("1727", "pvt", excluded=True)   # also if excluded

:meth:`~PreprocessedDataset.view` and :meth:`~PreprocessedDataset.plot`
show what the preprocessing did, with the raw data in gray.

All recordings are preprocessed when :meth:`~Dataset.preprocessed` is
called, because the preprocessing can exclude recordings (e.g., if too much
data are missing afterwards); then :meth:`~PreprocessedDataset.subjects`,
:meth:`~PreprocessedDataset.excluded` and the tables are complete.
Keyword arguments (``max_missing=30`` above) are passed on to the
preprocessing; which ones there are depends on the dataset. ``n_jobs=4``
preprocesses four recordings at the same time, ``on_error="skip"`` excludes
recordings that fail (reason ``"error: ..."``).

**The cache folder.** With ``cache``, the preprocessed recordings are
written there (``sub-<subject>_task-<task>.pypil``, with
``exclusions.csv``, ``settings.json`` and ``preprocess_info.json``) and
:meth:`~PreprocessedDataset.load` reads them; calling
:meth:`~Dataset.preprocessed` again with the same folder only preprocesses
what is not there yet. Without ``cache``, nothing is kept, and each
:meth:`~PreprocessedDataset.load` preprocesses again (a warning says so).

The folder is used as it is: pypillometry does not check whether its files
are up to date. If you call :meth:`~Dataset.preprocessed` with other
arguments than the folder was made with, a warning says that they do not
apply to the files there. After changing the preprocessing or its
arguments, use a new folder or ``overwrite=True`` (which deletes the
preprocessed files and preprocesses everything again). Exclusions with
:meth:`~Dataset.exclude` are not stored in the folder and always apply.

**Parameters of the preprocessing.** What the preprocessing stores in
``d.info["preprocess"]`` (a dict, e.g. tuned blink parameters or the
missing data that an exclusion criterion uses) is collected for all
recordings: :meth:`~PreprocessedDataset.preprocess_info` gives it as a
table (one row per recording), without loading the recordings. It is meant
for parameters: arrays and other objects are stored there as a short text
(with a warning), while the recordings keep them as they are.

.. code-block:: python

    # in preprocess():
    res = d.pupil.blinks_optimize_parameters()
    d = d.pupil.blinks_interpolate(**res.params)
    d.info["preprocess"] = dict(res.params, loss=res.loss)

    dsp.preprocess_info()          # the tuned parameters of all recordings

Event-related analysis across recordings
----------------------------------------

:meth:`~Dataset.segments` cuts all recordings around events and stacks the
segments into one :class:`~pypillometry.SegmentedEyeData` with the metadata
columns ``subject`` and ``task``, so the group average is an average of the
participants' averages:

.. code-block:: python

    seg = dsp.segments("stim", (-500, 2500) * u.ms, variables="pupil")
    seg = seg.pupil.baseline_correct((-200, 0))
    group = seg.average(by=["subject", "cond"]).average(by="cond")
    group.pupil.plot()

For anything beyond the same events in all recordings (merging the trial
table, rejecting trials), pass a function ``fn(d)`` that returns the epochs
of one recording; see :meth:`~Dataset.segments`.

Downloading and converting
--------------------------

:meth:`~Dataset.download` downloads the raw files of a dataset (several at a
time), :meth:`~Dataset.convert` writes the recordings as pypillometry files
(``sub-<subject>_task-<task>.pypil``) that load fast with
:meth:`EyeData.from_file <pypillometry.EyeData.from_file>`. Files that are
already there are skipped.

.. code-block:: python

    ds.download()                              # everything (see ds.info()["size"])
    ds.download(subjects=["1545", "1727"])     # some subjects, all tasks
    ds.convert("robison_pypil", tasks="pxb")   # raw, as .pypil files

Each file is checked against the checksum in the dataset's manifest (the
list of its files with their checksums, which comes with pypillometry), and
downloaded again if it does not match.

.. _datasets-storage:

Where the data are stored
-------------------------

By default in ``~/.cache/pypillometry/datasets/<name>`` (or
``$XDG_CACHE_HOME/pypillometry/datasets/<name>``), with the paths of the
repository. Set the environment variable ``PYPILLOMETRY_DATA_DIR`` to keep
all datasets somewhere else (then in ``$PYPILLOMETRY_DATA_DIR/<name>``), or
give a folder for one dataset:

.. code-block:: python

    ds = pp.datasets.get("robison2022", path="/data/robison2022")

.. _own-study:

Your own study
--------------

For your own data, write a small subclass of :class:`Dataset`: the folder,
a pattern that finds the recordings and a method that reads one. Then all
the methods above work for your study, too.

.. code-block:: python

    import pypillometry as pp

    class MyStudy(pp.Dataset):
        path = "/data/mystudy"                 # the folder with the files
        pattern = "sub-{subject}/{task}.edf"   # paths in the folder, with "/"

        def read(self, fname):
            return pp.EyeData.from_eyelink(fname)

    ds = MyStudy()
    ds.subjects()
    d = ds.load("01", "rl")
    ds.convert("/data/mystudy_pypil")

``*`` in the pattern stands for any characters within a name (e.g.,
``"sub-{subject}/{task}_*.edf"``); a regular expression with the groups
``subject`` and ``task`` works too (see :class:`Dataset`). The class can be
in a notebook or in your analysis code (e.g., a ``mystudy.py`` next to your
scripts).

Options (all optional, as class attributes; see :class:`Dataset`):

- **no tasks**: without ``{task}`` in the pattern, the study has one task
  (None), and ``ds.load(subject)`` needs no task
- **several files per recording**: a dict of patterns with the same fields,
  read by a method ``read_recording(self, files, subject, task)`` instead of
  ``read()``; ``files`` has one file per pattern. Recordings that miss a
  file are skipped.

  .. code-block:: python

      pattern = {
          "samples": "asc/{subject}_samples.asc",
          "events": "asc/{subject}_events.asc",
      }

- **tables**: ``tables = {"demographics": {"path": "demographics.csv"}}``,
  with ``read`` (arguments for :func:`pandas.read_csv`, or
  :func:`pandas.read_excel` for ``.xlsx``), ``subject_column`` and
  ``subject_digits`` (zero-pad subject IDs: 1 -> ``"001"``);
  ``participants_table`` names the one for :meth:`~Dataset.participants`
- **trials**: ``trials_tables = {task: table name}``, or one file per
  subject: ``{task: {"pattern": "beh/{subject}.csv"}}``
- **description**: ``title``, ``tracker``, ``citation``, ``tasks`` (task ->
  description), ...
- **exclusions**: ``exclusions = {"07": "eyetracker failed", ("12", "rl"):
  "fell asleep"}`` (subject: all tasks; ``(subject, task)``: one recording)
- **preprocessing**: a method ``preprocess(self, d, **kwargs)`` that returns
  the preprocessed recording (used by :meth:`~Dataset.preprocessed`; for a
  single recording: ``ds.preprocess(ds.load("10"))``). The subject and task
  are in ``d.info``. It can treat subjects differently and
  exclude a recording by raising :class:`Exclude` with the reason; keyword
  arguments make criteria adjustable:

  .. code-block:: python

      def preprocess(self, d, max_missing=50):
          margin = 100 if d.info["subject"] in ("10", "18") else 50   # slow eye opening
          d = d | pp.pupil.blinks_detect(margin=margin) | pp.pupil.blinks_interpolate()
          missing = d.quality_report()["pupil"]["left"]["missing_pct"].value
          if missing > max_missing:
              raise pp.Exclude(f"{missing:.0f}% missing")
          return d

If the data are on OSF (or figshare), set ``source = "osf:<project id>"``
(or ``"figshare:<item id>"``) and a ``name``: the files are then downloaded
when needed into ``path`` (default ``~/.cache/pypillometry/datasets/<name>``).
The list of the project's files is fetched once and kept in that folder;
:meth:`~Dataset.refresh` fetches it again (for a local study, it scans the
folder again).

Adding a dataset to pypillometry
--------------------------------

An open dataset in pypillometry is a module in ``pypillometry/datasets``
with a subclass of :class:`Dataset` (see
``pypillometry/datasets/robison2022.py`` or ``rlmw.py``):

1. make the manifest with :func:`make_manifest`, e.g.
   ``make_manifest("osf:db8qh", "pypillometry/datasets/manifests/robison2022.tsv")``
2. write the class as above, with ``name``, ``source`` and the description
   of the study (``title``, ``citation``, ``doi``, ``url``, ``license``,
   ``tracker``, ``sampling_rate``, ``tasks``)
3. add it to the list in ``pypillometry/datasets/__init__.py`` and to the
   table above
