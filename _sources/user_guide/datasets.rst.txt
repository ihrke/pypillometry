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

A dataset can suggest a preprocessing, as a :class:`~pypillometry.Pipeline`
that you apply yourself (``d | ds.preprocessing()``); none of the current
datasets has one yet.

For many recordings, :meth:`~Dataset.iterload` loads one at a time (so that
not all of them are in memory) and :meth:`~Dataset.load_all` all at once, as
a dict ``(subject, task) -> EyeData`` (``subject -> EyeData`` if the
dataset has no tasks). With ``on_error="skip"``, recordings that cannot be
read are skipped with a warning.

.. code-block:: python

    means = {}
    for subject, task, d in ds.iterload(tasks="pxb", on_error="skip"):
        means[subject] = d.data["left_pupil"].mean()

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

For your own data, write a small subclass of :class:`Dataset`: a regular
expression that finds the recordings and a method that reads one. Then all
the methods above work for your study, too.

.. code-block:: python

    import pypillometry as pp

    class MyStudy(pp.datasets.Dataset):
        # paths relative to the folder, with "/"; groups subject and task
        recording_pattern = r"sub-(?P<subject>\d+)/(?P<task>\w+)\.edf"

        def read_recording(self, files, subject, task):
            return pp.EyeData.from_eyelink(files["recording"])

    ds = MyStudy("/data/mystudy")      # the folder with the files
    ds.subjects()
    d = ds.load("01", "rl")
    ds.convert("/data/mystudy_pypil")

``read_recording()`` gets the local files as a dict: ``files["recording"]``
for a single pattern. Keep the class in your analysis code (e.g., a
``mystudy.py`` next to your scripts) and import it where you need it.

Options (all optional, as class attributes; see :class:`Dataset`):

- **no tasks**: without a ``task`` group in the pattern, the study has one
  task (None), and ``ds.load(subject)`` needs no task
- **several files per recording**: a dict of patterns with the same groups;
  ``read_recording()`` gets one file per pattern. Recordings that miss a
  file are skipped.

  .. code-block:: python

      recording_pattern = {
          "samples": r"asc/(?P<subject>\d+)_samples\.asc",
          "events": r"asc/(?P<subject>\d+)_events\.asc",
      }

- **tables**: ``tables = {"demographics": {"path": "demographics.csv"}}``,
  with ``read`` (arguments for :func:`pandas.read_csv`, or
  :func:`pandas.read_excel` for ``.xlsx``), ``subject_column`` and
  ``subject_digits`` (zero-pad subject IDs: 1 -> ``"001"``);
  ``participants_table`` names the one for :meth:`~Dataset.participants`
- **trials**: ``trials_tables = {task: table name}``, or one file per
  subject: ``{task: {"pattern": r"beh/(?P<subject>\d+)\.csv"}}``
- **description**: ``title``, ``tracker``, ``citation``, ``tasks`` (task ->
  description), ...
- **suggested preprocessing**: a method ``preprocessing(self, task=None)``
  that returns a :class:`~pypillometry.Pipeline`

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
