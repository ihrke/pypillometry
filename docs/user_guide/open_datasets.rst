.. currentmodule:: pypillometry.datasets


Open datasets
=============

:mod:`pp.datasets <pypillometry.datasets>` gives access to whole studies
whose raw data are openly available (on OSF, figshare, ...): their
recordings, demographics and behaviour. Every dataset has the same methods,
so you do not have to learn new functions for each study.

The data are not part of pypillometry. They are downloaded from the study's
repository when you first need them and kept in a cache. Please cite the
study (``ds.cite()``) when you use its data.

.. code-block:: python

    import pypillometry as pp

    pp.datasets.list_datasets()        # name, tracker, tasks, subjects, size
    ds = pp.datasets.get("robison2022")
    ds                                 # summary of the dataset

The available datasets:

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

What is in a dataset
--------------------

.. code-block:: python

    ds.tasks                 # task -> description
    ds.subjects()            # subject IDs (strings), ds.subjects("pvt") for one task
    ds.recordings()          # one row per subject and task (path, size, downloaded?)
    ds.participants()        # demographics, one row per subject
    ds.tables                # the other tables of the study
    ds.table("raven")        # load one of them (a pandas.DataFrame)
    ds.trials("pvt")         # behaviour in a task, one row per trial
    ds.files()               # all files in the repository

Loading recordings
------------------

:meth:`~OpenDataset.load` downloads one recording (if needed) and reads it
into an :class:`~pypillometry.EyeData` object. The data are raw: nothing is
preprocessed. ``d.info`` holds the dataset, subject and task.

.. code-block:: python

    d = ds.load("1727", "pvt")

Each dataset suggests a preprocessing, as a :class:`~pypillometry.Pipeline`
that you apply yourself. It is a starting point: look at its steps, check
the result and adapt it to your analysis.

.. code-block:: python

    preproc = ds.preprocessing()
    print(preproc)
    d = d | preproc

For many recordings, :meth:`~OpenDataset.iterload` loads one at a time (so
that not all of them are in memory) and :meth:`~OpenDataset.load_all` all at
once, as a dict ``(subject, task) -> EyeData``. With ``on_error="skip"``,
recordings that cannot be read are skipped with a warning.

.. code-block:: python

    means = {}
    for subject, task, d in ds.iterload(tasks="pxb", on_error="skip"):
        d = d | preproc
        means[subject] = d.data["left_pupil"].mean()

Downloading and converting
--------------------------

:meth:`~OpenDataset.download` downloads the raw files of a dataset (several
at a time), :meth:`~OpenDataset.convert` writes the recordings as
pypillometry files (``sub-<subject>_task-<task>.pypil``) that load fast with
:meth:`EyeData.from_file <pypillometry.EyeData.from_file>`. Files that are
already there are skipped.

.. code-block:: python

    ds.download()                              # everything (see ds.info()["size"])
    ds.download(subjects=["1545", "1727"])     # some subjects, all tasks
    ds.convert("robison_pypil", tasks="pxb")   # raw, as .pypil files

Each file is checked against the checksum in the dataset's manifest (a list
of the repository's files that comes with pypillometry), and downloaded
again if it does not match.

Where the data are stored
-------------------------

By default in ``~/.cache/pypillometry/datasets/<name>`` (or
``$XDG_CACHE_HOME/pypillometry/datasets/<name>``), with the paths of the
repository. Set the environment variable ``PYPILLOMETRY_DATA_DIR`` to keep
all datasets somewhere else (then in ``$PYPILLOMETRY_DATA_DIR/<name>``), or
give a folder for one dataset:

.. code-block:: python

    ds = pp.datasets.get("robison2022", cache_dir="/data/robison2022")

Adding a dataset
----------------

A dataset is a module in ``pypillometry/datasets`` with a subclass of
:class:`OpenDataset`. It describes the study, says which files are
recordings and tables, and reads one recording; everything else
(listing, downloading, loading, converting) is shared. See
``pypillometry/datasets/robison2022.py`` for an example:

1. make the manifest (the list of the repository's files with their
   checksums) with :func:`make_manifest`, e.g.
   ``make_manifest("osf:db8qh", "pypillometry/datasets/manifests/robison2022.tsv")``
2. write the class: ``name``, ``title``, ``citation``, ``doi``, ``url``,
   ``license``, ``tracker``, ``sampling_rate``, ``tasks``;
   ``recording_pattern``, a regular expression for the paths of the
   recordings with the groups ``subject`` and ``task``; ``tables`` (with
   ``participants_table`` and ``trials_tables``); the method ``_read()``
   that reads one recording; optionally ``preprocessing()``
3. import the module in ``pypillometry/datasets/__init__.py`` and add the
   dataset to the table above
