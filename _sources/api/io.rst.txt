.. currentmodule:: pypillometry

Reading and writing data
========================

See :doc:`/user_guide/loading_data`. Eyelink files are usually read with
:meth:`EyeData.from_eyelink() <EyeData.from_eyelink>`, saved
objects with :meth:`~EyeData.from_file`.

Files and URLs
--------------

.. autosummary::
   :toctree: generated
   :template: function.rst
   :nosignatures:

   read_eyelink
   read_tobii_prolab
   read_gazepoint
   read_file
   write_file
   download
   fetch_url
   local_copy

OSF
---

Files from `OSF <https://osf.io>`_ projects.

.. autosummary::
   :toctree: generated
   :template: function.rst
   :nosignatures:

   get_osf_project_files
   osf_authenticate

figshare
--------

Files from `figshare <https://figshare.com>`_ items (public, or private
with a personal token).

.. autosummary::
   :toctree: generated
   :template: function.rst
   :nosignatures:

   get_figshare_files
   fetch_figshare_file
   figshare_session

Datasets and studies
--------------------

Whole studies, ``pp.datasets``; see :doc:`/user_guide/studies` and
:doc:`/user_guide/datasets`.

.. currentmodule:: pypillometry.datasets

.. autosummary::
   :toctree: generated
   :template: function.rst
   :nosignatures:

   list_datasets
   get
   fix
   default_cache_dir
   make_manifest
   read_manifest

.. autosummary::
   :toctree: generated
   :template: class.rst
   :nosignatures:

   Dataset
   PreprocessedDataset
   Exclude
   RobisonBrewer2022
   RLMW

.. currentmodule:: pypillometry

Example datasets
----------------

Single recordings for the tutorials.

.. autosummary::
   :toctree: generated
   :template: function.rst
   :nosignatures:

   get_available_datasets
   get_example_data
   get_rlmw_002
   get_rlmw_002_short
   get_rlmw_010_edf
   get_nback_001
   get_robison_pxb
   get_robison_pvt
   get_robison_cd
