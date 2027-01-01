.. include:: _authors.rst

.. _changelog:

skops Changelog
===============

.. contents:: Table of Contents
    :depth: 1
    :local:

v0.17
-----
- Objects without a loader of their own, the built-in containers included, are
  now saved the way pickle's reduce protocol describes them: as a call of
  their class, or of its ``__new__``, with the arguments, items and state
  pickle gives them, all through one ``ObjectNode``. A reduce value which calls
  anything other than the object's own class is not used. This fixes
  ``complex`` numbers, which were loaded as ``0j``, and ``collections.deque``
  objects, which were loaded empty and without their ``maxlen``, without an
  error. Dict keys of any type, e.g. tuples, ``bool`` or ``None``, are now
  saved like any other object and keep their type, so keys such as ``1`` and
  ``"1"`` or two NaN keys are no longer refused. Subclasses of ``int``,
  ``float`` and ``str``, such as ``IntEnum`` members, used to be saved as JSON
  and loaded as the built-in type, and subclasses of ``bytes`` and
  ``bytearray`` lost their type too; they now keep their type and attributes.
  Loading an ``int``, ``float`` or ``str`` subclass now requires its class to
  be trusted. An object which is not
  a dict or list and reduces with list or dict items to another callable, or
  to a state setter, is refused instead of losing its items; so are a
  ``property``, ``staticmethod`` and ``classmethod``, a 0-dimensional NumPy
  array of dtype object, an object of a class implemented in C, e.g. in
  Cython, which does not save its data through ``__getstate__`` and
  ``__setstate__``, such as a ``threading`` lock, which pickle refuses too,
  or a ``numpy.random.SeedSequence``,
  and objects which used to be saved but failed to
  load, such as ``...``, ``NotImplemented``, ``array.array`` and compiled
  regular expressions, or loaded with another value, such as a ``deque``
  subclass, a ``functools.partial`` subclass or a ``str`` subclass whose
  ``__new__`` takes other arguments, when their reduce raises or calls
  something other than their class. ``dict``, ``list``,
  ``set``, ``tuple``, ``slice``, ``OrderedDict`` and ``defaultdict`` are
  trusted by default as before, but only in the form skops saves them in,
  e.g. a tuple created from a list whose items are in the file; a file which
  creates them another way, e.g. passes a large NumPy array for a tuple to
  iterate, or gives a list a state, requires them to be trusted explicitly.
  scikit-learn estimators are likewise trusted
  by default only if the file creates them with ``__new__`` and gives them
  their state, which is how they are saved and all a file could do with them
  before. The items of a ``dict``, ``list`` or ``set`` subclass are saved and
  put back as its built-in base stores them, so that e.g. an overridden
  ``__setitem__`` which needs the object's attributes does not run before they
  are set, unless its reduce calls its class, whose ``__init__`` then runs; a
  subclass whose own reduce gives items it does not store, e.g. with other
  keys, is refused. :pr:`602` by `Adrin Jalali`_.
- A NumPy scalar must now be loaded from a 0-dimensional array, as skops saves
  it. A crafted file could give a scalar type which is trusted by default, such
  as ``numpy.float64``, an array of any shape instead, of items of a zero-size
  dtype which take no space in the file, and make loading convert each of them,
  using memory and time chosen by the file. :pr:`605` by `Adrin Jalali`_.
- :func:`skops.io.visualize` no longer fails with a ``TypeError`` on a file
  containing a bound method; the name of the method is shown under it.
  :pr:`606` by `Adrin Jalali`_.
- The libsvm-backed SVM estimators ``sklearn.svm.SVC``, ``NuSVC``, ``SVR``,
  ``NuSVR`` and ``OneClassSVM`` are no longer trusted by default: skops
  validates that a loaded object is of a trusted type, but not the contents of
  its raw state, and these estimators pass their saved arrays
  (``support_vectors_``, ``_n_support``, ``_dual_coef_``, ``_intercept_``) to
  libsvm's C code, which indexes into them without bounds checks. A crafted
  file keeps each array's dtype and shape valid but makes them inconsistent, so
  skops loads the object successfully and the first ``.predict()`` reads or
  writes out of bounds, crashing the process. The raised
  ``UntrustedTypesFoundException`` explains the risk, and files from a trusted
  source still load with, for example, ``trusted=["sklearn.svm._classes.SVC"]``.
  :pr:`567` by `Adrin Jalali`_.
- Fix loading empty NumPy object arrays: the recorded shape is preserved even
  when a zero-length axis hides later dimensions from the nested list.
- Fix loading multi-dimensional NumPy object arrays whose cells are sequences
  of equal length, such as lists, tuples, or arrays: the cells used to be
  expanded into extra axes of the loaded array, changing its shape and the
  type of its cells. :issue:`561` by `Adrin Jalali`_.
- Loading a NumPy object array now checks that its recorded shape is the
  shape of its saved items. A file where the two disagree is refused with a
  ``ValueError`` when it is loaded, instead of being loaded with the shape of
  its items as in v0.16. :pr:`566` by `Adrin Jalali`_.
- Fix ``skops update`` failing when a relative output path contains a
  directory, including updates with ``--inplace``.
- Loading a skops file now checks that each part of the file holds the kind of
  content its loader expects, for instance that the keyword arguments of a
  ``functools.partial`` are stored as a dict. A file that does not is refused
  with an error while it is read, before anything in it is audited or
  constructed, instead of failing with an unrelated error, or being accepted,
  during construction. The key types of a dict are likewise required to be a
  list with one type entry per key, which is checked while the file is read.
  Since each key type is called on its key when the dict is built, each must
  also be the type of a key skops can save, a str, int, float or NumPy scalar
  type, which is checked before any of them is called. A function named there,
  such as ``builtins.eval`` trusted by the user, or a type trusted by default
  such as ``tuple``, is refused instead of being called on a key taken from
  the file. Both checks apply to files up to protocol 2; since protocol 3,
  dict keys are saved like any other object, see :pr:`602`. Files saved by
  earlier versions from a dict holding a ``property`` value, which used to keep
  the key type of that skipped entry, or with keys written as the same JSON
  key, such as ``1`` and ``"1"``, ``True`` and ``"true"``, or two NaN keys, are
  now refused when they are loaded, since their key types no longer match
  their entries. :pr:`547`, :pr:`570` and :pr:`602` by `Adrin Jalali`_.
- Fix a regression since v0.12.0 where saving an object whose ``__reduce__``
  raises failed at dump time. ``__reduce__`` is called on every object to
  detect a plain constructor call, but Cython extension types with a
  ``__cinit__`` and no ``__reduce__`` raise instead of returning one. pandas'
  ``BlockValuesRefs`` is such a type and every pandas ``Index`` except
  ``RangeIndex`` holds one, so objects containing such an index, or a
  ``Series`` or ``DataFrame`` using one, could not be saved. Such objects are
  now saved through ``__getstate__``/``__dict__`` again, as before v0.12.0.
  :pr:`550` by `Adrin Jalali`_.
- Objects which contain a reference to themselves can now be saved and
  loaded, and subclasses of the built-in containers are persisted the way
  pickle does it. :pr:`549` and :pr:`554` by `Adrin Jalali`_.

  - Circular references: objects which refer to themselves, directly or
    through their attributes, dicts, lists, or sets, including subclasses of
    these, can now be saved and loaded. They used to fail with a
    ``RecursionError``; this affected for instance the discrete distributions
    of ``scipy.stats`` and fitted :class:`sklearn.cluster.Birch` models, which
    is no longer listed as unsupported. Such a reference through the
    constructor arguments of an object, e.g. in a tuple, raises an
    ``UnsupportedTypeException`` when saving; one through the default factory
    of a ``defaultdict`` (unless its class has a ``__reduce__`` of its own) or
    the items of a
    ``collections.deque`` is supported (:pr:`602`).

  - Container subclasses: subclasses of ``dict``, ``list`` and ``set`` are now
    saved and loaded the way pickle does it for dicts and lists. The instance
    is created with ``__new__`` and filled in place instead of through its
    constructor, so a subclass whose constructor requires arguments can now
    be loaded, and its instance attributes, which used to be dropped, are
    saved and restored. Subclasses of ``set`` are treated the same way,
    although pickle builds them through their constructor, so that items which
    refer back to the set can be loaded. Subclasses of
    ``collections.defaultdict``, ``OrderedDict`` and ``Counter`` are created
    the same way, and keep their default factory, order and attributes; pickle
    drops the attributes of ``Counter`` and ``defaultdict`` subclasses
    (:pr:`602`). Files written with an earlier protocol load as before.

  - Loading: bound methods inherited from a class defined in another module
    can now be loaded, they used to be rejected as corrupted. A file in which
    nodes of different types share an ``__id__`` is now rejected instead of
    silently loading one of them in place of the other.
- Restore the ``skops`` command line entry point. It was declared in
  ``setup.py`` and lost when the packaging moved to ``pyproject.toml`` in
  v0.11.0, so ``skops convert`` and ``skops update`` had not been available
  from the command line since. ``python -m skops`` now also runs the CLI, and
  running it without a subcommand prints a usage error instead of a traceback.
  :pr:`548` by `Adrin Jalali`_.
- Fix saving of ``operator.methodcaller`` objects with keyword arguments: the
  method name and the keyword arguments were dropped, so the saved object
  could not be loaded. The file format now stores the keyword arguments and
  the persistence protocol is bumped to 3; files written with an earlier
  protocol load as before. :pr:`551` by `Adrin Jalali`_.
- Fix loading of ``collections.defaultdict`` objects whose keys are not
  strings, which failed with a ``TypeError``, and of objects whose class
  defines ``__slots__``, which failed with an ``AttributeError`` on Python
  3.11 and later. Subclasses of ``defaultdict`` are now loaded as their own
  type, with their instance attributes; they used to be loaded as a plain
  ``defaultdict``. :pr:`554` by `Adrin Jalali`_.

v0.16
-----
- Fix loading of time-zone-aware ``datetime.datetime`` and ``datetime.time``
  objects, and of ``zoneinfo.ZoneInfo`` and ``datetime.timezone`` instances.
  Their ``__reduce__`` output was not recognized as a constructor call, so they
  were saved without their state and could not be loaded even when trusted.
  ``ZoneInfo`` objects created with ``ZoneInfo.from_file`` are not backed by a
  key and now raise an error when saved instead of producing a file that
  cannot be loaded. :pr:`546` by `Adrin Jalali`_.
- Importing ``skops.io`` is faster: resolving the module of objects without
  ``__module__``, such as scipy ufuncs, no longer raises and catches an
  exception for every loaded module that lacks the attribute. :pr:`543` by
  `Adrin Jalali`_.
- The ``trusted`` argument of :func:`skops.io.load`, :func:`skops.io.loads`,
  :func:`skops.io.visualize` and :class:`skops.card.Card` now officially accepts
  types in addition to their fully qualified names, and :func:`skops.io.load`
  accepts a binary file object in addition to a path. :pr:`541` by
  `Adrin Jalali`_.

v0.15
-----
- The protocol number stored in a ``.skops`` file is now validated before any
  of its content is inspected: it must be an integer between 0 and the protocol
  of the installed skops version. Files saved with a newer protocol used to be
  silently loaded with the current loaders and now raise an error asking to
  update skops. The protocol selects which loaders audit and construct the
  file, so the developer notes in ``skops.io._protocol`` now also require that
  audit fixes to a loader are mirrored to all of its older versions.
  :pr:`537` by `Adrin Jalali`_.
- ``sklearn.tree._tree.Tree`` and
  ``sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor`` are no
  longer trusted by default: skops validates that a loaded object is of a
  trusted type, but not the contents of its raw state, and these types store
  unchecked node indices that scikit-learn can dereference out of bounds
  during ``.predict()``, crashing the process. The raised
  ``UntrustedTypesFoundException`` now explains the risk for these types.
  :pr:`535` by `Adrin Jalali`_.
- Fix a security issue where loading a ``numpy.random.Generator`` would resolve
  and call a ``numpy.random`` attribute whose name was taken from the file,
  even though ``get_untrusted_types`` reported nothing untrusted for that file.
  The bit generator type is now surfaced to the audit, and only genuine bit
  generators are instantiated when loading. :pr:`536` by `Adrin Jalali`_.
- Fix a security issue where ``skops update`` (:mod:`skops.cli`) would load a
  file while blindly trusting every type declared in it, allowing a malicious
  ``.skops`` file to execute arbitrary code. ``skops update`` now refuses to
  load types that are not trusted by default; use the new ``--trusted`` option
  to explicitly allow types you have reviewed.
  :pr:`533` by `Adrin Jalali`_.
- Support persisting scipy sparse *arrays* (e.g. ``csr_array``) through the same
  efficient ``npz`` format used for sparse matrices, and handle the
  ``scipy.special`` ufunc wrappers introduced in scipy 2.0. This adds
  compatibility with scipy 2.0 and scikit-learn 1.9. :pr:`534` by
  `Adrin Jalali`_.
- Fix importing :mod:`skops.io` raising ``ModuleNotFoundError`` when an
  already imported package exposes lazily loaded attributes whose optional
  dependencies are missing, for example ``transformers`` without
  ``torchvision``. Trusted type discovery now skips such attributes.
  :pr:`528` by `Adrin Jalali`_.

v0.14
-----
- Trust internal scikit-learn types needed by GradientBoosting and
  HistGradientBoosting models, so they no longer surface as untrusted types.
  :pr:`513` by :user:`cakedev0 <cakedev0>` and `Adrin Jalali`_.

v0.13
-----
- `Card` now requires a new parameter, `allow_pickle`, to call `get_model` with
  models that are not `.skops` files. This change is to mitigate security risks
  associated with pickles. :pr:`485` by :user:`Io_no <io-no>`.

v0.12
-----
- `huggingface_hub` dependency is now optional. :pr:`462` by `Adrin Jalali`_.
- Objects' `__reduce__` is used when the output of it is of the form
  `(type, (constructor_args,)` where type is the same as the `type(obj)`.
  :pr:`467` by `Adrin Jalali`_.
- `MethodNode` and `OperatorNode` have a hardened audit now, removing certain security
  vulnerabilities. :pr:`482` by `Adrin Jalali`_.

v0.11
-----
- Correctly restore ``default_factory`` when saving and loading a ``defaultdict``.
  :pr:`433` by `Adrin Jalali`_.
- Support more loss functions implemented in Cython in scikit-learn.
  :pr:`453` by `Adrin Jalali`_.
- Fixes for scikit-learn=1.6 release.
  :pr:`447` by :user:`Tamara Atanasoska <TamaraAtanasoska>`.

v0.10
-----
- Removes Pythn 3.8 support and adds Python 3.12 Support :pr:`418` by :user:`Thomas Lazarus <lazarust>`.
- Removes a shortcut to add `sklearn-intelex` as a not dependency.
  :pr:`420` by :user:`Thomas Lazarus <lazarust>`.
- ``trusted=True`` is now removed from ``skops.io.load`` and ``skops.io.loads``.
  This is to further encourage users to inspect the input data before loading
  it. :func:`skops.io.get_untrusted_types` can be used to get the untrusted types
  present in the input.
  :pr:`422` by `Adrin Jalali`_.
- ``skops.io`` now supports `numpy>=2`. :pr:`429` by `Adrin Jalali`_.

v0.9
----
- Add support for `quantile-forest <https://github.com/zillow/quantile-forest>`__
  estimators. :pr:`384` by :user:`Reid Johnson <reidjohnson>`.
- Fix an issue with visualizing Skops files for `scikit-learn` tree estimators.
  :pr:`386` by :user:`Reid Johnson <reidjohnson>`.
- ``skops.hub_utils.get_model_output`` and ``skops.hub_utils.push`` are
  deprecated and will be removed in version 0.10. :pr:`396` by `Adrin Jalali`_.

v0.8
----
- Adds the abillity to set the :attr:`.Section.folded` property when using :meth:`.Card.add`.
  :pr:`361` by :user:`Thomas Lazarus <lazarust>`.
- Add the CLI command to update Skops files to the latest Skops persistence format.
  (:func:`.cli._update.main`). :pr:`333` by :user:`Edoardo Abati <EdAbati>`
- Fix a bug that prevented persisting ``np.mean`` when using numpy>=1.25.0.
  :pr:`373` by `Adrin Jalali`_.

v0.7
----
- Add ability to copy plots on :meth:`.Card.save` so that they can be
  referenced in the model card. :pr:`330` by :user:`Thomas Lazarus <lazarust>`.
- `compression` and `compresslevel` from :class:`~zipfile.ZipFile` are now
  exposed to the user via :func:`.io.dumps` and :func:`.io.dump`. :pr:`345` by
  `Adrin Jalali`_.
- Fix: :func:`skops.io.visualize` is now capable of showing bytes. :pr:`352` by
  `Benjamin Bossan`_.
- All public ``numpy`` ufuncs (Universal Functions) and dtypes are trusted by default
  by :func:`.io.load`. :pr:`336` by :user:`Omar Arab Oghli <omar-araboghli>`.
- Sections in :class:`skops.card.Card` can now be folded once added to the
  card. :pr:`341` by :user:`Thomas Lazarus <lazarust>`.
- Model loading in :class:`skops.card.Card` is now cached to avoid loading the
  model multiple times. :pr:`299` by :user:`Juan Camacho <jucamohedano>`.

v0.6
----
- Add tabular regression example. :pr:`254` by :user:`Thomas Lazarus <lazarust>`.
- All public ``scipy.special`` ufuncs (Universal Functions) are trusted by default
  by :func:`.io.load`. :pr:`295` by :user:`Omar Arab Oghli <omar-araboghli>`.
- Add a new function :func:`skops.card.Card.add_metric_frame` to help users
  add metrics to their model cards. :pr:`298` by :user:`Thomas Lazarus <lazarust>`
- Add :func:`.Card.create_toc` to create a table of contents for the model card in
  markdown format. :pr:`305` by :user:`Thomas Lazarus <lazarust>`.
- Add example of using model card without the skops template. :pr:`291` by
  `Benjamin Bossan`_.
- Fix: skops persistence now also works with many functions from the
  :mod:`operator` module. :pr:`287` by `Benjamin Bossan`_.
- ``add_*`` methods on :class:`.Card` now have default section names (but
  ``None`` is no longer valid) and no longer add descriptions by default.
  :pr:`321` by `Benjamin Bossan`_.
- Add possibility to visualize a skops object and show untrusted types by using
  :func:`skops.io.visualize`. For colored output, install `rich`: `pip install
  rich`. :pr:`317` by `Benjamin Bossan`_.
- Fix issue with persisting :class:`numpy.random.Generator` using the skops
  format (the object could be loaded correctly but security could not be
  checked). :pr:`331` by `Benjamin Bossan`_.

v0.5
----
- Add CLI entrypoint support (:func:`.cli.entrypoint.main_cli`)
  and a command line function to convert Pickle files
  to Skops files (:func:`.cli._convert.main`). :pr:`249` by `Erin Aho`_
- Support more array-like data types for tabular data and list-like data types
  for text data. :pr:`179` by :user:`Francesco Cariaggi <anferico>`.
- Add an option `use_intelex` to :func:`skops.hub_utils.init` which, when
  enabled, will result in the Hugging Face inference API running with Intel's
  scikit-learn intelex library, which can accelerate inference times. :pr:`267`
  by `Benjamin Bossan`_.
- Model cards that have been written into a markdown file can now be parsed back
  into a :class:`skops.card.Card` object and edited further by using the
  :func:`skops.card.parse_modelcard` function. :pr:`257` by `Benjamin Bossan`_.

v0.4
----
- :func:`.io.dump` and :func:`.io.load` now work with file like objects,
  which means you can use them with the ``with open(...) as f: dump(obj, f)``
  pattern, like you'd do with ``pickle``. :pr:`234` by `Benjamin Bossan`_.
- All `scikit-learn` estimators are trusted by default.
  :pr:`237` by :user:`Edoardo Abati <EdAbati>`.
- Add `model_format` argument to :meth:`skops.hub_utils.init` to be stored in
  `config.json` so that we know how to load a model from the repository.
  :pr:`242` by `Merve Noyan`_.
- Persistence now supports bytes and bytearrays, added tests to verify that
  LightGBM, XGBoost, and CatBoost work now. :pr:`244` by `Benjamin Bossan`_.
- :class:`.card.Card` now allows to add content to existing sections, using a
  ``/`` to separate the subsections. E.g. use ``card.add(**{"Existing
  section/New section": "content"})`` to add "content" a new subsection called
  "New section" to an existing section called "Existing section". :pr:`203` by
  `Benjamin Bossan`_.

v0.3
----
- Utility function to add arbitrary files to be uploaded to the hub by using
  :func:`.hub_utils.add_files`. :pr:`123` by `Benjamin Bossan`_.
- Add ``private`` as an optional argument to :meth:`skops.hub_utils.push` to
  optionally set the visibility status of a repo when pushing to the hub.
  :pr:`130` by `Adrin Jalali`_.
- First release of the skops secure persistence feature (:pr:`128`) by `Adrin
  Jalali`_ and `Benjamin Bossan`_. Visit :ref:`persistence` for more
  information. This feature is not production ready yet but we're happy to
  receive feedback from users.
- Fix a bug that resulted in markdown tables being rendered incorrectly if
  entries contained line breaks. :pr:`156` by `Benjamin Bossan`_.
- Raise an error instead of warning the user if a given model file is empty.
  :pr:`214` by `Adrin Jalali`_.
- Use ``huggingface_hub`` v0.10.1 for model cards, drop ``modelcards``
  dependency. :pr:`162` by `Benjamin Bossan`_.
- Add source links to API documentation. :pr:`172` by :user:`Ayyuce Demirbas
  <ayyucedemirbas>`.
- Add support to load model if given Path/str to ``model`` argument in
  :mod:`skops.card` . :pr:`205` by :user:`Prajjwal Mishra <p-mishra1>`.


v0.2
----
- Tables, e.g. cross-validation results, can now be added to model cards using
  the :meth:`.Card.add_table` method. :pr:`90` by `Benjamin Bossan`_.
- Add method :meth:`.Card.render` which returns the model card as a string.
  :pr:`94` by `Benjamin Bossan`_.
- Make :meth:`skops.hub_utils.init` atomic. Now it doesn't leave a trace on the
  filesystem if it fails for some reason. :pr:`60` by `Adrin Jalali`_
- When adding figures or tables, it's now possible to set ``folded=True`` to
  render the content inside a details tag. :pr:`108` by `Benjamin Bossan`_.
- Add ``skops.hub_utils.get_model_output`` to get the model's output using
  The Hugging Face Hub's inference API, and return an array with the outputs.
  :pr:`105` by `Adrin Jalali`_.

v0.1
----

This is the first release of the library. It include two main modules:

- :mod:`skops.hub_utils`: tools to create a model repository to be stored on
  `Hugging Face Hub <https://hf.co/models>`__, mainly through
  :func:`skops.hub_utils.init` and ``skops.hub_utils.push``.
- :mod:`skops.card`: tools to create a model card explaining what the model does
  and how it should be used. The model card can then be stored as the
  ``README.md`` file on the Hugging Face Hub, with pre-populated metadata to
  help Hub understand the model.


Contributors
~~~~~~~~~~~~

:user:`Adrin Jalali <adrinjalali>`, :user:`Merve Noyan <merveenoyan>`,
:user:`Benjamin Bossan <BenjaminBossan>`, :user:`Ayyuce Demirbas
<ayyucedemirbas>`, :user:`Prajjwal Mishra <p-mishra1>`, :user:`Francesco Cariaggi <anferico>`,
:user:`Erin Aho <E-Aho>`, :user:`Thomas Lazarus <lazarust>`
