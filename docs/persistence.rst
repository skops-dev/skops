.. _persistence:

Secure persistence with skops
=============================

.. note::

   As with any deserialization format, you should only load skops files from
   sources you trust. Always review the types reported by
   :func:`skops.io.get_untrusted_types`, and consider using
   :func:`skops.io.visualize` to inspect the file structure before loading.

Skops offers a way to save and load sklearn models without using :mod:`pickle`.
The ``pickle`` module is not secure, but with skops, you can [more] securely
save and load models without using ``pickle``.

``Pickle`` is the standard serialization format for sklearn and for Python in
general (``cloudpickle`` and ``joblib`` use the same format). One of the main
advantages of ``pickle`` is that it can be used for almost all Python objects
but this flexibility also makes it inherently insecure. This is because loading
certain types of objects requires the ability to run arbitrary code, which can
be misused for malicious purposes. For example, an attacker can use it to steal
secrets from your machine or install a virus. As the `Python docs
<https://docs.python.org/3/library/pickle.html#module-pickle>`__ say:

.. warning::

    The pickle module is not secure. Only unpickle data you trust. It is
    possible to construct malicious pickle data which will execute arbitrary
    code during unpickling. Never unpickle data that could have come from an
    untrusted source, or that could have been tampered with.

In contrast to ``pickle``, the :func:`skops.io.dump` and :func:`skops.io.load`
functions have a more limited scope, while preventing users from running
arbitrary code or loading unknown and malicious objects.

When loading a file, :func:`skops.io.load`/:func:`skops.io.loads` will traverse
the input, check for known and unknown types, and will only construct those
objects if they are trusted, either by default or by the user.

Usage
-----

The code snippet below illustrates how to use :func:`skops.io.dump` and
:func:`skops.io.load`. Note that one needs `XGBoost
<https://xgboost.readthedocs.io/en/stable/>`__ installed to run this:

.. code:: python

    from xgboost.sklearn import XGBClassifier
    from sklearn.model_selection import GridSearchCV, train_test_split
    from sklearn.datasets import load_iris
    from skops.io import dump, load, get_untrusted_types

    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4)
    param_grid = {"tree_method": ["exact", "approx", "hist"]}
    clf = GridSearchCV(XGBClassifier(), param_grid=param_grid).fit(X_train, y_train)
    print(clf.score(X_test, y_test))
    0.9666666666666667
    dump(clf, "my-model.skops")
    # ...
    unknown_types = get_untrusted_types(file="my-model.skops")
    print(unknown_types)
    ['sklearn.metrics._scorer._passthrough_scorer',
    'xgboost.core.Booster', 'xgboost.sklearn.XGBClassifier']
    loaded = load("my-model.skops", trusted=unknown_types)
    print(loaded.score(X_test, y_test))
    0.9666666666666667

    # in memory
    from skops.io import dumps, loads
    serialized = dumps(clf)
    loaded = loads(serialized, trusted=unknown_types)

Note that the ``get_untrusted_types`` function is used to check which types are
not trusted by default. The user can then decide whether to trust them or not.
Before version 0.10, users could pass ``trusted=True`` to skip the
audit phase, which is now removed to encourage users to validate the input
before loading.

Note that everything in the above list is safe to load. We already have many
types included as trusted by default, and some of the above values might be
added to that list in the future.

Once you check the list and you validate that everything in the list is safe,
you can load the file with ``trusted=unknown_types``:

At the moment, we support the vast majority of sklearn estimators. This
includes complex use cases such as :class:`sklearn.pipeline.Pipeline`,
:class:`sklearn.model_selection.GridSearchCV`, classes using objects defined in
Cython such as :class:`sklearn.tree.DecisionTreeClassifier`, and more. If you
discover an sklearn estimator that does not work, please open an issue on the
skops `GitHub page <https://github.com/skops-dev/skops/issues>`__ and let us
know.

At the moment, ``skops`` cannot persist arbitrary Python code. This means if
you have custom functions (say, a custom function to be used with
:class:`sklearn.preprocessing.FunctionTransformer`), it will not work. However,
most ``numpy`` and ``scipy`` functions should work. Therefore, you can save
objects having references to functions or universal functions (ufuncs)
such as ``numpy.sqrt``.

Compression
~~~~~~~~~~~

If file size is an issue, you can compress the file by setting the
``compression`` and ``compresslevel`` arguments to :func:`skops.io.dump` and
:func:`skops.io.dumps`. For example, to compress the file using ``zlib`` with
level 9:

.. code:: python

    from zipfile import ZIP_DEFLATED
    dump(clf, "my-model.skops", compression=ZIP_DEFLATED, compresslevel=9)

Check the documentation of these two arguments under :class:`zipfile.ZipFile`
for more details.

Command Line Interface
----------------------

Skops has a command line interface to:

- convert scikit-learn models persisted with ``Pickle`` to ``Skops`` files.
- update ``Skops`` files to the latest version.

The ``skops`` command is installed together with the package. ``python -m skops``
is equivalent and can be used when the scripts directory of the Python
environment is not on ``PATH``.

``skops convert``
~~~~~~~~~~~~~~~~~

.. warning::
    This command loads the given pickle file(s) to retrieve the objects and
    then saves them to a skops file. Therefore you should only use this on
    files which you absolutely trust.

To convert a file from the command line, use the ``skops convert`` entrypoint.

Below is an example call to convert a file ``my_model.pkl`` to ``my_model.skops``:

.. code:: console

    skops convert my_model.pkl

To convert multiple files, you can use bash commands to iterate the above call.
For example, to convert all ``.pkl`` files in the current directory:

.. code:: console

    for FILE in *.pkl; do skops convert FILE; done

Further help for the different supported options can be found by calling
``skops convert --help`` in a terminal.

``skops update``
~~~~~~~~~~~~~~~~

To update a ``Skops`` file from the command line, use the ``skops update`` command.
Skops will check the protocol version of the file to determine if it needs to be updated to the current version.

The below command is an example on how to create an updated version of a file
``my_model.skops`` and save it as ``my_model-updated.skops``:

.. code-block:: console

    skops update my_model.skops -o my_model-updated.skops

Updating a file requires loading it, and loading is only safe for trusted types.
By default ``skops update`` only loads types that skops trusts, and refuses to
proceed if the file contains other types, printing the offending types. If, after
reviewing them, you trust those types, pass them explicitly with ``--trusted``:

.. code-block:: console

    skops update my_model.skops -o my_model-updated.skops --trusted a.Type b.OtherType

Never pass types to ``--trusted`` without reviewing them first: a malicious file
can declare arbitrary types, and trusting them can lead to arbitrary code
execution on load.

Further help for the different supported options can be found by calling
``skops update --help`` in a terminal.

Visualization
-------------

Skops files can be visualized using :func:`skops.io.visualize`. If you have
a skops file called ``my-model.skops``, you can visualize it like this:

.. code:: python

    import skops.io as sio
    sio.visualize("my-model.skops")

The output could look like this:

.. code::

    root: sklearn.preprocessing._data.MinMaxScaler
    └── attrs: builtins.dict
        ├── feature_range: builtins.tuple
        │   ├── content: json-type(-555)
        │   └── content: json-type(123)
        ├── copy: unsafe_lib.UnsafeType [UNSAFE]
        ├── clip: json-type(false)
        └── _sklearn_version: json-type("1.2.0")

``unsafe_lib.UnsafeType`` was recognized as untrusted and marked.

It's also possible to visualize the object dumped as bytes:

    import skops.io as sio
    my_model = ...
    sio.visualize(sio.dumps(my_model))

There are various options to customize the output. By default, the security of
nodes is color coded if `rich <https://github.com/Textualize/rich>`_ is
installed, otherwise they all have the same color. To install ``rich``, run:

.. code::

    python -m pip install rich

or, when installing skops, install it like this:

    python -m pip install skops[rich]

To disable colors, even if ``rich`` is installed, pass ``use_colors=False`` to
:func:`skops.io.visualize`.

It's also possible to change what colors are being used, e.g. by passing
``visualize(..., color_safe="cyan")`` to change the color for trusted nodes from
green to cyan. The ``rich`` docs list the `supported standard colors
<https://rich.readthedocs.io/en/stable/appendix/colors.html>`_.

Note that the visualization feature is intended to help understand the structure
of the object, e.g. what attributes are identified as untrusted. It is not a
replacement for a proper security check of the included types in the file. In
particular, just because an object's visualization looks innocent does *not*
mean you can just call `sio.load(<file>,
trusted=get_untrusted_types(file=<file>))` on this object -- only pass the
types you really trust to the ``trusted`` argument.

Supported libraries
-------------------

Skops intends to support all of **scikit-learn**, that is, not only its
estimators, but also other classes like cross validation splitters. Furthermore,
most types from **numpy** and **scipy** should be supported, such as (sparse)
arrays, dtypes, random generators, and ufuncs. **pandas** objects, that is
``DataFrame``, ``Series``, the indexes ``Index``, ``RangeIndex``,
``DatetimeIndex``, ``TimedeltaIndex`` and ``CategoricalIndex``, the extension
arrays and extension dtypes of pandas itself, and the scalars ``Timestamp``,
``Timedelta``, ``NA`` and ``NaT``, are supported as well with pandas 2.0 or
later, without time zones. They are stored as the arrays they are made of and
rebuilt through the public pandas constructors, so that no pandas internals end
up in the file, and a file written with one pandas version loads with any
other.

The pandas types are not trusted by default. ``skops.io.PANDAS_TYPES`` holds
the public names of every pandas class skops builds, and is what to pass to
load the pandas objects of a file, along with the other types you trust:

.. code-block:: python

    from skops.io import PANDAS_TYPES, get_untrusted_types, load

    unknown_types = get_untrusted_types(file="my-model.skops")
    # review the names that are not pandas ones
    print(sorted(set(unknown_types) - set(PANDAS_TYPES)))
    loaded = load("my-model.skops", trusted=[*PANDAS_TYPES, MyEstimator])

A loader only accepts the classes it builds, so a file cannot name another
pandas class, or a module of pandas such as its test suite, under a trusted
name. Passing the pandas classes themselves as ``trusted`` works too and stands
for these public names; files written by skops before 0.17 with pandas before
3.0 name some classes by the private module that defines them, e.g.
``pandas.core.series.Series``, which such a class does not cover. The public
names are only accepted on skops' pandas loaders, so trusting them
does not let the generic loaders, which call a class with arguments from the
file, build pandas objects either. For the same reason the pandas classes
themselves, rather than their instances, cannot be saved: a trusted class
object could be called later by another trusted object, with arguments from
the file.

To keep this first version within what fitted estimators hold, a
``MultiIndex``, as made by grouping on several columns, and time zone aware
datetimes, with their ``DatetimeTZDtype`` and aware ``Timestamp`` objects, are
not supported yet: saving them raises an ``UnsupportedTypeException``. Convert
aware datetimes to naive UTC values, e.g. with ``series.dt.tz_convert(None)``
for a column or ``index.tz_convert(None)`` for an index, and keep the zone's
name separately, and a ``MultiIndex`` to columns, e.g. with ``reset_index()``.
Do so before fitting too: some estimators, such as those of
``category_encoders``, keep the dtypes of every input column, and cannot be
saved if one of them is time zone aware.

The dtypes are kept, including the missing value of a string dtype,
``pandas.NA`` or ``NaN``, where the loading pandas version has them: strings
with ``NaN`` as missing value load as object arrays on pandas 2.0, and on 2.1
and 2.2 without pyarrow. The storage of a string dtype, python or pyarrow, is
kept when pyarrow is installed, except that pandas 2.1 and 2.2 have strings
with ``NaN`` as missing value only with pyarrow storage. The ``flags`` of a
``Series`` or ``DataFrame`` are kept too. Their ``attrs`` are not supported:
pandas deep copies them on most operations, into every column, row or group it
hands out, so a ``Series`` or ``DataFrame`` with ``attrs`` cannot be saved;
clear them before saving, or before fitting an estimator that keeps parts of
the data, e.g. with ``obj.attrs = {}``. For the same reason, the name of an
``Index`` or ``Series`` must be a plain label: a ``str``, an ``int``, a
``float``, a ``bool``, ``None``, a numpy bool, integer, float, string or
datetime-like scalar, a ``Timestamp``, a ``Timedelta``, ``pandas.NA`` or
``pandas.NaT``, or a flat tuple of these. Names which subclass ``str`` or
``int``, e.g. the members of a ``str`` or ``int`` enum, are saved as the plain
``str`` or ``int`` they are, as are such strings in a string array. The ``freq`` of an index is not kept, since restoring it would call
pandas' offset constructors with arguments from the file. Arrays pandas shares
between objects, e.g. a ``Series`` built over a numpy array without a copy, or
two columns of a
``DataFrame`` holding one extension array, are saved for each pandas object, so
the loaded pandas objects do not share memory with each other, and a file
naming one array for two pandas objects is refused. The pyarrow backed
arrays and dtypes, those with an ``ArrowDtype``, are not supported yet, and
neither are the period, interval and sparse arrays, dtypes and indexes, the
plain ``NumpyExtensionArray``. Other pandas objects, such as the ``Period``,
``Interval`` and date offset scalars, are saved through their state, as before
pandas was supported, under their own names: :func:`skops.io.get_untrusted_types`
lists them, and trusting one lets the file call its constructor with arguments
of its own, which pandas parses, e.g. as dates or frequencies. Files written by
skops before 0.17 with pandas 3 that saved one of the types above through its
state are refused as possibly malicious; skops 0.16 could not load most of them
back either, so save the original objects again with this version, after
converting a ``MultiIndex`` or time zone aware datetimes as above. A pandas
class used as a parameter, e.g. ``make_column_selector(
dtype_include=pd.CategoricalDtype)``, is one of these: give the dtype by name,
such as ``"category"``, instead. The extension arrays and dtypes of other libraries
are saved through their state under their own class, as any other object.

Apart from this core, we plan to support machine learning libraries commonly
used be the community. So far, we have tested the following libraries:

- `LightGBM <https://lightgbm.readthedocs.io/>`_ (scikit-learn API)
- `XGBoost <https://xgboost.readthedocs.io/en/stable/>`_ (scikit-learn API)
- `CatBoost <https://catboost.ai/en/docs/>`_

If you run into a problem using any of the mentioned libraries, this could mean
there is a bug in skops. Please open an issue on `our issue tracker
<https://github.com/skops-dev/skops/issues>`__ (but please check first if a
corresponding issue already exists).

In terms of security, we do not audit these libraries for security issues.
Therefore, you should only load a skops file containing a model of any of those
libraries if you trust them to be secure. It's not a perfect solution, but it's
still better than trusting pickle files, which anyone can tamper with easily.

Backwards compatibility
-----------------------

Compatibility across skops versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The skops persistence format is in flux, as we steadily work on improving it,
making it more secure and supporting more types. When we make a change that is
incompatible with existing skops files, the protocol will be bumped to the next
higher number (the protocol can be checked in the schema of the skops file). At
the same time, we will ensure that existing skops files with lower protocol
versions still load as always, even if they contained a bug (in which case we
will warn about it). The exceptions are files which a security fix requires to
be refused, for instance because their content no longer matches its own
description; the changelog lists these cases. Therefore, it is generally safe
to assume that your skops files will keep on working with future versions of
skops.

You may want to periodically load and dump old skops files using newer versions
of skops to benefit from the updates to the protocol.

One caveat to the backwards compatibility promise is that the skops files have
to be created based on a release version of skops. If you create skops files
using a skops version installed from, say, the ``main`` git branch, it is
possible to end up in an inconsistent state. Therefore, don't use any
non-release version of skops for creating skops files intended to be loaded with
future skops versions.

Compatibility across sklearn versions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Using skops to load a model saved in one sklearn version and loading it with
another sklearn version is not recommended, because the behavior of the model
may change across versions. In some cases loading the model in a different
version might not be possible due to internal changes in scikit-learn. Such
changes don't happen very often, but they can happen, thus you should be
cautious. To replicate a model trained with one sklearn version using a
different sklearn version, it is advised to retrain the model on the same data
using the same training process.

The potential compatibility issue between sklearn versions is not skops
specific. It is general sklearn behavior which skops cannot avoid. According to
the sklearn `docs on model persistence
<https://scikit-learn.org/stable/model_persistence.html#security-maintainability-limitations>`_:

    While models saved using one version of scikit-learn might load in other
    versions, this is entirely unsupported and inadvisable. It should also be
    kept in mind that operations performed on such data could give different and
    unexpected results.

Roadmap
-------

The safety mechanisms in place prevent running arbitrary code when loading a
file. The loader has been tested across a wide range of sklearn and third-party
estimators and is considered ready for production use.

At the moment, persisting and loading arbitrary C extension types is not
possible, unless a python object wraps around them and handles persistence and
loading via ``__getstate__`` and ``__setstate__``. We plan to develop an API
which would help third party libraries to make their C extension types
``skops`` compatible.

You can check on our `"issue tracker
<https://github.com/skops-dev/skops/labels/persistence>`__ which features are
planned for the near future.
