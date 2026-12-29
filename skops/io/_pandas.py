"""Persistence of pandas objects.

pandas objects are not persisted through ``__reduce__`` or ``__getstate__``:
those expose internals such as block managers, index engines and reference
trackers, which change between pandas versions and cannot be rebuilt from data
alone. Instead, every object is taken apart into the public pieces its
constructor accepts, and rebuilt by calling that constructor with an explicit
dtype, so that no type inference happens on load:

- an :class:`~pandas.Index` is stored as its values and name,
- a :class:`~pandas.Series` as its values, index and name,
- a :class:`~pandas.DataFrame` as its columns, index and one array per column,
- extension arrays as the numpy arrays or scalars they are made of, plus their
  dtype; the numeric and boolean extension dtypes by their class alone, and the
  string, categorical and time zone aware datetime dtypes as their parts,
- a :class:`~pandas.Timestamp` or :class:`~pandas.Timedelta` as the numpy
  scalar of its value, plus the zone of an aware Timestamp, and ``pandas.NA``
  and ``pandas.NaT`` by their names alone.

Values with a numpy dtype are stored as numpy arrays, everything else as lists
of scalars, and strings with their missing values as a single JSON list, see
:class:`_Strings`.

The data of a pandas object, its values, codes, mask or columns, is its own:
the writer saves arrays pandas shares between objects once for each, see
:func:`_own_arrays`, and the loader refuses a file naming one for two objects,
see ``_OWNED_ENTRIES``. Indexes and dtypes, which pandas does not change, may
be shared.

pandas is optional and slow to import, so ``skops.io`` does not import it. The
``get_state`` handlers are registered when the first pandas object is
saved, see :func:`register_if_imported`, and the nodes only import pandas when
they construct an object.

Not preserved: the ``freq`` of datetime-like indexes and arrays, since
restoring it would call pandas' offset constructors with arguments from the
file. Time zones are kept, see :func:`_zone`. A string dtype keeps its
missing value, ``pandas.NA`` or ``NaN``, and its storage, python or pyarrow,
when the loading environment has them, see :func:`_string_dtype`.

Not supported: the pyarrow backed arrays and dtypes, those with an
``ArrowDtype``, whose names pyarrow parses; the string dtype with pyarrow
storage is a string dtype, and supported as one. Not supported yet, to keep
the first version small: the period, interval and sparse arrays, dtypes and
indexes, and the plain ``NumpyExtensionArray`` around a numpy array. They are
refused when saving, and can be added as their own nodes when needed.

The pandas types are not trusted by default, since this support is new; a user
passes :data:`PANDAS_TYPES`, the names of every pandas class the nodes build,
so that any other name in :func:`skops.io.get_untrusted_types` stands out.
Trusting them should mean trusting pandas and nothing else, so loading stays
within pandas' constructors and the data from the file. Every node lists the
public pandas classes it builds, by their name in ``pandas`` or
``pandas.arrays``; a file declaring any other class is refused while it is
read, before anything is constructed, and the built object is checked to be of
the declared class. These names are only accepted on the pandas loaders: a file
declaring one with a generic loader, which would call its constructor with
arguments from the file, is refused, see ``RESERVED_TYPE_LOADERS``. Classes are
looked up in those two namespaces rather than imported from a module the file
names, so a file cannot make the loader import any other part of pandas, such
as its test suite, which ships with it. In
particular, no name from the file is looked up in pandas' registry of extension
dtypes, where any imported library can register a dtype whose parser would
then run, and no time zone name reaches pandas, whose parser can open any
file on disk: a zone is UTC or a fixed offset, built here, or a zoneinfo zone,
which the user trusts as such. The pandas classes themselves cannot be saved,
only their instances: trusting them would let other trusted objects, e.g. a
function transformer, call them later with arguments from the file.
"""

from __future__ import annotations

import datetime
import functools
import json
import pickle
import re
import sys
import warnings
import zoneinfo
from typing import Any, cast

import numpy as np

from ._audit import Node, _check_node_type, get_tree
from ._general import (
    ConstructorFromReduceNode,
    DictNode,
    JsonNode,
    ListNode,
    ObjectNode,
    object_get_state,
)
from ._numpy import NdArrayNode
from ._protocol import PROTOCOL
from ._utils import (
    RESERVED_TYPE_LOADERS,
    LoadContext,
    SaveContext,
    TrustedTypes,
    _get_state,
    _is_pandas_class,
    get_module,
    get_state,
)
from .exceptions import UnsupportedTypeException

# Classes that later pandas versions renamed, mapped to their current name and
# the pandas version that introduced it, so that a file never names a class
# the loading version may not have. An entry can go once the versions before
# the rename are no longer supported. The test suite checks each entry against
# the running pandas version.
_RENAMED_CLASSES = {
    "PandasArray": ("NumpyExtensionArray", "2.1"),
}

_ARROW_UNSUPPORTED = (
    "The pyarrow backed arrays and dtypes of pandas, those with an ArrowDtype,"
    " are not supported yet."
)


def _public_name(cls: type) -> str | None:
    """The name a file holds for a pandas class, or ``None`` if it has none.

    This is also the name a user passes as ``trusted``: the name of the class
    in ``pandas.arrays`` for the array classes and in ``pandas`` for everything
    else, under its current name if it was renamed. pandas 3 reports these as
    ``__module__`` already, but older versions report the defining module, e.g.
    ``pandas.core.series``, and a file must not depend on that, since those
    modules are private and move between versions. The types of ``pandas.NA``
    and ``pandas.NaT`` are named by ``pandas.api.typing``, where pandas 3
    defines them, on every version. Deprecated aliases such as
    ``pandas.arrays.PandasArray`` warn when accessed, hence the suppression.
    """
    import pandas as pd

    if cls is type(pd.NA) or cls is type(pd.NaT):
        return f"pandas.api.typing.{cls.__name__}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for module in (pd.arrays, pd):
            if getattr(module, cls.__name__, None) is cls:
                class_name = _RENAMED_CLASSES.get(cls.__name__, (cls.__name__,))[0]
                return f"{module.__name__}.{class_name}"
    return None


def _nearest_public_name(cls: type) -> str | None:
    # The public name of ``cls`` or of its closest base class that has one,
    # e.g. ``pandas.arrays.ArrowStringArray`` for the private string array
    # classes of some pandas versions.
    for base in cls.__mro__:
        if (name := _public_name(base)) is not None:
            return name
    return None  # pragma: no cover


def _public_trusted(trusted: Any) -> Any:
    # pandas classes passed as ``trusted`` are matched by the public names the
    # file holds, rather than by their defining module, which pandas before 3.0
    # reports, or by an old name.
    if isinstance(trusted, (str, type)):
        trusted = [trusted]
    if not isinstance(trusted, (list, tuple)):
        return trusted
    return [
        (_public_name(entry) or entry)
        if isinstance(entry, type) and _is_pandas_class(entry)
        else entry
        for entry in trusted
    ]


def _supported_name(obj: Any, loader: str, name: str | None = None) -> str:
    """The public name to write for ``obj``, if ``loader`` builds its class.

    Only write a file the loader accepts: a class that is not among the ones
    the node builds, e.g. a private one, or one not supported yet, is refused
    now rather than when the file is loaded.
    """
    cls = type(obj)
    node = NODE_TYPE_MAPPING[(loader, PROTOCOL)]
    name = name or _public_name(cls)
    module, _, class_name = (name or "").rpartition(".")
    if module != node._module or class_name not in node._classes:
        raise UnsupportedTypeException(
            f"Objects of type {get_module(cls)}.{cls.__name__} are not supported yet."
        )
    return f"{module}.{class_name}"


def _pandas_state(
    obj: Any,
    loader: str,
    content: dict[str, Any],
    save_context: SaveContext,
    name: str | None = None,
) -> dict[str, Any]:
    # ``name`` is the public name to write, if it is not the one of the class.
    cls = type(obj)
    # The nodes below rebuild objects with the pandas constructors, so an
    # instance of a subclass defined by another library would silently be
    # loaded as its pandas base class. Refuse those instead.
    if not _is_pandas_class(cls):
        raise UnsupportedTypeException(
            f"{get_module(cls)}.{cls.__name__} is a subclass of a pandas type"
            " defined outside pandas, which is not supported: it would be loaded"
            " as its pandas base class."
        )

    module, _, class_name = _supported_name(obj, loader, name).rpartition(".")
    # The owned entries are prepared in order, after the entries before them
    # are saved, which may hold the same arrays, e.g. an index made from a
    # column. An object saved again, e.g. in ``[s, s]``, takes the arrays
    # prepared the first time, which are then saved as references, rather
    # than copies of its own arrays.
    memo = cast(Any, save_context.memo)
    if loader in _WITH_ATTRS and memo.get(_IN_ATTRS):
        raise UnsupportedTypeException(_ATTRS_MESSAGE)
    prepared = memo.setdefault(_PREPARED_DATA, {})
    owned = prepared.setdefault(id(obj), {})
    state_content = {}
    for key, value in content.items():
        if key in _OWNED_ENTRIES:
            if key not in owned:
                owned[key] = _own_arrays(value, save_context)
            value = owned[key]
        memo[_IN_ATTRS] = memo.get(_IN_ATTRS, 0) + (key == "attrs")
        try:
            state_content[key] = get_state(value, save_context)
        finally:
            memo[_IN_ATTRS] -= key == "attrs"
    return {
        "__class__": class_name,
        "__module__": module,
        "__loader__": loader,
        "content": state_content,
    }


def _own_arrays(value: Any, save_context: SaveContext) -> Any:
    """``value``, a copy if it is an array already saved.

    The arrays of a pandas object, numpy or extension arrays, are written for
    it alone, see ``_OWNED_ENTRIES``. pandas shares them between objects, e.g.
    a Series built over a numpy array without a copy before pandas 3, or the
    columns of ``df.assign(b=df["a"])`` holding one extension array. A list,
    the columns of a DataFrame or the codes of a MultiIndex, is checked item
    by item, including for an array repeated in it.
    """
    import pandas as pd

    arrays = (np.ndarray, pd.api.extensions.ExtensionArray)
    if isinstance(value, arrays):
        return value.copy() if id(value) in save_context.memo else value
    if type(value) is list:
        seen: set[int] = set()
        items = []
        for item in value:
            if isinstance(item, arrays):
                repeated = id(item) in seen or id(item) in save_context.memo
                seen.add(id(item))
                item = item.copy() if repeated else item
            items.append(item)
        return items
    return value


def _values(obj: Any) -> Any:
    # The array behind an Index or Series: a numpy array for numpy dtypes, the
    # extension array otherwise.
    if isinstance(obj.dtype, np.dtype):
        if obj.dtype.kind == "V":
            raise UnsupportedTypeException(
                f"pandas objects of dtype {obj.dtype} are not supported."
            )
        return _strings_or_array(obj.to_numpy())
    return obj.array


def _is_string_item(item: Any) -> bool:
    # a str, or a missing value, None or NaN
    return type(item) is str or item is None or (type(item) is float and item != item)


class _Strings:
    """A 1-d object array of strings and missing values, saved as a JSON list.

    Saved as an object array, every string would be a node of its own, many
    times the size of the string and slow to load, and columns of strings are
    common: they are object arrays before pandas 3, and the values of every
    string array.
    """

    def __init__(self, items: list[Any]) -> None:
        self.items = items


def _strings_or_array(values: np.ndarray) -> Any:
    # ``values`` as ``_Strings`` if it is a 1-d object array of strings and
    # missing values only, as it is otherwise
    if values.dtype != object or values.ndim != 1:
        return values
    items = values.tolist()
    if not all(_is_string_item(item) for item in items):
        return values
    return _Strings(items)


def strings_get_state(obj: _Strings, save_context: SaveContext) -> dict[str, Any]:
    # NaN is written as the NaN of Python's json module, which reads it back
    return {
        "__class__": "list",
        "__module__": "builtins",
        "__loader__": "JsonNode",
        "content": json.dumps(obj.items),
        "is_json": True,
    }


def _array_values(values: Any) -> Any:
    """The loaded values of an Index, Series, column or array, checked.

    The object array of a JSON list from ``strings_get_state``, or a
    one-dimensional numpy or extension array. Anything else is refused, in
    particular a numpy scalar, which pandas would repeat for every label of
    a long index, e.g. a ``RangeIndex`` of a billion labels, which takes no
    space in the file.
    """
    import pandas as pd

    if isinstance(values, list) and all(_is_string_item(v) for v in values):
        array = np.empty(len(values), dtype=object)
        array[:] = values
        return array
    # numpy arrays exactly, the writer saving no subclass: a masked array, for
    # instance, is trusted by default and would wrap an array of another object
    is_array = type(values) is np.ndarray or isinstance(
        values, pd.api.extensions.ExtensionArray
    )
    if is_array and values.ndim == 1:
        _check_item_size(values)
        return values
    raise ValueError(
        "Expected a one-dimensional array or a list of strings and missing"
        f" values, got {type(values).__name__}. This is probably due to a"
        " corrupted or a malicious file."
    )


def _check_item_size(values: Any) -> None:
    # Numpy dtypes skops never writes for pandas values, which pandas turns
    # into far more memory than the file holds: items of no bytes, e.g. "<U0",
    # any number of which fit in a few hundred bytes; fixed width strings,
    # which become a Python object per item, strings being saved as lists;
    # void items; and dates and durations in another byte order, which pandas
    # converts.
    dtype = values.dtype
    if isinstance(dtype, np.dtype) and (
        dtype.kind in "VU"
        or (dtype.itemsize == 0 and len(values))
        or (dtype.kind in "Mm" and not dtype.isnative)
    ):
        raise ValueError(
            f"Arrays of dtype {dtype} cannot be loaded as pandas values. This is"
            " probably due to a corrupted or a malicious file."
        )


def _numpy_1d(values: Any, what: str) -> np.ndarray:
    # ``values`` if it is a one-dimensional numpy array, see _array_values
    if type(values) is not np.ndarray or values.ndim != 1:
        raise ValueError(
            f"The {what} must be a one-dimensional array, got"
            f" {type(values).__name__}. This is probably due to a corrupted or a"
            " malicious file."
        )
    _check_item_size(values)
    return values


def _is_lexsorted(codes: list[np.ndarray]) -> bool:
    # Whether the rows of ``codes``, one array per level, are in lexicographic
    # order, which a MultiIndex's sortorder claims for its first levels.
    if not codes or len(codes[0]) < 2:
        return True
    undecided = np.ones(len(codes[0]) - 1, dtype=bool)
    for level_codes in codes:
        previous, following = level_codes[:-1], level_codes[1:]
        if np.any(undecided & (following < previous)):
            return False
        undecided &= following == previous
    return True


def index_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    content = {"values": _values(obj), "name": obj.name}
    return _pandas_state(obj, "PandasIndexNode", content, save_context)


def range_index_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    content = {"start": obj.start, "stop": obj.stop, "step": obj.step, "name": obj.name}
    return _pandas_state(obj, "PandasRangeIndexNode", content, save_context)


def multi_index_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    import pandas as pd

    # A RangeIndex level is saved as a plain index, see PandasMultiIndexNode.
    levels = [
        pd.Index(np.asarray(level)) if isinstance(level, pd.RangeIndex) else level
        for level in obj.levels
    ]
    content = {
        "levels": levels,
        "codes": list(obj.codes),
        "sortorder": obj.sortorder,
        "names": list(obj.names),
    }
    return _pandas_state(obj, "PandasMultiIndexNode", content, save_context)


def _frame_content(obj: Any) -> dict[str, Any]:
    # The metadata of a Series or DataFrame: ``attrs``, a dict of anything,
    # and the one flag pandas has.
    return {
        "attrs": dict(obj.attrs),
        "allows_duplicate_labels": obj.flags.allows_duplicate_labels,
    }


def _with_frame_content(obj: Any, content: dict[str, Any]) -> Any:
    allows_duplicate_labels = content["allows_duplicate_labels"]
    if not isinstance(allows_duplicate_labels, bool):
        raise ValueError(
            "allows_duplicate_labels must be a bool. This is probably due to a"
            " corrupted or a malicious file."
        )
    if not allows_duplicate_labels:
        # raises if the labels are not unique
        obj = obj.set_flags(allows_duplicate_labels=False)
    obj.attrs = content["attrs"]
    return obj


def series_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    content = {
        "values": _values(obj),
        "index": obj.index,
        "name": obj.name,
        **_frame_content(obj),
    }
    return _pandas_state(obj, "PandasSeriesNode", content, save_context)


def dataframe_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # Columns sharing one array are each written on their own, see _own_arrays.
    data = [_values(obj.iloc[:, i]) for i in range(obj.shape[1])]
    content = {
        "columns": obj.columns,
        "index": obj.index,
        "data": data,
        **_frame_content(obj),
    }
    return _pandas_state(obj, "PandasDataFrameNode", content, save_context)


_FIXED_OFFSET = re.compile(r"^UTC([+-])(\d{2}):(\d{2})(?::(\d{2}))?$")


def _zone(tz: Any) -> str | zoneinfo.ZoneInfo:
    """The time zone of a pandas object, as it is saved.

    "UTC" and fixed offsets, as "UTC+01:00" or "UTC+00:19:32" with seconds,
    are stored by that name and built by skops when loading, without looking
    anything up. A named zone is saved as a ``zoneinfo.ZoneInfo``, which the
    user trusts explicitly, since loading it reads the zone's data from the
    system's time zone database: ``get_untrusted_types`` lists it. A pytz
    zone, the default of pandas before 3.0, is saved as the zoneinfo zone of
    its name. Other zones, e.g. those of dateutil, cannot be saved.
    """
    if isinstance(tz, zoneinfo.ZoneInfo):
        try:
            tz.__reduce__()
        except pickle.PicklingError as err:
            # Created with ``ZoneInfo.from_file``: its key, if it has one,
            # need not describe its data, and the key is all the file holds.
            # Refused like ``skops.io`` refuses such objects on their own.
            raise UnsupportedTypeException(
                "ZoneInfo objects created with ZoneInfo.from_file are not"
                " supported, since their time zone data cannot be loaded from a"
                " key; create the zone with ZoneInfo(key) instead."
            ) from err
        # a subclass, e.g. pendulum's, as the zone of its key
        return tz if type(tz) is zoneinfo.ZoneInfo else zoneinfo.ZoneInfo(tz.key)
    if type(tz).__module__.partition(".")[0] == "dateutil" and type(tz).__name__ in (
        "tzlocal",
        "tzwinlocal",
    ):
        # the zone of the machine, which a fixed offset would misrepresent
        raise UnsupportedTypeException(
            f"The time zone {tz!r} is the local zone of the machine and cannot be"
            " saved; use zoneinfo.ZoneInfo with the name of the zone instead."
        )
    name = getattr(tz, "zone", None)
    if name is not None and name != "UTC":
        return zoneinfo.ZoneInfo(name)
    offset = tz.utcoffset(None)
    if offset is None or offset.microseconds:
        raise UnsupportedTypeException(
            f"The time zone {tz!r} cannot be saved: only UTC, fixed offsets of"
            " whole seconds and zoneinfo zones can. Zones of dateutil are not"
            " supported; use zoneinfo.ZoneInfo with the name of the zone instead."
        )
    seconds = int(offset.total_seconds())
    if seconds == 0:
        return "UTC"
    sign, seconds = ("-", -seconds) if seconds < 0 else ("+", seconds)
    name = f"UTC{sign}{seconds // 3600:02d}:{seconds % 3600 // 60:02d}"
    if seconds % 60:
        name += f":{seconds % 60:02d}"
    return name


def _timezone(value: Any) -> datetime.tzinfo:
    # The time zone of a loaded pandas object, see _zone: a zoneinfo zone,
    # which its own node built and the user trusted, or "UTC" or a fixed
    # offset, built here. No name from the file reaches pandas, whose parser
    # would also accept "tzlocal()" and "dateutil/<path>", the latter opening
    # any file on disk.
    message = "This is probably due to a corrupted or a malicious file."
    if isinstance(value, zoneinfo.ZoneInfo):
        return value
    if not isinstance(value, str):
        raise ValueError(f"{value!r} is not a time zone. {message}")
    if value == "UTC":
        return datetime.timezone.utc
    match = _FIXED_OFFSET.match(value)
    if not match:
        raise ValueError(
            f"{value!r} is neither UTC nor a fixed offset, the only time zones"
            f" stored by name. {message}"
        )
    sign, hours, minutes, seconds = match.groups()
    offset = datetime.timedelta(
        hours=int(hours), minutes=int(minutes), seconds=int(seconds or 0)
    )
    try:
        return datetime.timezone(-offset if sign == "-" else offset)
    except ValueError as err:
        # beyond the 24 hours datetime.timezone accepts
        raise ValueError(f"{value!r} is not a valid fixed offset. {message}") from err


def numpy_backed_array_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # DatetimeArray and TimedeltaArray wrap a numpy array.
    # Time zone aware datetimes are stored as naive UTC values plus the zone,
    # since ``to_numpy`` would otherwise give an array of Timestamp objects.
    tz = getattr(obj, "tz", None)
    values = obj if tz is None else obj.tz_convert("UTC").tz_localize(None)
    content = {
        "values": values.to_numpy(),
        "tz": None if tz is None else _zone(tz),
    }
    return _pandas_state(obj, "PandasNumpyBackedArrayNode", content, save_context)


def timestamp_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # A Timestamp as the numpy datetime64 of its value, which keeps its unit
    # and its nanoseconds, in UTC when it is aware, plus the name of its zone.
    tz = obj.tz
    value = obj if tz is None else obj.tz_convert("UTC").tz_localize(None)
    content = {
        "value": value.to_datetime64(),
        "tz": None if tz is None else _zone(tz),
    }
    return _pandas_state(obj, "PandasTimestampNode", content, save_context)


def timedelta_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    content = {"value": obj.to_timedelta64()}
    return _pandas_state(obj, "PandasTimedeltaNode", content, save_context)


def na_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # ``pandas.NA`` is a singleton, so nothing but its name is stored.
    return _pandas_state(obj, "PandasNANode", {}, save_context)


def nat_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # ``pandas.NaT`` is a singleton too, which pandas recognises as missing by
    # identity: a copy built from its state, as the generic path would, is not
    # missing to ``pandas.isna`` and acts as the year 1 in arithmetic.
    return _pandas_state(obj, "PandasNaTNode", {}, save_context)


def masked_array_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # IntegerArray, FloatingArray and BooleanArray: a numpy array of values and
    # a boolean mask of the missing entries, which is what their constructor
    # takes. Masked positions hold arbitrary values, so they are zeroed.
    numpy_dtype = obj.dtype.numpy_dtype
    content = {
        "values": obj.to_numpy(dtype=numpy_dtype, na_value=numpy_dtype.type(0)),
        "mask": obj.isna(),
    }
    return _pandas_state(obj, "PandasMaskedArrayNode", content, save_context)


def categorical_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    content = {"codes": obj.codes, "dtype": obj.dtype}
    return _pandas_state(obj, "PandasCategoricalNode", content, save_context)


def extension_array_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # Any other extension array, of which only the string arrays are
    # supported: stored as their scalars, with ``None`` for missing values,
    # plus their dtype. They are named by their storage, since some pandas
    # versions have private string array classes.
    import pandas as pd

    if isinstance(obj.dtype, pd.ArrowDtype):
        raise UnsupportedTypeException(_ARROW_UNSUPPORTED)
    name = None
    if isinstance(obj.dtype, pd.StringDtype):
        storage = obj.dtype.storage
        name = "pandas.arrays." + (
            "StringArray" if storage == "python" else "ArrowStringArray"
        )
    # refused before the conversion below, which costs a Python object per item
    _supported_name(obj, "PandasExtensionArrayNode", name)
    values = obj.to_numpy(dtype=object, na_value=None)
    content = {"values": _strings_or_array(values), "dtype": obj.dtype}
    return _pandas_state(
        obj, "PandasExtensionArrayNode", content, save_context, name=name
    )


def extension_dtype_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # The numeric and boolean extension dtypes have no state: their class is
    # all there is to store. The others are stored as parts below, and any
    # other one is not supported.
    import pandas as pd

    if isinstance(obj, pd.ArrowDtype):
        raise UnsupportedTypeException(_ARROW_UNSUPPORTED)
    return _pandas_state(obj, "PandasExtensionDtypeNode", {}, save_context)


def string_dtype_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # The name of a string dtype leaves out how it behaves: "string" is the
    # name of the dtype with pandas.NA as missing value on every version, but
    # also of the one with NaN on pandas 2.1 and 2.2, whose storage is
    # "pyarrow_numpy". The storage and the missing value are stored instead.
    na_value = obj.na_value
    content = {
        "storage": "python" if obj.storage == "python" else "pyarrow",
        "na_value": "NaN" if isinstance(na_value, float) else "NA",
    }
    return _pandas_state(obj, "PandasStringDtypeNode", content, save_context)


def _string_dtype(storage: str, nan: bool) -> Any:
    """The string dtype closest to a saved one that this pandas version has.

    The missing value, ``pandas.NA`` or ``NaN``, decides how the strings
    behave, e.g. whether comparisons return booleans or ``NA``, and is always
    kept. The storage, python or pyarrow, holds the same values, and is kept
    when pyarrow is installed.

    pandas 2.3 and later have ``NaN`` strings of both storages, 2.1 and 2.2 only
    with pyarrow, under the storage name "pyarrow_numpy", and 2.0 not at all.
    Without such a dtype, strings with ``NaN`` as missing value are object
    arrays of strings, which is how pandas keeps them without a string dtype.
    """
    import pandas as pd

    candidates = [storage, "python"] if storage == "pyarrow" else ["python"]
    for candidate in candidates:
        try:
            if not nan:
                return pd.StringDtype(candidate)
            return pd.StringDtype(candidate, na_value=np.nan)
        except ImportError:
            # pyarrow is not installed
            continue
        except TypeError:
            # pandas before 2.3, which has no ``na_value``
            break
    try:
        return pd.StringDtype("pyarrow_numpy")
    except (ImportError, ValueError):
        return np.dtype(object)


def datetime_tz_dtype_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    content = {"unit": obj.unit, "tz": _zone(obj.tz)}
    return _pandas_state(obj, "PandasDatetimeTZDtypeNode", content, save_context)


def categorical_dtype_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    import pandas as pd

    # The string form of a categorical dtype does not include its categories.
    # pandas keeps the flag as given, e.g. a numpy bool, which would be saved
    # as an array; None, for no categories, stays None
    ordered = None if obj.ordered is None else bool(obj.ordered)
    categories = obj.categories
    if isinstance(categories, pd.RangeIndex):
        # loaded as a plain index, see PandasCategoricalDtypeNode
        categories = pd.Index(np.asarray(categories))
    content = {"categories": categories, "ordered": ordered}
    return _pandas_state(obj, "PandasCategoricalDtypeNode", content, save_context)


# The key under which the loaders record, in the memo of the load context, the
# nodes in the entries of _OWNED_ENTRIES: an object no file can name as an
# ``__id__``, nodes being kept there for the whole load.
_OWNED_ARRAYS = object()
# the same for the writer, under which _pandas_state keeps the owned entries
# it prepared for each object
_PREPARED_DATA = object()
# and under which it counts the ``attrs`` being saved, see _ATTRS_MESSAGE
_IN_ATTRS = object()

# The loaders of the objects with ``attrs``, which may not hold such objects:
# pandas deep copies ``attrs`` on most operations, and a Series or DataFrame
# deep copies its own ``attrs`` afresh, so objects a file shares between
# them, a few bytes each, would be copied once per path to them, a number
# doubling with each level.
_WITH_ATTRS = ("PandasSeriesNode", "PandasDataFrameNode")
_ATTRS_MESSAGE = (
    "The attrs of a pandas Series or DataFrame cannot hold a Series or a DataFrame."
)

# The entries holding the data of a pandas object, each node of which, or of
# the list it holds, belongs to that object alone: a file naming one array for
# many objects through its ``__id__`` costs nothing, while pandas may copy it
# for each, e.g. to convert strings, codes or byte orders, or to consolidate
# the columns of a DataFrame. Whatever the node claims to be, since a JSON node
# declared as a ``str`` may hold a list. The writer writes them so, see
# _own_arrays. Other entries, e.g. an index or the dtype, may be shared: they
# are built once, and pandas does not change them.
_OWNED_ENTRIES = ("values", "codes", "mask", "data")

# the end of the messages of the loaders' errors
_CORRUPTED = "This is probably due to a corrupted or a malicious file."


def _check_attrs(attrs: Node) -> None:
    # See _WITH_ATTRS. Every node is visited once, so that this costs what
    # the file holds, whatever the objects it shares.
    seen: set[int] = set()
    stack: list[Any] = [attrs]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
            continue
        if isinstance(node, dict):
            stack.extend(node.values())
            continue
        if not isinstance(node, Node) or id(node) in seen:
            continue
        seen.add(id(node))
        if type(node).__name__ in _WITH_ATTRS:
            raise ValueError(f"{_ATTRS_MESSAGE} {_CORRUPTED}")
        stack.extend(node.children.values())
        stack.append(getattr(node, "cached", None))


class _PandasNode(Node):
    """Base class of the pandas nodes.

    The children are the entries of ``state["content"]``. ``_allowed_types``
    of each subclass names every entry and the node types it may hold, which
    is checked while the file is read, and ``_build`` builds the object from
    the constructed children.

    The audit trusts the class a file declares, so the declared class has to
    be one the loader builds: ``_module`` and ``_classes`` of each subclass
    name them by their public names, see :func:`_public_name`, the declaration
    is checked while the file is read, and the built object is checked to be
    of the declared class, see ``_built_name``. The dump functions only write
    these names, see :func:`_pandas_state`.
    """

    _module: str = "pandas"
    _classes: tuple[str, ...] = ()

    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self._load_context = load_context
        self._content: dict[str, Any] | None = None
        trusted = _public_trusted(trusted)
        self.trusted = self._get_trusted(trusted, [])
        declared_ok = (
            self.module_name == self._module and self.class_name in self._classes
        )
        if not declared_ok:
            raise ValueError(
                f"{self.module_name}.{self.class_name} is not a class"
                f" {type(self).__name__} builds. This is probably due to a"
                " corrupted or a malicious file."
            )
        allowed_types = self._allowed_types()
        if not isinstance(state.get("content"), dict):
            raise ValueError(
                f"The content of {self.module_name}.{self.class_name} must be a"
                " dict. This is probably due to a corrupted or a malicious file."
            )
        if set(state["content"]) != set(allowed_types):
            raise ValueError(
                f"Expected the entries {sorted(allowed_types)}, got"
                f" {sorted(state['content'])}. This is probably due to a corrupted"
                " or a malicious file."
            )
        self.content = {
            key: get_tree(
                value, load_context, trusted=trusted, allowed_types=allowed_types[key]
            )
            for key, value in state["content"].items()
        }
        self.children = dict(self.content)
        if "attrs" in self.content:
            _check_attrs(self.content["attrs"])
        for key, item_types in self._list_item_types().items():
            for node in cast(ListNode, self.content[key]).content:
                _check_node_type(type(node), item_types)
        self._check_own_arrays()
        zone = self.content.get("tz")
        if isinstance(zone, ConstructorFromReduceNode) and (
            f"{zone.module_name}.{zone.class_name}" != "zoneinfo.ZoneInfo"
        ):
            raise ValueError(
                "A time zone must be UTC, a fixed offset or a zoneinfo.ZoneInfo."
                " This is probably due to a corrupted or a malicious file."
            )

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        # The node types each entry may hold, ``None`` for any: names for
        # instance can be any hashable.
        raise NotImplementedError  # pragma: no cover

    def _list_item_types(self) -> dict[str, tuple[type[Node], ...]]:
        # The node types the items of each list entry may hold, checked as the
        # file is read; a list entry not named here may hold anything.
        return {}

    def _check_own_arrays(self) -> None:
        # See _OWNED_ENTRIES. A node named again by its ``__id__`` is the same
        # node, see get_tree.
        memo = cast(Any, self._load_context.memo)
        owned = memo.setdefault(_OWNED_ARRAYS, set())
        for key in _OWNED_ENTRIES:
            child = self.content.get(key)
            if child is None:
                continue
            nodes = [child]
            if isinstance(child, ListNode):
                nodes += child.content
            for node in nodes:
                if id(node) in owned:
                    raise ValueError(
                        f"An array of {self.module_name}.{self.class_name} is"
                        " also an array of another object. This is probably due"
                        " to a corrupted or a malicious file."
                    )
                owned.add(id(node))

    def _construct_content(self) -> dict[str, Any]:
        # constructed once, in _construct, before the build
        if self._content is None:
            self._content = {
                key: node.construct() for key, node in self.content.items()
            }
        return self._content

    def _build(self):
        raise NotImplementedError  # pragma: no cover

    def _built_name(self, obj: Any) -> str | None:
        # The public name of the built object, which has to be the declared
        # one. Loaders whose class follows the environment override this.
        return _public_name(type(obj))

    def _construct(self):
        # The children first: their errors, e.g. of a trusted object in the
        # attrs of a Series, are their own.
        self._construct_content()
        try:
            obj = self._build()
        except (TypeError, NotImplementedError, OverflowError, ValueError) as err:
            # pandas refusing values skops never writes, e.g. a float16 index;
            # the errors of skops' own checks say so already
            if isinstance(err, ValueError) and _CORRUPTED in str(err):
                raise
            raise ValueError(
                f"The data of {self.module_name}.{self.class_name} cannot be"
                f" built: {err}. This is probably due to a corrupted or a"
                " malicious file."
            ) from err
        declared = f"{self.module_name}.{self.class_name}"
        built = self._built_name(obj)
        if built != declared:
            raise ValueError(
                f"The file declares {declared}, but its data builds"
                f" {built or get_module(type(obj)) + '.' + type(obj).__name__}."
                " This is probably due to a corrupted or a malicious file."
            )
        return obj


class PandasIndexNode(_PandasNode):
    # ``pd.Index`` returns the subclass for the dtype of the values
    _classes = (
        "Index",
        "DatetimeIndex",
        "TimedeltaIndex",
        "CategoricalIndex",
    )

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {"values": _VALUES_NODES, "name": None}

    def _build(self):
        import pandas as pd

        content = self._construct_content()
        values = _array_values(content["values"])
        if values.dtype.kind == "S":
            # pandas makes an object per item of an index of bytes, and the
            # writer saves none: pandas keeps bytes labels in object arrays
            raise ValueError(
                f"An index cannot hold values of dtype {values.dtype}. {_CORRUPTED}"
            )
        # The dtype is passed to prevent inference, and ``tupleize_cols`` keeps
        # an object Index of tuples from becoming a MultiIndex.
        return pd.Index(
            values,
            dtype=values.dtype,
            name=content["name"],
            tupleize_cols=False,
            copy=False,
        )


class PandasRangeIndexNode(_PandasNode):
    _classes = ("RangeIndex",)

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {
            "start": (JsonNode,),
            "stop": (JsonNode,),
            "step": (JsonNode,),
            "name": None,
        }

    def _build(self):
        import pandas as pd

        content = self._construct_content()
        start, stop, step = content["start"], content["stop"], content["step"]
        try:
            if not all(type(x) is int for x in (start, stop, step)) or step == 0:
                raise TypeError
            # a range whose length does not fit in an int64 cannot be indexed
            len(range(start, stop, step))
        except (TypeError, OverflowError) as err:
            raise ValueError(
                f"RangeIndex({start!r}, {stop!r}, {step!r}) is not a valid range"
                " index. This is probably due to a corrupted or a malicious file."
            ) from err
        return pd.RangeIndex(start, stop, step, name=content["name"])


class PandasMultiIndexNode(_PandasNode):
    _classes = ("MultiIndex",)

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {
            "levels": (ListNode,),
            "codes": (ListNode,),
            "sortorder": (JsonNode,),
            "names": (ListNode,),
        }

    def _list_item_types(self) -> dict[str, tuple[type[Node], ...]]:
        # Not a RangeIndex level, which holds any number of labels in a few
        # bytes, all of which pandas materialises on first use, e.g. a repr;
        # the writer saves one as a plain index.
        return {"levels": (PandasIndexNode,), "codes": (NdArrayNode,)}

    def _build(self):
        import pandas as pd

        content = self._construct_content()
        levels, codes = content["levels"], content["codes"]
        sortorder = content["sortorder"]
        # The checks of pandas' verify_integrity, done here and over the
        # codes, which cost what the file holds.
        message = _CORRUPTED
        codes = [
            _numpy_1d(level_codes, "codes of a MultiIndex") for level_codes in codes
        ]
        if len(levels) != len(codes) or len({len(c) for c in codes}) > 1:
            raise ValueError(
                f"A MultiIndex needs codes of one length for each level. {message}"
            )
        # A level may hold a missing value, once since levels are unique, with
        # codes pointing at it, e.g. after groupby(..., dropna=False).
        for level, level_codes in zip(levels, codes):
            if level_codes.dtype.kind not in "iu" or not level.is_unique:
                raise ValueError(
                    "The codes of a MultiIndex must be integers into levels of"
                    f" unique values. {message}"
                )
            if len(level_codes) and (
                level_codes.min() < -1 or level_codes.max() >= len(level)
            ):
                raise ValueError(
                    f"The codes of a MultiIndex are out of range. {message}"
                )
        if sortorder is not None and (
            type(sortorder) is not int
            or not 0 <= sortorder <= len(levels)
            or not _is_lexsorted(codes[:sortorder])
        ):
            raise ValueError(
                f"The sortorder {sortorder!r} does not hold for the codes. {message}"
            )
        return pd.MultiIndex(
            levels=levels,
            codes=codes,
            sortorder=sortorder,
            names=content["names"],
            verify_integrity=False,
        )


class PandasSeriesNode(_PandasNode):
    _classes = ("Series",)

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {
            "values": _VALUES_NODES,
            "index": _INDEX_NODES,
            "name": None,
            "attrs": (DictNode,),
            "allows_duplicate_labels": (JsonNode,),
        }

    def _build(self):
        import pandas as pd

        content = self._construct_content()
        values, index = _array_values(content["values"]), content["index"]
        if len(values) != len(index):
            raise ValueError(
                f"A Series of {len(values)} values cannot have an index of"
                f" {len(index)} labels. This is probably due to a corrupted or a"
                " malicious file."
            )
        name = content["name"]
        series = pd.Series(
            values, index=index, dtype=values.dtype, name=name, copy=False
        )
        return _with_frame_content(series, content)


class PandasDataFrameNode(_PandasNode):
    _classes = ("DataFrame",)

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {
            "columns": _INDEX_NODES,
            "index": _INDEX_NODES,
            "data": (ListNode,),
            "attrs": (DictNode,),
            "allows_duplicate_labels": (JsonNode,),
        }

    def _list_item_types(self) -> dict[str, tuple[type[Node], ...]]:
        return {"data": _VALUES_NODES}

    def _build(self):
        import pandas as pd

        content = self._construct_content()
        index, column_labels = content["index"], content["columns"]
        data = [_array_values(values) for values in content["data"]]
        # Checked before building anything: pd.concat pads columns of
        # different lengths, so one long column and many short ones would
        # take rows times columns of memory before the index is assigned.
        lengths = {len(values) for values in data}
        if len(data) != len(column_labels) or lengths - {len(index)}:
            raise ValueError(
                f"A DataFrame of {len(index)} rows and {len(column_labels)}"
                f" columns cannot hold {len(data)} columns of"
                f" {sorted(lengths)} rows. This is probably due to a corrupted or"
                " a malicious file."
            )
        if data:
            # Series with the dtypes of the values, so that nothing is inferred,
            # and without copying the arrays just read from the file
            columns = {
                i: pd.Series(values, dtype=values.dtype, copy=False)
                for i, values in enumerate(data)
            }
            frame = pd.DataFrame(columns, copy=False)
            frame.index = index
        else:
            frame = pd.DataFrame(index=index)
        frame.columns = column_labels
        return _with_frame_content(frame, content)


# the units of datetime and timedelta values pandas keeps as they are
_UNITS = {(unit, 1) for unit in ("s", "ms", "us", "ns")}


class PandasNumpyBackedArrayNode(_PandasNode):
    _module = "pandas.arrays"
    _classes = ("DatetimeArray", "TimedeltaArray")

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {"values": (NdArrayNode,), "tz": _TZ_NODES}

    def _build(self):
        import pandas as pd

        content = self._construct_content()
        values, tz = _array_values(content["values"]), content["tz"]
        # A DatetimeArray or TimedeltaArray, which ``pd.array`` infers from the
        # dtype of the values on every pandas version.
        kind = "M" if self.class_name == "DatetimeArray" else "m"
        if values.dtype.kind != kind:
            raise ValueError(
                f"The values of a {self.class_name} must have a {np.dtype(kind)}"
                " dtype. This is probably due to a corrupted or a malicious file."
            )
        if tz is not None and kind == "m":
            raise ValueError(
                "A TimedeltaArray has no time zone. This is probably due to a"
                " corrupted or a malicious file."
            )
        unit = np.datetime_data(values.dtype)
        if unit not in _UNITS or not values.dtype.isnative:
            # pandas converts other units and byte orders, a copy per array,
            # or refuses them, and skops writes none of them
            raise ValueError(
                f"The values of a {self.class_name} have an unsupported unit,"
                f" {values.dtype}. This is probably due to a corrupted or a"
                " malicious file."
            )
        array = pd.array(values, copy=False)
        if tz is not None:
            array = array.tz_localize("UTC").tz_convert(_timezone(tz))
        return array


class PandasTimestampNode(_PandasNode):
    _classes = ("Timestamp",)

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {"value": (NdArrayNode,), "tz": _TZ_NODES}

    def _build(self):
        import pandas as pd

        content = self._construct_content()
        if not isinstance(content["value"], np.datetime64):
            raise ValueError(
                "The value of a Timestamp must be a numpy datetime64. This is"
                " probably due to a corrupted or a malicious file."
            )
        stamp = pd.Timestamp(content["value"])
        if content["tz"] is not None:
            stamp = stamp.tz_localize("UTC").tz_convert(_timezone(content["tz"]))
        return stamp


class PandasTimedeltaNode(_PandasNode):
    _classes = ("Timedelta",)

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {"value": (NdArrayNode,)}

    def _build(self):
        import pandas as pd

        value = self._construct_content()["value"]
        if not isinstance(value, np.timedelta64):
            raise ValueError(
                "The value of a Timedelta must be a numpy timedelta64. This is"
                " probably due to a corrupted or a malicious file."
            )
        return pd.Timedelta(value)


class PandasNANode(_PandasNode):
    # named by pandas.api.typing on every version, see _public_name
    _module = "pandas.api.typing"
    _classes = ("NAType",)

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {}

    def _build(self):
        import pandas as pd

        return pd.NA


class PandasNaTNode(_PandasNode):
    # named by pandas.api.typing on every version, see _public_name
    _module = "pandas.api.typing"
    _classes = ("NaTType",)

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {}

    def _build(self):
        import pandas as pd

        return pd.NaT


class PandasMaskedArrayNode(_PandasNode):
    _module = "pandas.arrays"
    _classes = ("IntegerArray", "FloatingArray", "BooleanArray")

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {"values": (NdArrayNode,), "mask": (NdArrayNode,)}

    def _build(self):
        import pandas as pd

        content = self._construct_content()
        cls = getattr(pd.arrays, self.class_name)
        values = _numpy_1d(content["values"], f"values of a {self.class_name}")
        mask = _numpy_1d(content["mask"], f"mask of a {self.class_name}")
        return cls(values, mask)


class PandasCategoricalNode(_PandasNode):
    _module = "pandas.arrays"
    _classes = ("Categorical",)

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {"codes": (NdArrayNode,), "dtype": (PandasCategoricalDtypeNode,)}

    def _build(self):
        import pandas as pd

        content = self._construct_content()
        codes = _numpy_1d(content["codes"], "codes of a Categorical")
        return pd.Categorical.from_codes(codes, dtype=content["dtype"])


_STRING_ARRAYS = ("StringArray", "ArrowStringArray")


class PandasExtensionArrayNode(_PandasNode):
    # The string arrays, built by ``pd.array`` from their dtype, whose node is
    # audited itself.
    _module = "pandas.arrays"
    _classes = _STRING_ARRAYS

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        # Only a string dtype: with another one, pd.array would parse the
        # values as dates or integers, or materialise the categories of a
        # categorical dtype, before the class of the result is checked.
        # The values are the list of strings the writer saves, not an array,
        # whose items pd.array would turn into strings one by one.
        return {"values": (JsonNode,), "dtype": (PandasStringDtypeNode,)}

    def _build(self):
        import pandas as pd

        content = self._construct_content()
        # the declared class follows the storage the file holds
        dtype_node = self.content["dtype"]
        assert isinstance(dtype_node, PandasStringDtypeNode)  # see _allowed_types
        storage = dtype_node.content["storage"].construct()
        if storage != ("python" if self.class_name == "StringArray" else "pyarrow"):
            raise ValueError(
                f"A {self.class_name} cannot have the storage {storage!r}. This"
                " is probably due to a corrupted or a malicious file."
            )
        values, dtype = _array_values(content["values"]), content["dtype"]
        if dtype == np.dtype(object):
            # Strings with NaN as missing value, kept in an object array by
            # pandas versions without such a string dtype: the writer saves
            # missing values as None.
            values = values.copy()
            values[pd.isna(values)] = np.nan
        return pd.array(values, dtype=dtype)

    def _built_name(self, obj: Any) -> str | None:
        # The class of a string array follows the string storage of the
        # environment, and some pandas versions have private subclasses of
        # the public ones, e.g. for the strings with ``NaN`` as missing value.
        # Versions without the string dtype of the file keep the strings in an
        # object array, see PandasExtensionDtypeNode.
        built = _nearest_public_name(type(obj))
        string_arrays = ["pandas.arrays." + name for name in _STRING_ARRAYS]
        if built in string_arrays or (
            built == "pandas.arrays.NumpyExtensionArray"
            and obj.to_numpy().dtype == object
        ):
            return f"{self.module_name}.{self.class_name}"
        return built


class PandasExtensionDtypeNode(_PandasNode):
    # The dtypes without state, built from their class alone.
    _classes = (
        "Int8Dtype",
        "Int16Dtype",
        "Int32Dtype",
        "Int64Dtype",
        "UInt8Dtype",
        "UInt16Dtype",
        "UInt32Dtype",
        "UInt64Dtype",
        "Float32Dtype",
        "Float64Dtype",
        "BooleanDtype",
    )

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {}

    def _build(self):
        import pandas as pd

        # No name is parsed: pandas.api.types.pandas_dtype would look a name up
        # in pandas' registry of extension dtypes, where any imported library
        # can register a dtype whose parser would then run.
        return getattr(pd, self.class_name)()


class PandasStringDtypeNode(_PandasNode):
    _classes = ("StringDtype",)

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {"storage": (JsonNode,), "na_value": (JsonNode,)}

    def _build(self):
        content = self._construct_content()
        storage, na_value = content["storage"], content["na_value"]
        if storage not in ("python", "pyarrow") or na_value not in ("NA", "NaN"):
            raise ValueError(
                f"Unknown string dtype with storage {storage!r} and missing value"
                f" {na_value!r}. This is probably due to a corrupted or a malicious"
                " file."
            )
        return _string_dtype(storage, nan=na_value == "NaN")

    def _built_name(self, obj: Any) -> str | None:
        if obj == np.dtype(object):
            # strings with NaN as missing value where pandas has no such dtype
            return f"{self.module_name}.{self.class_name}"
        return super()._built_name(obj)


class PandasCategoricalDtypeNode(_PandasNode):
    _classes = ("CategoricalDtype",)

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        # Not a RangeIndex, which holds any number of categories in a few
        # bytes, all of which pandas materialises on first use, e.g. a repr;
        # the writer saves one as a plain index.
        return {
            "categories": (PandasIndexNode, PandasMultiIndexNode, JsonNode),
            "ordered": (JsonNode,),
        }

    def _build(self):
        import pandas as pd

        content = self._construct_content()
        categories, ordered = content["categories"], content["ordered"]
        # the writer stores an index, or None, and a bool, or None
        if not (categories is None or isinstance(categories, pd.Index)) or not (
            ordered is None or isinstance(ordered, bool)
        ):
            raise ValueError(
                "The categories of a CategoricalDtype must be an index and its"
                " ordered flag a bool. This is probably due to a corrupted or a"
                " malicious file."
            )
        return pd.CategoricalDtype(categories, ordered=ordered)


class PandasDatetimeTZDtypeNode(_PandasNode):
    _classes = ("DatetimeTZDtype",)

    def _allowed_types(self) -> dict[str, tuple[type[Node], ...] | None]:
        return {"unit": (JsonNode,), "tz": _TZ_NODES}

    def _build(self):
        import pandas as pd

        content = self._construct_content()
        return pd.DatetimeTZDtype(unit=content["unit"], tz=_timezone(content["tz"]))


# The node types the values, the index and the dtype of a pandas object may be
# stored as.
_ARRAY_NODES = (
    NdArrayNode,
    # a list of strings, see _Strings
    JsonNode,
    PandasNumpyBackedArrayNode,
    PandasMaskedArrayNode,
    PandasCategoricalNode,
    PandasExtensionArrayNode,
)
# The values of an Index, a Series or a DataFrame column may also be the
# extension array of another library, saved the generic way, see
# _generic_outside_pandas, whose class the user trusts or not. The generic
# loaders cannot build a pandas class, see RESERVED_TYPE_LOADERS, and the
# values must be an array, see _array_values.
_VALUES_NODES = (*_ARRAY_NODES, ObjectNode, ConstructorFromReduceNode)
_INDEX_NODES = (PandasIndexNode, PandasRangeIndexNode, PandasMultiIndexNode)
# a time zone: UTC or a fixed offset by name, or a zoneinfo zone, see _zone
_TZ_NODES = (JsonNode, ConstructorFromReduceNode)


_registered = False


def _generic_outside_pandas(func):
    """Save extension arrays and dtypes of other libraries the generic way.

    They derive from pandas' extension base classes, so the functions above
    are dispatched for them too, but rebuilding them with the pandas
    constructors would load them as their pandas base class. They are saved
    as they were before pandas was supported, through their state, under
    their own class, which the user then trusts or not.
    """

    @functools.wraps(func)
    def get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
        if not _is_pandas_class(type(obj)):
            return object_get_state(obj, save_context)
        return func(obj, save_context)

    return get_state


def register_if_imported() -> None:
    """Register the ``get_state`` handlers of pandas types, if pandas is imported.

    This is called before every dump. An object can only contain pandas
    objects if pandas has been imported, so checking ``sys.modules`` is
    enough, and skops itself never imports pandas.
    """
    global _registered
    # A test suite may hide pandas with ``sys.modules["pandas"] = None``, or
    # with an import hook: only a module that is there counts.
    pd = sys.modules.get("pandas")
    if _registered or pd is None:
        return

    dispatch_functions = [
        (_Strings, strings_get_state),
        (pd.Index, index_get_state),
        (pd.RangeIndex, range_index_get_state),
        (pd.MultiIndex, multi_index_get_state),
        (pd.Series, series_get_state),
        (pd.DataFrame, dataframe_get_state),
        (pd.api.extensions.ExtensionArray, extension_array_get_state),
        (pd.arrays.DatetimeArray, numpy_backed_array_get_state),
        (pd.arrays.TimedeltaArray, numpy_backed_array_get_state),
        (pd.Timestamp, timestamp_get_state),
        (pd.Timedelta, timedelta_get_state),
        (type(pd.NA), na_get_state),
        (type(pd.NaT), nat_get_state),
        (pd.arrays.IntegerArray, masked_array_get_state),
        (pd.arrays.FloatingArray, masked_array_get_state),
        (pd.arrays.BooleanArray, masked_array_get_state),
        (pd.Categorical, categorical_get_state),
        (pd.api.extensions.ExtensionDtype, extension_dtype_get_state),
        (pd.StringDtype, string_dtype_get_state),
        (pd.CategoricalDtype, categorical_dtype_get_state),
        (pd.DatetimeTZDtype, datetime_tz_dtype_get_state),
    ]
    # StringArray subclasses NumpyExtensionArray, but its numpy form is an
    # object array which loses the string dtype, so it takes the generic path.
    dispatch_functions.append((pd.arrays.StringArray, extension_array_get_state))

    extensions = pd.api.extensions
    extension_types = (extensions.ExtensionArray, extensions.ExtensionDtype)
    for cls, func in dispatch_functions:
        if issubclass(cls, extension_types):
            func = _generic_outside_pandas(func)
        _get_state.register(cls)(func)
    _registered = True


NODE_TYPE_MAPPING = {
    ("PandasIndexNode", PROTOCOL): PandasIndexNode,
    ("PandasRangeIndexNode", PROTOCOL): PandasRangeIndexNode,
    ("PandasMultiIndexNode", PROTOCOL): PandasMultiIndexNode,
    ("PandasSeriesNode", PROTOCOL): PandasSeriesNode,
    ("PandasDataFrameNode", PROTOCOL): PandasDataFrameNode,
    ("PandasNumpyBackedArrayNode", PROTOCOL): PandasNumpyBackedArrayNode,
    ("PandasTimestampNode", PROTOCOL): PandasTimestampNode,
    ("PandasTimedeltaNode", PROTOCOL): PandasTimedeltaNode,
    ("PandasNANode", PROTOCOL): PandasNANode,
    ("PandasNaTNode", PROTOCOL): PandasNaTNode,
    ("PandasMaskedArrayNode", PROTOCOL): PandasMaskedArrayNode,
    ("PandasCategoricalNode", PROTOCOL): PandasCategoricalNode,
    ("PandasExtensionArrayNode", PROTOCOL): PandasExtensionArrayNode,
    ("PandasExtensionDtypeNode", PROTOCOL): PandasExtensionDtypeNode,
    ("PandasStringDtypeNode", PROTOCOL): PandasStringDtypeNode,
    ("PandasCategoricalDtypeNode", PROTOCOL): PandasCategoricalDtypeNode,
    ("PandasDatetimeTZDtypeNode", PROTOCOL): PandasDatetimeTZDtypeNode,
}


# The names of the pandas classes the nodes above build, which are all the
# pandas names a file can hold. Users pass them as ``trusted`` instead of the
# names a file lists, see the module docstring; documented in persistence.rst.
PANDAS_TYPES: tuple[str, ...] = tuple(
    sorted(
        {
            f"{node._module}.{class_name}"
            for node in NODE_TYPE_MAPPING.values()
            for class_name in node._classes
        }
    )
)

# The pandas types are only loaded by these loaders, see RESERVED_TYPE_LOADERS:
# trusting PANDAS_TYPES must not let a generic loader build them, e.g. a
# DatetimeTZDtype whose time zone pandas would read from any file on disk.
for (_loader, _), _node in NODE_TYPE_MAPPING.items():
    for _class_name in _node._classes:
        RESERVED_TYPE_LOADERS.setdefault(f"{_node._module}.{_class_name}", set()).add(
            _loader
        )
# pandas also names Categorical by the pandas namespace, where pandas 3 defines
# it; a file must not declare that name with a generic loader either.
RESERVED_TYPE_LOADERS["pandas.Categorical"] = {"PandasCategoricalNode"}
