"""Tests for persisting pandas objects."""

from __future__ import annotations

import datetime as dt
import io
import json
import struct
import subprocess
import sys
import warnings
import zoneinfo
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
from packaging.version import Version

from skops.io import (
    PANDAS_TYPES,
    dump,
    dumps,
    get_untrusted_types,
    load,
    loads,
    visualize,
)
from skops.io._pandas import _RENAMED_CLASSES
from skops.io._protocol import PROTOCOL
from skops.io._utils import get_type_name
from skops.io.exceptions import (
    UnsupportedTypeException,
    UntrustedTypesFoundException,
)
from skops.io.tests._utils import _assert_vals_equal

pd = pytest.importorskip("pandas")


INDEXES = [
    pd.Index([1, 2, 3], name="ints"),
    pd.Index([1.5, np.nan, 3.0]),
    pd.Index([True, False]),
    pd.Index(["a", None, "c"], name="strings"),
    pd.Index([1, "a", None], dtype=object),
    pd.Index([(1, 2), (3, 4)], dtype=object, tupleize_cols=False),
    pd.Index([], dtype=object),
    pd.Index([1, None, 3], dtype="Int64"),
    pd.RangeIndex(5),
    pd.RangeIndex(2, 20, 3, name="range"),
    pd.date_range("2024-01-01", periods=3, name="dates"),
    pd.date_range("2024-01-01", periods=3, tz=zoneinfo.ZoneInfo("Europe/Berlin")),
    pd.date_range("2024-01-01", periods=2, tz="UTC"),
    # a fixed offset parsed from the strings
    pd.to_datetime(["2024-01-01T00:00:00+01:00", "2024-01-02T00:00:00+01:00"]),
    pd.DatetimeIndex(["2024-01-01", None]),
    pd.timedelta_range("1D", periods=2),
    pd.CategoricalIndex(["a", "b", "a"], categories=["b", "a"], ordered=True),
    pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=["letters", None]),
    pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], sortorder=0),
]

SERIES = [
    pd.Series([1, 2, 3]),
    pd.Series([1.5, np.nan], index=["a", "b"], name="floats"),
    pd.Series(["x", "y", None]),
    pd.Series(["x", 1, None], dtype=object),
    pd.Series(np.array(["x", "y"], dtype=object), dtype=object),
    pd.Series([1, None, 3], dtype="Int64"),
    pd.Series([True, None], dtype="boolean"),
    pd.Series([1.5, None], dtype="Float64"),
    pd.Series(["a", "b", "a"], dtype="category"),
    pd.Series(pd.Categorical(["a", "b"], categories=["b", "a", "c"], ordered=True)),
    pd.Series(pd.to_datetime(["2024-01-01", None])),
    pd.Series(pd.date_range("2024-01-01", periods=2, tz="UTC")),
    pd.Series(pd.to_timedelta([1, 2], unit="D")),
    pd.Series([1, 2], index=pd.MultiIndex.from_tuples([("a", 1), ("b", 2)])),
    pd.Series([1, 2, 3], index=[1, 1, 2]),
    pd.Series([1], name=("a", "b")),
    pd.Series([], dtype=float),
    # the shape of category_encoders' TargetEncoder.mapping values
    pd.Series([0.49, 0.66, 0.6], index=pd.Index([1, 2, -1]), name="category"),
    # pandas scalars in an object column
    pd.Series(
        [
            pd.Timestamp(
                "2024-01-01 00:00:00.000000001", tz=zoneinfo.ZoneInfo("Europe/Berlin")
            ),
            pd.Timedelta(1, unit="ns"),
            pd.NA,
            pd.NaT,
        ],
        dtype=object,
    ),
]

FRAMES = [
    pd.DataFrame(
        {"i": [1, 2], "f": [1.5, np.nan], "s": ["a", None], "b": [True, False]}
    ),
    pd.DataFrame(
        {
            "o": pd.Series(["a", "b"], dtype=object),
            "n": pd.array([1, None], dtype="Int64"),
            "c": pd.Categorical(["x", "y"]),
            "t": pd.date_range(
                "2024-01-01", periods=2, tz=zoneinfo.ZoneInfo("Europe/Berlin")
            ),
        }
    ),
    pd.DataFrame([[1, 2], [3, 4]], columns=["a", "a"]),
    pd.DataFrame({"a": [1, 2]}, index=pd.Index(["x", "x"], name="dups")),
    pd.DataFrame(index=pd.RangeIndex(3)),
    pd.DataFrame(columns=["a", "b"]),
    pd.DataFrame(),
    pd.DataFrame(
        np.arange(6).reshape(2, 3),
        columns=pd.MultiIndex.from_tuples([("x", 1), ("x", 2), ("y", 1)]),
    ),
    pd.DataFrame(
        {"a": [1]}, index=pd.MultiIndex.from_tuples([("k", 0)], names=["l", "n"])
    ),
]

# the plain wrapper of a numpy array, under its old name on pandas 2.0
_NumpyBackedArray = (
    getattr(pd.arrays, "NumpyExtensionArray", None) or pd.arrays.PandasArray
)

ARRAYS = [
    pd.array([1, None], dtype="Int64"),
    pd.array([1.5, None], dtype="Float64"),
    pd.array([True, None], dtype="boolean"),
    pd.array(["a", None], dtype="string"),
    pd.Categorical(["a", "b"], categories=["b", "a"], ordered=True),
    pd.array(pd.to_datetime(["2024-01-01", None])),
    pd.array(
        pd.to_datetime(["2024-01-01"]).tz_localize(dt.timezone(dt.timedelta(hours=1)))
    ),
    # fixed offsets with seconds, as in the local mean time of old data
    pd.array(
        pd.to_datetime(["1850-01-01"]).tz_localize(
            dt.timezone(dt.timedelta(minutes=19, seconds=32))
        )
    ),
    pd.array(
        pd.to_datetime(["2024-01-01"]).tz_localize(
            dt.timezone(-dt.timedelta(hours=3, minutes=30, seconds=45))
        )
    ),
    pd.array(pd.to_timedelta([1], unit="s")),
]

DTYPES = [
    pd.Int64Dtype(),
    pd.BooleanDtype(),
    pd.StringDtype(),
    pd.CategoricalDtype(["b", "a"], ordered=True),
    pd.CategoricalDtype(),
    pd.DatetimeTZDtype("ns", "UTC"),
    pd.DatetimeTZDtype("us", zoneinfo.ZoneInfo("Europe/Berlin")),
    pd.DatetimeTZDtype("ns", dt.timezone(dt.timedelta(seconds=30))),
]


SCALARS = [
    pd.Timestamp("2024-01-01 00:00:00.000000001"),
    pd.Timestamp("2024-01-01", tz=zoneinfo.ZoneInfo("Europe/Berlin")),
    pd.Timestamp("2024-01-01", tz=dt.timezone(dt.timedelta(hours=1))),
    pd.Timestamp("2024-01-01").as_unit("s"),
    pd.Timedelta(1, unit="ns"),
    pd.Timedelta(days=1).as_unit("ms"),
    pd.NA,
    pd.NaT,
]


def _id(obj):
    return f"{type(obj).__name__}-{getattr(obj, 'dtype', '')}"


# what a file of pandas objects may need trusted: the pandas names, and the
# zoneinfo zones of time zone aware objects, see test_named_zones_need_trust
TRUSTED = [*PANDAS_TYPES, "zoneinfo.ZoneInfo"]


def _loads(dumped):
    # pandas types are not trusted by default: a user passes PANDAS_TYPES,
    # which hold every pandas name a file can hold
    untrusted = get_untrusted_types(data=dumped)
    assert untrusted and set(untrusted) <= set(TRUSTED)
    return loads(dumped, trusted=TRUSTED)


@pytest.mark.parametrize("obj", INDEXES + SERIES + FRAMES + ARRAYS + DTYPES, ids=_id)
def test_roundtrip(obj):
    loaded = _loads(dumps(obj))
    # the strict pandas comparison shared with the estimator tests
    _assert_vals_equal(obj, loaded)


@pytest.mark.parametrize("obj", SCALARS, ids=repr)
def test_scalar_roundtrip(obj):
    loaded = _loads(dumps(obj))
    assert type(loaded) is type(obj)
    # the repr shows the unit, the nanoseconds and the zone
    assert repr(loaded) == repr(obj)


@pytest.mark.parametrize("singleton", [pd.NA, pd.NaT], ids=repr)
def test_missing_value_singletons_keep_their_identity(singleton):
    # pandas recognises these by identity: a copy of NaT is not missing to
    # pd.isna, and acts as the year 1 in arithmetic
    loaded = _loads(dumps({"fill_value_": singleton, "values_": [singleton]}))
    assert loaded["fill_value_"] is singleton
    assert loaded["values_"][0] is singleton
    assert pd.isna(loaded["fill_value_"])
    series = _loads(dumps(pd.Series([singleton, 1], dtype=object)))
    assert series.isna().tolist() == [True, False]


@pytest.mark.parametrize(
    "index",
    [
        pd.date_range("2024-01-01", periods=3, freq="D"),
        pd.timedelta_range("1D", periods=2, freq="6h"),
    ],
    ids=["DatetimeIndex", "TimedeltaIndex"],
)
def test_index_freq_is_not_kept(index):
    # restoring it would call pandas' offset constructors with arguments from
    # the file; usual workloads do not need it
    loaded = _loads(dumps(index))
    assert loaded.freq is None
    assert loaded.equals(index)


def _state_of(obj):
    # the state of ``obj`` as a file holds it, to put in a crafted file
    with ZipFile(io.BytesIO(dumps(obj))) as zip_file:
        state = json.loads(zip_file.read("schema.json"))
    del state["protocol"], state["_skops_version"]
    return state


def test_attrs_and_flags_are_kept():
    frame = pd.DataFrame({"a": [1, 2]}).set_flags(allows_duplicate_labels=False)
    frame.attrs = {"unit": "m", "source": [1, 2]}
    loaded = _loads(dumps(frame))
    assert loaded.attrs == frame.attrs
    assert loaded.flags.allows_duplicate_labels is False
    series = pd.Series([1], name="s")
    series.attrs = {"unit": "s"}
    assert _loads(dumps(series)).attrs == {"unit": "s"}


def test_json_entries_of_the_wrong_type_are_refused():
    dumped = dumps(pd.DataFrame({"a": [1]}))

    def edit(schema):
        schema["content"]["allows_duplicate_labels"]["content"] = json.dumps(1)
        schema["content"]["allows_duplicate_labels"]["__id__"] = -1

    with pytest.raises(ValueError, match="must be a"):
        _loads(_with_edited_schema(dumped, edit))


def test_single_pandas_class_as_trusted():
    # a single class rather than a list, matched by its public name
    loads(dumps(pd.Int64Dtype()), trusted=pd.Int64Dtype)


def test_duplicate_labels_flag_is_validated():
    # a file cannot claim unique labels the data does not have
    dumped = dumps(pd.DataFrame({"a": [1, 2]}, index=["x", "x"]))

    def edit(schema):
        schema["content"]["allows_duplicate_labels"]["content"] = "false"

    with pytest.raises(ValueError, match="Index has duplicates"):
        _loads(_with_edited_schema(dumped, edit))


def test_pandas_types():
    # the public names of the classes the loaders build, which a user passes
    # as trusted; a tuple so that it cannot be changed by accident
    from skops.io._pandas import NODE_TYPE_MAPPING

    assert isinstance(PANDAS_TYPES, tuple)
    expected = {
        f"{node._module}.{name}"
        for node in NODE_TYPE_MAPPING.values()
        for name in node._classes
    }
    assert set(PANDAS_TYPES) == expected
    assert all(name.startswith("pandas.") for name in PANDAS_TYPES)
    assert "pandas.DataFrame" in PANDAS_TYPES


def test_pandas_types_are_not_trusted_by_default():
    dumped = dumps(FRAMES[1])
    untrusted = get_untrusted_types(data=dumped)
    assert "pandas.DataFrame" in untrusted
    with pytest.raises(UntrustedTypesFoundException, match="pandas.DataFrame"):
        loads(dumped)
    loads(dumped, trusted=untrusted)


def test_class_without_public_name_is_unsupported():
    # the dtype of a numpy-backed extension array has no public name; a file
    # never names a private class, whose module moves between versions
    with pytest.raises(UnsupportedTypeException, match="not supported"):
        dumps(pd.Series([1, 2]).array.dtype)


def _with_edited_schema(dumped, edit):
    # ``dumped`` with ``edit`` applied to its schema, to mimic a crafted file
    with ZipFile(io.BytesIO(dumped)) as zip_file:
        schema = json.loads(zip_file.read("schema.json"))
        files = {
            name: zip_file.read(name)
            for name in zip_file.namelist()
            if name != "schema.json"
        }
    edit(schema)
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as zip_file:
        zip_file.writestr("schema.json", json.dumps(schema))
        for name, data in files.items():
            zip_file.writestr(name, data)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "module, class_name",
    [
        # a pandas class that is not a dtype
        ("pandas", "Series"),
        # dtypes whose parsers consult pandas' registry of extension dtypes or
        # the file system, which have loaders of their own
        ("pandas", "DatetimeTZDtype"),
        ("pandas", "IntervalDtype"),
        # its names would be parsed by pyarrow
        ("pandas", "ArrowDtype"),
        # a private module, and pandas' own test suite, which ships with it
        ("pandas.core.dtypes.dtypes", "NumpyEADtype"),
        ("pandas.tests.extension.decimal.array", "DecimalDtype"),
        ("pandas.conftest", "Anything"),
    ],
)
def test_dtype_node_refuses_other_classes(module, class_name):
    # the name based dtype loader only accepts the public dtype classes it
    # builds; anything else is refused while the file is read, before any
    # module the file names could be imported
    dumped = dumps(pd.Int64Dtype())

    def edit(schema):
        schema["__module__"], schema["__class__"] = module, class_name

    imported = set(sys.modules)
    with pytest.raises(
        ValueError, match="not a class PandasExtensionDtypeNode|only be loaded by"
    ):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))
    assert module == "pandas" or module in imported or module not in sys.modules


# The skops loaders that build an object from the class a file names, or hand
# out the class itself, which a file could then call through other objects.
GENERIC_LOADERS = [
    "ObjectNode",
    "ConstructorFromReduceNode",
    "TypeNode",
    "FunctionNode",
    "MethodNode",
    "PartialNode",
]


@pytest.mark.parametrize("loader", GENERIC_LOADERS)
def test_pandas_names_only_on_pandas_loaders(loader):
    # Trusting PANDAS_TYPES must not let a generic loader build those classes:
    # it would call their constructors with arguments from the file, e.g. a
    # DatetimeTZDtype whose time zone pandas reads from any file on disk.
    for name in PANDAS_TYPES:
        module, _, class_name = name.rpartition(".")
        state = {
            "__class__": class_name,
            "__module__": module,
            "__loader__": loader,
            "__id__": 1,
            "content": {},
        }
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as zip_file:
            zip_file.writestr(
                "schema.json", json.dumps({**state, "protocol": PROTOCOL})
            )
        with pytest.raises(ValueError, match="can only be loaded by Pandas"):
            get_untrusted_types(data=buffer.getvalue())


def _constructor_call_file(module, class_name, *args, protocol=None):
    # a file calling ``module.class_name(*args)`` through the generic loader,
    # the way skops saves e.g. a ZoneInfo, with JSON arguments
    items = [
        {
            "__class__": type(arg).__name__,
            "__module__": "builtins",
            "__loader__": "JsonNode",
            "content": json.dumps(arg),
            "is_json": True,
            "__id__": 1000 + i,
        }
        for i, arg in enumerate(args)
    ]
    schema = {
        "__class__": class_name,
        "__module__": module,
        "__loader__": "ConstructorFromReduceNode",
        "content": {
            "__class__": "tuple",
            "__module__": "builtins",
            "__loader__": "TupleNode",
            "content": items,
            "__id__": 999,
        },
        "__id__": 998,
        "protocol": PROTOCOL if protocol is None else protocol,
    }
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as zip_file:
        zip_file.writestr("schema.json", json.dumps(schema))
    return buffer.getvalue()


def test_datetime_dtype_through_a_generic_loader_is_refused():
    # the case of the review: pandas.DatetimeTZDtype("ns", "dateutil/<path>")
    # through ConstructorFromReduceNode, whose time zone would be read from a
    # file outside the zoneinfo directories
    crafted = _constructor_call_file(
        "pandas", "DatetimeTZDtype", "ns", "dateutil//etc/localtime"
    )
    with pytest.raises(ValueError, match="not by ConstructorFromReduceNode"):
        loads(crafted, trusted=PANDAS_TYPES)


@pytest.mark.parametrize("cls", [pd.DataFrame, pd.Series, pd.DatetimeTZDtype])
def test_pandas_class_itself_cannot_be_saved(cls):
    # Only instances: a trusted class object could be called later by another
    # trusted object, with arguments from the file. The class is named by its
    # public name on every pandas version, which only the pandas loaders take.
    assert get_type_name(cls) in PANDAS_TYPES
    with pytest.raises(UnsupportedTypeException, match="not the class itself"):
        dumps({"cls": cls})


def test_function_transformer_cannot_call_a_trusted_pandas_class(tmp_path):
    # The case of the review: a FunctionTransformer, trusted by default, whose
    # func is pandas.Series and whose kw_args name a time zone file, would make
    # pandas read that file when the transformer runs.
    from sklearn.preprocessing import FunctionTransformer

    zone = tmp_path / "zone"
    zone.write_bytes(b"not a zone")
    dtype = f"datetime64[ns, dateutil/{zone}]"
    transformer = FunctionTransformer(func=pd.Series, kw_args={"dtype": dtype})
    with pytest.raises(UnsupportedTypeException, match="not the class itself"):
        dumps(transformer)
    # a file holding it anyway is refused while it is read
    dumped = dumps(FunctionTransformer(func=np.log1p, kw_args={"dtype": dtype}))

    def edit(schema):
        func = schema["content"]["content"]["func"]
        func.update(
            {"__loader__": "TypeNode", "__module__": "pandas", "__class__": "Series"}
        )
        func.pop("content", None)

    with pytest.raises(ValueError, match="not by TypeNode"):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


def test_array_node_refuses_other_classes():
    # a trusted name cannot label an object of another class: an array
    # declared as a DataFrame is refused while the file is read
    dumped = dumps(pd.array(["a", None], dtype="string"))

    def edit(schema):
        schema["__module__"], schema["__class__"] = "pandas", "DataFrame"

    with pytest.raises(
        ValueError, match="not a class PandasExtensionArrayNode|only be loaded by"
    ):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


def test_na_node_refuses_other_modules():
    dumped = dumps(pd.NA)
    assert get_untrusted_types(data=dumped) == ["pandas.api.typing.NAType"]

    def edit(schema):
        schema["__module__"] = "pandas.io.anything"

    with pytest.raises(ValueError, match="not a class PandasNANode"):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


def test_arrow_backed_types_are_unsupported():
    pa = pytest.importorskip("pyarrow")
    arrow = pd.ArrowDtype(pa.int64())
    for obj in [arrow, pd.array([1, None], dtype=arrow), pd.Series([1], dtype=arrow)]:
        with pytest.raises(UnsupportedTypeException, match="not supported"):
            dumps(obj)
    # the string dtype with pyarrow storage is a string dtype, and supported
    strings = pd.array(["a", None], dtype=pd.StringDtype("pyarrow"))
    _assert_vals_equal(strings, _loads(dumps(strings)))


def _string_dtypes():
    # every string dtype this pandas version has: both storages, if pyarrow is
    # installed, with pandas.NA and, from pandas 2.1 on, with NaN as missing
    # value, which pandas 2.1 and 2.2 call the "pyarrow_numpy" storage
    dtypes = [pd.StringDtype("python")]
    candidates = [
        lambda: pd.StringDtype("pyarrow"),
        lambda: pd.StringDtype("python", na_value=np.nan),
        lambda: pd.StringDtype("pyarrow", na_value=np.nan),
    ]
    has_na_value = True
    for candidate in candidates:
        try:
            dtypes.append(candidate())
        except ImportError:
            pass
        except TypeError:
            has_na_value = False
    if not has_na_value:
        # pandas 2.1 and 2.2; deprecated from 2.3 on, which has na_value
        try:
            dtypes.append(pd.StringDtype("pyarrow_numpy"))
        except (ImportError, ValueError):
            pass
    return dtypes


@pytest.mark.parametrize("dtype", _string_dtypes(), ids=repr)
def test_string_dtype_keeps_missing_value_and_storage(dtype):
    # the name of a string dtype leaves out its missing value: on pandas 2.1
    # and 2.2, "string" is also the name of the dtype with NaN, which would
    # then load as the one with pandas.NA, whose comparisons return NA
    series = pd.Series(["a", None], dtype=dtype)
    loaded = _loads(dumps(series))
    assert loaded.dtype == series.dtype
    assert type(loaded.array) is type(series.array)
    pd.testing.assert_series_equal(loaded == "b", series == "b")


def test_string_dtype_fallbacks(monkeypatch):
    # without pyarrow the python storage is used, and without a string dtype
    # with NaN as missing value, object arrays of strings
    from skops.io._pandas import _string_dtype

    real = pd.StringDtype

    def no_pyarrow(storage=None, *args, **kwargs):
        if storage is not None and storage.startswith("pyarrow"):
            raise ImportError("no pyarrow")
        return real(storage, *args, **kwargs)

    monkeypatch.setattr(pd, "StringDtype", no_pyarrow)
    assert _string_dtype("pyarrow", nan=False) == real("python")
    nan_strings = _string_dtype("pyarrow", nan=True)
    assert nan_strings == np.dtype(object) or nan_strings == real(
        "python", na_value=np.nan
    )

    def old_pandas(storage=None, **kwargs):
        if kwargs or storage != "python":
            raise ImportError("no pyarrow") if kwargs == {} else TypeError("old")
        return real(storage)

    monkeypatch.setattr(pd, "StringDtype", old_pandas)
    assert _string_dtype("python", nan=True) == np.dtype(object)


@pytest.mark.parametrize(
    "storage, na_value", [("pyarrow_numpy", "NaN"), ("python", "nan"), (1, "NA")]
)
def test_string_dtype_node_refuses_unknown_parts(storage, na_value):
    dumped = dumps(pd.StringDtype("python"))

    def edit(schema):
        schema["content"]["storage"]["content"] = json.dumps(storage)
        schema["content"]["na_value"]["content"] = json.dumps(na_value)

    with pytest.raises(ValueError, match="Unknown string dtype"):
        loads(_with_edited_schema(dumped, edit), trusted=["pandas.StringDtype"])


@pytest.mark.parametrize(
    "name",
    ["dateutil//etc/localtime", "tzlocal()", "../../etc/localtime", "Europe/Berlin"],
)
def test_time_zone_names_are_not_looked_up(name):
    # pandas' own parser would open any file on disk for "dateutil/<path>";
    # only "UTC" and fixed offsets are stored by name, named zones are
    # zoneinfo.ZoneInfo objects the user trusts
    dumped = dumps(pd.date_range("2024-01-01", periods=2, tz="UTC"))

    def edit(schema):
        schema["content"]["values"]["content"]["tz"]["content"] = json.dumps(name)

    with pytest.raises(ValueError, match="neither UTC nor a fixed offset"):
        loads(_with_edited_schema(dumped, edit), trusted=TRUSTED)


def test_zone_node_must_be_a_zoneinfo():
    # the node of a named zone is checked to be a ZoneInfo while the file is
    # read, whatever else the user trusts
    zone = zoneinfo.ZoneInfo("Europe/Berlin")
    dumped = dumps(pd.DatetimeTZDtype("ns", zone))

    def edit(schema):
        schema["content"]["tz"]["__module__"] = "pathlib"
        schema["content"]["tz"]["__class__"] = "Path"

    with pytest.raises(ValueError, match="UTC, a fixed offset or a zoneinfo"):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


def test_named_zones_need_trust():
    # a named zone is a zoneinfo zone, whose data loading reads from the time
    # zone database: the user trusts it explicitly, while UTC and fixed
    # offsets need nothing beyond the pandas names
    named = dumps(
        pd.date_range("2024-01-01", periods=2, tz=zoneinfo.ZoneInfo("Asia/Tokyo"))
    )
    assert "zoneinfo.ZoneInfo" in get_untrusted_types(data=named)
    with pytest.raises(UntrustedTypesFoundException, match="zoneinfo.ZoneInfo"):
        loads(named, trusted=PANDAS_TYPES)
    for tz in ["UTC", dt.timezone(dt.timedelta(hours=-3))]:
        fixed = dumps(pd.date_range("2024-01-01", periods=2, tz=tz))
        assert set(get_untrusted_types(data=fixed)) <= set(PANDAS_TYPES)


def test_file_backed_zone_is_unsupported():
    # a zone created with ZoneInfo.from_file may carry a key that does not
    # describe its data, and the key is all the file holds, so it is refused
    # like skops.io refuses such zones on their own. This one is a minimal
    # version 1 TZif file with a single offset of one hour, under the key UTC.
    tzif = (
        b"TZif\x00"
        + bytes(15)
        # number of isut, isstd, leap, transition, type and abbreviation entries
        + struct.pack(">6l", 0, 0, 0, 0, 1, 4)
        # the single type entry: utoff, isdst, abbreviation index
        + struct.pack(">lbb", 3600, 0, 0)
        + b"UTC\x00"
    )
    tz = zoneinfo.ZoneInfo.from_file(io.BytesIO(tzif), key="UTC")
    with pytest.raises(UnsupportedTypeException, match="ZoneInfo.from_file"):
        dumps(pd.DatetimeTZDtype("ns", tz))
    with pytest.raises(UnsupportedTypeException, match="ZoneInfo.from_file"):
        dumps(pd.array(pd.to_datetime(["2024-01-01"]).tz_localize(tz)))


def test_declared_class_must_be_one_the_loader_builds():
    # the audit trusts the class a file declares, so a loader only accepts the
    # classes it builds: a trusted name cannot make it build another class
    dumped = dumps(pd.RangeIndex(3))

    def edit(schema):
        schema["__class__"] = "Series"

    with pytest.raises(
        ValueError, match="not a class PandasRangeIndexNode builds|only be loaded by"
    ):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))

    def edit_module(schema):
        schema["__module__"] = "pandas.core.indexes.range"

    with pytest.raises(
        ValueError, match="not a class PandasRangeIndexNode builds|only be loaded by"
    ):
        get_untrusted_types(data=_with_edited_schema(dumped, edit_module))


def test_built_object_must_be_of_the_declared_class():
    # the declared class is one the loader builds, but the data builds another
    dumped = dumps(pd.Index(pd.to_datetime(["2024-01-01"])))

    def edit(schema):
        schema["__class__"] = "Index"

    with pytest.raises(ValueError, match="builds pandas.DatetimeIndex"):
        loads(_with_edited_schema(dumped, edit), trusted=["pandas.Index"])


def test_numpy_backed_array_follows_the_declared_class():
    # the declared class, not the dtype of the values, decides between the
    # plain wrapper and the datetime-like arrays, and must fit the values
    timedeltas = dumps(pd.array(pd.to_timedelta([1], unit="s")))
    aware = dumps(pd.array(pd.to_datetime(["2024-01-01"]).tz_localize("UTC")))

    def to_datetime_array(schema):
        schema["__class__"] = "DatetimeArray"

    with pytest.raises(ValueError, match="must have a datetime64 dtype"):
        loads(
            _with_edited_schema(timedeltas, to_datetime_array),
            trusted=["pandas.arrays.DatetimeArray"],
        )

    def to_wrapper(schema):
        schema["__class__"] = "NumpyExtensionArray"

    # the plain wrapper is not supported yet
    with pytest.raises(ValueError, match="not a class PandasNumpyBackedArrayNode"):
        get_untrusted_types(data=_with_edited_schema(aware, to_wrapper))

    def with_zone(schema):
        schema["content"]["tz"]["content"] = json.dumps("UTC")

    with pytest.raises(ValueError, match="TimedeltaArray has no time zone"):
        loads(
            _with_edited_schema(timedeltas, with_zone),
            trusted=["pandas.arrays.TimedeltaArray"],
        )


def test_pandas_classes_as_trusted_entries():
    # a pandas class passed as trusted is matched by the public name the file
    # holds, which on pandas 2.x differs from its defining module
    loads(dumps(pd.Int64Dtype()), trusted=[pd.Int64Dtype])
    loads(dumps(pd.Series([1], index=pd.Index([1]))), trusted=[pd.Series, pd.Index])


def test_sub_second_offset_is_unsupported():
    # the name of a fixed offset holds whole seconds; a finer offset cannot be
    # written, and must not be rounded silently
    tz = dt.timezone(dt.timedelta(microseconds=1))
    with pytest.raises(UnsupportedTypeException, match="whole seconds"):
        dumps(pd.DatetimeTZDtype("ns", tz))


def test_child_of_wrong_kind_is_refused():
    # the values of an Index are an array; a file holding something else there
    # is refused while it is read, before anything is constructed
    dumped = dumps(pd.Index([1, 2]))

    def edit(schema):
        schema["content"]["values"] = {
            "__class__": "list",
            "__module__": "builtins",
            "__loader__": "ListNode",
            "content": [],
            "__id__": 1,
        }

    with pytest.raises(ValueError, match="Expected a node of type"):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


def _npy(array):
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def _with_edited_files(dumped, edit):
    # like _with_edited_schema, with the other files of the archive editable
    with ZipFile(io.BytesIO(dumped)) as zip_file:
        schema = json.loads(zip_file.read("schema.json"))
        files = {n: zip_file.read(n) for n in zip_file.namelist() if n != "schema.json"}
    edit(schema, files)
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as zip_file:
        zip_file.writestr("schema.json", json.dumps(schema))
        for name, data in files.items():
            zip_file.writestr(name, data)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "obj, values_path",
    [
        (pd.Series([1, 2]), ("values",)),
        (pd.Index([1, 2]), ("values",)),
        (pd.DataFrame({"a": [1, 2]}), ("data", "content", 0)),
        (pd.array(pd.to_timedelta([1, 2], unit="s")), ("values",)),
    ],
    ids=["Series", "Index", "DataFrame", "TimedeltaArray"],
)
@pytest.mark.parametrize("kind", ["0-d", "scalar", "2-d"])
def test_values_must_be_one_dimensional(obj, values_path, kind):
    # A numpy scalar as the values of a Series is repeated for every label of
    # its index, and a RangeIndex of 10**9 labels takes no space in a file:
    # pandas would allocate gigabytes. Values must be 1-d arrays.
    dumped = dumps(obj)
    values = np.zeros((2, 2)) if kind == "2-d" else np.array(1)

    def edit(schema, files):
        node = schema["content"]
        for key in values_path:
            node = node[key]
        files[node["file"]] = _npy(values.astype(np.dtype(node.get("dtype", "f8"))))
        if kind == "scalar":
            # the class of a numpy scalar, which NdArrayNode builds
            node["__module__"], node["__class__"] = "numpy", "float64"
        if "index" in schema["content"] and kind != "2-d":
            stop = schema["content"]["index"]["content"]["stop"]
            stop["content"] = json.dumps(10**9)

    with pytest.raises(ValueError, match="one-dimensional"):
        _loads(_with_edited_files(dumped, edit))


def test_dataframe_columns_must_fit_its_axes():
    # pd.concat pads columns of different lengths, so one long column and many
    # short ones would take rows times columns of memory: refused before that
    frame = pd.DataFrame({f"c{i}": [1.0] for i in range(3)})
    dumped = dumps(frame)

    def long_column(schema, files):
        files[schema["content"]["data"]["content"][0]["file"]] = _npy(np.zeros(10**5))

    with pytest.raises(ValueError, match="cannot hold 3 columns"):
        _loads(_with_edited_files(dumped, long_column))

    def fewer_columns(schema, files):
        del schema["content"]["data"]["content"][0]

    with pytest.raises(ValueError, match="cannot hold 2 columns"):
        _loads(_with_edited_files(dumped, fewer_columns))


def test_series_values_must_fit_its_index():
    dumped = dumps(pd.Series([1, 2]))

    def long_index(schema, files):
        schema["content"]["index"]["content"]["stop"]["content"] = json.dumps(10**9)

    with pytest.raises(ValueError, match="cannot have an index of 1000000000"):
        _loads(_with_edited_files(dumped, long_index))


@pytest.mark.parametrize("values", ["x", 1, {"a": "b"}, ["a", 1], ["a", [None]]])
def test_json_values_must_be_strings(values):
    # values may be a JSON list of strings and missing values, see _Strings;
    # any other JSON is refused
    dumped = dumps(pd.Index(["a", "b"], dtype=object))

    def edit(schema):
        schema["content"]["values"]["content"] = json.dumps(values)

    with pytest.raises(ValueError, match="list of strings and missing values"):
        loads(_with_edited_schema(dumped, edit), trusted=["pandas.Index"])


def test_strings_are_one_json_list():
    # one node for the whole column, not one per string: about 15 times
    # smaller than before for short strings
    values = [f"category {i % 5000}" for i in range(20_000)] + [None, np.nan]
    series = pd.Series(values, dtype=object)
    dumped = dumps(series)
    with ZipFile(io.BytesIO(dumped)) as zip_file:
        schema = json.loads(zip_file.read("schema.json"))
    assert schema["content"]["values"]["__loader__"] == "JsonNode"
    assert len(dumped) < 30 * len(values)
    loaded = _loads(dumped)
    pd.testing.assert_series_equal(loaded, series)
    # the missing values keep their kind
    assert loaded[20_000] is None
    assert isinstance(loaded[20_001], float)


def test_other_object_values_keep_their_types():
    # numpy strings, or a mix with other objects, are saved item by item
    for values in [np.array(["a", "b"]).astype(object), ["a", b"b"], ["a", 1]]:
        series = pd.Series(values, dtype=object)
        loaded = _loads(dumps(series))
        assert [type(v) for v in loaded] == [type(v) for v in series]


def test_missing_entry_is_refused():
    dumped = dumps(pd.Index([1, 2]))

    def edit(schema):
        del schema["content"]["name"]

    with pytest.raises(ValueError, match="Expected the entries"):
        loads(_with_edited_schema(dumped, edit))


@pytest.mark.parametrize(
    "obj",
    [
        pd.PeriodDtype("M"),
        pd.period_range("2024-01", periods=2, freq="M"),
        pd.array(pd.period_range("2024-01", periods=1, freq="M")),
        pd.IntervalDtype("int64"),
        pd.interval_range(0, 2),
        pd.SparseDtype(float, 0.0),
        pd.arrays.SparseArray([0, 1]),
        pd.Series(pd.arrays.SparseArray([0, 1])),
        pd.Series([1, 2]).array,
    ],
    ids=_id,
)
def test_types_not_supported_yet(obj):
    # refused when saving, to keep the first version small
    with pytest.raises(UnsupportedTypeException, match="not supported yet"):
        dumps(obj)


def test_subclass_from_other_library_is_unsupported():
    class MySeries(pd.Series):
        pass

    with pytest.raises(UnsupportedTypeException, match="subclass of a pandas type"):
        dumps(MySeries([1, 2]))


class ThirdPartyDtype(pd.api.extensions.ExtensionDtype):
    """The dtype of an extension array defined outside pandas."""

    name = "third_party"
    type = object

    @classmethod
    def construct_array_type(cls):
        return ThirdPartyArray


class ThirdPartyArray(pd.api.extensions.ExtensionArray):
    """An extension array defined outside pandas, as pint-pandas does."""

    dtype = ThirdPartyDtype()

    def __init__(self, values):
        self.values = np.asarray(values, dtype=object)

    @classmethod
    def _from_sequence(cls, scalars, *, dtype=None, copy=False):
        return cls(list(scalars))

    @classmethod
    def _from_factorized(cls, values, original):  # pragma: no cover
        return cls(values)

    def __getitem__(self, item):
        if isinstance(item, (int, np.integer)):
            return self.values[item]
        return type(self)(self.values[item])

    def __len__(self):
        return len(self.values)

    def __eq__(self, other):  # pragma: no cover
        return np.asarray(self.values == np.asarray(other, dtype=object), dtype=bool)

    @property
    def nbytes(self):  # pragma: no cover
        return self.values.nbytes

    def isna(self):
        return np.array([value is None for value in self.values], dtype=bool)

    def take(self, indices, allow_fill=False, fill_value=None):
        values = pd.api.extensions.take(
            self.values, indices, allow_fill=allow_fill, fill_value=fill_value
        )
        return type(self)(values)

    def copy(self):
        return type(self)(self.values.copy())

    @classmethod
    def _concat_same_type(cls, to_concat):
        return cls(np.concatenate([array.values for array in to_concat]))


def test_extension_types_from_other_libraries_are_saved_generically():
    # They derive from pandas' extension base classes, but are saved through
    # their state under their own class, as before pandas was supported, and
    # not rebuilt as a pandas class.
    array = ThirdPartyArray(["a", 1])
    dumped = dumps({"fitted_": array, "dtype_": array.dtype})
    untrusted = get_untrusted_types(data=dumped)
    assert {get_type_name(ThirdPartyArray), get_type_name(ThirdPartyDtype)} <= set(
        untrusted
    )
    loaded = loads(dumped, trusted=untrusted)
    assert type(loaded["fitted_"]) is ThirdPartyArray
    assert loaded["fitted_"].values.tolist() == ["a", 1]
    assert type(loaded["dtype_"]) is ThirdPartyDtype


@pytest.mark.parametrize(
    "container",
    [pd.Series, pd.Index, lambda array: pd.DataFrame({"a": array})],
    ids=["Series", "Index", "DataFrame"],
)
def test_containers_of_extension_arrays_from_other_libraries(container):
    # The array is saved the generic way, under its own class, and the
    # container loads once the user trusts that class too.
    obj = container(ThirdPartyArray(["a", None, "b"]))
    dumped = dumps(obj)
    untrusted = set(get_untrusted_types(data=dumped))
    assert untrusted - set(PANDAS_TYPES) == {get_type_name(ThirdPartyArray)}
    with pytest.raises(UntrustedTypesFoundException, match="ThirdPartyArray"):
        loads(dumped, trusted=PANDAS_TYPES)
    loaded = loads(dumped, trusted=[*PANDAS_TYPES, ThirdPartyArray])
    values = loaded.iloc[:, 0] if isinstance(loaded, pd.DataFrame) else loaded
    assert type(values.array) is ThirdPartyArray
    assert list(values.array.values) == ["a", None, "b"]


def test_visualize(capsys):
    visualize(dumps(FRAMES[0]))
    assert "pandas.DataFrame" in capsys.readouterr().out


def test_file_uses_public_type_names():
    # older pandas versions report the defining module of a class, e.g.
    # pandas.core.series.Series, and pandas 3 reports pandas.Series; the file
    # always holds the public name, which is the one a user passes as trusted
    dumped = dumps(pd.Series([1], index=pd.Index([1])))
    with ZipFile(io.BytesIO(dumped)) as zip_file:
        schema = json.loads(zip_file.read("schema.json"))
    assert (schema["__module__"], schema["__class__"]) == ("pandas", "Series")
    index = schema["content"]["index"]
    assert (index["__module__"], index["__class__"]) == ("pandas", "Index")


def test_renamed_classes_match_pandas_version():
    # each rename is a fact about pandas: before the version that introduced
    # the new name only the old one exists, from then on the new one does
    def exists(name):
        with warnings.catch_warnings():
            # the old name may live on as a deprecated alias that warns
            warnings.simplefilter("ignore")
            return any(hasattr(module, name) for module in (pd, pd.arrays))

    for old, (new, since) in _RENAMED_CLASSES.items():
        if Version(pd.__version__) < Version(since):
            assert exists(old) and not exists(new), old
        else:
            assert exists(new), new


# Small objects which together hold every pandas node, for the tampering test.
TAMPER_OBJECTS = [
    pd.Series(["a", None], index=pd.RangeIndex(2), name="s"),
    pd.DataFrame({"i": [1, 2]}, index=pd.Index(["x", "y"])),
    pd.MultiIndex.from_tuples([("a", 1)]),
    pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC"),
    pd.array([1, None], dtype="Int64"),
    pd.array(["a", None], dtype="string"),
    pd.Categorical(["a"]),
    pd.Timestamp("2024-01-01"),
    pd.Timedelta(1),
    pd.NA,
    pd.NaT,
    pd.array(pd.to_timedelta([1], unit="s")),
]

# Names no loader builds: pandas' test suite and configuration, which ship
# with it, a private class, an invented module, and no pandas at all.
HOSTILE_NAMES = [
    "pandas.tests.extension.decimal.array.DecimalDtype",
    "pandas.conftest.Anything",
    "pandas.core.dtypes.dtypes.NumpyEADtype",
    "pandas.io.anything.NAType",
    "builtins.eval",
    "os.system",
]


def _pandas_node_paths(state, path=()):
    # the paths to the states of the pandas nodes in a schema
    from skops.io._pandas import NODE_TYPE_MAPPING

    if isinstance(state, dict):
        if (state.get("__loader__"), PROTOCOL) in NODE_TYPE_MAPPING:
            yield path
        for key, value in state.items():
            yield from _pandas_node_paths(value, path + (key,))
    elif isinstance(state, list):
        for i, value in enumerate(state):
            yield from _pandas_node_paths(value, path + (i,))


def _at(state, path):
    for key in path:
        state = state[key]
    return state


def _builds_declared(module, name, obj):
    # whether ``obj`` is of the class a file declares, decided independently
    # of the check the loaders do themselves
    if module == "pandas.api.typing":
        return obj is {"NAType": pd.NA, "NaTType": pd.NaT}[name]
    if name in ("StringArray", "ArrowStringArray"):
        # the class follows the storage of the environment, or is an object
        # array where pandas has no string dtype with the saved missing value
        strings = (pd.arrays.StringArray, pd.arrays.ArrowStringArray)
        return isinstance(obj, strings) or (
            type(obj) is _NumpyBackedArray and obj.to_numpy().dtype == object
        )
    if name == "StringDtype":
        return isinstance(obj, pd.StringDtype) or obj == np.dtype(object)
    namespace = pd.arrays if module == "pandas.arrays" else pd
    return type(obj) is getattr(namespace, name)


@pytest.mark.parametrize("obj", TAMPER_OBJECTS, ids=_id)
def test_tampered_class_names(obj, monkeypatch):
    # Every pandas node of a file, declared as every other pandas class and as
    # hostile names, while the user trusts PANDAS_TYPES and the hostile names.
    # A name the node does not build is refused while the file is read; one it
    # does build either fails to construct or builds exactly that class.
    from skops.io._pandas import NODE_TYPE_MAPPING, _PandasNode

    built = []
    construct = _PandasNode._construct

    def recording_construct(node):
        result = construct(node)
        built.append((node.module_name, node.class_name, result))
        return result

    monkeypatch.setattr(_PandasNode, "_construct", recording_construct)
    dumped = dumps(obj)
    with ZipFile(io.BytesIO(dumped)) as zip_file:
        schema = json.loads(zip_file.read("schema.json"))
    imported = set(sys.modules)
    trusted = [*PANDAS_TYPES, *HOSTILE_NAMES]
    # the classes one loader builds from the same data: the string arrays of
    # either storage
    interchangeable = [{"pandas.arrays.StringArray", "pandas.arrays.ArrowStringArray"}]
    for path in _pandas_node_paths(schema):
        state = _at(schema, path)
        node = NODE_TYPE_MAPPING[(state["__loader__"], PROTOCOL)]
        original = f"{state['__module__']}.{state['__class__']}"
        for name in [*PANDAS_TYPES, *HOSTILE_NAMES]:
            if name == original:
                continue
            module, _, class_name = name.rpartition(".")

            def edit(schema):
                tampered = _at(schema, path)
                tampered["__module__"], tampered["__class__"] = module, class_name

            tampered = _with_edited_schema(dumped, edit)
            if module != node._module or class_name not in node._classes:
                # refused by the node, or before it is built, if another
                # pandas loader builds that name
                with pytest.raises(ValueError, match="is not a class|only be loaded"):
                    get_untrusted_types(data=tampered)
                continue
            built.clear()
            try:
                loads(tampered, trusted=trusted)
            except (ValueError, TypeError):
                continue
            assert any({original, name} <= names for names in interchangeable), name
            for built_module, built_name, result in built:
                assert _builds_declared(built_module, built_name, result), name
    # no module the file names was imported
    assert {m for m in set(sys.modules) - imported if m.startswith("pandas.")} == set()


FIXTURE_DIR = Path(__file__).parent / "data"


def cross_version_objects():
    """Objects whose files, written by one pandas version, load on every other.

    :func:`write_pandas_fixture_file` dumps them with the running pandas version
    into ``data/``, and :func:`test_load_file_of_other_pandas_version` loads
    every file there. Add a file for a new pandas minor version when it changes
    how any of these is represented, and never regenerate an existing one.

    They hold every pandas node, and are built the same way on every pandas
    version: frequencies from offsets, not from their aliases, which changed.
    The string dtypes, which depend on the version and on pyarrow, are in
    :func:`string_fixture_objects`.
    """
    frame = pd.DataFrame(
        {
            "i": [1, 2],
            "f": [1.5, np.nan],
            "s": ["a", None],
            "o": pd.Series(["a", 1], dtype=object),
            "c": pd.Categorical(["x", "y"], categories=["y", "x"], ordered=True),
            "t": pd.date_range("2024-01-01", periods=2, tz="Europe/Berlin"),
        }
    )
    frame.attrs = {"unit": "m"}
    return {
        "str_index": pd.Index(["a", None, "c"], name="strings"),
        "str_series": pd.Series(["x", "y", None], index=["a", "b", "c"]),
        "mixed_frame": frame,
        "unique_labels": pd.DataFrame({"a": [1]}).set_flags(
            allows_duplicate_labels=False
        ),
        "datetime_index": pd.date_range("2024-01-01", periods=3, name="dates"),
        "datetime_index_tz": pd.date_range("2024-01-01", periods=3, tz="UTC"),
        "month_end_index": pd.date_range(
            "2024-01-31", periods=3, freq=pd.offsets.MonthEnd()
        ),
        "hourly_index": pd.date_range("2024-01-01", periods=3, freq=pd.offsets.Hour()),
        "datetime_fixed_offset": pd.to_datetime(["2024-01-01T00:00:00+01:00"]),
        "timedelta_index": pd.timedelta_range("1D", periods=2),
        "categorical_index": pd.CategoricalIndex(
            ["a", "b", "a"], categories=["b", "a"], ordered=True
        ),
        "multi_index": pd.MultiIndex.from_tuples(
            [("a", 1), ("b", 2)], names=["letters", None]
        ),
        "range_index": pd.RangeIndex(2, 20, 3, name="range"),
        "nullable_frame": pd.DataFrame(
            {
                "i": pd.array([1, None], dtype="Int64"),
                "b": pd.array([True, None], dtype="boolean"),
                "f": pd.array([1.5, None], dtype="Float64"),
            }
        ),
        "duplicate_columns": pd.DataFrame([[1, 2]], columns=["a", "a"]),
        # the shape of category_encoders' TargetEncoder.mapping
        "encoder_mapping": {"col": pd.Series([0.49, 0.66], index=pd.Index([1, 2]))},
        "dtypes": [
            pd.Int64Dtype(),
            pd.CategoricalDtype(["b", "a"], ordered=True),
            pd.DatetimeTZDtype("ns", "Europe/Berlin"),
        ],
        "scalars": [
            pd.NA,
            pd.NaT,
            pd.Timestamp("2024-01-01 00:00:00.000000001", tz="Europe/Berlin"),
            pd.Timedelta(1, unit="ns"),
        ],
    }


def _string_key(dtype):
    # the storage and the missing value of a string dtype, e.g. "pyarrow-NaN"
    storage = "python" if dtype.storage == "python" else "pyarrow"
    return f"{storage}-{'NaN' if isinstance(dtype.na_value, float) else 'NA'}"


def string_fixture_objects():
    """A Series of every string dtype the running pandas version has.

    Which those are depends on the pandas version and on pyarrow, so they are
    checked by how they behave rather than against objects built when loading.
    """
    return {
        _string_key(dtype): pd.Series(["a", None, "c"], dtype=dtype)
        for dtype in _string_dtypes()
    }


def write_pandas_fixture_file():
    """Dump the cross-version objects with the running pandas version.

    Run it with pyarrow installed, so that the file has the pyarrow string
    dtypes too.
    """
    import pyarrow  # noqa: F401

    path = FIXTURE_DIR / f"pandas-{pd.__version__}.skops"
    objects = {"common": cross_version_objects(), "strings": string_fixture_objects()}
    dump(objects, path, compression=ZIP_DEFLATED, compresslevel=9)
    return path


def _as_objects(values):
    # the values as Python objects, with ``None`` for every missing value
    return values.to_numpy(dtype=object, na_value=None)


def assert_same_data(expected, actual):
    """Equality up to the dtype differences between pandas versions.

    Strings are ``str`` in pandas 3 and ``object`` before, datetimes have a
    microsecond resolution in pandas 3 and nanoseconds before, and a file keeps
    the dtypes of the version that wrote it. The values are therefore compared
    as Python objects, with a single marker for missing values.
    """
    if expected is pd.NA or expected is pd.NaT:
        assert actual is expected
        return
    assert type(actual) is type(expected)
    if isinstance(expected, (pd.DataFrame, pd.Series)):
        assert expected.attrs == actual.attrs
        assert (
            expected.flags.allows_duplicate_labels
            == actual.flags.allows_duplicate_labels
        )
    if isinstance(expected, pd.DataFrame):
        assert expected.shape == actual.shape
        assert_same_data(expected.columns, actual.columns)
        assert_same_data(expected.index, actual.index)
        for i in range(expected.shape[1]):
            np.testing.assert_array_equal(
                _as_objects(expected.iloc[:, i]), _as_objects(actual.iloc[:, i])
            )
    elif isinstance(expected, pd.Series):
        assert expected.name == actual.name
        assert_same_data(expected.index, actual.index)
        np.testing.assert_array_equal(_as_objects(expected), _as_objects(actual))
    elif isinstance(expected, pd.MultiIndex):
        assert list(expected.names) == list(actual.names)
        assert_same_data(expected.to_frame(index=False), actual.to_frame(index=False))
    elif isinstance(expected, pd.Index):
        assert expected.name == actual.name
        np.testing.assert_array_equal(_as_objects(expected), _as_objects(actual))
    elif isinstance(expected, pd.DatetimeTZDtype):
        # Named zones load as zoneinfo zones, which pandas 2 does not consider
        # equal to the pytz zone it makes from a name: the same zone, by name.
        assert expected.unit == actual.unit
        assert str(expected.tz) == str(actual.tz)
    elif isinstance(expected, pd.CategoricalDtype):
        # the categories keep the string dtype of the version that wrote them
        assert expected.ordered == actual.ordered
        assert_same_data(expected.categories, actual.categories)
    elif isinstance(expected, dict):
        assert expected.keys() == actual.keys()
        for key in expected:
            assert_same_data(expected[key], actual[key])
    elif isinstance(expected, list):
        assert len(expected) == len(actual)
        for expected_item, actual_item in zip(expected, actual):
            assert_same_data(expected_item, actual_item)
    else:
        assert expected == actual


def _has_string_dtype(key):
    # whether this pandas version has the string dtype of ``key``
    return key in {_string_key(dtype) for dtype in _string_dtypes()}


def assert_same_strings(key, actual):
    # A Series of strings from string_fixture_objects, loaded with this pandas
    # version: same values, same missing value semantics, and the same storage
    # if pyarrow is installed.
    assert _as_objects(actual).tolist() == ["a", None, "c"]
    storage, na_value = key.split("-")
    equal = actual == "b"
    if na_value == "NA":
        # "boolean", or "bool[pyarrow]" for the pyarrow storage
        assert equal.isna().tolist() == [False, True, False]
    else:
        assert equal.dtype == bool and equal.tolist() == [False, False, False]
    if isinstance(actual.dtype, pd.StringDtype):
        # the storage is kept when this version has it with the same missing
        # value: pandas 2.1 and 2.2 have NaN strings with pyarrow storage only
        if _has_string_dtype(key):
            assert _string_key(actual.dtype) == key
    else:
        # pandas versions without a string dtype with NaN keep object strings
        assert na_value == "NaN" and actual.dtype == object


@pytest.mark.parametrize(
    "path", sorted(FIXTURE_DIR.glob("pandas-*.skops")), ids=lambda path: path.stem
)
def test_load_file_of_other_pandas_version(path):
    # the names in the file are the public ones, which every version resolves
    assert set(get_untrusted_types(file=path)) <= set(TRUSTED)
    loaded = load(path, trusted=TRUSTED)
    assert_same_data(cross_version_objects(), loaded["common"])
    assert loaded["strings"]
    for key, strings in loaded["strings"].items():
        assert_same_strings(key, strings)


def _reference(state):
    # a reference to the node of ``state``, as a file holds for an object it
    # contains more than once
    return {
        "__class__": state["__class__"],
        "__module__": state["__module__"],
        "__loader__": "CachedNode",
        "__id__": state["__id__"],
    }


@pytest.mark.parametrize("values", [[1.0, 2.0], ["a", "b"]], ids=["floats", "strings"])
def test_columns_referring_to_one_array_are_refused(values):
    # pd.concat copies every column, so columns that all refer to one array
    # would take rows times columns of memory from a file of rows plus columns
    frame = pd.DataFrame({f"c{i}": pd.Series(values, dtype=object) for i in range(3)})
    if isinstance(values[0], float):
        frame = frame.astype(float)
    dumped = dumps(frame)

    def edit(schema):
        data = schema["content"]["data"]["content"]
        data[1] = data[2] = _reference(data[0])

    with pytest.raises(ValueError, match="also an array of another object"):
        _loads(_with_edited_schema(dumped, edit))


@pytest.mark.parametrize(
    "series",
    [pd.Series([1.0, 2.0]), pd.Series(["a", None], dtype="string"), pd.Series(["a"])],
    ids=["floats", "string-dtype", "default-strings"],
)
def test_frame_with_columns_sharing_an_array_round_trips(series):
    # pandas shares one array between the columns of pd.concat([s, s], axis=1),
    # and the writer saves each column on its own
    frame = pd.concat([series, series], axis=1)
    _assert_vals_equal(frame, _loads(dumps(frame)))


def test_multiindex_codes_referring_to_one_array_are_refused():
    dumped = dumps(pd.MultiIndex.from_arrays([[0, 1], [0, 1]]))

    def edit(schema):
        codes = schema["content"]["codes"]["content"]
        codes[1] = _reference(codes[0])

    with pytest.raises(ValueError, match="also an array of another object"):
        _loads(_with_edited_schema(dumped, edit))


def test_multiindex_range_levels_are_saved_as_plain_indexes():
    # A RangeIndex holds any number of labels in a few bytes, all of which
    # pandas materialises on first use, e.g. a repr. A genuine one is saved as
    # a plain index of the same labels, and one in a file is refused.
    index = pd.MultiIndex.from_product([pd.RangeIndex(10), ["a"]])[:2]
    assert isinstance(index.levels[0], pd.RangeIndex)
    loaded = _loads(dumps(index))
    pd.testing.assert_index_equal(loaded, index, exact="equiv")
    assert not isinstance(loaded.levels[0], pd.RangeIndex)

    with ZipFile(io.BytesIO(dumps(pd.RangeIndex(10**12)))) as zip_file:
        range_index = json.loads(zip_file.read("schema.json"))
    del range_index["protocol"], range_index["_skops_version"]

    def edit(schema):
        schema["content"]["levels"]["content"][0] = range_index

    with pytest.raises(ValueError, match="got PandasRangeIndexNode"):
        _loads(_with_edited_schema(dumps(index), edit))


def test_multiindex_is_validated():
    dumped = dumps(pd.MultiIndex.from_arrays([[1, 0], ["b", "a"]]))

    def out_of_range(schema, files):
        files[schema["content"]["codes"]["content"][0]["file"]] = _npy(
            np.array([5, 0], dtype=np.int8)
        )

    with pytest.raises(ValueError, match="out of range"):
        _loads(_with_edited_files(dumped, out_of_range))

    def false_sortorder(schema, files):
        sortorder = schema["content"]["sortorder"]
        sortorder["content"] = json.dumps(1)
        # None is one object, whose node the file shares with the names
        sortorder["__id__"] = -1

    with pytest.raises(ValueError, match="sortorder 1 does not hold"):
        _loads(_with_edited_files(dumped, false_sortorder))

    def float_codes(schema, files):
        node = schema["content"]["codes"]["content"][0]
        node["__class__"] = "ndarray"
        files[node["file"]] = _npy(np.array([1.0, 0.0]))

    with pytest.raises(ValueError, match="must be integers"):
        _loads(_with_edited_files(dumped, float_codes))

    def array_level(schema, files):
        level = schema["content"]["levels"]["content"][0]
        level.update(level["content"]["values"])
        del level["content"]

    with pytest.raises(ValueError, match="Expected a node of type PandasIndexNode"):
        _loads(_with_edited_files(dumped, array_level))

    def short_codes(schema, files):
        files[schema["content"]["codes"]["content"][0]["file"]] = _npy(
            np.array([0], dtype=np.int8)
        )

    with pytest.raises(ValueError, match="codes of one length"):
        _loads(_with_edited_files(dumped, short_codes))
    # a sortorder that holds is kept
    index = pd.MultiIndex(levels=[[0, 1]], codes=[[0, 1]], sortorder=1)
    assert _loads(dumps(index)).sortorder == 1


def test_string_array_only_takes_a_string_dtype():
    # with a categorical dtype, pd.array would materialise the categories, a
    # RangeIndex of any length, before the built class is checked
    dumped = dumps(pd.array(["a", "b"], dtype="string"))
    with ZipFile(io.BytesIO(dumps(pd.CategoricalDtype(["a", "b"])))) as zip_file:
        categorical = json.loads(zip_file.read("schema.json"))
    del categorical["protocol"], categorical["_skops_version"]

    def edit(schema):
        schema["content"]["dtype"] = categorical

    with pytest.raises(ValueError, match="Expected a node of type"):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


@pytest.mark.parametrize(
    "obj, kind",
    [(pd.Timestamp("2024-01-01"), "datetime64"), (pd.Timedelta(1), "timedelta64")],
    ids=["Timestamp", "Timedelta"],
)
def test_scalar_values_must_be_numpy_scalars(obj, kind):
    # numpy.object_ over a 0-d string array would hand pandas a string from
    # the file, which it parses, e.g. "now"
    dumped = dumps(obj)

    def edit(schema, files):
        node = schema["content"]["value"]
        node["__class__"] = "object_"
        files[node["file"]] = _npy(np.array("now"))

    with pytest.raises(ValueError, match=f"must be a numpy {kind}"):
        _loads(_with_edited_files(dumped, edit))


@pytest.mark.parametrize(
    "tz, match",
    [(5, "not a time zone"), (None, "not a time zone")]
    + [("UTC+99:00", "not a valid fixed offset")],
)
def test_timezone_names_are_validated(tz, match):
    dumped = dumps(pd.DatetimeTZDtype("ns", "UTC"))

    def edit(schema):
        schema["content"]["tz"]["content"] = json.dumps(tz)

    with pytest.raises(ValueError, match=match):
        loads(_with_edited_schema(dumped, edit), trusted=["pandas.DatetimeTZDtype"])


@pytest.mark.parametrize("content", [["values", "name", "freq"], None])
def test_content_must_be_a_dict(content):
    dumped = dumps(pd.Index([1, 2]))

    def edit(schema):
        schema["content"] = content

    with pytest.raises(ValueError, match="must be a dict"):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


@pytest.mark.parametrize(
    "entry, value", [("stop", 2**63), ("step", 0), ("stop", "5"), ("start", True)]
)
def test_range_index_is_validated(entry, value):
    dumped = dumps(pd.Series([1, 2]))

    def edit(schema):
        schema["content"]["index"]["content"][entry]["content"] = json.dumps(value)

    with pytest.raises(ValueError, match="not a valid range index"):
        _loads(_with_edited_schema(dumped, edit))


@pytest.mark.parametrize("shape", [(), (2, 2)], ids=["0-d", "2-d"])
def test_array_parts_must_be_one_dimensional(shape):
    dumped = dumps(pd.array([1, None], dtype="Int64"))

    def edit_masked(schema, files):
        for key, dtype in [("values", np.int64), ("mask", bool)]:
            files[schema["content"][key]["file"]] = _npy(np.zeros(shape, dtype=dtype))

    with pytest.raises(ValueError, match="one-dimensional"):
        _loads(_with_edited_files(dumped, edit_masked))

    def edit_categorical(schema, files):
        node = schema["content"]["codes"]
        files[node["file"]] = _npy(np.zeros(shape, dtype=np.int8))

    with pytest.raises(ValueError, match="one-dimensional"):
        _loads(_with_edited_files(dumps(pd.Categorical(["a", "b"])), edit_categorical))


def test_unsupported_arrays_are_refused_before_conversion(monkeypatch):
    # converting a sparse array of 10**7 zeros to Python objects took seconds
    # and hundreds of megabytes before it was refused
    array = pd.arrays.SparseArray([0, 1])

    def to_numpy(*args, **kwargs):
        raise AssertionError("converted before being refused")

    monkeypatch.setattr(type(array), "to_numpy", to_numpy)
    with pytest.raises(UnsupportedTypeException, match="not supported yet"):
        dumps(array)


def test_pandas_classes_have_one_name():
    # The class of a pandas object has the name the pandas loaders write, on
    # every pandas version: a trusted class, a class saved as an object, and
    # the instances in the same file all agree.
    frame = pd.DataFrame({"a": [1]})
    dumped = dumps({"frame": frame, "cat": pd.Categorical(["a"])})
    untrusted = get_untrusted_types(data=dumped)
    assert set(untrusted) <= set(PANDAS_TYPES), untrusted
    loaded = loads(dumped, trusted=[pd.DataFrame, pd.Categorical, *PANDAS_TYPES])
    assert isinstance(loaded["cat"], pd.Categorical)
    assert get_type_name(pd.Categorical) == "pandas.arrays.Categorical"


def test_trusted_class_does_not_open_generic_loaders():
    # A pandas class passed as trusted stands for its public name, which only
    # the pandas loaders may declare: a file naming the private module that
    # defines it, which pandas before 3.0 reports, is not covered by that
    # trust, so a generic loader cannot call the class with file arguments.
    module = pd.DatetimeTZDtype.__module__
    crafted = _constructor_call_file(module, "DatetimeTZDtype", "ns", "UTC")
    if module != "pandas":
        with pytest.raises(UntrustedTypesFoundException, match="DatetimeTZDtype"):
            loads(crafted, trusted=[pd.DatetimeTZDtype])
    else:
        with pytest.raises(ValueError, match="can only be loaded"):
            loads(crafted, trusted=[pd.DatetimeTZDtype])


def test_categorical_name_of_the_pandas_namespace_is_reserved():
    # pandas 3 names Categorical pandas.Categorical; a generic loader must not
    # build it from raw codes under that name
    dumped = dumps(pd.Categorical(["a"]))

    def edit(schema):
        schema["__module__"] = "pandas"
        schema["__loader__"] = "ObjectNode"

    with pytest.raises(ValueError, match="before 0.17 with pandas 3"):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


def test_bound_method_of_a_pandas_object_is_refused_when_saving():
    # its owner is a pandas object, which only the pandas loaders build
    with pytest.raises(UnsupportedTypeException, match="MethodNode"):
        dumps(pd.DataFrame({"a": [1, 2]}).mean)


def test_handlers_are_registered_when_pandas_is_imported_while_saving():
    # pandas may be imported for the first time while an object is saved, in
    # its __getstate__; its objects then still take the pandas loaders
    code = """
import sys

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] == "pandas":
            raise ImportError("blocked")

sys.meta_path.insert(0, Block())
import skops.io as sio
assert "pandas" not in sys.modules
sys.meta_path.pop(0)

class Holder:
    def __getstate__(self):
        import pandas as pd
        return {"s": pd.Series([1, 2], index=[3, 4])}

import io, json, zipfile
data = sio.dumps(Holder())
schema = json.loads(zipfile.ZipFile(io.BytesIO(data)).read("schema.json"))
print(schema["content"]["content"]["s"]["__loader__"])
"""
    root = Path(__file__).parents[3]
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "PandasSeriesNode"


@pytest.mark.parametrize(
    "make",
    [
        lambda tz: pd.Series(pd.date_range("2024-01-01", periods=2, tz=tz)),
        lambda tz: pd.date_range("2024-03-30", periods=3, freq="D", tz=tz),
        lambda tz: pd.DatetimeTZDtype("ns", tz),
        lambda tz: pd.Timestamp("2024-01-01", tz=tz),
    ],
    ids=["Series", "DatetimeIndex", "DatetimeTZDtype", "Timestamp"],
)
def test_zoneinfo_zones_stay_zoneinfo(make):
    # pandas before 3.0 builds a pytz zone from a zone name, which it does
    # not consider equal to the zoneinfo zone the object was made with
    obj = make(zoneinfo.ZoneInfo("Europe/Berlin"))
    loaded = _loads(dumps(obj))
    if isinstance(obj, pd.Timestamp):
        assert loaded == obj and type(loaded.tz) is zoneinfo.ZoneInfo
    else:
        _assert_vals_equal(obj, loaded)


def test_pytz_zones_load_as_zoneinfo_zones():
    # pandas before 3.0 makes pytz zones from names: they are saved as the
    # zoneinfo zone of the same name, with the same values
    index = pd.date_range("2024-03-30", periods=3, freq="D", tz="Europe/Berlin")
    loaded = _loads(dumps(index))
    assert type(loaded.tz) is zoneinfo.ZoneInfo and str(loaded.tz) == "Europe/Berlin"
    assert loaded.asi8.tolist() == index.asi8.tolist()


def test_dateutil_zones_are_unsupported():
    dateutil_tz = pytest.importorskip("dateutil.tz")
    zone = dateutil_tz.gettz("Europe/Berlin")
    with pytest.raises(UnsupportedTypeException, match="dateutil"):
        dumps(pd.DatetimeTZDtype("ns", zone))


def test_dtype_without_state_holds_no_entries():
    # the numeric and boolean dtypes are stored by their class alone: there is
    # no name for pandas to parse
    dumped = dumps(pd.Int64Dtype())
    with ZipFile(io.BytesIO(dumped)) as zip_file:
        schema = json.loads(zip_file.read("schema.json"))
    assert schema["content"] == {}

    def edit(schema):
        schema["content"] = {"name": _state_of("period[M]")}

    with pytest.raises(ValueError, match="Expected the entries"):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


def test_protocol_0_function_cannot_name_a_pandas_class(tmp_path):
    # The function loader of protocol 0 imports a name from its content, not
    # the one the file declares for it: a pandas class there would be handed
    # to a trusted FunctionTransformer, which calls it later with file
    # arguments, as for TypeNode.
    from sklearn.preprocessing import FunctionTransformer

    dumped = dumps(FunctionTransformer(func=np.log1p))

    def edit(schema):
        schema["protocol"] = 0
        func = schema["content"]["content"]["func"]
        func.clear()
        func.update(
            {
                "__class__": "function",
                "__module__": "builtins",
                "__loader__": "FunctionNode",
                "content": {"module_path": "pandas", "function": "Series"},
                "__id__": 999,
            }
        )

    with pytest.raises(ValueError, match="cannot be loaded as a function"):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


@pytest.mark.parametrize("dtype", ["<U0", "|S0", "|V4"])
def test_values_of_empty_or_void_items_are_refused(dtype):
    # items of no bytes hold any number of values in a tiny file, while pandas
    # allocates for every one; pandas never writes these, nor void items
    dumped = dumps(pd.Index([1.0, 2.0]))

    def edit(schema, files):
        node = schema["content"]["values"]
        node["__class__"] = "ndarray"
        # numpy turns these dtypes into items of one byte when it creates an
        # array, but reads them from a header as they are
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(
            header, {"descr": dtype, "fortran_order": False, "shape": (10**6,)}
        )
        files[node["file"]] = header.getvalue() + (
            b"\0" * 4 * 10**6 if "V" in dtype else b""
        )

    with pytest.raises(ValueError, match="cannot be loaded as pandas values"):
        _loads(_with_edited_files(dumped, edit))


def test_class_without_module_name_can_be_saved():
    # a class whose __module__ is None saved before the pandas support
    class NoModule:
        pass

    NoModule.__module__ = None  # type: ignore[assignment]
    dumps(NoModule())


@pytest.mark.parametrize(
    "edit_content, match",
    [
        ({"categories": ["a", "b"]}, "must be an index"),
        ({"ordered": "yes"}, "must be an index"),
    ],
)
def test_categorical_dtype_parts_are_validated(edit_content, match):
    dumped = dumps(pd.CategoricalDtype(["a", "b"]))

    def edit(schema):
        for key, value in edit_content.items():
            schema["content"][key] = {
                "__class__": type(value).__name__,
                "__module__": "builtins",
                "__loader__": "JsonNode",
                "content": json.dumps(value),
                "is_json": True,
                "__id__": 777,
            }

    with pytest.raises(ValueError, match=match):
        _loads(_with_edited_schema(dumped, edit))


def test_values_pandas_refuses_raise_the_corrupted_file_error():
    # pandas' own errors on values skops never writes, e.g. a float16 index
    dumped = dumps(pd.Index([1.0, 2.0]))

    def edit(schema, files):
        node = schema["content"]["values"]
        files[node["file"]] = _npy(np.array([1.0, 2.0], dtype=np.float16))

    with pytest.raises(ValueError, match="corrupted or a malicious file"):
        _loads(_with_edited_files(dumped, edit))


def test_local_dateutil_zone_is_unsupported():
    dateutil_tz = pytest.importorskip("dateutil.tz")
    with pytest.raises(UnsupportedTypeException, match="local zone"):
        dumps(pd.DatetimeTZDtype("ns", dateutil_tz.tzlocal()))


@pytest.mark.parametrize(
    "obj",
    [
        pd.Period("2024-01", freq="M"),
        pd.Interval(0, 1),
        pd.offsets.Day(2),
        pd.offsets.MonthEnd(),
        pd.DateOffset(months=1),
    ],
    ids=repr,
)
def test_other_pandas_scalars_are_saved_through_their_state(obj):
    # Not built by skops' pandas loaders: saved as before pandas was supported,
    # under names the user trusts explicitly, as listed
    dumped = dumps(obj)
    untrusted = get_untrusted_types(data=dumped)
    assert untrusted
    assert not set(untrusted) & set(PANDAS_TYPES)
    assert loads(dumped, trusted=untrusted) == obj


def test_numpy_bool_ordered_flag_round_trips():
    # pandas keeps the flag as given; it is saved as a bool
    dtype = pd.CategoricalDtype(["a", "b"], ordered=np.True_)
    loaded = _loads(dumps(dtype))
    assert loaded == dtype
    assert loaded.ordered is True


def test_range_categories_are_saved_as_an_index():
    dtype = pd.CategoricalDtype(pd.RangeIndex(3))
    assert isinstance(dtype.categories, pd.RangeIndex)
    loaded = _loads(dumps(dtype))
    assert loaded == dtype
    assert not isinstance(loaded.categories, pd.RangeIndex)


def test_range_categories_are_refused():
    # a RangeIndex holds any number of categories in a few bytes, which pandas
    # materialises on first use
    dumped = dumps(pd.CategoricalDtype([0, 1, 2]))
    range_state = json.loads(
        ZipFile(io.BytesIO(dumps(pd.RangeIndex(10**12)))).read("schema.json")
    )
    del range_state["protocol"], range_state["_skops_version"]

    def edit(schema):
        range_state["__id__"] = 4242
        schema["content"]["categories"] = range_state

    with pytest.raises(ValueError, match="got PandasRangeIndexNode"):
        _loads(_with_edited_schema(dumped, edit))


@pytest.mark.parametrize("dtype", ["M8[D]", "M8[h]", "M8[Y]", "M8[2ns]", ">M8[ns]"])
def test_datetime_values_of_other_units_are_refused(dtype):
    # pandas converts them, a copy per array, or refuses them
    dumped = dumps(pd.array(pd.to_datetime(["2024-01-01"])))

    def edit(schema, files):
        node = schema["content"]["values"]
        files[node["file"]] = _npy(np.array(["2024-01-01"], dtype=dtype))

    with pytest.raises(ValueError, match="unsupported unit|cannot be loaded as"):
        _loads(_with_edited_files(dumped, edit))


def test_void_columns_are_unsupported():
    with pytest.raises(UnsupportedTypeException, match="not supported"):
        dumps(pd.Series(np.zeros(2, dtype="V4")))


def test_void_codes_are_refused():
    dumped = dumps(pd.Categorical(["a", "b"]))

    def edit(schema, files):
        codes = schema["content"]["codes"]
        files[codes["file"]] = _npy(np.zeros(2, dtype="V1"))

    with pytest.raises(ValueError, match="cannot be loaded as pandas values"):
        _loads(_with_edited_files(dumped, edit))


class _RaisesOnLoad:
    def __init__(self):
        self.value = 1

    def __setstate__(self, state):
        raise TypeError("my own error")


def test_errors_of_children_are_not_reported_as_pandas_errors():
    # only pandas' own build is reported as a corrupted file
    series = pd.Series([1, 2])
    series.attrs["obj"] = _RaisesOnLoad()
    dumped = dumps(series)
    trusted = [*TRUSTED, *get_untrusted_types(data=dumped)]
    with pytest.raises(TypeError, match="my own error"):
        loads(dumped, trusted=trusted)


def _frame():
    return pd.DataFrame(
        {
            "i": pd.array([1, None, 3, 4], dtype="Int64"),
            "c": pd.Categorical(["a", "b", "a", "b"]),
            "s": ["w", "x", "y", "z"],
            "t": pd.date_range("2024", periods=4, tz="UTC"),
            "f": [1.0, 2.0, 3.0, 4.0],
        },
        index=pd.Index(["p", "q", "r", "s"]),
    )


@pytest.mark.parametrize(
    "make",
    [
        lambda: [_frame(), _frame()["i"], _frame()["c"], _frame()["s"]],
        lambda: (lambda df: [df, df["i"], df["c"], df["s"], df["t"]])(_frame()),
        lambda: (lambda df: [df, df.copy(deep=False)])(_frame()),
        lambda: (lambda df: [df, df.copy()])(_frame()),
        lambda: (lambda df: [df.iloc[:2], df.iloc[2:]])(_frame()),
        lambda: (lambda df: [df, df.head(2)])(_frame()),
        lambda: (lambda df: [df, df.set_index("i", drop=False)])(_frame()),
        lambda: (lambda df: [df, df.set_index("c", drop=False)])(_frame()),
        lambda: (lambda s: [s, s.to_frame()])(_frame()["i"]),
        lambda: (lambda s: [s, s.to_frame()])(_frame()["c"]),
        lambda: (lambda s: [s, s.copy(deep=False)])(_frame()["c"]),
        lambda: (lambda s: [s, s.copy(deep=False)])(_frame()["t"]),
        lambda: (lambda idx: [idx, idx.rename("n")])(_frame().index),
        lambda: (lambda a: [pd.Series(a), pd.Index(a)])(pd.array([1, 2], "Int64")),
    ],
    ids=[
        "frame-and-columns-of-another",
        "frame-and-its-columns",
        "shallow-copy",
        "deep-copy",
        "slices",
        "head",
        "set-index-Int64",
        "set-index-category",
        "Int64-to-frame",
        "category-to-frame",
        "category-shallow-copy",
        "tz-shallow-copy",
        "index-rename",
        "Int64-series-and-index",
    ],
)
def test_objects_sharing_values_round_trip(make):
    # The values skops shares between the objects it writes, e.g. a DataFrame
    # and one of its columns, a frame and its slices or copies, load back. Run
    # with and without pyarrow, which backs the strings of pandas 3.
    objs = make()
    loaded = _loads(dumps(objs))
    for obj, back in zip(objs, loaded):
        _assert_vals_equal(obj, back)


def test_shared_values_of_string_arrays_are_refused_in_a_frame():
    # the values of a column's string array belong to it, as in
    # test_arrays_of_pandas_objects_are_their_own
    dumped = dumps(
        [
            pd.DataFrame({"a": pd.array(["x", "y"], dtype="string")}),
            pd.DataFrame({"a": pd.array(["x", "y"], dtype="string")}),
        ]
    )

    def edit(schema):
        first, second = schema["content"]
        column = first["content"]["data"]["content"][0]
        second["content"]["data"]["content"][0]["content"]["values"] = _reference(
            column["content"]["values"]
        )

    with pytest.raises(ValueError, match="also an array of another object"):
        _loads(_with_edited_schema(dumped, edit))


@pytest.mark.parametrize(
    "make, key",
    [
        (lambda: pd.Index(["a", "b"], dtype=object), "values"),
        (lambda: pd.Series([1.0, 2.0]), "values"),
        (lambda: pd.Series(pd.array([1, None], dtype="Int64")), "values"),
        (lambda: pd.Index(pd.to_datetime(["2024-01-01", "2024-01-02"])), "values"),
        (lambda: pd.array(pd.to_datetime(["2024-01-01", "2024-01-02"])), "values"),
        (lambda: pd.array(pd.to_datetime(["2024-01-01"]).tz_localize("UTC")), "values"),
        (lambda: pd.array([1, None], dtype="Int64"), "values"),
        (lambda: pd.array([1, None], dtype="Int64"), "mask"),
        (lambda: pd.array(["a", "b"], dtype="string"), "values"),
        (lambda: pd.Categorical(["a", "b"]), "codes"),
        (lambda: pd.DataFrame({"a": [1.0], "b": [2.0]}), "data"),
        (lambda: pd.MultiIndex.from_arrays([[1, 0], ["b", "a"]]), "codes"),
    ],
    ids=[
        "Index",
        "Series",
        "Series-of-IntegerArray",
        "DatetimeIndex",
        "DatetimeArray",
        "DatetimeArray-tz",
        "IntegerArray",
        "IntegerArray-mask",
        "StringArray",
        "Categorical",
        "DataFrame",
        "MultiIndex",
    ],
)
def test_arrays_of_pandas_objects_are_their_own(make, key):
    # pandas may copy the data of each object, e.g. to convert strings, codes
    # or byte orders, or to consolidate the columns of a frame, so a file
    # naming one array, or one pandas array, for many objects is refused while
    # it is read
    dumped = dumps([make(), make()])

    def edit(schema):
        first, second = schema["content"]
        second["content"][key] = first["content"][key]

    with pytest.raises(ValueError, match="also an array of another object"):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


def test_shared_arrays_are_written_for_each_object():
    # an array pandas shares between objects, e.g. before pandas 3 a frame and
    # its column, is written for each of them
    values = np.arange(3.0)
    objs = [pd.Series(values, copy=False), pd.Index(values, copy=False), values]
    loaded = _loads(dumps(objs))
    _assert_vals_equal(objs, loaded)


@pytest.mark.parametrize(
    "make",
    [
        lambda: (
            pd.DataFrame({"a": [1, 1, None], "b": [1, 2, 3]})
            .groupby(["a", "b"], dropna=False)
            .size()
        ),
        lambda: pd.DataFrame({"a": [1.0, None], "b": ["x", "y"]}).value_counts(
            dropna=False
        ),
    ],
    ids=["groupby", "value_counts"],
)
def test_multiindex_levels_with_missing_values_round_trip(make):
    # pandas puts a missing value in a level, with codes pointing at it
    obj = make()
    _assert_vals_equal(obj, _loads(dumps(obj)))


def test_string_array_class_follows_its_storage():
    dumped = dumps(pd.array(["a", "b"], dtype=pd.StringDtype("python")))

    def edit(schema):
        schema["content"]["dtype"]["content"]["storage"]["content"] = json.dumps(
            "pyarrow"
        )

    with pytest.raises(ValueError, match="cannot have the storage"):
        _loads(_with_edited_schema(dumped, edit))


def test_string_array_values_are_a_list_of_strings():
    # an array of numbers would be turned into strings one by one
    dumped = dumps(pd.array(["a", "b"], dtype="string"))

    def edit(schema, files):
        node = schema["content"]["values"]
        node.update(
            {
                "__class__": "ndarray",
                "__module__": "numpy",
                "__loader__": "NdArrayNode",
                "type": "numpy",
                "shape": "[2]",
                "file": "values.npy",
            }
        )
        node.pop("content"), node.pop("is_json")
        files["values.npy"] = _npy(np.arange(2))

    with pytest.raises(ValueError, match="Expected a node of type"):
        _loads(_with_edited_files(dumped, edit))


def test_fixed_width_string_values_are_refused():
    # skops saves strings as lists; numpy strings would become a Python object
    # per item
    dumped = dumps(pd.Index([1.0, 2.0]))

    def edit(schema, files):
        files[schema["content"]["values"]["file"]] = _npy(np.array(["a", "b"]))

    with pytest.raises(ValueError, match="cannot be loaded as pandas values"):
        _loads(_with_edited_files(dumped, edit))


def test_nan_strings_keep_nan_without_a_nan_string_dtype():
    # pandas versions without strings with NaN as missing value keep them in
    # an object array, with NaN as missing value too
    from skops.io._pandas import _string_dtype

    dumped = dumps(pd.array(["a", None], dtype=pd.StringDtype("python")))

    def edit(schema):
        schema["content"]["dtype"]["content"]["na_value"]["content"] = json.dumps("NaN")

    loaded = _loads(_with_edited_schema(dumped, edit))
    assert loaded[0] == "a"
    if _string_dtype("python", nan=True) == np.dtype(object):
        assert loaded[1] is np.nan or loaded[1] != loaded[1]


def test_saving_does_not_need_pandas_importable(monkeypatch):
    # a test suite may hide pandas, e.g. with sys.modules["pandas"] = None
    import skops.io._pandas as pandas_module

    monkeypatch.setattr(pandas_module, "_registered", False)
    monkeypatch.setitem(sys.modules, "pandas", None)
    assert loads(dumps({"a": 1})) == {"a": 1}


def test_zoneinfo_subclasses_are_saved_as_zoneinfo():
    class Zone(zoneinfo.ZoneInfo):
        pass

    dtype = pd.DatetimeTZDtype("ns", Zone("Europe/Berlin"))
    loaded = _loads(dumps(dtype))
    assert type(loaded.tz) is zoneinfo.ZoneInfo
    assert loaded.tz.key == "Europe/Berlin"


def test_ownership_does_not_depend_on_the_declared_class():
    # a JSON node holds whatever its content says, whatever class it claims
    dumped = dumps([pd.Index(["a", "b"], dtype=object)] * 2)

    def edit(schema):
        first, second = schema["content"]
        second.update(json.loads(json.dumps(first)), __id__=-1)
        first["content"]["values"]["__class__"] = "str"
        second["content"]["values"] = first["content"]["values"]

    with pytest.raises(ValueError, match="also an array of another object"):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


def test_columns_must_be_arrays():
    # a nested list as a column would become an object array per column
    dumped = dumps(pd.DataFrame({"a": [1.0, 2.0]}))

    def edit(schema):
        data = schema["content"]["data"]
        data["content"] = [json.loads(json.dumps(data))]
        data["content"][0]["__id__"] = -1

    with pytest.raises(ValueError, match="Expected a node of type"):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


@pytest.mark.parametrize(
    "make",
    [
        lambda: pd.MultiIndex.from_arrays([[1, 2], [3, 4]], names=[np.True_, "b"]),
        lambda: (lambda s: [s, s * 2])(pd.Series([1.0, 2.0], name=np.True_)),
        lambda: pd.DataFrame({np.True_: [1.0], np.False_: [2.0]}),
    ],
    ids=["MultiIndex-names", "Series-names", "DataFrame-columns"],
)
def test_names_may_be_shared(make):
    # names are not data an object owns: numpy cannot copy its bools, so
    # objects named by one share it, and the loader allows that
    obj = make()
    _assert_vals_equal(obj, _loads(dumps(obj)))


@pytest.mark.parametrize(
    "make",
    [
        lambda: pd.concat([pd.Series([1, 2, None], dtype="Int64")] * 2, axis=1),
        lambda: pd.concat([pd.Series(["x", "y", "x"], dtype="category")] * 2, axis=1),
        lambda: pd.DataFrame({"a": pd.array([1, 2, None], dtype="Int64")}).assign(
            b=lambda df: df["a"]
        ),
    ],
    ids=["concat-Int64", "concat-category", "assign"],
)
def test_loaded_columns_do_not_share_their_arrays(make):
    # pandas shares one extension array between the columns, and tracks it;
    # the loaded columns each have their own
    frame = make()
    first, second = frame.columns
    expected = frame[second].copy()
    loaded = _loads(dumps(frame))
    _assert_vals_equal(frame, loaded)
    loaded.iloc[0, 0] = loaded.iloc[1, 0]
    pd.testing.assert_series_equal(loaded.iloc[:, 1], expected, check_names=False)


def test_loaded_objects_do_not_share_an_extension_array():
    series = pd.Series(pd.array([1, 2, None], dtype="Int64"), name="a")
    loaded_series, loaded_frame = _loads(dumps([series, series.to_frame()]))
    loaded_frame.iloc[0, 0] = 100
    assert loaded_series[0] == 1


def test_errors_of_pandas_say_the_file_may_be_malicious():
    # a file cannot claim unique labels the data does not have
    dumped = dumps(pd.DataFrame({"a": [1, 2]}, index=["x", "x"]))

    def edit(schema):
        schema["content"]["allows_duplicate_labels"]["content"] = "false"

    with pytest.raises(ValueError, match="(?s)Index has duplicates.*malicious"):
        _loads(_with_edited_schema(dumped, edit))


@pytest.mark.parametrize("dtype", [">M8[ns]", ">m8[ns]"])
def test_datetimes_in_another_byte_order_are_refused(dtype):
    # numpy values of pandas objects are in the byte order of the machine
    dumped = dumps(pd.Series(np.zeros(2, dtype=dtype.lstrip(">"))))

    def edit(schema, files):
        files[schema["content"]["values"]["file"]] = _npy(np.zeros(2, dtype=dtype))

    with pytest.raises(ValueError, match="cannot be loaded as pandas values"):
        _loads(_with_edited_files(dumped, edit))


def test_codes_of_a_multiindex_are_arrays():
    # a masked array, trusted by default, could wrap one array for many
    # MultiIndexes, each converting it
    dumped = dumps(pd.MultiIndex.from_arrays([[1, 0], ["b", "a"]]))
    with ZipFile(io.BytesIO(dumps(np.ma.array([0, 1])))) as zip_file:
        masked = json.loads(zip_file.read("schema.json"))
        files = {n: zip_file.read(n) for n in zip_file.namelist()}
    del masked["protocol"], masked["_skops_version"]

    def edit(schema, zip_files):
        schema["content"]["codes"]["content"][0] = masked
        zip_files.update({n: b for n, b in files.items() if n != "schema.json"})

    with pytest.raises(ValueError, match="Expected a node of type NdArrayNode"):
        get_untrusted_types(data=_with_edited_files(dumped, edit))


def test_values_are_plain_numpy_arrays():
    from skops.io._pandas import _array_values

    with pytest.raises(ValueError, match="Expected a one-dimensional array"):
        _array_values(np.ma.array([1.0, 2.0]))


@pytest.mark.parametrize(
    "obj",
    [
        pd.Series(np.arange(100_000.0)),
        pd.DataFrame(
            {"a": np.arange(100_000.0), "b": pd.array(range(100_000), "Int64")}
        ),
    ],
    ids=["Series", "DataFrame"],
)
def test_an_object_saved_again_is_written_once(obj):
    # its arrays are not copied for each time it is saved
    assert len(dumps([obj] * 10)) < 1.5 * len(dumps([obj]))
    _assert_vals_equal([obj] * 10, _loads(dumps([obj] * 10)))


def test_attrs_may_hold_indexes_and_arrays():
    frame = pd.DataFrame({"a": [1.0, 2.0]})
    frame.attrs = {"index": pd.Index(["x", "y"]), "values": np.arange(2)}
    loaded = _loads(dumps(frame))
    _assert_vals_equal(loaded.attrs, frame.attrs)


@pytest.mark.parametrize(
    "inner", [pd.Series([1.0]), pd.DataFrame({"a": [1.0]})], ids=["Series", "DataFrame"]
)
def test_attrs_cannot_hold_series_or_frames(inner):
    # pandas deep copies attrs on most operations, and a Series or DataFrame
    # its own attrs afresh: shared ones would be copied once per path
    outer = pd.Series([1.0, 2.0])
    outer.attrs = {"inner": [inner]}
    with pytest.raises(UnsupportedTypeException, match="cannot hold a Series"):
        dumps(outer)


def test_attrs_referring_to_series_are_refused():
    # a Series saved first, then named in the attrs of another by its id
    inner = pd.Series([1.0])
    dumped = dumps([inner, pd.Series([2.0])])

    def edit(schema):
        first, second = schema["content"]
        attrs = second["content"]["attrs"]
        attrs["content"] = {"a": _reference(first), "b": _reference(first)}
        attrs["key_types"] = {
            "__class__": "list",
            "__module__": "builtins",
            "__loader__": "ListNode",
            "content": [
                {
                    "__class__": "str",
                    "__module__": "builtins",
                    "__loader__": "TypeNode",
                    "__id__": -2,
                },
            ]
            * 2,
            "__id__": -3,
        }

    with pytest.raises(ValueError, match="cannot hold a Series"):
        get_untrusted_types(data=_with_edited_schema(dumped, edit))


def test_index_of_fixed_width_bytes_is_refused():
    dumped = dumps(pd.Index([1.0, 2.0]))

    def edit(schema, files):
        files[schema["content"]["values"]["file"]] = _npy(np.array([b"a", b"b"]))

    with pytest.raises(ValueError, match="cannot hold values of dtype"):
        _loads(_with_edited_files(dumped, edit))
