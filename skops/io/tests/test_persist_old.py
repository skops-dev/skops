"""Persistence tests for old versions of the protocol"""

from __future__ import annotations

import io
import json
import operator
from collections import defaultdict, namedtuple
from datetime import timedelta, timezone
from functools import partial
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from scipy import special
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from skops.io import dumps, get_untrusted_types, loads, visualize
from skops.io._audit import get_tree
from skops.io._protocol import PROTOCOL
from skops.io._utils import SaveContext, get_module, read_schema
from skops.io.exceptions import UntrustedTypesFoundException
from skops.io.old import _general_v2
from skops.io.tests._utils import (
    assert_method_outputs_equal,
    assert_params_equal,
    downgrade_state,
    dumps_v2,
    get_state_v2,
    make_save_context,
    replace_child,
)


def dummy_func(X):
    return X


def test_downgrade_state_assigns_unused_id():
    # The __id__ given to the downgraded node must not be in use by another
    # node of the file, otherwise both are loaded as the same object. Using the
    # id() of a new object is not enough: the ids in the file belong to objects
    # of dump time, some of which have been freed since.
    dumped = dumps_v2(FunctionTransformer(func=np.sqrt), protocol=0)
    old_state = {
        "__class__": "ufunc",
        "__module__": "numpy",
        "__loader__": "FunctionNode",
        "content": {"module_path": "numpy", "function": "sqrt"},
    }
    downgraded = downgrade_state(
        data=dumped,
        keys=["content", "content", "func"],
        old_state=old_state,
        protocol=0,
    )
    with ZipFile(io.BytesIO(downgraded), "r") as zip_file:
        schema = json.loads(zip_file.read("schema.json"))
    func_state = schema["content"]["content"]["func"]

    # the ids of all other nodes; shared objects like None legitimately repeat
    other_ids: set[int] = set()

    def collect(state):
        if state is func_state:
            return
        if isinstance(state, dict):
            if "__id__" in state:
                other_ids.add(state["__id__"])
            for value in state.values():
                collect(value)
        elif isinstance(state, list):
            for value in state:
                collect(value)

    collect(schema)
    assert func_state["__id__"] not in other_ids


@pytest.fixture
def save_context():
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as zip_file:
        yield SaveContext(zip_file=zip_file)


#############
# VERSION 0 #
#############


@pytest.mark.parametrize("func", [np.sqrt, len, special.exp10, dummy_func])
def test_persist_function_v0(func):
    call_count = 0

    # function_get_state as it was for protocol 0
    def old_function_get_state(obj, save_context):
        # added for testing
        nonlocal call_count
        call_count += 1
        # end

        res = {
            "__class__": obj.__class__.__name__,
            "__module__": get_module(obj),
            "__loader__": "FunctionNode",
            "content": {
                "module_path": get_module(obj),
                "function": obj.__name__,
            },
        }
        return res

    estimator = FunctionTransformer(func=func)
    X, y = [0, 1], [2, 3]
    estimator.fit(X, y)

    # the rest of the file as it was for protocol 0 too
    dumped = dumps_v2(estimator, protocol=0)
    # importent: downgrade the state to mimic older version
    downgraded = downgrade_state(
        data=dumped,
        keys=["content", "content", "func"],
        old_state=old_function_get_state(func, None),
        protocol=0,
    )
    loaded = loads(downgraded, trusted=get_untrusted_types(data=downgraded))

    # sanity check: ensure that the old get_state function was really called
    assert call_count == 1

    # check that loaded estimator is identical
    assert_params_equal(estimator.__dict__, loaded.__dict__)
    assert_method_outputs_equal(estimator, loaded, X)


@pytest.mark.parametrize(
    "rng",
    [
        np.random.default_rng(),
        np.random.Generator(np.random.PCG64DXSM(seed=123)),
    ],
    ids=["default_rng", "Generator"],
)
def test_random_generator_v0(rng):
    call_count = 0

    # random_generator_get_state as it was for protocol 0
    def old_random_generator_get_state(obj, save_context):
        # added for testing
        nonlocal call_count
        call_count += 1
        # end

        bit_generator_state = obj.bit_generator.state
        res = {
            "__class__": obj.__class__.__name__,
            "__module__": get_module(type(obj)),
            "__loader__": "RandomGeneratorNode",
            "content": {"bit_generator": bit_generator_state},
        }
        return res

    rng.random(123)  # move RNG forwards
    dumped = dumps(rng)
    # importent: downgrade the whole state to mimic older version
    downgraded = downgrade_state(
        data=dumped,
        keys=None,
        old_state=old_random_generator_get_state(rng, None),
        protocol=0,
    )

    # old loader only worked with trusted=True, see #329
    # update: we have removed trusted=True, so this doesn't work anymore.
    with pytest.raises(AttributeError):
        loads(downgraded, trusted=[])


#############
# VERSION 1 #
#############


@pytest.mark.parametrize(
    "rng",
    [
        np.random.default_rng(),
        np.random.Generator(np.random.PCG64DXSM(seed=123)),
    ],
    ids=["default_rng", "Generator"],
)
def test_random_generator_v1(save_context, rng):
    call_count = 0

    # random_generator_get_state as it was for protocol 0
    def old_random_generator_get_state(obj, save_context):
        # added for testing
        nonlocal call_count
        call_count += 1
        # end

        bit_generator_state = get_state_v2(obj.bit_generator.state, save_context)
        res = {
            "__class__": obj.__class__.__name__,
            "__module__": get_module(type(obj)),
            "__loader__": "RandomGeneratorNode",
            "content": {"bit_generator": bit_generator_state},
        }
        return res

    rng.random(123)  # move RNG forwards
    dumped = dumps(rng)
    # importent: downgrade the whole state to mimic older version
    downgraded = downgrade_state(
        data=dumped,
        keys=None,
        old_state=old_random_generator_get_state(rng, save_context),
        protocol=1,
    )

    loads(downgraded, trusted=[])


def _dump_v1_generator(save_context, rng) -> bytes:
    """Produce a protocol-1 ``RandomGeneratorNode`` file for a Generator."""

    def old_random_generator_get_state(obj, save_context):
        return {
            "__class__": obj.__class__.__name__,
            "__module__": get_module(type(obj)),
            "__loader__": "RandomGeneratorNode",
            "content": {
                "bit_generator": get_state_v2(obj.bit_generator.state, save_context)
            },
        }

    return downgrade_state(
        data=dumps(rng),
        keys=None,
        old_state=old_random_generator_get_state(rng, save_context),
        protocol=1,
    )


def _tamper_v1_bit_generator_name(
    data: bytes, new_name: str | None = None, drop: bool = False
) -> bytes:
    src = ZipFile(io.BytesIO(data))
    schema = json.loads(src.read("schema.json"))
    bit_generator_state = schema["content"]["bit_generator"]
    entry = bit_generator_state["content"]
    if drop:
        # drop the key type as well so that the dict is otherwise consistent
        index = list(entry).index("bit_generator")
        del entry["bit_generator"]
        del bit_generator_state["key_types"]["content"][index]
    else:
        entry["bit_generator"]["content"] = json.dumps(new_name)
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as out:
        for name in src.namelist():
            if name == "schema.json":
                out.writestr(name, json.dumps(schema))
            else:
                out.writestr(name, src.read(name))
    return buffer.getvalue()


# The current RandomGeneratorNode is hardened against a bit generator name read
# from the file being resolved and called as a numpy.random attribute (see
# test_audit.py). The protocol-1 reader shares that shape and the same fix, so
# it gets the same checks.
def test_random_generator_v1_smuggled_bit_generator_is_surfaced(save_context):
    rng = np.random.default_rng(42)
    rng.random(5)
    evil = _tamper_v1_bit_generator_name(
        _dump_v1_generator(save_context, rng), "set_bit_generator"
    )
    assert get_untrusted_types(data=evil) == ["numpy.random.set_bit_generator"]
    with pytest.raises(UntrustedTypesFoundException):
        loads(evil)


def test_random_generator_v1_construct_rejects_non_bit_generator(save_context):
    rng = np.random.default_rng(42)
    rng.random(5)
    evil = _tamper_v1_bit_generator_name(
        _dump_v1_generator(save_context, rng), "set_bit_generator"
    )
    with pytest.raises(ValueError, match="Expected a numpy.random bit generator"):
        loads(evil, trusted=["numpy.random.set_bit_generator"])


def test_random_generator_v1_missing_name_is_rejected(save_context):
    rng = np.random.default_rng(42)
    rng.random(5)
    broken = _tamper_v1_bit_generator_name(
        _dump_v1_generator(save_context, rng), drop=True
    )
    with pytest.raises(ValueError, match="Could not find the bit generator name"):
        get_untrusted_types(data=broken)


def test_random_generator_v1_wrong_child_type_is_rejected(save_context):
    # As for the current node (see test_audit.py), the bit generator state has
    # to be a dict, and a file with any other node there is refused before the
    # audit.
    rng = np.random.default_rng(42)
    slice_state = {
        "__class__": "slice",
        "__module__": "builtins",
        "__loader__": "SliceNode",
        "content": {"start": None, "stop": None, "step": None},
    }
    broken = downgrade_state(
        data=_dump_v1_generator(save_context, rng),
        keys=["content", "bit_generator"],
        old_state=slice_state,
        protocol=1,
    )
    msg = "Expected a node of type dict, got SliceNode"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=broken)
    with pytest.raises(ValueError, match=msg):
        loads(broken)


#############
# VERSION 2 #
#############

# Protocol 3 saves the built-in containers and other objects without a node of
# their own through ``ObjectNode``. Files up to protocol 2 hold the nodes below,
# which are read by the readers in ``skops.io.old._general_v2``.
PointV2 = namedtuple("PointV2", ["x", "y"])


def _partial_with_namespace():
    obj = partial(int, base=2)
    obj.__dict__["name"] = "binary"
    return obj


V2_OBJECTS = [
    pytest.param({"a": 1, 2: [3.5, None]}, "DictNode", id="dict"),
    pytest.param([1, "a", (2, 3)], "ListNode", id="list"),
    pytest.param({1, 2, 3}, "SetNode", id="set"),
    pytest.param((1, [2, 3]), "TupleNode", id="tuple"),
    pytest.param(PointV2(1, [2]), "TupleNode", id="namedtuple"),
    pytest.param(defaultdict(list, {"a": [1]}), "DefaultDictNode", id="defaultdict"),
    pytest.param(slice(1, None, 2), "SliceNode", id="slice"),
    pytest.param(partial(int, base=2), "PartialNode", id="partial"),
    pytest.param(_partial_with_namespace(), "PartialNode", id="partial-namespace"),
    pytest.param(operator.itemgetter(1), "OperatorFuncNode", id="itemgetter"),
    pytest.param(timezone(timedelta(hours=2)), "ConstructorFromReduceNode", id="tz"),
    pytest.param(StandardScaler(with_mean=False), "ObjectNode", id="estimator"),
]


@pytest.mark.parametrize("obj, loader", V2_OBJECTS)
@pytest.mark.parametrize("protocol", [0, 1, 2])
def test_general_nodes_v2(obj, loader, protocol):
    data = dumps_v2(obj, protocol=protocol)
    with ZipFile(io.BytesIO(data)) as zip_file:
        schema, load_context = read_schema(zip_file)
        node = get_tree(schema, load_context, trusted=None)
    assert schema["__loader__"] == loader
    assert isinstance(node, getattr(_general_v2, loader))

    loaded = loads(data, trusted=get_untrusted_types(data=data))
    assert type(loaded) is type(obj)
    assert repr(loaded) == repr(obj)
    assert getattr(loaded, "__dict__", None) == getattr(obj, "__dict__", None)


@pytest.mark.parametrize("obj, loader", V2_OBJECTS)
def test_general_nodes_v2_not_in_current_protocol(obj, loader):
    # The old loaders are only registered up to protocol 2, so a file of the
    # current protocol cannot use them.
    data = dumps_v2(obj, protocol=PROTOCOL)
    trusted = get_untrusted_types(data=dumps(obj))
    if loader == "ObjectNode":
        # read by the current ObjectNode, which requires the "call" entry
        with pytest.raises(ValueError, match="Expected 'type', 'new' or 'defaultdict'"):
            loads(data, trusted=trusted)
        return
    with pytest.raises(TypeError, match=f"Can't find loader {loader}"):
        loads(data, trusted=trusted)


@pytest.mark.parametrize(
    "func, arg",
    [
        (operator.attrgetter("real"), 3.5),
        (operator.itemgetter(1), "banana"),
        (operator.methodcaller("replace", "a", "b"), "banana"),
    ],
    ids=["attrgetter", "itemgetter", "methodcaller"],
)
@pytest.mark.parametrize("protocol", [0, 1, 2])
def test_operator_func_v2(func, arg, protocol):
    # Up to protocol 2 an OperatorFuncNode state held the positional arguments
    # only. Such files load and behave as before.
    data = dumps_v2(func, protocol=protocol)
    type_name = f"operator.{type(func).__name__}"
    assert get_untrusted_types(data=data) == [type_name]
    loaded = loads(data, trusted=[type_name])
    assert loaded(arg) == func(arg)


@pytest.mark.parametrize(
    "func",
    [
        operator.attrgetter("real"),
        operator.itemgetter(1),
        operator.methodcaller("replace", "a", "b"),
    ],
    ids=["attrgetter", "itemgetter", "methodcaller"],
)
@pytest.mark.parametrize("protocol", [0, 1, 2])
def test_operator_func_v2_wrong_child_type_is_rejected(monkeypatch, func, protocol):
    # The positional arguments in "attrs" have to be a tuple, and a file with
    # any other node there is refused before building that child.
    def unreachable_init(self, *args, **kwargs):
        raise AssertionError("SliceNode.__init__ should not be reached")

    monkeypatch.setattr(_general_v2.SliceNode, "__init__", unreachable_init)

    type_name = f"operator.{type(func).__name__}"
    bad_state = {
        "__class__": type(func).__name__,
        "__module__": "operator",
        "__loader__": "OperatorFuncNode",
        "attrs": {
            "__class__": "slice",
            "__module__": "builtins",
            "__loader__": "SliceNode",
            "content": {"start": None, "stop": None, "step": None},
        },
    }
    broken = downgrade_state(
        data=dumps(func),
        keys=None,
        old_state=bad_state,
        protocol=protocol,
    )
    msg = "Expected a node of type tuple, got SliceNode"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=broken)
    with pytest.raises(ValueError, match=msg):
        loads(broken, trusted=[type_name])


@pytest.mark.parametrize("protocol", [0, 1, 2])
def test_operator_func_v2_aliased_wrong_child_type_is_rejected(protocol):
    # ``get_tree`` also checks ``allowed_types`` when a child resolves to an
    # earlier memoized node through ``__id__``; verify the protocol-2 reader
    # refuses a list alias in ``attrs`` too.
    dumped = dumps_v2({"a": [1, 2], "b": operator.itemgetter(0)}, protocol=protocol)
    schema = json.loads(ZipFile(io.BytesIO(dumped)).read("schema.json"))
    list_id = schema["content"]["a"]["__id__"]
    bad_state = {
        "__class__": "itemgetter",
        "__module__": "operator",
        "__loader__": "OperatorFuncNode",
        "attrs": {
            "__class__": "list",
            "__module__": "builtins",
            "__loader__": "ListNode",
            "__id__": list_id,
        },
    }
    broken = downgrade_state(
        data=dumped,
        keys=["content", "b"],
        old_state=bad_state,
        protocol=protocol,
    )
    msg = "Expected a node of type tuple, got ListNode"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=broken)
    with pytest.raises(ValueError, match=msg):
        loads(broken, trusted=["operator.itemgetter"])


class TaggedDict(dict):
    """Dict subclass whose constructor sets an attribute."""

    def __init__(self, items=()):
        super().__init__(items)
        self.tagged = True


class TaggedList(list):
    """List subclass whose constructor sets an attribute."""

    def __init__(self, items):
        super().__init__(items)
        self.tagged = True


class TaggedSet(set):
    """Set subclass whose constructor sets an attribute."""

    def __init__(self, items):
        super().__init__(items)
        self.tagged = True


@pytest.mark.parametrize(
    "container_type, items",
    [
        pytest.param(TaggedDict, {"a": 1, "b": 2}, id="dict"),
        pytest.param(TaggedList, [1, 2, 3], id="list"),
        pytest.param(TaggedSet, {1, 2, 3}, id="set"),
    ],
)
@pytest.mark.parametrize("protocol", [0, 1, 2])
def test_container_subclass_v2(container_type, items, protocol):
    # Up to protocol 2 an instance of a subclass of dict, list or set was built
    # through its constructor, and its attributes were not saved. Such files
    # load as before, here with the attribute the constructor sets.
    obj = container_type(items)
    data = dumps_v2(obj, protocol=protocol)
    type_name = f"{get_module(container_type)}.{container_type.__name__}"
    assert get_untrusted_types(data=data) == [type_name]
    loaded = loads(data, trusted=[type_name])
    assert type(loaded) is container_type
    assert loaded == obj
    assert loaded.tagged is True


@pytest.mark.parametrize("protocol", [0, 1, 2])
def test_operator_func_v2_wrong_module_is_rejected(protocol):
    # The class named by an OperatorFuncNode is looked up in ``operator`` only.
    state = get_state_v2(operator.methodcaller("fit"), make_save_context())
    state.update(__module__="foo", protocol=protocol)
    with pytest.raises(ValueError, match="Expected module 'operator'"):
        loads(_file_of_v2(state))


def _file_of_v2(schema: dict) -> bytes:
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as zip_file:
        zip_file.writestr("schema.json", json.dumps(schema))
    return buffer.getvalue()


# Schemas of files saved by skops v0.16.0, the last release with protocol 2,
# written by running v0.16.0 itself, see the README next to them. They test the
# old readers on what a release wrote, not on what ``dumps_v2`` writes with the
# current code.
V016_DATA = Path(__file__).parent / "data" / "v0.16.0"

V016_EXPECTED = {
    "dict": {1: "a", 2: [3.5, None], "s": (1, 2)},
    "defaultdict": defaultdict(list, {"a": [1]}),
    "timezone": timezone(timedelta(hours=2)),
    "zoneinfo": ZoneInfo("UTC"),
    "slice": slice(1, None, 2),
    "set": {1, 2},
}


def _v016_schema(name):
    return json.loads((V016_DATA / f"{name}.json").read_text())


def _v016_file(schema):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as zip_file:
        zip_file.writestr("schema.json", json.dumps(schema))
    return buffer.getvalue()


def _set_path(schema, path, value):
    node = schema
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value


@pytest.mark.parametrize(
    "name", sorted(V016_EXPECTED) + ["itemgetter", "partial", "generator"]
)
def test_v016_files_load(name):
    schema = _v016_schema(name)
    assert (schema["protocol"], schema["_skops_version"]) == (2, "0.16.0")
    data = _v016_file(schema)
    # these types are not trusted by default, as in v0.16.0 itself
    expected_untrusted = {
        "itemgetter": ["operator.itemgetter"],
        "partial": ["functools.partial"],
        "timezone": ["datetime.timedelta", "datetime.timezone"],
        "zoneinfo": ["zoneinfo.ZoneInfo"],
    }.get(name, [])
    assert get_untrusted_types(data=data) == expected_untrusted
    loaded = loads(data, trusted=expected_untrusted)
    if name == "itemgetter":
        assert loaded([5, 6]) == 6
    elif name == "partial":
        assert loaded("101") == 5
        assert loaded.name == "binary"
    elif name == "generator":
        assert loaded.random() == np.random.default_rng(42).random()
    else:
        expected = V016_EXPECTED[name]
        assert type(loaded) is type(expected)
        assert loaded == expected
    if name == "defaultdict":
        assert loaded.default_factory is list


# a node of another type, put where an old reader expects one of a given type
SLICE_V2 = {
    "__class__": "slice",
    "__module__": "builtins",
    "__loader__": "SliceNode",
    "content": {"start": None, "stop": None, "step": None},
    "__id__": 1,
}


@pytest.mark.parametrize(
    "name, path, msg",
    [
        ("dict", ["key_types"], "Expected a node of type list"),
        ("dict", ["key_types", "content", 0], "Expected a list of TypeNode"),
        ("defaultdict", ["content", "main"], "Expected a node of type dict"),
        ("partial", ["content", "args"], "Expected a node of type tuple"),
        ("partial", ["content", "kwds"], "Expected a node of type dict"),
        ("partial", ["content", "namespace"], "Expected a node of type dict"),
        ("itemgetter", ["attrs"], "Expected a node of type tuple"),
        ("timezone", ["content"], "Expected a node of type tuple"),
        ("zoneinfo", ["content"], "Expected a node of type tuple"),
        ("generator", ["content", "bit_generator"], "Expected a node of type dict"),
    ],
)
def test_v016_files_with_a_child_of_another_type_are_rejected(name, path, msg):
    schema = _v016_schema(name)
    _set_path(schema, path, SLICE_V2)
    data = _v016_file(schema)
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)
    with pytest.raises(ValueError, match=msg):
        loads(data, trusted=["builtins.slice"])


GENERATOR_NAME = ["content", "bit_generator", "content", "bit_generator", "content"]


def test_v016_generator_with_another_bit_generator_name_is_rejected():
    schema = _v016_schema("generator")
    _set_path(schema, GENERATOR_NAME, json.dumps("seed"))
    data = _v016_file(schema)
    # the name is reported as a type the file would load ...
    assert get_untrusted_types(data=data) == ["numpy.random.seed"]
    with pytest.raises(UntrustedTypesFoundException):
        loads(data)
    # ... and refused even when trusted, since it is no bit generator
    with pytest.raises(ValueError, match="Expected a numpy.random bit generator"):
        loads(data, trusted=["numpy.random.seed"])


def test_v016_generator_without_a_bit_generator_name_is_rejected():
    schema = _v016_schema("generator")
    entry = schema["content"]["bit_generator"]
    index = list(entry["content"]).index("bit_generator")
    del entry["content"]["bit_generator"]
    del entry["key_types"]["content"][index]
    data = _v016_file(schema)
    msg = "Could not find the bit generator name"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)
    with pytest.raises(ValueError, match=msg):
        loads(data)


class _MethodOwnerWithState:
    def __init__(self):
        self.x = 5

    def method(self):
        return self.x


@pytest.mark.parametrize(
    "obj",
    [
        ZoneInfo("UTC"),
        np.random.default_rng(0),
        np.random.RandomState(0),
        np.array([(1, 2), None], dtype=object),
        _MethodOwnerWithState().method,
    ],
    ids=["ZoneInfo", "Generator", "RandomState", "object-array", "bound-method"],
)
def test_dumps_v2_refuses_what_it_cannot_write_as_before(obj):
    # Their state changed in protocol 3; a file version 0.16.0 never wrote
    # would not test anything.
    with pytest.raises(NotImplementedError, match="as protocol 2 did"):
        dumps_v2(obj)


def _with_protocol(data: bytes, protocol: int) -> bytes:
    """Return a copy of a skops dump that states the given protocol."""
    src = ZipFile(io.BytesIO(data))
    schema = json.loads(src.read("schema.json"))
    schema["protocol"] = protocol
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as out:
        for name in src.namelist():
            if name == "schema.json":
                out.writestr(name, json.dumps(schema))
            else:
                out.writestr(name, src.read(name))
    return buffer.getvalue()


# Up to protocol 2 the keys of a dict were saved as JSON strings, with their
# types in a list of their own, see ``DictNode`` in skops.io.old. Since protocol
# 3 keys are saved like any other object and there is nothing to check.
DICT_PROTOCOLS = pytest.mark.parametrize("protocol", [0, 1, 2])


@DICT_PROTOCOLS
def test_dict_key_type_of_unexpected_node_type_is_rejected(protocol):
    # ``DictNode._construct`` calls each entry of the key-type list on its key,
    # so the list has to hold nothing but types. The check above only makes
    # sure that the list itself is a ListNode, which accepts any node as an
    # entry.
    data = replace_child(dumps_v2({"a": 1}), ["key_types", "content", 0], SLICE_V2)
    data = _with_protocol(data, protocol)
    msg = "Expected a list of TypeNode as the key types of a dict, got SliceNode"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)
    with pytest.raises(ValueError, match=msg):
        loads(data)


@DICT_PROTOCOLS
def test_dict_key_type_aliased_to_earlier_node_is_rejected(protocol):
    # The same through the memo: the entry claims to be a TypeNode, but its
    # __id__ is that of the estimator loaded earlier, so get_tree hands back
    # that ObjectNode, and that is what the check has to look at. The alias
    # declares the estimator's own type, so it passes the check that an __id__
    # is reused only for the same type, and the key-type check is what catches
    # it.
    data = dumps_v2([LogisticRegression(), {"a": 1}])
    schema = json.loads(ZipFile(io.BytesIO(data)).read("schema.json"))
    estimator_state = schema["content"][0]
    alias = {
        "__class__": estimator_state["__class__"],
        "__module__": estimator_state["__module__"],
        "__loader__": "TypeNode",
        "__id__": estimator_state["__id__"],
    }
    data = replace_child(data, ["content", 1, "key_types", "content", 0], alias)
    data = _with_protocol(data, protocol)
    msg = "Expected a list of TypeNode as the key types of a dict, got ObjectNode"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)
    with pytest.raises(ValueError, match=msg):
        loads(data)


@DICT_PROTOCOLS
@pytest.mark.parametrize("n_key_types", [0, 2], ids=["too-few", "too-many"])
def test_dict_key_type_count_mismatch_is_rejected(n_key_types, protocol):
    # ``DictNode._construct`` pairs key types with entries through ``zip``,
    # which silently truncates, so there has to be one key type per entry.
    data = dumps_v2({"a": 1})
    schema = json.loads(ZipFile(io.BytesIO(data)).read("schema.json"))
    key_type_state = schema["key_types"]["content"][0]
    data = replace_child(data, ["key_types", "content"], [key_type_state] * n_key_types)
    data = _with_protocol(data, protocol)
    msg = f"Expected one key type per entry of the dict, got {n_key_types} key types"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)
    with pytest.raises(ValueError, match=msg):
        loads(data)


# Called by test_dict_key_type_that_is_not_a_key_type_is_rejected if a function
# named as a key type were ever called on its key.
CALLED_KEY_TYPES: list = []


def _record_key(key):
    CALLED_KEY_TYPES.append(key)
    return key


@DICT_PROTOCOLS
@pytest.mark.parametrize(
    "module, name, key",
    [
        ("builtins", "eval", "1+1"),
        (__name__, "_record_key", "a"),
        ("builtins", "tuple", "abc"),
        ("builtins", "list", "abc"),
    ],
    ids=["eval", "function", "tuple", "list"],
)
def test_dict_key_type_that_is_not_a_key_type_is_rejected(module, name, key, protocol):
    # A TypeNode imports whatever it names, functions too, since functions
    # such as ``len`` are saved through it. A key type is called on a key
    # taken from the file, so a trusted function named there would be called
    # on a string the file chose, e.g. ``eval("1+1")`` giving the key 2. Types
    # trusted by default such as ``tuple`` are no key type ``dumps`` writes
    # either, and would split a long key into one string per character.
    data = dumps_v2({key: 1})
    schema = json.loads(ZipFile(io.BytesIO(data)).read("schema.json"))
    key_type_state = schema["key_types"]["content"][0]
    key_type_state.update({"__module__": module, "__class__": name})
    data = replace_child(data, ["key_types", "content", 0], key_type_state)
    data = _with_protocol(data, protocol)
    CALLED_KEY_TYPES.clear()
    msg = (
        "Expected the type of a str, int, float or numpy scalar as the key type "
        f"of a dict entry, got {name}"
    )
    with pytest.raises(ValueError, match=msg):
        loads(data, trusted=[f"{module}.{name}"])
    assert CALLED_KEY_TYPES == []


@DICT_PROTOCOLS
def test_dict_key_types_aliased_to_enclosing_list_is_rejected(protocol):
    # The key types refer through ``__id__`` to the list which holds the dict.
    # That list is still being loaded, so it has no content yet.
    data = dumps_v2([{"a": 1}])
    schema = json.loads(ZipFile(io.BytesIO(data)).read("schema.json"))
    alias = {
        "__class__": "list",
        "__module__": "builtins",
        "__loader__": "ListNode",
        "__id__": schema["__id__"],
    }
    data = replace_child(data, ["content", 0, "key_types"], alias)
    data = _with_protocol(data, protocol)
    msg = "got a list which is still being loaded"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)
    with pytest.raises(ValueError, match=msg):
        loads(data)


def test_visualize_key_types_of_old_dict_are_hidden(capsys):
    # Files up to protocol 2 hold the types of the keys of a dict next to its
    # entries; they are not shown, but an entry named the same is.
    visualize(dumps_v2({1: "a", "key_types": [2]}))

    expected = [
        "root: builtins.dict",
        '├── 1: json-type("a")',
        "└── key_types: builtins.list",
        "    └── content: json-type(2)",
    ]
    stdout, _ = capsys.readouterr()
    assert stdout.strip() == "\n".join(expected)
