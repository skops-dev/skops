from __future__ import annotations

import io
import json
import operator
import re
import tracemalloc
from collections import OrderedDict, defaultdict
from contextlib import suppress
from datetime import timezone
from functools import partial
from zipfile import ZipFile

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from skops.io import dumps, get_untrusted_types, loads
from skops.io._audit import (
    CachedNode,
    Node,
    audit_tree,
    check_type,
    get_tree,
    temp_setattr,
)
from skops.io._general import (
    DictNode,
    JsonNode,
    ListNode,
    MethodNode,
    ObjectNode,
    OperatorFuncNode,
    TupleNode,
    dict_get_state,
    method_get_state,
    operator_func_get_state,
)
from skops.io._protocol import PROTOCOL
from skops.io._utils import LoadContext, get_state, gettype
from skops.io.tests._utils import make_load_context, make_save_context


class CustomType:
    """A custom untrusted class."""

    def __init__(self, value):
        self.value = value


@pytest.mark.parametrize(
    "module_name, type_name, trusted, expected",
    [
        ("sklearn", "Pipeline", ["sklearn.Pipeline"], True),
        ("sklearn", "Pipeline", ["sklearn.preprocessing.StandardScaler"], False),
        ("builtins", "int", ["builtins.int"], True),
        ("builtins", "int", [], False),
    ],
    ids=["list-True", "list-False", "int-True", "int-False"],
)
def test_check_type(module_name, type_name, trusted, expected):
    assert check_type(module_name, type_name, trusted) == expected


def test_audit_tree_untrusted():
    var = {"a": CustomType(1), 2: CustomType(2)}
    state = dict_get_state(var, make_save_context())
    load_context = make_load_context()

    node = DictNode(state, load_context, trusted=None)
    with pytest.raises(
        TypeError,
        match=re.escape(
            "Untrusted types found in the file: ['test_audit.CustomType']."
        ),
    ):
        audit_tree(node, None)

    # there shouldn't be an error with trusted=everything
    node = DictNode(state, make_load_context(), trusted=["test_audit.CustomType"])
    audit_tree(node, None)

    untrusted_list = get_untrusted_types(data=dumps(var))
    assert untrusted_list == ["test_audit.CustomType"]

    # passing the type would fix it.
    node = DictNode(state, make_load_context(), trusted=untrusted_list)
    audit_tree(node, None)

    # the type itself can be passed instead of its name
    node = DictNode(state, make_load_context(), trusted=[CustomType])
    audit_tree(node, [CustomType])


def test_audit_tree_defaults():
    # test that the default types are trusted
    var = {"a": 1, 2: "b"}
    state = dict_get_state(var, make_save_context())
    node = DictNode(state, make_load_context(), trusted=None)
    audit_tree(node, None)


@pytest.mark.parametrize(
    "trusted, defaults, expected",
    [
        (None, int, ["builtins.int"]),
        ([int], None, ["builtins.int"]),
    ],
    ids=["untrusted", "untrusted_list"],
)
def test_Node_get_trusted(trusted, defaults, expected):
    assert Node._get_trusted(trusted, defaults) == expected


@pytest.mark.parametrize(
    "values, is_safe",
    [
        ([1, 2], True),
        ([1, {1: 2}], True),
        ([1, {1: CustomType(1)}], False),
        (eval, False),
        (pytest.mark.parametrize, False),
    ],
    ids=["int", "dict", "untrusted", "eval", "parametrize"],
)
def test_list_safety(values, is_safe):
    content = dumps(values)

    with ZipFile(io.BytesIO(content), "r") as zip_file:
        schema = json.loads(zip_file.read("schema.json"))
        tree = get_tree(
            schema,
            load_context=LoadContext(src=zip_file, protocol=-1),
            trusted=None,
        )
        assert tree.is_safe() == is_safe


def test_gettype_error():
    msg = re.escape("Object '' of module 'test' is unknown")
    with pytest.raises(ValueError, match=msg):
        gettype(module_name="test", cls_or_func="")

    msg = re.escape("Object 'test' of module '' is unknown")
    with pytest.raises(ValueError, match=msg):
        gettype(module_name="", cls_or_func="test")

    # ImportError if the module cannot be imported
    with pytest.raises(ImportError):
        gettype(module_name="invalid-module", cls_or_func="invalid-type")


@pytest.mark.parametrize(
    "data, file, exception, message",
    [
        ("not-none", "not-none", ValueError, "Only one of data or file"),
        (None, None, ValueError, "Exactly one of data or file should be passed"),
        ("string", None, TypeError, "a bytes-like object is required, not 'str'"),
    ],
    ids=["both", "neither", "string-data"],
)
def test_get_untrusted_types_validation(data, file, exception, message):
    with pytest.raises(exception, match=message):
        get_untrusted_types(data=data, file=file)


def test_temp_setattr():
    # Test that temp_setattr works as expected
    class A:
        def __init__(self):
            self.a = 1

    temp = A()
    with suppress(ValueError):
        with temp_setattr(temp, a=2, b=3):
            assert temp.a == 2
            assert getattr(temp, "b") == 3
            raise ValueError  # to make sure context manager handles exceptions

    assert temp.a == 1
    assert not hasattr(temp, "b")


def test_format_object_node():
    estimator = LogisticRegression(random_state=0, solver="liblinear")
    state = get_state(estimator, make_save_context())
    node = ObjectNode(state, make_load_context())
    expected = "sklearn.linear_model._logistic.LogisticRegression"
    assert node.format() == expected


@pytest.mark.parametrize(
    "inp, expected",
    [
        ("hello", 'json-type("hello")'),
        (123, "json-type(123)"),
        (0.456, "json-type(0.456)"),
        (True, "json-type(true)"),
        (False, "json-type(false)"),
        (None, "json-type(null)"),
    ],
)
def test_format_json_node(inp, expected):
    state = get_state(inp, make_save_context())
    node = JsonNode(state, make_load_context())
    assert node.format() == expected


def test_method_node_invalid_state():
    # Test that MethodNode raises a ValueError if the state is invalid.
    # The __class__ and __module__ should match what's inside the content.
    var = FunctionTransformer().fit
    state = method_get_state(var, make_save_context())
    state["content"]["obj"]["__class__"] = "foo"
    load_context = make_load_context()

    with pytest.raises(ValueError, match="Expected object of type"):
        MethodNode(state, load_context, trusted=None)


def test_operator_func_node_invalid_state():
    var = operator.methodcaller("fit")
    state = operator_func_get_state(var, make_save_context())
    state["__module__"] = "foo"
    load_context = make_load_context()

    with pytest.raises(ValueError, match="Expected module 'operator'"):
        OperatorFuncNode(state, load_context, trusted=None)


def test_cached_node_unknown_id_raises():
    # A CachedNode refers, through __id__, to a node loaded earlier in the same
    # context; a missing or unknown __id__ means the file is corrupted.
    cached_state = {
        "__class__": "list",
        "__module__": "builtins",
        "__loader__": "CachedNode",
    }
    msg = "A cached node refers to an unknown object id"
    with pytest.raises(ValueError, match=msg):
        get_tree(cached_state, make_load_context(), trusted=None)

    with pytest.raises(ValueError, match=msg):
        get_tree({**cached_state, "__id__": 123}, make_load_context(), trusted=None)


def _tamper_bit_generator_name(data: bytes, new_name: str) -> bytes:
    """Rewrite the bit generator class name inside a dumped Generator file."""
    src = ZipFile(io.BytesIO(data))
    schema = json.loads(src.read("schema.json"))
    schema["content"]["bit_generator"]["content"]["bit_generator"]["content"] = (
        json.dumps(new_name)
    )
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as out:
        for name in src.namelist():
            if name == "schema.json":
                out.writestr(name, json.dumps(schema))
            else:
                out.writestr(name, src.read(name))
    return buffer.getvalue()


def test_random_generator_smuggled_bit_generator_is_surfaced():
    # Non-regression test: a Generator's bit generator is identified in the file
    # by a class name that gets resolved to a numpy.random attribute and called
    # at load time. That name must be surfaced to the audit, otherwise
    # get_untrusted_types() reports [] for a file that would have skops call an
    # attacker-chosen numpy.random attribute.
    np = pytest.importorskip("numpy")

    data = dumps(np.random.default_rng(42))
    # sanity check: a genuine Generator is fully trusted by default
    assert get_untrusted_types(data=data) == []

    evil = _tamper_bit_generator_name(data, "set_bit_generator")
    assert get_untrusted_types(data=evil) == ["numpy.random.set_bit_generator"]

    # loading without trusting it must fail before the callable is invoked, so
    # the process-global numpy RNG must be left untouched.
    state_before = np.random.get_state()
    from skops.io import loads
    from skops.io.exceptions import UntrustedTypesFoundException

    with pytest.raises(UntrustedTypesFoundException):
        loads(evil)
    assert np.random.get_state()[0] == state_before[0]


def test_random_generator_missing_name_is_rejected():
    # If the bit generator name can't be found where a genuine file always puts
    # it, the file is corrupted/tampered: we refuse it with a clear error rather
    # than reporting a non-actionable "unknown" untrusted type.
    np = pytest.importorskip("numpy")

    from skops.io import loads

    data = dumps(np.random.default_rng(42))
    # drop the bit generator name from the serialized state, together with
    # its key type so that the dict is otherwise consistent
    src = ZipFile(io.BytesIO(data))
    schema = json.loads(src.read("schema.json"))
    bit_generator_state = schema["content"]["bit_generator"]
    index = list(bit_generator_state["content"]).index("bit_generator")
    del bit_generator_state["content"]["bit_generator"]
    del bit_generator_state["key_types"]["content"][index]
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as out:
        for name in src.namelist():
            if name == "schema.json":
                out.writestr(name, json.dumps(schema))
            else:
                out.writestr(name, src.read(name))
    broken = buffer.getvalue()

    with pytest.raises(ValueError, match="Could not find the bit generator name"):
        get_untrusted_types(data=broken)
    with pytest.raises(ValueError, match="Could not find the bit generator name"):
        loads(broken)


def test_random_generator_construct_rejects_non_bit_generator():
    # Defense in depth: even if the smuggled name is explicitly trusted, the
    # node must refuse to instantiate anything that is not a real bit generator
    # instead of calling an arbitrary numpy.random attribute.
    np = pytest.importorskip("numpy")

    from skops.io import loads

    data = dumps(np.random.default_rng(42))
    evil = _tamper_bit_generator_name(data, "set_bit_generator")

    state_before = np.random.get_state()
    with pytest.raises(ValueError, match="Expected a numpy.random bit generator"):
        loads(evil, trusted=["numpy.random.set_bit_generator"])
    assert np.random.get_state()[0] == state_before[0]


def _put_in_state(obj, keys: list, value) -> bytes:
    """Dump ``obj`` with the node at ``keys`` of its state replaced by ``value``."""
    # dumped together, so that the nodes of both have distinct ids
    data = dumps([obj, value])
    schema = json.loads(ZipFile(io.BytesIO(data)).read("schema.json"))
    return _replace_child(data, ["content", 0, *keys], schema["content"][1])


def _iter_states(state):
    """Yield every node state in a part of a schema."""
    if isinstance(state, dict):
        if "__loader__" in state:
            yield state
        for value in state.values():
            yield from _iter_states(value)
    elif isinstance(state, list):
        for value in state:
            yield from _iter_states(value)


_RS = np.random.RandomState(0).get_state(legacy=False)
_MT19937 = np.random.Generator(np.random.MT19937(0))
_SEED_SEQ = dict(entropy=0, spawn_key=(), pool_size=4, n_children_spawned=0)
_NOT_PLAIN = "Expected only dicts, lists, tuples, numbers, strings and arrays"


@pytest.mark.parametrize(
    "obj, keys, value",
    [
        (
            np.random.RandomState(0),
            ["content"],
            {**_RS, "state": defaultdict(list, {"pos": 624})},
        ),
        (np.random.RandomState(0), ["content"], {**_RS, "state": OrderedDict(pos=1)}),
        (
            _MT19937,
            ["content", "bit_generator"],
            {**_MT19937.bit_generator.state, "state": defaultdict(list, {"pos": 624})},
        ),
        (np.random.default_rng(0), ["content", "seed_seq"], OrderedDict(entropy=0)),
        (
            np.random.default_rng(0),
            ["content", "seed_seq"],
            {**_SEED_SEQ, "entropy": np.ma.array([1, 2])},
        ),
        (
            np.random.default_rng(0),
            ["content", "seed_seq"],
            {**_SEED_SEQ, "entropy": np.array([defaultdict(list)], dtype=object)},
        ),
    ],
    ids=[
        "RandomState-defaultdict",
        "RandomState-OrderedDict",
        "Generator-defaultdict",
        "SeedSequence-OrderedDict",
        "SeedSequence-MaskedArray",
        "SeedSequence-object-array",
    ],
)
def test_random_state_with_other_containers_is_rejected(obj, keys, value):
    # numpy reads a random state with ``state[key]``, so e.g. a defaultdict
    # in it would have its default factory called for a missing key. Only
    # the plain containers numpy itself uses are accepted.
    data = _put_in_state(obj, keys, value)
    with pytest.raises(ValueError, match=_NOT_PLAIN):
        loads(data)


def test_random_state_referring_to_an_enclosing_dict_is_rejected():
    # The state is a reference to a dict which is still being read when the
    # random state is, so only the constructed state shows its content.
    obj = {"bit_generator": "MT19937", "state": defaultdict(list), "rs": None}
    data = dumps({**obj, "rs": np.random.RandomState(0)})
    schema = json.loads(ZipFile(io.BytesIO(data)).read("schema.json"))
    alias = {key: schema[key] for key in ("__class__", "__module__", "__loader__")}
    alias["__id__"] = schema["__id__"]
    (rs_state,) = [
        state
        for state in _iter_states(schema)
        if state["__loader__"] == "RandomStateNode"
    ]
    rs_state["content"] = alias
    data = _replace_child(data, ["content"], schema["content"])
    with pytest.raises(ValueError, match=_NOT_PLAIN):
        loads(data)


def test_random_state_which_holds_itself_is_rejected():
    # An item which reuses the ``__id__`` of its list is loaded as that list,
    # on which numpy recurses until the interpreter crashes.
    value = {**_SEED_SEQ, "entropy": [0]}
    data = _put_in_state(np.random.default_rng(0), ["content", "seed_seq"], value)
    schema = json.loads(ZipFile(io.BytesIO(data)).read("schema.json"))
    seed_seq = schema["content"][0]["content"]["seed_seq"]
    # the list [0], the key types of a dict are a list of types
    (entropy,) = [
        state
        for state in _iter_states(seed_seq)
        if state["__loader__"] == "ListNode"
        and [item["__loader__"] for item in state["content"]] == ["JsonNode"]
    ]
    entropy["content"] = [dict(entropy)]
    data = _replace_child(data, ["content", 0, "content", "seed_seq"], seed_seq)
    with pytest.raises(ValueError, match=_NOT_PLAIN):
        loads(data)


@pytest.mark.parametrize(
    "seed_seq, msg",
    [
        ({**_SEED_SEQ, "pool_size": 1025}, "pool_size from 4 to 1024"),
        ({**_SEED_SEQ, "pool_size": 32_000}, "pool_size from 4 to 1024"),
        ({**_SEED_SEQ, "pool_size": 3}, "pool_size from 4 to 1024"),
        ({**_SEED_SEQ, "pool_size": 4.0}, "pool_size from 4 to 1024"),
        ({**_SEED_SEQ, "pool_size": True}, "pool_size from 4 to 1024"),
        ({**_SEED_SEQ, "pool_size": "4"}, "pool_size from 4 to 1024"),
        ({**_SEED_SEQ, "other": 1}, "Expected a dict with the keys"),
        (
            {**_SEED_SEQ, "entropy": np.zeros(2**14, "uint32"), "pool_size": 1024},
            "times the size of the entropy",
        ),
    ],
    ids=["1025", "32000", "3", "float", "bool", "str", "key", "work"],
)
def test_seed_sequence_state_is_checked(seed_seq, msg):
    # SeedSequence hashes each word of its entropy into each word of its pool,
    # and both are read from the file.
    data = _put_in_state(np.random.default_rng(0), ["content", "seed_seq"], seed_seq)
    with pytest.raises(ValueError, match=msg):
        loads(data)


def test_cached_node_resolves_to_memoized_node():
    # A "CachedNode" state refers, through __id__, to a node that was already
    # loaded in the same LoadContext. Constructing it yields the cached object.
    load_context = make_load_context()
    state = get_state([1, 2], make_save_context())
    node = get_tree(state, load_context, trusted=None)

    cached_state = {
        "__class__": "list",
        "__module__": "builtins",
        "__loader__": "CachedNode",
        "__id__": state["__id__"],
    }
    cached_node = CachedNode(cached_state, load_context, trusted=None)
    assert cached_node.cached is node
    assert cached_node.construct() == [1, 2]

    # get_tree short-circuits on an already memoized __id__ and hands back the
    # original node instead of building a CachedNode.
    assert get_tree(cached_state, load_context, trusted=None) is node


def test_circular_reference_resolves_to_same_node():
    # A reference back to an object whose state is being saved is stored as a
    # CachedNode with the __id__ of that object, which get_tree resolves to the
    # node holding the object's actual state.
    obj: list[object] = [1]
    obj.append(obj)
    state = get_state(obj, make_save_context())
    assert state["content"][1]["__loader__"] == "CachedNode"
    assert state["content"][1]["__id__"] == state["__id__"]

    node = get_tree(state, make_load_context(), trusted=None)
    assert isinstance(node, ListNode)
    assert node.content[1] is node
    assert node.get_unsafe_set() == set()
    loaded = node.construct()
    assert loaded[1] is loaded


def test_get_tree_rejects_id_shared_by_different_types():
    # An __id__ identifies one object of a dump, so all states carrying it
    # describe the same type. A file where a state of another type carries an
    # already seen __id__ is refused, instead of loading the first node in its
    # place.
    state = get_state({"a": [1], "b": (2,)}, make_save_context())
    content = state["content"]
    content["b"]["__id__"] = content["a"]["__id__"]

    msg = re.escape(
        "is used for an object of type builtins.list and for an object of type"
        " builtins.tuple"
    )
    with pytest.raises(ValueError, match=msg):
        get_tree(state, make_load_context(), trusted=None)


def test_construct_refuses_unresolvable_circular_reference():
    # Only nodes which can hand out a partially constructed instance resolve a
    # reference back to themselves. For any other node, e.g. a tuple, a file
    # claiming such a reference is refused with a clear error instead of
    # recursing until the interpreter gives up. dumps never produces such a
    # file, so this only happens for a corrupted or malicious one.
    state = get_state((1, 2), make_save_context())
    state["content"] = [
        state["content"][0],
        {
            "__class__": "tuple",
            "__module__": "builtins",
            "__loader__": "CachedNode",
            "__id__": state["__id__"],
        },
    ]
    node = get_tree(state, make_load_context(), trusted=None)
    # the audit terminates, and a tuple of ints is trusted
    assert node.get_unsafe_set() == set()
    with pytest.raises(ValueError, match="contains a reference to itself"):
        node.construct()


def _replace_child(data: bytes, keys: list[str | int], new_state: dict | list) -> bytes:
    """Return a copy of a skops dump with the node at ``keys`` replaced."""
    src = ZipFile(io.BytesIO(data))
    schema = json.loads(src.read("schema.json"))
    parent = schema
    for key in keys[:-1]:
        parent = parent[key]
    parent[keys[-1]] = new_state
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as out:
        for name in src.namelist():
            if name == "schema.json":
                out.writestr(name, json.dumps(schema))
            else:
                out.writestr(name, src.read(name))
    return buffer.getvalue()


# A node that is trusted by default and that no parent expects as a child.
SLICE_STATE = {
    "__class__": "slice",
    "__module__": "builtins",
    "__loader__": "SliceNode",
    "content": {"start": None, "stop": None, "step": None},
}

_TREE = DecisionTreeClassifier(random_state=0).fit([[0.0], [1.0]], [0, 1]).tree_


def test_get_tree_allowed_types():
    load_context = make_load_context()
    state = get_state((1, 2), make_save_context())

    node = get_tree(state, load_context, trusted=None, allowed_types=(TupleNode,))
    assert isinstance(node, TupleNode)
    assert (
        get_tree(state, load_context, trusted=None, allowed_types=(DictNode, TupleNode))
        is node
    )

    msg = "Expected a node of type DictNode or ListNode, got TupleNode"
    with pytest.raises(ValueError, match=msg):
        get_tree(
            state,
            make_load_context(),
            trusted=None,
            allowed_types=(DictNode, ListNode),
        )
    # The node is in the memo of ``load_context`` by now and is handed back
    # from there; the check applies to that node too.
    with pytest.raises(ValueError, match=msg):
        get_tree(state, load_context, trusted=None, allowed_types=(DictNode, ListNode))


def test_get_tree_rejects_unexpected_node_before_building_it():
    # The loader named in the file is checked before its node is built, so a
    # rejected subtree is not read at all: the unknown loader inside this list
    # would raise a TypeError if the ListNode were built.
    state = {
        "__class__": "list",
        "__module__": "builtins",
        "__loader__": "ListNode",
        "content": [
            {"__class__": "list", "__module__": "builtins", "__loader__": "NoSuchNode"}
        ],
    }
    with pytest.raises(TypeError, match="Can't find loader NoSuchNode"):
        get_tree(state, make_load_context(), trusted=None)

    msg = "Expected a node of type DictNode, got ListNode"
    with pytest.raises(ValueError, match=msg):
        get_tree(state, make_load_context(), trusted=None, allowed_types=(DictNode,))


@pytest.mark.parametrize(
    "obj, keys, expected",
    [
        ({"a": 1}, ["key_types"], "ListNode"),
        (defaultdict(list), ["content", "main"], "DictNode"),
        (partial(np.add, 1), ["content", "args"], "TupleNode"),
        (partial(np.add, 1), ["content", "kwds"], "DictNode"),
        (partial(np.add, 1), ["content", "namespace"], "DictNode or JsonNode"),
        (operator.itemgetter(1), ["attrs"], "TupleNode"),
        (timezone.utc, ["content"], "TupleNode"),
        (np.array([1, "a"], dtype=object), ["shape"], "TupleNode"),
        (np.ma.MaskedArray([1, 2]), ["content", "mask"], "NdArrayNode"),
        (np.random.RandomState(0), ["content"], "DictNode"),
        (np.random.default_rng(0), ["content", "seed_seq"], "DictNode"),
        (np.dtype("float64"), ["content"], "NdArrayNode"),
        (_TREE, ["content"], "DictNode or TupleNode"),
        (_TREE, ["__reduce__", "args"], "TupleNode"),
    ],
    ids=[
        "dict.key_types",
        "defaultdict.main",
        "partial.args",
        "partial.kwds",
        "partial.namespace",
        "itemgetter.attrs",
        "timezone.content",
        "ndarray.shape",
        "maskedarray.mask",
        "randomstate.content",
        "generator.seed_seq",
        "dtype.content",
        "tree.attrs",
        "tree.args",
    ],
)
def test_child_of_unexpected_node_type_is_rejected(obj, keys, expected):
    # Each node states which kind of child its ``_construct`` relies on, and a
    # file with any other node there is refused while the tree is built, i.e.
    # before the audit. So neither loading nor listing the untrusted types
    # gets as far as constructing anything from such a file, and the user is
    # told that the file is corrupted instead of getting an unrelated error
    # from construct, or no error at all.
    data = _replace_child(dumps(obj), keys, SLICE_STATE)
    msg = f"Expected a node of type {expected}, got SliceNode"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)
    with pytest.raises(ValueError, match=msg):
        loads(data)


def test_child_aliased_to_earlier_node_is_rejected():
    # ``get_tree`` hands back the node it already built for an ``__id__`` it
    # has seen before, whatever else the state says, so a file can point a
    # child at any earlier node of the tree. The type is checked on the node
    # that is handed back, which catches this too.
    data = dumps([LogisticRegression(), {"a": 1}])
    schema = json.loads(ZipFile(io.BytesIO(data)).read("schema.json"))
    alias = {
        "__class__": "list",
        "__module__": "builtins",
        "__loader__": "ListNode",
        "__id__": schema["content"][0]["__id__"],
    }
    data = _replace_child(data, ["content", 1, "key_types"], alias)
    msg = "Expected a node of type ListNode, got ObjectNode"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)
    with pytest.raises(ValueError, match=msg):
        loads(data)


def _object_array_with_shape(saved_shape: tuple, shape: tuple) -> bytes:
    """Return the dump of an object array where the shape is replaced.

    The array is saved with ``saved_shape``, which is the shape its items keep,
    and the file states ``shape`` instead.
    """
    data = dumps(np.full(saved_shape, "value", dtype=object))
    state = get_state(shape, make_save_context())
    # These ids are not the ones of objects of the dump above, so they are
    # removed, for them not to be mistaken for the id of one of its nodes.
    del state["__id__"]
    for dim_state in state["content"]:
        del dim_state["__id__"]
    return _replace_child(data, ["shape"], state)


OBJECT_ARRAY_SHAPE_MSG = "which is not the shape of its saved items"


@pytest.mark.parametrize(
    "saved_shape, shape",
    [
        ((2, 3), (1_000_000,)),
        ((2, 3), (2, 1_000_000)),
        ((2, 3), (2, 2)),
        ((2, 3), (3, 2)),
        ((2, 3), (2, 3, 1)),
        ((2, 3), (2.0, 3)),
        ((2, 3), (0, 3)),
        ((0, 3), (1, 3)),
        ((0, 3), (0, -1)),
    ],
    ids=[
        "more-items",
        "more-items-last-axis",
        "fewer-items",
        "transposed",
        "more-axes",
        "float-axis",
        "empty",
        "not-empty",
        "negative-axis-after-empty-axis",
    ],
)
def test_object_array_shape_not_matching_items_is_rejected(saved_shape, shape):
    # An object array is saved as a nested list of its items along with its
    # shape, and a file can state a shape which its items don't have. Such a
    # file is refused, instead of loading an array where items are missing,
    # dropped, or indexed into, as with the strings of the "more-axes" case.
    data = _object_array_with_shape(saved_shape, shape)
    with pytest.raises(ValueError, match=OBJECT_ARRAY_SHAPE_MSG):
        loads(data)


def _traced_peak(func) -> int:
    """Return the peak of the memory allocated while calling ``func``, in bytes."""
    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before, _ = tracemalloc.get_traced_memory()
        func()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not tracing:
            tracemalloc.stop()
    return peak - before


def test_object_array_shape_is_checked_before_allocating():
    # The shape stated in the file is not what decides how much memory loading
    # an object array takes: a file of a few hundred bytes stating a shape of a
    # million cells, i.e. an array of 8 MB, is refused before anything of that
    # size is allocated, rather than after.
    loads(dumps(np.full((1,), "value", dtype=object)))  # imports and caches
    data = _object_array_with_shape((1,), (1_000_000,))
    assert len(data) < 1_000

    def load():
        with pytest.raises(ValueError, match=OBJECT_ARRAY_SHAPE_MSG):
            loads(data)

    assert _traced_peak(load) < 1_000_000


def test_object_array_axis_after_empty_axis_is_not_allocated():
    # There are no items to check the axes following an empty axis against.
    # The array has no cells whatever these axes are, and loading it does not
    # take memory depending on them either.
    loads(dumps(np.full((0, 3), "value", dtype=object)))  # imports and caches
    data = _object_array_with_shape((0, 3), (0, 1_000_000))
    loaded = []
    assert _traced_peak(lambda: loaded.append(loads(data))) < 1_000_000
    assert loaded[0].shape == (0, 1_000_000)
    assert loaded[0].dtype == object


def test_object_array_rows_sharing_a_list_are_rejected():
    # ``get_tree`` hands back the node it already built for an ``__id__``, so a
    # file can make every row of an object array the very same list, and by
    # nesting such lists describe an array of any size with a few nodes. The
    # lists of a saved array are all distinct, so such a file is refused, even
    # though its items do have the shape it states.
    data = dumps(np.full((2, 3), "value", dtype=object))
    schema = json.loads(ZipFile(io.BytesIO(data)).read("schema.json"))
    alias = {
        "__class__": "list",
        "__module__": "builtins",
        "__loader__": "ListNode",
        "__id__": schema["content"][0]["__id__"],
    }
    data = _replace_child(data, ["content", 1], alias)
    with pytest.raises(ValueError, match=OBJECT_ARRAY_SHAPE_MSG):
        loads(data)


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


# Files up to protocol 2 are read by the DictNode in skops.io.old, which has its
# own copy of the key-type checks, so each check is tested in both readers.
DICT_PROTOCOLS = pytest.mark.parametrize("protocol", [0, 1, 2, PROTOCOL])


@DICT_PROTOCOLS
def test_dict_key_type_of_unexpected_node_type_is_rejected(protocol):
    # ``DictNode._construct`` calls each entry of the key-type list on its key,
    # so the list has to hold nothing but types. The check above only makes
    # sure that the list itself is a ListNode, which accepts any node as an
    # entry.
    data = _replace_child(dumps({"a": 1}), ["key_types", "content", 0], SLICE_STATE)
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
    data = dumps([LogisticRegression(), {"a": 1}])
    schema = json.loads(ZipFile(io.BytesIO(data)).read("schema.json"))
    estimator_state = schema["content"][0]
    alias = {
        "__class__": estimator_state["__class__"],
        "__module__": estimator_state["__module__"],
        "__loader__": "TypeNode",
        "__id__": estimator_state["__id__"],
    }
    data = _replace_child(data, ["content", 1, "key_types", "content", 0], alias)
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
    data = dumps({"a": 1})
    schema = json.loads(ZipFile(io.BytesIO(data)).read("schema.json"))
    key_type_state = schema["key_types"]["content"][0]
    data = _replace_child(
        data, ["key_types", "content"], [key_type_state] * n_key_types
    )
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
    data = dumps({key: 1})
    schema = json.loads(ZipFile(io.BytesIO(data)).read("schema.json"))
    key_type_state = schema["key_types"]["content"][0]
    key_type_state.update({"__module__": module, "__class__": name})
    data = _replace_child(data, ["key_types", "content", 0], key_type_state)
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
    data = dumps([{"a": 1}])
    schema = json.loads(ZipFile(io.BytesIO(data)).read("schema.json"))
    alias = {
        "__class__": "list",
        "__module__": "builtins",
        "__loader__": "ListNode",
        "__id__": schema["__id__"],
    }
    data = _replace_child(data, ["content", 0, "key_types"], alias)
    data = _with_protocol(data, protocol)
    msg = "got a list which is still being loaded"
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)
    with pytest.raises(ValueError, match=msg):
        loads(data)


@pytest.mark.parametrize(
    "scalar",
    [np.float64(1.0), np.bool_(True), np.complex128(1j), np.int8(1)],
    ids=lambda scalar: type(scalar).__name__,
)
@pytest.mark.parametrize("dtype", ["V0", None], ids=["zero-size", "same-dtype"])
def test_numpy_scalar_with_an_array_of_another_shape_is_rejected(scalar, dtype):
    # A scalar is saved as a 0-dimensional array. A file giving a default
    # trusted scalar type an array of any other shape is refused, instead of
    # converting each of its items: those of a zero-size dtype take no space
    # in the file, whatever their number.
    data = dumps(scalar)
    src = ZipFile(io.BytesIO(data))
    schema = json.loads(src.read("schema.json"))
    array = np.empty(1000, dtype=dtype or scalar.dtype)
    buffer = io.BytesIO()
    np.save(buffer, array)
    out_buffer = io.BytesIO()
    with ZipFile(out_buffer, "w") as out:
        out.writestr("schema.json", json.dumps(schema))
        out.writestr(schema["file"], buffer.getvalue())

    with pytest.raises(ValueError, match="Expected a 0-dimensional array"):
        loads(out_buffer.getvalue())


@pytest.mark.parametrize(
    "scalar",
    [np.float64(1.5), np.bool_(True), np.complex128(1j), np.int8(-3), np.str_("a")],
    ids=lambda scalar: type(scalar).__name__,
)
def test_numpy_scalar_round_trip(scalar):
    loaded = loads(dumps(scalar))
    assert type(loaded) is type(scalar)
    assert loaded == scalar
