from __future__ import annotations

import io
import json
import operator
import re
import tracemalloc
from collections import defaultdict
from contextlib import suppress
from datetime import timezone
from functools import partial
from zipfile import ZipFile

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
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
from skops.io._numpy import NdArrayNode
from skops.io._protocol import PROTOCOL
from skops.io._utils import LoadContext, SaveContext, get_state, gettype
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


@pytest.mark.parametrize(
    "owner, func, loader",
    [
        ((), "count", "TupleNode"),
        (partial(len), "__call__", "PartialNode"),
        # the vector from the advisory: ``tofile`` writes the array to a file
        (np.array(["payload"], dtype=object), "tofile", "NdArrayNode"),
        (None, "__eq__", "JsonNode"),
    ],
    ids=["tuple", "partial", "object-array", "json"],
)
def test_method_node_rejects_owner_not_constructing_declared_type(owner, func, loader):
    # ``__init__`` checks that the declared type of the node equals the
    # declared type of its ``obj``, both taken from the file. Here ``obj``
    # declares the method owner's type, so that check passes, but its loader
    # builds a tuple, a ``functools.partial``, an ndarray or a JSON value
    # whatever it declares, and the audit would report the method under the
    # trusted-looking name. The tree is refused while it is built, so nothing
    # is constructed and ``get_untrusted_types`` refuses the file as well.
    state = method_get_state(FunctionTransformer().fit, make_save_context())
    declared = state["content"]["obj"]
    owner_state = get_state(owner, make_save_context())
    owner_state["__class__"] = declared["__class__"]
    owner_state["__module__"] = declared["__module__"]
    state["content"]["obj"] = owner_state
    state["content"]["func"] = func

    msg = (
        "declared as sklearn.preprocessing._function_transformer"
        f".FunctionTransformer, but a {loader} does not construct the type it"
        " declares"
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        get_tree(state, make_load_context(), trusted=None)


@pytest.mark.parametrize(
    "owner, declared, built",
    [
        (
            np.array(["payload"], dtype=object),
            ("sklearn.preprocessing", "FunctionTransformer"),
            "numpy.ndarray",
        ),
        # the declared class is looked up among the modules imported so far,
        # and the lookup must not end up as ``getattr(None, "__class__")``,
        # which is the type of the ``None`` this owner builds
        (None, ("a_module_not_imported", "__class__"), "builtins.NoneType"),
    ],
    ids=["object-array", "module-not-imported"],
)
def test_method_node_construct_checks_owner_type(monkeypatch, owner, declared, built):
    # A second line of defence, independent of the audit: should a loader claim
    # to build its declared type and not do so, the built owner is still
    # compared with the declared class before ``getattr``.
    for loader in (NdArrayNode, JsonNode):
        monkeypatch.setattr(loader, "constructs_declared_type", lambda self: True)
    module, cls = declared
    owner_state = get_state(owner, make_save_context())
    owner_state.update({"__module__": module, "__class__": cls})
    state = {
        "__module__": module,
        "__class__": cls,
        "__loader__": "MethodNode",
        "content": {"obj": owner_state, "func": "tofile"},
    }
    node = get_tree(state, make_load_context(), trusted=None)
    msg = re.escape(f"Expected object of type {module}.{cls}, got {built}")
    with pytest.raises(ValueError, match=msg):
        node.construct()


@pytest.mark.parametrize("func", ["__class__", "__reduce_ex__", "validate", "func"])
def test_method_node_rejects_attribute_not_bound_to_owner(func):
    # ``func`` can name any attribute of the owner, while only a Python method
    # bound to the owner is saved as a ``MethodNode``. ``__class__`` is the
    # owner's class and ``__reduce_ex__`` a built-in method. ``validate`` and
    # ``func`` are instance attributes saved in the file: a bool, and a method
    # bound to another object.
    owner = FunctionTransformer(func=FunctionTransformer().transform)
    state = method_get_state(owner.fit, make_save_context())
    state["content"]["func"] = func

    node = get_tree(state, make_load_context(), trusted=None)
    msg = f"FunctionTransformer.{func} to be a method bound to the loaded object"
    with pytest.raises(ValueError, match=msg):
        node.construct()


@pytest.mark.parametrize(
    "method",
    [
        FunctionTransformer().fit,
        Pipeline([("clf", LogisticRegression())]).predict_proba,
    ],
    ids=["function", "available_if"],
)
def test_method_node_loads_genuine_bound_method(method):
    # The checks in ``_construct`` do not get in the way of a real bound method.
    # ``Pipeline.predict_proba`` is not a function of the class but an
    # ``available_if`` descriptor, which also returns a method bound to its
    # owner.
    data = dumps(method)
    loaded = loads(data, trusted=get_untrusted_types(data=data))
    assert loaded.__func__.__name__ == method.__func__.__name__
    assert type(loaded.__self__) is type(method.__self__)


@pytest.mark.parametrize("module", ["numpy.ma", "numpy.ma.core"])
def test_method_node_owner_module_of_another_version(module):
    # The module of a class can differ between the versions writing and reading
    # a file: ``MaskedArray`` is in ``numpy.ma.core`` before numpy 2 and in
    # ``numpy.ma`` since. Both names are the same class, which is what the owner
    # is compared with, so a file written with either of them loads.
    method = np.ma.MaskedArray([1, 2], mask=[False, True]).filled
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as zip_file:
        state = method_get_state(method, SaveContext(zip_file=zip_file))
    state["__module__"] = state["content"]["obj"]["__module__"] = module

    load_context = LoadContext(src=ZipFile(buffer), protocol=PROTOCOL)
    loaded = get_tree(state, load_context, trusted=None).construct()
    assert type(loaded.__self__) is np.ma.MaskedArray
    assert loaded(0).tolist() == method(0).tolist()


def test_method_node_receiver_of_other_type_is_rejected(tmp_path):
    # End to end through the public API: a crafted file whose audit lists the
    # method under a trusted-looking owner is loaded with exactly that list
    # trusted. A "json" NdArrayNode builds a numpy object array whatever module
    # and class it declares, so the receiver below is reported as a Pipeline but
    # would be an ndarray. DictNode calls each key type with its key, which
    # would run ``ndarray.tofile(target, sep="\n")`` while loading.
    module, cls = "sklearn.pipeline", "Pipeline"
    target = tmp_path / "written_by_load.txt"

    def json_node(value):
        return {
            "__class__": type(value).__name__,
            "__module__": "builtins",
            "__loader__": "JsonNode",
            "content": json.dumps(value),
            "is_json": True,
        }

    def container(loader, content, **extra):
        name = {"TupleNode": "tuple", "ListNode": "list", "DictNode": "dict"}[loader]
        return {
            "__class__": name,
            "__module__": "builtins",
            "__loader__": loader,
            "content": content,
            **extra,
        }

    str_type = {"__class__": "str", "__module__": "builtins", "__loader__": "TypeNode"}
    receiver = {
        "__class__": cls,
        "__module__": module,
        "__loader__": "NdArrayNode",
        "type": "json",
        "content": [json_node("written"), json_node("by load")],
        "shape": container("TupleNode", [json_node(2)]),
    }
    writer = {
        "__class__": cls,
        "__module__": module,
        "__loader__": "PartialNode",
        "content": {
            "func": {
                "__class__": cls,
                "__module__": module,
                "__loader__": "MethodNode",
                "content": {"obj": receiver, "func": "tofile"},
            },
            "args": container("TupleNode", []),
            "kwds": container(
                "DictNode",
                {"sep": json_node("\n")},
                key_types=container("ListNode", [str_type]),
            ),
            "namespace": json_node(None),
        },
    }

    def to_file(schema):
        schema.update(protocol=PROTOCOL, _skops_version="0.16.0")
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as zip_file:
            zip_file.writestr("schema.json", json.dumps(schema))
        return buffer.getvalue()

    msg = "but a NdArrayNode does not construct the type it declares"
    # The dict key type that would call the method is refused while the file
    # is read: the method's owner is refused before DictNode gets to check its
    # key types.
    data = to_file(
        container(
            "DictNode",
            {str(target): json_node(0)},
            key_types=container("ListNode", [writer]),
        )
    )
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)
    assert not target.exists()

    # The method itself is refused by the audit, rather than listed as
    # ``sklearn.pipeline.Pipeline.tofile``, since an NdArrayNode does not build
    # the type it declares; loading it, whatever is trusted, is refused too.
    data = to_file(writer["content"]["func"])
    with pytest.raises(ValueError, match=msg):
        get_untrusted_types(data=data)
    with pytest.raises(ValueError, match=msg):
        loads(data, trusted=[f"{module}.{cls}", f"{module}.{cls}.tofile"])
    assert not target.exists()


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
