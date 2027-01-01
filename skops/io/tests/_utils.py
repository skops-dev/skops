from __future__ import annotations

import io
import json
import sys
import warnings
from functools import wraps
from typing import Any
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator
from sklearn.utils._testing import assert_allclose_dense_sparse

from skops.io._protocol import PROTOCOL
from skops.io._utils import LoadContext, SaveContext, get_module, get_state

# TODO: Investigate why that seems to be an issue on MacOS (only observed with
# Python 3.8)
ATOL = 1e-6 if sys.platform == "darwin" else 1e-7


def _is_steps_like(obj):
    # helper function to check if an object is something like Pipeline.steps,
    # i.e. a list of tuples of names and estimators
    if not isinstance(obj, list):  # must be a list
        return False

    if not obj:  # must not be empty
        return False

    if not isinstance(obj[0], tuple):  # must be list of tuples
        return False

    lens = set(map(len, obj))
    if not lens == {2}:  # all elements must be length 2 tuples
        return False

    keys, vals = list(zip(*obj))

    if len(keys) != len(set(keys)):  # keys must be unique
        return False

    if not all(map(lambda x: isinstance(x, (type(None), BaseEstimator)), vals)):
        # values must be BaseEstimators or None
        return False

    return True


# The pairs of values being compared further up the stack, see
# ``_skip_circular_references``.
_COMPARING: set[tuple[int, int]] = set()


def _skip_circular_references(func):
    """Return early for a pair of values which is already being compared.

    Objects can refer back to themselves, directly or through their
    attributes, e.g. the tree of a fitted Birch. Comparing such a pair again
    would recurse forever; it is being compared further up the stack already.
    """

    @wraps(func)
    def wrapper(val1, val2, path=""):
        key = (id(val1), id(val2))
        if key in _COMPARING:
            return
        _COMPARING.add(key)
        try:
            return func(val1, val2, path=path)
        finally:
            _COMPARING.discard(key)

    return wrapper


def _assert_generic_objects_equal(val1, val2, path=""):
    def _is_builtin(val):
        # Check if value is a builtin type
        return getattr(getattr(val, "__class__", {}), "__module__", None) == "builtins"

    if isinstance(val1, (list, tuple, np.ndarray)):
        assert len(val1) == len(val2), f"Path: len({path})"
        for subval1, subval2 in zip(val1, val2):
            _assert_generic_objects_equal(subval1, subval2, path=f"{path}[]")
            return

    assert type(val1) is type(val2), f"Path: type({path})"
    if hasattr(val1, "__dict__"):
        assert_params_equal(val1.__dict__, val2.__dict__, path=f"{path}.__dict__")
    elif _is_builtin(val1):
        assert val1 == val2, f"Path: {path}"
    else:
        # not a normal Python class, could be e.g. a Cython class
        _assert_tuples_equal(
            val1.__reduce__(), val2.__reduce__(), path=f"{path}.__reduce__"
        )


def _assert_tuples_equal(val1, val2, path=""):
    assert len(val1) == len(val2), f"Path: len({path})"
    for subval1, subval2 in zip(val1, val2):
        _assert_vals_equal(subval1, subval2, path=f"{path}[]")


@_skip_circular_references
def _assert_vals_equal(val1, val2, path=""):
    if isinstance(val1, type):  # e.g. could be np.int64
        assert val1 is val2, f"Path: {path}"
    elif hasattr(val1, "__getstate__") and (val1.__getstate__() is not None):
        # This includes BaseEstimator since they implement __getstate__ and
        # that returns the parameters as well.
        # Since Python 3.11, all objects have a __getstate__ but they return
        # None by default, in which case this check is not performed.
        # Some objects return a tuple of parameters, others a dict.
        state1 = val1.__getstate__()
        state2 = val2.__getstate__()
        assert type(state1) is type(state2), f"Path: {path}"
        if isinstance(state1, tuple):
            _assert_tuples_equal(state1, state2, path=path)
        else:
            assert_params_equal(
                val1.__getstate__(), val2.__getstate__(), path=f"{path}.__getstate__()"
            )
    elif sparse.issparse(val1):
        assert sparse.issparse(val2) and ((val1 - val2).nnz == 0), f"Path: {path}"
    elif isinstance(val1, (np.ndarray, np.generic)):
        if len(val1.dtype) == 0:
            # for arrays with at least 2 dimensions, check that contiguity is
            # preserved, but only if the array is not a view
            if val1.squeeze().ndim > 1 and val1.flags["OWNDATA"]:
                assert val1.flags["C_CONTIGUOUS"] is val2.flags["C_CONTIGUOUS"], (
                    f"Path: {path}.flags"
                )
                assert val1.flags["F_CONTIGUOUS"] is val2.flags["F_CONTIGUOUS"], (
                    f"Path: {path}.flags"
                )
            if val1.dtype == object:
                assert val2.dtype == object, f"Path: {path}.dtype"
                assert val1.shape == val2.shape, f"Path: {path}.shape"
                for subval1, subval2 in zip(val1, val2):
                    _assert_generic_objects_equal(subval1, subval2, path=f"{path}[]")
            else:
                # simple comparison of arrays with simple dtypes, almost all
                # arrays are of this sort.
                np.testing.assert_array_equal(val1, val2, err_msg=f"Path: {path}")
        elif len(val1.shape) == 1:
            # comparing arrays with structured dtypes, but they have to be 1D
            # arrays. This is what we get from the Tree's state.
            assert np.all([x == y for x, y in zip(val1, val2)]), f"Path: {path}"
        else:
            # we don't know what to do with these values, for now.
            assert False, f"Path: {path}"
    elif isinstance(val1, (tuple, list)):
        _assert_tuples_equal(val1, val2, path=path)
    elif isinstance(val1, float) and np.isnan(val1):
        assert np.isnan(val2), f"Path: {path}"
    elif isinstance(val1, dict):
        # dictionaries are compared by comparing their values recursively.
        assert set(val1.keys()) == set(val2.keys()), f"Path: {path}.keys()"
        for key in val1:
            _assert_vals_equal(val1[key], val2[key], path=f"{path}[{key}]")
    elif hasattr(val1, "__dict__") and hasattr(val2, "__dict__"):
        _assert_vals_equal(val1.__dict__, val2.__dict__, path=f"{path}.__dict__")
    elif isinstance(val1, np.ufunc):
        assert val1 == val2, f"Path: {path}"
    elif val1.__class__.__module__ == "builtins":
        assert val1 == val2, f"Path: {path}"
    else:
        _assert_generic_objects_equal(val1, val2, path=path)


def _clean_params(params):
    # this function deals with cleaning special parameters that for one reason
    # or another should be removed or modified.
    params = params.copy()

    # see #375
    keys_to_remove = ["_has_canonical_format", "_has_sorted_indices"]
    for key in keys_to_remove:
        params.pop(key, None)

    return params


@_skip_circular_references
def assert_params_equal(params1, params2, path=""):
    # helper function to compare estimator dictionaries of parameters
    if params1 is None and params2 is None:
        return

    params1, params2 = _clean_params(params1), _clean_params(params2)
    assert len(params1) == len(params2), f"Path: len({path})"
    assert set(params1.keys()) == set(params2.keys()), f"Path: {path}.keys()"
    for key in params1:
        with warnings.catch_warnings():
            # this is to silence the deprecation warning from _DictWithDeprecatedKeys
            warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
            val1, val2 = params1[key], params2[key]
            subpath = f"{path}[{key}]"
        assert type(val1) is type(val2), f"Path: type({subpath})"

        if _is_steps_like(val1):
            # Deal with Pipeline.steps, FeatureUnion.transformer_list, etc.
            assert _is_steps_like(val2), f"Path: {subpath}"
            val1, val2 = dict(val1), dict(val2)

        if isinstance(val1, (tuple, list)):
            assert len(val1) == len(val2)
            for subval1, subval2 in zip(val1, val2):
                _assert_vals_equal(subval1, subval2, path=f"{subpath}[]")
        elif isinstance(val1, dict):
            assert_params_equal(val1, val2, path=subpath)
        else:
            _assert_vals_equal(val1, val2, path=subpath)


def assert_method_outputs_equal(estimator, loaded, X):
    # helper function that checks the output of all supported methods
    for method in [
        "predict",
        "predict_proba",
        "decision_function",
        "transform",
        "predict_log_proba",
    ]:
        err_msg = (
            f"{estimator.__class__.__name__}.{method}() doesn't produce the same"
            " results after loading the persisted model."
        )
        if hasattr(estimator, method):
            X_out1 = getattr(estimator, method)(X)
            X_out2 = getattr(loaded, method)(X)
            assert_allclose_dense_sparse(X_out1, X_out2, err_msg=err_msg, atol=ATOL)


def _unused_id(schema: dict) -> int:
    """Return an ``__id__`` which no node of ``schema`` uses.

    The ``__id__`` of a node is the ``id()`` of the object at dump time. Some of
    those objects were temporaries which have been freed since, so the ``id()``
    of an object created after dumping can coincide with one of them. Two nodes
    sharing an ``__id__`` are loaded as the same object.
    """
    used: set[int] = set()

    def collect(state):
        if isinstance(state, dict):
            if "__id__" in state:
                used.add(state["__id__"])
            for value in state.values():
                collect(value)
        elif isinstance(state, list):
            for value in state:
                collect(value)

    collect(schema)
    return max(used, default=0) + 1


def downgrade_state(
    *, data: bytes, keys: list[str] | None, old_state: dict, protocol: int
):
    """Function to downgrade the persisted state of a skops object.

    This function is important for testing upgrades to the skops persistence
    protocol. When an upgrade is made, we add a test to ensure that the old
    state can still be loaded successfully. For this, we need to generate a
    state that looks like it came from the previous protocol. This function
    helps doing that.

    The caller should pass the new state, the path to the sub-state that needs
    to be downgraded, the actual old state to be downgraded to, and the protocol
    of that old version. Then this function will replace the new state with the
    old state and insert the old protocol number. It also adds an ``__id__``
    field, which is expected for memoization.

    Here is an example of how to use it:

    .. code:: python

        estimator = ...
        # get the state of the object using current protocol
        dumped = sio.dumps(estimator)
        # let's assume that estimator.foo.bar was changed
        keys = ["foo", "bar"]
        old_state = old_get_state_function(bar)
        downgraded = downgrad_state(
            data=dumped,
            keys=keys,
            old_state=old_state
            protocol=current_protocol - 1,
        )
        # check that this does not raise an error:
        sio.loads(downgrade, trusted=...)

    Parameters
    ----------
    data : bytes
        The old state, as generated by ``skops.io.dumps``.

    keys : list of str, or None
        The keys that lead to the old state. E.g. if we want to replace
        ``state["foo"]["bar"]``, then keys should be ``["foo", "bar"]``. If
        ``keys=None``, the whole schema is instead replaced by the old state
        being passed.

    old_state : dict
        The old state, as would be produced by the old ``get_state`` function.

    protocol : int
        The protocol number corresponding to the old state.

    Returns
    -------
    bytes
        The old state, as would have been dumped by ``skops.io.dumps``.

    """
    # load from bytes
    with ZipFile(io.BytesIO(data), "r") as zip_file:
        schema = json.loads(zip_file.read("schema.json"))

    # replace state in schema using old state
    if keys is None:
        # replace all fields
        schema = old_state
        schema["__id__"] = _unused_id(schema)
    else:
        # replace specific field
        state = schema
        for key in keys[:-1]:
            state = state[key]
        state[keys[-1]] = old_state

        # there has to be an __id__ field for memoization
        state[keys[-1]]["__id__"] = _unused_id(schema)

    schema["protocol"] = protocol

    # dump into bytes
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as zip_file:
        zip_file.writestr("schema.json", json.dumps(schema, indent=2))
    return buffer.getbuffer().tobytes()


def make_save_context() -> SaveContext:
    """Return a ``SaveContext`` backed by a throwaway in-memory zip file."""
    return SaveContext(zip_file=ZipFile(io.BytesIO(), "w"))


def make_load_context() -> LoadContext:
    """Return a ``LoadContext`` backed by an empty in-memory zip file.

    Each call returns a new context, and hence a new memo, so that the nodes
    of one tree are not reused when building another one.
    """
    buffer = io.BytesIO()
    with ZipFile(buffer, "w"):
        pass
    return LoadContext(src=ZipFile(buffer, "r"), protocol=PROTOCOL)


def get_state_v2(value, save_context: SaveContext) -> dict:
    """Return the state of ``value`` as skops wrote it up to protocol 2.

    Protocol 3 saves the built-in containers and other objects without a node
    of their own through ``ObjectNode``. This writes them the way the nodes in
    ``skops.io.old._general_v2`` read them, to test that such files still
    load. NumPy arrays, functions and the other types with a ``get_state`` of
    their own are written by the current ``get_state``; if what it writes
    holds a protocol 3 ``ObjectNode``, e.g. the elements of an object array
    or the owner of a bound method, the value is refused, and so are a few
    types whose state changed otherwise, so a test cannot write a file
    version 0.16.0 never wrote.
    """
    import operator
    import pickle
    from collections import defaultdict
    from functools import partial
    from zoneinfo import ZoneInfo

    from skops.io._utils import _get_state

    def state(**kwargs):
        return {
            "__class__": type(value).__name__,
            "__module__": get_module(type(value)),
            **kwargs,
        }

    if isinstance(value, (ZoneInfo, np.random.Generator, np.random.RandomState)):
        raise NotImplementedError(
            f"dumps_v2 cannot write {type(value).__name__} as protocol 2 did."
        )

    __id__ = save_context.memoize(value)
    res: dict[str, Any]
    if isinstance(value, defaultdict):
        res = state(
            __loader__="DefaultDictNode",
            content={
                "main": get_state_v2(dict(value), save_context),
                "default_factory": get_state_v2(value.default_factory, save_context),
            },
        )
    elif isinstance(value, dict):
        content = {}
        key_types = []
        for key, item in value.items():
            key_types.append(type(key))
            if np.isscalar(key) and hasattr(key, "item"):
                key = key.item()
            content[key] = get_state_v2(item, save_context)
        res = state(
            __loader__="DictNode",
            content=content,
            key_types=get_state_v2(key_types, save_context),
        )
    elif isinstance(value, (list, set)):
        res = state(
            __loader__="ListNode" if isinstance(value, list) else "SetNode",
            content=[get_state_v2(item, save_context) for item in value],
        )
    elif isinstance(value, tuple):
        res = state(
            __loader__="TupleNode",
            content=[get_state_v2(item, save_context) for item in value],
        )
    elif isinstance(value, slice):
        res = state(
            __loader__="SliceNode",
            content={"start": value.start, "stop": value.stop, "step": value.step},
        )
    elif isinstance(value, partial):
        _, _, (func, args, kwds, namespace) = value.__reduce__()
        res = state(
            __loader__="PartialNode",
            content={
                "func": get_state_v2(func, save_context),
                "args": get_state_v2(args, save_context),
                "kwds": get_state_v2(kwds, save_context),
                "namespace": get_state_v2(namespace, save_context),
            },
        )
        res["__class__"] = "partial"
    elif isinstance(
        value, (operator.attrgetter, operator.itemgetter, operator.methodcaller)
    ):
        _, attrs = value.__reduce__()
        res = state(
            __loader__="OperatorFuncNode", attrs=get_state_v2(attrs, save_context)
        )
    elif type(value) in (str, int, float, bool, type(None)):
        res = {
            "__class__": "str",
            "__module__": "builtins",
            "__loader__": "JsonNode",
            "content": json.dumps(value),
            "is_json": True,
        }
    elif _get_state.dispatch(type(value)) is not _get_state.dispatch(object):
        # e.g. functions, types, NumPy arrays and scalars
        res = get_state(value, save_context)
        if _holds_protocol_3_node(res):
            raise NotImplementedError(
                f"dumps_v2 cannot write {type(value).__name__} as protocol 2 did."
            )
    else:
        try:
            reduced = value.__reduce__()
        except (TypeError, pickle.PicklingError):
            reduced = ()
        if (
            len(reduced) >= 2
            and reduced[0] is type(value)
            and all(item is None for item in reduced[2:])
        ):
            res = state(
                __loader__="ConstructorFromReduceNode",
                content=get_state_v2(reduced[1], save_context),
            )
        else:
            res = state(__loader__="ObjectNode")
            attrs = value.__getstate__() if hasattr(value, "__getstate__") else None
            if attrs is None:
                attrs = getattr(value, "__dict__", None)
            if attrs is not None:
                res["content"] = get_state_v2(attrs, save_context)
    res["__id__"] = __id__
    return res


def _holds_protocol_3_node(state) -> bool:
    # Only protocol 3 writes an ``ObjectNode`` with a ``call`` entry.
    if isinstance(state, dict):
        if state.get("__loader__") == "ObjectNode" and "call" in state:
            return True
        return any(_holds_protocol_3_node(item) for item in state.values())
    if isinstance(state, list):
        return any(_holds_protocol_3_node(item) for item in state)
    return False


def dumps_v2(obj, protocol: int = 2) -> bytes:
    """Return a skops file of ``obj`` as written up to protocol 2."""
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as zip_file:
        save_context = SaveContext(zip_file=zip_file, protocol=protocol)
        state = get_state_v2(obj, save_context)
        state["protocol"] = protocol
        state["_skops_version"] = "0.16.0"
        zip_file.writestr("schema.json", json.dumps(state))
    return buffer.getvalue()


def replace_child(data: bytes, keys: list[str | int], new_state: dict | list) -> bytes:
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
