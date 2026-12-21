from __future__ import annotations

import io
import json
import operator
import pickle
import uuid
import zoneinfo
from collections import defaultdict
from functools import partial
from reprlib import Repr
from types import FunctionType, MethodType
from typing import Any

import numpy as np

from ._audit import Node, get_tree
from ._protocol import PROTOCOL
from ._trusted_types import (
    CONTAINER_TYPE_NAMES,
    NUMPY_DTYPE_TYPE_NAMES,
    NUMPY_UFUNC_TYPE_NAMES,
    PRIMITIVE_TYPE_NAMES,
    SCIPY_UFUNC_TYPE_NAMES,
    SKLEARN_ESTIMATOR_TYPE_NAMES,
    SKLEARN_INTERNAL_TYPE_NAMES,
)
from ._utils import (
    LoadContext,
    SaveContext,
    TrustedTypes,
    _import_obj,
    get_module,
    get_state,
    gettype,
)
from .exceptions import UnsupportedTypeException

arepr = Repr()
arepr.maxstring = 24


def _get_attrs_state(obj: Any, save_context: SaveContext) -> dict[str, Any] | None:
    """Return the state of the instance attributes of a container, if any.

    A plain dict, list or set has no instance attributes. An instance of a
    subclass has a ``__dict__``, unless the class defines ``__slots__``, and
    its attributes are read the way ``object_get_state`` reads them: through
    ``__getstate__`` when the object has one, and from ``__dict__`` otherwise.
    Every object has a ``__getstate__`` since Python 3.11, and the default one
    returns ``None`` when there is nothing to save. A class which defines its
    own decides what is worth saving, an empty dict included, and gets it back
    through ``__setstate__``, as with pickle. ``None`` is returned when there
    is nothing to save, so that the state of an object without attributes is
    the same on every Python version.
    """
    if hasattr(obj, "__getstate__"):
        attrs = obj.__getstate__()
    else:
        # Python < 3.11, where only a custom ``__getstate__`` exists: an empty
        # ``__dict__`` is what the default ``__getstate__`` reports as ``None``.
        attrs = getattr(obj, "__dict__", None) or None
    if attrs is None:
        return None
    return get_state(attrs, save_context)


def _get_attrs_tree(
    state: dict[str, Any], load_context: LoadContext, trusted: TrustedTypes | None
) -> Node | None:
    """Return the node of the ``attrs`` entry of ``state``, if there is one.

    The entry is written by ``_get_attrs_state``, for instances which have
    attributes.
    """
    attrs = state.get("attrs")
    if attrs is None:
        return None
    return get_tree(attrs, load_context, trusted=trusted)


def _set_attrs(instance: Any, attrs: Node | None) -> None:
    """Give ``instance`` its attributes back from the node of their state.

    ``ObjectNode``, ``DictNode``, ``ListNode`` and ``SetNode`` create the
    instance with ``__new__`` and then restore its attributes the way pickle
    does: through ``__setstate__`` when the instance has one, and otherwise
    by updating its ``__dict__``. The default ``__getstate__`` of an object
    whose class defines ``__slots__`` returns a ``(dict_state, slots_state)``
    tuple instead of a dict, and the slot values are set one by one.
    """
    if attrs is None:
        return
    state = attrs.construct()
    if state is None:
        return
    if hasattr(instance, "__setstate__"):
        instance.__setstate__(state)
        return
    slots_state = None
    if isinstance(state, tuple) and len(state) == 2:
        state, slots_state = state
    if state:
        instance.__dict__.update(state)
    if slots_state:
        for name, value in slots_state.items():
            setattr(instance, name, value)


def _json_key(key: Any) -> Any:
    """Return the key under which ``json.dumps`` writes a dict key."""
    if isinstance(key, str):
        return key
    if key is None or isinstance(key, (bool, int, float)):
        # the same conversion as ``json.dumps``, e.g. True -> "true", 1 -> "1"
        return json.dumps(key)
    # ``json.dumps`` refuses any other key when the file is written
    return key


def dict_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    res = {
        "__class__": obj.__class__.__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "DictNode",
    }

    key_types = []
    content = {}
    json_keys: dict[Any, Any] = {}
    for key, value in obj.items():
        if isinstance(value, property):
            continue
        # one key type per saved entry; ``DictNode`` pairs them up on load
        key_types.append(type(key))
        original_key = key
        if np.isscalar(key) and hasattr(key, "item"):
            # convert numpy value to python object
            key = key.item()
        # Keys are written as JSON strings, so e.g. 1 and "1", True and "true",
        # or two NaN keys would be written as the same key, and only one of
        # them read back, which ``DictNode`` refuses as a corrupted file.
        json_key = _json_key(key)
        if json_key in json_keys:
            raise UnsupportedTypeException(
                f"Cannot save a dict with the keys {json_keys[json_key]!r} and "
                f"{original_key!r}, since both would be saved as the key "
                f"{json_key!r}."
            )
        json_keys[json_key] = original_key
        content[key] = get_state(value, save_context)
    res["content"] = content
    res["key_types"] = get_state(key_types, save_context)
    attrs = _get_attrs_state(obj, save_context)
    if attrs is not None:
        res["attrs"] = attrs
    return res


def _check_dict_key_types(key_types: Node, n_entries: int) -> None:
    """Check the key types of a dict while its file is read.

    ``DictNode._construct`` pairs the key types with the entries through
    ``zip`` and calls each key type on its key, so there has to be one
    ``TypeNode`` per entry. Used by the ``DictNode`` of every protocol.
    """
    # A ``__id__`` can alias the key types to a list which is still being
    # loaded, e.g. one that encloses the dict, and has no content yet.
    content = getattr(key_types, "content", None)
    if not isinstance(content, list):
        raise ValueError(
            "Expected a list of TypeNode as the key types of a dict, got a list "
            "which is still being loaded. This is probably due to a corrupted or a "
            "malicious file."
        )
    # The entries are the nodes ``get_tree`` handed back, so this also covers
    # an entry aliased to another node through ``__id__``.
    for key_type in content:
        if not isinstance(key_type, TypeNode):
            raise ValueError(
                "Expected a list of TypeNode as the key types of a dict, got "
                f"{type(key_type).__name__}. This is probably due to a corrupted "
                "or a malicious file."
            )
    # ``zip`` would silently drop entries or types if their numbers differ.
    if len(content) != n_entries:
        raise ValueError(
            "Expected one key type per entry of the dict, got "
            f"{len(content)} key types for {n_entries} entries. This is probably "
            "due to a corrupted or a malicious file."
        )


# The types of the keys ``dict_get_state`` can save: JSON only takes str, int,
# float, bool and None keys, and numpy scalars are converted to those first.
# ``np.str_`` and ``np.float64`` derive from ``str`` and ``float``.
_DICT_KEY_TYPES = (str, int, float, np.bool_, np.number)


def _construct_dict_key_types(key_types: Node) -> list[type]:
    """Construct the key types of a dict and check them before any is called.

    A ``TypeNode`` imports whatever it names, a function as well as a type,
    since functions such as ``len`` are saved through it too, and several
    types, such as ``tuple``, are trusted by default. A key type is called on
    a key taken from the file, so a trusted function named there, e.g.
    ``builtins.eval``, would be called on a string chosen by the file, and
    ``tuple`` would turn a long key into a tuple of one string per character.
    ``dict_get_state`` saves ``type(key)``, so a genuine file only holds the
    types of keys it can save.
    """
    constructed = key_types.construct()
    for k_type in constructed:
        if not (isinstance(k_type, type) and issubclass(k_type, _DICT_KEY_TYPES)):
            name = getattr(k_type, "__name__", type(k_type).__name__)
            raise ValueError(
                "Expected the type of a str, int, float or numpy scalar as the "
                f"key type of a dict entry, got {name}. This is probably due to a "
                "corrupted or a malicious file."
            )
    return constructed


class DictNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.trusted = self._get_trusted(trusted, [dict, "collections.OrderedDict"])
        self.key_types = get_tree(
            state["key_types"], load_context, trusted=trusted, allowed_types=(ListNode,)
        )
        _check_dict_key_types(self.key_types, len(state["content"]))
        self.content = {
            key: get_tree(value, load_context, trusted=trusted)
            for key, value in state["content"].items()
        }
        self.children = {"key_types": self.key_types, "content": self.content}
        # the instance attributes of a subclass, see ``_get_attrs_state``
        self.attrs = _get_attrs_tree(state, load_context, trusted)
        if self.attrs is not None:
            self.children["attrs"] = self.attrs

    def _construct(self):
        cls: type[object] = gettype(self.module_name, self.class_name)
        # As pickle does, the instance is created with ``__new__`` instead of
        # through its constructor, filled in place and then given its
        # attributes back. It is stored before its items are constructed, so
        # that items which refer back to it get the instance, see
        # ``Node.construct``.
        instance: Any = cls.__new__(cls)
        self._constructed = instance
        key_types = _construct_dict_key_types(self.key_types)
        for k_type, (key, val) in zip(key_types, self.content.items()):
            instance[k_type(key)] = val.construct()
        _set_attrs(instance, self.attrs)
        return instance


def defaultdict_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    res = {
        "__class__": obj.__class__.__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "DefaultDictNode",
    }
    content = {}
    # explicitly pass a dict object instead of _DictWithDeprecatedKeys and
    # later construct a _DictWithDeprecatedKeys object.
    content["main"] = get_state(dict(obj), save_context)
    content["default_factory"] = get_state(obj.default_factory, save_context)
    res["content"] = content
    attrs = _get_attrs_state(obj, save_context)
    if attrs is not None:
        res["attrs"] = attrs
    return res


class DefaultDictNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.trusted = self._get_trusted(trusted, ["collections.defaultdict"])
        self.main = get_tree(
            state["content"]["main"],
            load_context,
            trusted=trusted,
            allowed_types=(DictNode,),
        )
        self.default_factory = get_tree(
            state["content"]["default_factory"], load_context, trusted=trusted
        )
        self.children = {"main": self.main, "default_factory": self.default_factory}
        # the instance attributes of a subclass, see ``_get_attrs_state``
        self.attrs = _get_attrs_tree(state, load_context, trusted)
        if self.attrs is not None:
            self.children["attrs"] = self.attrs

    def _construct(self):
        cls: type[object] = gettype(self.module_name, self.class_name)
        # Like ``DictNode``: the instance is created with ``__new__``, stored,
        # given its default factory, filled in place and then given its
        # attributes back. Pickle builds a defaultdict through its constructor
        # with the default factory instead, which a subclass whose constructor
        # takes other arguments does not accept.
        instance: Any = cls.__new__(cls)
        self._constructed = instance
        instance.default_factory = self.default_factory.construct()
        for key, value in self.main.construct().items():
            instance[key] = value
        _set_attrs(instance, self.attrs)
        return instance


def list_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    res = {
        "__class__": obj.__class__.__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "ListNode",
    }
    content = [get_state(value, save_context) for value in obj]

    res["content"] = content
    attrs = _get_attrs_state(obj, save_context)
    if attrs is not None:
        res["attrs"] = attrs
    return res


class ListNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.trusted = self._get_trusted(trusted, [list])
        self.content = [
            get_tree(value, load_context, trusted=trusted) for value in state["content"]
        ]
        self.children = {"content": self.content}
        # the instance attributes of a subclass, see ``_get_attrs_state``
        self.attrs = _get_attrs_tree(state, load_context, trusted)
        if self.attrs is not None:
            self.children["attrs"] = self.attrs

    def _construct(self):
        cls: type[object] = gettype(self.module_name, self.class_name)
        # As pickle does, the instance is created with ``__new__`` instead of
        # through its constructor, filled in place and then given its
        # attributes back. It is stored before its items are constructed, so
        # that items which refer back to it get the instance, see
        # ``Node.construct``.
        instance: Any = cls.__new__(cls)
        self._constructed = instance
        instance.extend([item.construct() for item in self.content])
        _set_attrs(instance, self.attrs)
        return instance


def set_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    res = {
        "__class__": obj.__class__.__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "SetNode",
    }
    content = [get_state(value, save_context) for value in obj]
    res["content"] = content
    attrs = _get_attrs_state(obj, save_context)
    if attrs is not None:
        res["attrs"] = attrs
    return res


class SetNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.trusted = self._get_trusted(trusted, [set])
        self.content = [
            get_tree(value, load_context, trusted=trusted) for value in state["content"]
        ]
        self.children = {"content": self.content}
        # the instance attributes of a subclass, see ``_get_attrs_state``
        self.attrs = _get_attrs_tree(state, load_context, trusted)
        if self.attrs is not None:
            self.children["attrs"] = self.attrs

    def _construct(self):
        cls: type[object] = gettype(self.module_name, self.class_name)
        # Like ``ListNode``: the instance is created with ``__new__``, stored,
        # filled in place and then given its attributes back. Pickle builds a
        # set subclass through its constructor instead, which would leave no
        # instance to hand out to items which refer back to it. The items are
        # added with the built-in ``set.update``, as the constructor would, so
        # that an overridden ``update`` does not run on a bare instance.
        instance: Any = cls.__new__(cls)
        self._constructed = instance
        set.update(instance, [item.construct() for item in self.content])
        _set_attrs(instance, self.attrs)
        return instance


def tuple_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    res = {
        "__class__": obj.__class__.__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "TupleNode",
    }
    content = tuple(get_state(value, save_context) for value in obj)
    res["content"] = content
    return res


class TupleNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.trusted = self._get_trusted(trusted, [tuple])
        self.content = [
            get_tree(value, load_context, trusted=trusted) for value in state["content"]
        ]
        self.children = {"content": self.content}

    def _construct(self):
        # Returns a tuple or a namedtuple instance.

        cls = gettype(self.module_name, self.class_name)
        content = tuple(value.construct() for value in self.content)

        if self.isnamedtuple(cls):
            return cls(*content)
        return content

    def isnamedtuple(self, t) -> bool:
        # This is needed since namedtuples need to have the args when
        # initialized.
        b = t.__bases__
        if len(b) != 1 or b[0] is not tuple:
            return False
        f = getattr(t, "_fields", None)
        if not isinstance(f, tuple):
            return False
        return all(isinstance(n, str) for n in f)


def function_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    res = {
        "__class__": obj.__name__,
        "__module__": get_module(obj),
        "__loader__": "FunctionNode",
    }
    return res


class FunctionNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        # TODO: what do we trust?
        self.trusted = self._get_trusted(
            trusted, default=SCIPY_UFUNC_TYPE_NAMES + NUMPY_UFUNC_TYPE_NAMES
        )
        self.children = {}

    def _construct(self):
        return gettype(self.module_name, self.class_name)

    def _get_function_name(self) -> str:
        return f"{self.module_name}.{self.class_name}"

    def get_unsafe_set(self) -> set[str]:
        fn_name = self._get_function_name()
        if (self.trusted is True) or (fn_name in self.trusted):
            return set()

        return {fn_name}


def partial_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    _, _, (func, args, kwds, namespace) = obj.__reduce__()
    res = {
        "__class__": "partial",  # don't allow any subclass
        "__module__": get_module(type(obj)),
        "__loader__": "PartialNode",
        "content": {
            "func": get_state(func, save_context),
            "args": get_state(args, save_context),
            "kwds": get_state(kwds, save_context),
            "namespace": get_state(namespace, save_context),
        },
    }
    return res


class PartialNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        # TODO: should we trust anything?
        self.trusted = self._get_trusted(trusted, [])
        content = state["content"]
        self.func = get_tree(content["func"], load_context, trusted=trusted)
        self.args = get_tree(
            content["args"], load_context, trusted=trusted, allowed_types=(TupleNode,)
        )
        self.kwds = get_tree(
            content["kwds"], load_context, trusted=trusted, allowed_types=(DictNode,)
        )
        # the ``__dict__`` of the partial object, or None if it had none
        self.namespace = get_tree(
            content["namespace"],
            load_context,
            trusted=trusted,
            allowed_types=(DictNode, JsonNode),
        )
        self.children = {
            "func": self.func,
            "args": self.args,
            "kwds": self.kwds,
            "namespace": self.namespace,
        }

    def _construct(self):
        func = self.func.construct()
        args = self.args.construct()
        kwds = self.kwds.construct()
        namespace = self.namespace.construct()
        instance = partial(func, *args, **kwds)  # always use partial, not a subclass
        # ``namespace`` is the ``__dict__`` of the original partial object, or
        # None if it had none; this is what ``partial.__setstate__`` restores.
        if namespace:
            instance.__dict__.update(namespace)
        return instance


def type_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # To serialize a type, we first need to set the metadata to tell that it's
    # a type, then store the type's info itself in the content field.
    res = {
        "__class__": obj.__name__,
        "__module__": get_module(obj),
        "__loader__": "TypeNode",
    }
    return res


class TypeNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        # TODO: what do we trust?
        self.trusted = self._get_trusted(
            trusted,
            PRIMITIVE_TYPE_NAMES + CONTAINER_TYPE_NAMES + NUMPY_DTYPE_TYPE_NAMES,
        )
        # We use a bare Node type here since a Node only checks the type in the
        # dict using __class__ and __module__ keys.
        self.children = {}

    def _construct(self):
        return _import_obj(self.module_name, self.class_name)


def slice_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    res = {
        "__class__": obj.__class__.__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "SliceNode",
        "content": {
            "start": obj.start,
            "stop": obj.stop,
            "step": obj.step,
        },
    }
    return res


class SliceNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.trusted = self._get_trusted(trusted, [slice])
        self.start = state["content"]["start"]
        self.stop = state["content"]["stop"]
        self.step = state["content"]["step"]
        self.children = {"start": self.start, "stop": self.stop, "step": self.step}

    def _construct(self):
        return slice(self.start, self.stop, self.step)

    def get_unsafe_set(self):
        return set()


def object_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # This method is for objects which can either be persisted with json, or
    # the ones for which we can get/set attributes through
    # __getstate__/__setstate__ or reading/writing to __dict__.

    # We first check if the object can be serialized using json.
    try:
        # if we can simply use json, then we're done.
        obj_str = json.dumps(obj)
        return {
            "__class__": "str",
            "__module__": "builtins",
            "__loader__": "JsonNode",
            "content": obj_str,
            "is_json": True,
        }
    except Exception:
        pass

    # Then we check if the output of __reduce__ is of the form
    # (constructor, (constructor_args,)), optionally followed by ``None``
    # entries for the state, list items, dict items and state setter of the
    # pickle protocol, i.e. the constructor call alone restores the object.
    # ``datetime.timezone`` for instance returns ``(timezone, (offset,), None)``.
    # If the constructor is the same as the object's type, then we consider it
    # safe to call it with the specified arguments.
    #
    # The call is only a probe for that shape. Objects that cannot be pickled
    # raise from ``__reduce__``, e.g. Cython extension types with a
    # ``__cinit__`` such as ``pandas._libs.internals.BlockValuesRefs``, and for
    # those we fall through to the ``__getstate__``/``__dict__`` path below, as
    # we did before this probe existed.
    try:
        reduce_output = obj.__reduce__()
    except Exception:
        reduce_output = ()
    if (
        len(reduce_output) >= 2
        and reduce_output[0] is type(obj)
        and all(item is None for item in reduce_output[2:])
    ):
        return {
            "__class__": type(obj).__name__,
            "__module__": get_module(type(obj)),
            "__loader__": "ConstructorFromReduceNode",
            "content": get_state(reduce_output[1], save_context),
        }

    # Otherwise we recover the object from the __dict__ or __getstate__
    res = {
        "__class__": obj.__class__.__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "ObjectNode",
    }

    # __getstate__ takes priority over __dict__, and if non exist, we only save
    # the type of the object, and loading would mean instantiating the object.
    if hasattr(obj, "__getstate__"):
        attrs = obj.__getstate__()
    elif hasattr(obj, "__dict__"):
        attrs = obj.__dict__
    else:
        return res

    content = get_state(attrs, save_context)
    # it's sufficient to store the "content" because we know that this dict can
    # only have str type keys
    res["content"] = content
    return res


def zoneinfo_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # ``ZoneInfo.__reduce__`` returns ``(ZoneInfo._unpickle, (key, from_cache))``,
    # i.e. a classmethod rather than the type, which ``object_get_state`` does
    # not accept as a constructor. Calling the type with the key is what
    # ``_unpickle`` does, so the object can be persisted as a plain constructor
    # call and loaded with ``ConstructorFromReduceNode``. The ``from_cache``
    # flag is deliberately not preserved: it only controls whether the object
    # is the process-wide cached instance for its key, and a loaded object
    # always is.
    try:
        obj.__reduce__()
    except pickle.PicklingError as err:
        # Objects created with ``ZoneInfo.from_file`` hold data that did not
        # come from a key, so they cannot be loaded from one. Pickle refuses
        # them for the same reason, and so do we, instead of writing a file
        # that fails to load or loads different time zone data.
        raise UnsupportedTypeException(
            "ZoneInfo objects created with ZoneInfo.from_file are not supported,"
            " since their time zone data cannot be loaded from a key; create the"
            " object with ZoneInfo(key) instead."
        ) from err
    return {
        "__class__": type(obj).__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "ConstructorFromReduceNode",
        "content": get_state((obj.key,), save_context),
    }


class ConstructorFromReduceNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        # ``__reduce__`` gives the constructor arguments as a tuple
        self.content = get_tree(
            state["content"], load_context, trusted=trusted, allowed_types=(TupleNode,)
        )
        self.children = {"content": self.content}

    def _construct(self):
        cls = gettype(self.module_name, self.class_name)
        _check_not_operator_func(cls)
        return cls(*self.content.construct())


class ObjectNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)

        content = state.get("content")
        self.attrs: Node | None = None
        if content is not None:
            self.attrs = get_tree(content, load_context, trusted=trusted)

        self.children = {"attrs": self.attrs}
        # TODO: what do we trust?
        self.trusted = self._get_trusted(
            trusted,
            default=SKLEARN_ESTIMATOR_TYPE_NAMES + SKLEARN_INTERNAL_TYPE_NAMES,
        )

    def _construct(self):
        cls: type[object] = gettype(self.module_name, self.class_name)

        # Instead of simply constructing the instance, we use __new__, which
        # bypasses the __init__, and then we set the attributes. This solves the
        # issue of required init arguments. Note that the instance created here
        # might not be valid until all its attributes have been set below.
        instance = cls.__new__(cls)
        # Make the instance available to attributes which refer back to it, see
        # ``Node.construct``.
        self._constructed = instance
        _set_attrs(instance, self.attrs)
        return instance


def method_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # This method is used to persist bound methods, which are
    # dependent on a specific instance of an object.
    # It stores the state of the object the method is bound to,
    # and prepares both to be persisted.
    owner = obj.__self__
    func_name = obj.__func__.__name__
    # MethodNode checks these against the type of the persisted owner, so the
    # module has to be the one of the owner's class, not the one where the
    # method is defined, which differs when the method is inherited from a
    # class in another module.
    res = {
        "__class__": owner.__class__.__name__,
        "__module__": get_module(type(owner)),
        "__loader__": "MethodNode",
        "content": {
            "func": func_name,
            "obj": get_state(owner, save_context),
        },
    }
    return res


class MethodNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        obj = get_tree(state["content"]["obj"], load_context, trusted=trusted)
        if self.module_name != obj.module_name or self.class_name != obj.class_name:
            raise ValueError(
                f"Expected object of type {self.module_name}.{self.class_name}, got"
                f" {obj.module_name}.{obj.class_name}. This is probably due to a"
                " corrupted or a malicious file."
            )
        self.obj = obj
        self.func: str = state["content"]["func"]
        self.children = {"obj": self.obj, "func": self.func}
        # TODO: what do we trust?
        self.trusted = self._get_trusted(trusted, [])

    def get_unsafe_set(self) -> set[str]:
        res = super().get_unsafe_set()
        res.add(f"{self.obj.module_name}.{self.obj.class_name}.{self.func}")
        return res

    def _construct(self):
        loaded_obj = self.obj.construct()
        method = getattr(loaded_obj, self.func)
        return method


def unsupported_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    raise UnsupportedTypeException(
        f"Objects of type {obj.__class__.__name__} are not supported yet."
    )


class JsonNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.content = state["content"]
        self.children = {}
        self.trusted = self._get_trusted(trusted, PRIMITIVE_TYPE_NAMES)

    def is_safe(self) -> bool:
        # JsonNode is always considered safe.
        # TODO: should we consider a JsonNode always safe?
        return True

    def is_self_safe(self) -> bool:
        return True

    def get_unsafe_set(self) -> set[str]:
        return set()

    def _construct(self):
        return json.loads(self.content)

    def format(self) -> str:
        """Representation of the node's content.

        Since no module is used, just show the content.

        """
        return f"json-type({self.content})"


def bytes_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    f_name = f"{uuid.uuid4()}.bin"
    save_context.zip_file.writestr(f_name, obj)
    res = {
        "__class__": obj.__class__.__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "BytesNode",
        "file": f_name,
    }
    return res


def bytearray_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    res = bytes_get_state(obj, save_context)
    res["__loader__"] = "BytearrayNode"
    return res


class BytesNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.trusted = self._get_trusted(trusted, [bytes])
        self.content = io.BytesIO(load_context.src.read(state["file"]))
        self.children = {"content": self.content}

    def _construct(self) -> Any:
        # ``Any`` since ``BytearrayNode`` overrides this to return a bytearray
        content = self.content.getvalue()
        return content

    def format(self):
        content = self.content.getvalue()
        byte_repr = arepr.repr(content)
        return byte_repr


class BytearrayNode(BytesNode):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.trusted = self._get_trusted(trusted, [bytearray])

    def _construct(self):
        content_bytes = super()._construct()
        content_bytearray = bytearray(list(content_bytes))
        return content_bytearray

    def format(self):
        return f"bytearray({super().format()})"


def operator_func_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    constructor, args = obj.__reduce__()
    kwargs: dict[str, Any] = {}
    if isinstance(constructor, partial):
        # ``methodcaller`` with keyword arguments reduces to
        # ``(partial(methodcaller, name, **kwargs), args)``, i.e. the method
        # name and the keyword arguments live in the partial, not in ``args``.
        args = constructor.args + args
        kwargs = dict(constructor.keywords)
        constructor = constructor.func
    if constructor is not type(obj):  # pragma: no cover
        raise UnsupportedTypeException(
            f"Unsupported __reduce__ output for {obj.__class__.__name__}: "
            f"{obj.__reduce__()!r}"
        )
    if not isinstance(obj, operator.itemgetter):
        # The names, i.e. every argument of an attrgetter and the first one of
        # a methodcaller, are saved as plain strings for ``OperatorFuncNode``
        # to audit them. A subclass of str such as ``np.str_`` would be saved
        # through another node.
        n_names = 1 if isinstance(obj, operator.methodcaller) else len(args)
        args = tuple(str.__str__(arg) for arg in args[:n_names]) + args[n_names:]
    res = {
        "__class__": obj.__class__.__name__,
        "__module__": "operator",
        "__loader__": "OperatorFuncNode",
        "attrs": get_state(args, save_context),
        "kwargs": get_state(kwargs, save_context),
    }
    return res


# The only callables an ``OperatorFuncNode`` builds. It looks its class up in
# the ``operator`` module, where e.g. ``call`` would call an object taken from
# the file with arguments taken from the file.
_OPERATOR_FUNCS = ("attrgetter", "itemgetter", "methodcaller")


def _check_operator_func_class(class_name: str) -> None:
    """Raise ``ValueError`` if ``class_name`` is not one of ``_OPERATOR_FUNCS``."""
    if class_name not in _OPERATOR_FUNCS:
        raise ValueError(
            f"Expected one of {', '.join(_OPERATOR_FUNCS)} from the operator "
            f"module, got {class_name}. This is probably due to a corrupted or a "
            "malicious file."
        )


def _check_not_operator_func(cls: Any) -> None:
    """Raise ``ValueError`` if ``cls`` is ``attrgetter`` or ``methodcaller``.

    Called by the nodes which call a type named in the file with arguments
    from the file, so that only ``OperatorFuncNode``, which audits the names,
    builds one of them. The type itself is compared, since a file can name it
    through another module, e.g. ``_operator``.
    """
    if cls is operator.attrgetter or cls is operator.methodcaller:
        raise ValueError(
            f"Expected operator.{cls.__name__} to be saved as an "
            "OperatorFuncNode. This is probably due to a corrupted or a malicious "
            "file."
        )


def _get_operator_func_names(class_name: str, attrs: Node) -> list[str]:
    """Return the names an operator function looks up, to be audited.

    A ``methodcaller`` calls the method named by its first argument and an
    ``attrgetter`` reads the attributes named by its arguments, so the type
    alone does not tell what loading it gives access to. ``OperatorFuncNode``
    reports each name as ``operator.<class>.<name>``, like the
    ``<type>.<method>`` reported by ``MethodNode``, and it has to be trusted as
    well. The names are read while the file is read, so each has to be saved
    as a string.

    An ``itemgetter`` only does ``obj[item]``: an item picks an entry of the
    object it is given and names nothing to look up or call, so it has no
    names. Used by the ``OperatorFuncNode`` of every protocol.
    """
    if class_name == "itemgetter":
        return []
    # A ``__id__`` can alias the arguments to a tuple which is still being
    # loaded, e.g. one that encloses the function, and has no content yet.
    content = getattr(attrs, "content", None)
    if not isinstance(content, list):
        raise ValueError(
            f"Expected a tuple of arguments for operator.{class_name}, got a "
            "tuple which is still being loaded. This is probably due to a "
            "corrupted or a malicious file."
        )
    # every argument of an attrgetter is a name, only the first of a methodcaller
    nodes = content if class_name == "attrgetter" else content[:1]
    names = []
    for node in nodes:
        try:
            # A ``JsonNode`` only parses JSON, and keeps the value, which is
            # the one the function is built with. A node referenced many times
            # through its ``__id__`` gives the same string each time, not a copy.
            name = node.construct() if isinstance(node, JsonNode) else node
        except (TypeError, ValueError):
            name = node
        if not isinstance(name, str):
            raise ValueError(
                f"Expected a string as the name used by operator.{class_name}, "
                f"got {type(name).__name__}. This is probably due to a corrupted "
                "or a malicious file."
            )
        names.append(name)
    return names


class OperatorFuncNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        if self.module_name != "operator":
            raise ValueError(
                f"Expected module 'operator', got {self.module_name}. This is probably"
                " due to a corrupted or a malicious file."
            )
        _check_operator_func_class(self.class_name)
        self.trusted = self._get_trusted(trusted, [])
        self.attrs = get_tree(
            state["attrs"], load_context, trusted=trusted, allowed_types=(TupleNode,)
        )
        self.names = _get_operator_func_names(self.class_name, self.attrs)
        # ``kwargs`` was added in protocol 3; older files are read by the node
        # in ``skops/io/old/_general_v2.py``
        self.kwargs = get_tree(
            state["kwargs"], load_context, trusted=trusted, allowed_types=(DictNode,)
        )
        self.children = {"attrs": self.attrs, "kwargs": self.kwargs}

    def _get_untrusted_names(self) -> set[str]:
        """The names which are not trusted, as the audit reports them."""
        prefix = f"operator.{self.class_name}."
        return {prefix + name for name in set(self.names)} - set(self.trusted)

    def is_self_safe(self) -> bool:
        # the names have to be trusted as well as the type
        return super().is_self_safe() and not self._get_untrusted_names()

    def get_unsafe_set(self) -> set[str]:
        return super().get_unsafe_set() | self._get_untrusted_names()

    def _construct(self):
        op = getattr(operator, self.class_name)
        attrs = self.attrs.construct()
        kwargs = self.kwargs.construct()
        return op(*attrs, **kwargs)


# <class 'builtin_function_or_method'>
builtin_function_or_method = type(len)


# tuples of type and function that gets the state of that type
GET_STATE_DISPATCH_FUNCTIONS = [
    (dict, dict_get_state),
    (defaultdict, defaultdict_get_state),
    (list, list_get_state),
    (set, set_get_state),
    (tuple, tuple_get_state),
    (bytes, bytes_get_state),
    (bytearray, bytearray_get_state),
    (slice, slice_get_state),
    (FunctionType, function_get_state),
    (MethodType, method_get_state),
    (partial, partial_get_state),
    (type, type_get_state),
    (builtin_function_or_method, type_get_state),
    (operator.attrgetter, operator_func_get_state),
    (operator.itemgetter, operator_func_get_state),
    (operator.methodcaller, operator_func_get_state),
    (zoneinfo.ZoneInfo, zoneinfo_get_state),
    (object, object_get_state),
]

NODE_TYPE_MAPPING = {
    ("DictNode", PROTOCOL): DictNode,
    ("DefaultDictNode", PROTOCOL): DefaultDictNode,
    ("ListNode", PROTOCOL): ListNode,
    ("SetNode", PROTOCOL): SetNode,
    ("TupleNode", PROTOCOL): TupleNode,
    ("BytesNode", PROTOCOL): BytesNode,
    ("BytearrayNode", PROTOCOL): BytearrayNode,
    ("SliceNode", PROTOCOL): SliceNode,
    ("FunctionNode", PROTOCOL): FunctionNode,
    ("MethodNode", PROTOCOL): MethodNode,
    ("PartialNode", PROTOCOL): PartialNode,
    ("TypeNode", PROTOCOL): TypeNode,
    ("ConstructorFromReduceNode", PROTOCOL): ConstructorFromReduceNode,
    ("ObjectNode", PROTOCOL): ObjectNode,
    ("JsonNode", PROTOCOL): JsonNode,
    ("OperatorFuncNode", PROTOCOL): OperatorFuncNode,
}
