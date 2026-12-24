"""Readers for the general nodes of protocols 0 to 2.

Protocol 3 saves every object which has no node of its own, the built-in
containers included, the way pickle's reduce protocol describes it, through
``ObjectNode`` in ``skops.io._general``. The nodes below are the ones skops
used before for dicts, lists, sets, tuples, defaultdicts, slices, partials,
operator functions and other objects, and read the files written with them.

Each of them declares the built-in types it stands for in ``builtin_types``,
so that a node which requires e.g. a dict child, see ``allowed_types`` in
``get_tree``, accepts them as it did before.
"""

from __future__ import annotations

import operator
from functools import partial
from typing import Any

import numpy as np

from skops.io._audit import Node, get_tree
from skops.io._general import JsonNode, TypeNode, _check_reduce_class, _set_attrs
from skops.io._trusted_types import (
    SKLEARN_ESTIMATOR_TYPE_NAMES,
    SKLEARN_INTERNAL_TYPE_NAMES,
)
from skops.io._utils import LoadContext, TrustedTypes, gettype

PROTOCOL = 2


def _get_attrs_tree(
    state: dict[str, Any], load_context: LoadContext, trusted: TrustedTypes | None
) -> Node | None:
    """Return the node of the ``attrs`` entry of ``state``, if there is one."""
    attrs = state.get("attrs")
    if attrs is None:
        return None
    return get_tree(attrs, load_context, trusted=trusted)


def _check_dict_key_types(key_types: Node, n_entries: int) -> None:
    """Check the key types of a dict while its file is read.

    ``DictNode._construct`` pairs the key types with the entries through
    ``zip`` and calls each key type on its key, so there has to be one
    ``TypeNode`` per entry.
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


# The types of the keys these files can hold: JSON only takes str, int, float,
# bool and None keys, and numpy scalars were converted to those first.
_DICT_KEY_TYPES = (str, int, float, np.bool_, np.number)


def _construct_dict_key_types(key_types: Node) -> list[type]:
    """Construct the key types of a dict and check them before any is called.

    A ``TypeNode`` imports whatever it names, a function as well as a type, and
    several types, such as ``tuple``, are trusted by default. A key type is
    called on a key taken from the file, so a trusted function named there,
    e.g. ``builtins.eval``, would be called on a string chosen by the file.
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


class ListNode(Node):
    builtin_types = (list,)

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

    def _construct(self):
        content_type = gettype(self.module_name, self.class_name)
        if content_type is not list:
            return content_type([item.construct() for item in self.content])

        # Fill a plain list in place and make it available to children which
        # refer back to it, see ``Node.construct``.
        content: list[Any] = []
        self._constructed = content
        content.extend(item.construct() for item in self.content)
        return content


class SetNode(Node):
    builtin_types = (set,)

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

    def _construct(self):
        content_type = gettype(self.module_name, self.class_name)
        if content_type is not set:
            return content_type([item.construct() for item in self.content])

        # Fill a plain set in place and make it available to children which
        # refer back to it, see ``Node.construct``.
        content: set[Any] = set()
        self._constructed = content
        content.update(item.construct() for item in self.content)
        return content


class DictNode(Node):
    builtin_types = (dict,)

    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.trusted = self._get_trusted(trusted, [dict, "collections.OrderedDict"])
        self.key_types = get_tree(
            state["key_types"], load_context, trusted=trusted, allowed_types=(list,)
        )
        _check_dict_key_types(self.key_types, len(state["content"]))
        self.content = {
            key: get_tree(value, load_context, trusted=trusted)
            for key, value in state["content"].items()
        }
        self.children = {"key_types": self.key_types, "content": self.content}

    def _construct(self):
        content = gettype(self.module_name, self.class_name)()
        # Make the dict available to children which refer back to it, see
        # ``Node.construct``.
        self._constructed = content
        key_types = _construct_dict_key_types(self.key_types)
        for k_type, (key, val) in zip(key_types, self.content.items()):
            content[k_type(key)] = val.construct()
        return content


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
            allowed_types=(dict,),
        )
        self.default_factory = get_tree(
            state["content"]["default_factory"], load_context, trusted=trusted
        )
        self.children = {"main": self.main, "default_factory": self.default_factory}
        self.attrs = _get_attrs_tree(state, load_context, trusted)
        if self.attrs is not None:
            self.children["attrs"] = self.attrs

    def _construct(self):
        cls: type[object] = gettype(self.module_name, self.class_name)
        instance: Any = cls.__new__(cls)
        self._constructed = instance
        instance.default_factory = self.default_factory.construct()
        for key, value in self.main.construct().items():
            instance[key] = value
        _set_attrs(instance, self.attrs)
        return instance


class TupleNode(Node):
    builtin_types = (tuple,)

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


class PartialNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.trusted = self._get_trusted(trusted, [])
        content = state["content"]
        self.func = get_tree(content["func"], load_context, trusted=trusted)
        self.args = get_tree(
            content["args"], load_context, trusted=trusted, allowed_types=(tuple,)
        )
        self.kwds = get_tree(
            content["kwds"], load_context, trusted=trusted, allowed_types=(dict,)
        )
        # the ``__dict__`` of the partial object, or None if it had none
        self.namespace = get_tree(
            content["namespace"],
            load_context,
            trusted=trusted,
            allowed_types=(dict, JsonNode),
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
        if namespace:
            instance.__dict__.update(namespace)
        return instance


# Protocol 2 reader for ``operator.attrgetter``, ``operator.itemgetter`` and
# ``operator.methodcaller`` objects, with their positional arguments only.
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
        self.trusted = self._get_trusted(trusted, [])
        self.attrs = get_tree(
            state["attrs"], load_context, trusted=trusted, allowed_types=(tuple,)
        )
        self.children = {"attrs": self.attrs}

    def _construct(self):
        op = getattr(operator, self.class_name)
        attrs = self.attrs.construct()
        return op(*attrs)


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
            state["content"], load_context, trusted=trusted, allowed_types=(tuple,)
        )
        self.children = {"content": self.content}

    def _construct(self):
        cls = gettype(self.module_name, self.class_name)
        # An old node must not be less strict than the current one, see
        # ``skops.io._protocol``, and the current ``ObjectNode`` checks this.
        _check_reduce_class(cls, self.format())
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
        self.trusted = self._get_trusted(
            trusted,
            default=SKLEARN_ESTIMATOR_TYPE_NAMES + SKLEARN_INTERNAL_TYPE_NAMES,
        )

    def _construct(self):
        cls: type[object] = gettype(self.module_name, self.class_name)
        _check_reduce_class(cls, self.format())
        # The instance is created with __new__, bypassing __init__, and then
        # given its attributes.
        instance = cls.__new__(cls)
        # Make the instance available to attributes which refer back to it, see
        # ``Node.construct``.
        self._constructed = instance
        _set_attrs(instance, self.attrs)
        return instance


# ``get_tree`` looks a node up by the protocol of the file, and falls back to
# the current node when nothing is registered for that protocol. None of the
# loaders below exists in protocol 3, and their state did not change between
# protocol 0 and 2, so they are registered for every one of these protocols.
NODE_TYPE_MAPPING = {
    (loader, protocol): node
    for loader, node in (
        ("DictNode", DictNode),
        ("DefaultDictNode", DefaultDictNode),
        ("ListNode", ListNode),
        ("SetNode", SetNode),
        ("TupleNode", TupleNode),
        ("SliceNode", SliceNode),
        ("PartialNode", PartialNode),
        ("OperatorFuncNode", OperatorFuncNode),
        ("ConstructorFromReduceNode", ConstructorFromReduceNode),
        ("ObjectNode", ObjectNode),
    )
    for protocol in range(PROTOCOL + 1)
}
