from __future__ import annotations

import io
from contextlib import contextmanager
from typing import Any, Callable, Generator, Type, Union, cast

from ._protocol import PROTOCOL
from ._utils import (
    RESERVED_TYPE_LOADERS,
    LoadContext,
    TrustedTypes,
    get_module,
    get_type_paths,
    is_allowed_loader,
)
from .exceptions import UntrustedTypesFoundException

NODE_TYPE_MAPPING: dict[tuple[str, int], Type[Node]] = {}
VALID_NODE_CHILD_TYPES = Union[
    "Node", list["Node"], dict[str, "Node"], Type, str, io.BytesIO, None
]


def check_type(module_name: str, type_name: str, trusted: list[str]) -> bool:
    """Check if a type is safe to load.

    A type is safe to load only if it's present in the trusted list.

    Parameters
    ----------
    module_name : str
        The module name of the type.

    type_name : str
        The class name of the type.

    trusted : True, or list of str
        If ``True``, the tree is considered safe. Otherwise trusted has to be
        a list of trusted types.

    Returns
    -------
    is_safe : bool
        True if the type is safe, False otherwise.
    """
    return module_name + "." + type_name in trusted


def audit_tree(tree: Node, trusted: TrustedTypes | None) -> None:
    """Audit a tree of nodes.

    A tree is safe if it only contains trusted types.

    Parameters
    ----------
    tree : skops.io._dispatch.Node
        The tree to audit.

    trusted : list of str or type, or None
        The types trusted in addition to the ones trusted by default, given by
        their fully qualified name or as the type itself.

    Raises
    ------
    UntrustedTypesFoundException
        If the tree contains an untrusted type.
    """
    unsafe = tree.get_unsafe_set() - set(get_type_paths(trusted))
    if unsafe:
        raise UntrustedTypesFoundException(unsafe)


class UNINITIALIZED:
    """Sentinel value to indicate that a value has not been initialized yet."""


# Node: types for Generator mean: YieldType, SendType, ReturnType
@contextmanager
def temp_setattr(obj: Any, **kwargs: Any) -> Generator[None, None, None]:
    """Context manager to temporarily set attributes on an object."""
    existing_attrs = {k for k in kwargs.keys() if hasattr(obj, k)}
    previous_values = {k: getattr(obj, k, None) for k in kwargs}
    for k, v in kwargs.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in previous_values.items():
            if k in existing_attrs:
                setattr(obj, k, v)
            else:
                delattr(obj, k)


class Node:
    """A node in the tree of objects.

    This class is a parent class for all nodes in the tree of objects. Each
    type of object (e.g. dict, list, etc.) has its own subclass of Node.

    Each child class has to implement two methods: ``__init__`` and
    ``_construct``.

    ``__init__`` takes care of traversing the state tree and to create the
    corresponding ``Node`` objects. It has access to the ``load_context`` which
    in turn has access to the source zip file. The child class's ``__init__``
    must store each child (an unloaded value, a ``Node``, a list of nodes,
    etc.) in a typed attribute, and mirror them in the ``children`` attribute,
    which is a dictionary of ``{child_name: child}``. ``_construct`` reads the
    typed attributes, while ``get_unsafe_set`` parses and validates the values
    set under ``children``. Note that primitives are persisted as a
    ``JsonNode``.

    ``_construct`` takes care of constructing the object. It is only called
    once and the result is cached in ``construct`` which is implemented in this
    class. All required data to construct an instance should be loaded during
    ``__init__``.

    The separation of ``__init__`` and ``_construct`` is necessary because
    audit methods are called after ``__init__`` and before ``construct``.
    Therefore ``__init__`` should avoid creating any instances or importing
    any modules, to avoid running potentially untrusted code.

    Parameters
    ----------
    state : dict
        A dict representing the state of the dumped object.

    load_context : LoadContext
        The context of the loading process.

    trusted : list of str or type, default=None
        The object will be loaded only if all of its required types are listed
        in ``trusted`` or are trusted by default. Types can be given by their
        fully qualified name or as the type itself.

    memoize : bool, default=True
        If ``True``, the object will be memoized in the load context, if it has
        the ``__id__`` set. This is used to avoid loading the same object
        multiple times.
    """

    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
        memoize: bool = True,
    ) -> None:
        self.class_name, self.module_name = state["__class__"], state["__module__"]
        self._is_safe = None
        # the constructed object can be anything, hence ``Any``
        self._constructed: Any = UNINITIALIZED
        # set while ``_construct`` runs, see ``construct``
        self._constructing = False
        saved_id = state.get("__id__")
        if saved_id and memoize:
            # hold reference to obj in case same instance encountered again in
            # save state
            load_context.memoize(self, saved_id)

        # subclasses should always:
        # 1. call super().__init__()
        # 2. set self.trusted = self._get_trusted(trusted, ...) where ... is a
        #    list of appropriate trusted types
        # 3. store each child in a typed attribute and mirror them in
        #    self.children; do not construct the children objects yet
        # 4. pass ``allowed_types`` to ``get_tree`` for each child whose kind
        #    ``_construct`` relies on, e.g. a dict of keyword arguments
        self.trusted = self._get_trusted(trusted, [])
        # ``children`` is the generic view of the node's children, used to audit
        # and visualize the tree. Subclasses read their children through the
        # typed attributes they set in ``__init__`` instead.
        self.children: dict[str, VALID_NODE_CHILD_TYPES] = {}

    def construct(self) -> Any:
        """Construct the object.

        We only construct the object once, and then cache the result.

        A node is reached again while its own ``_construct`` runs when the saved
        object contained a reference to itself, directly or through its
        children. ``ObjectNode``, ``DictNode``, ``DefaultDictNode``, ``ListNode``
        and ``SetNode`` support this by storing the instance in ``_constructed`` before
        constructing the children, so the second call returns the partially
        constructed instance, like pickle does. Any other node raises instead
        of recursing until the interpreter gives up.
        """
        if self._constructed is not UNINITIALIZED:
            return self._constructed
        if self._constructing:
            raise ValueError(
                f"Cannot construct an object of type {self.format()} which contains"
                " a reference to itself. This is only supported for objects,"
                " dicts, lists, and sets."
            )

        self._constructing = True
        try:
            self._constructed = self._construct()
        except BaseException:
            # ``_construct`` may have stored a partially constructed instance
            self._constructed = UNINITIALIZED
            raise
        finally:
            self._constructing = False
        return self._constructed

    def _construct(self) -> Any:
        raise NotImplementedError(
            f"{self.__class__.__name__} should implement a '_construct' method"
        )

    @staticmethod
    def _get_trusted(
        trusted: TrustedTypes | None,
        default: TrustedTypes,
    ) -> list[str]:
        """Return a trusted list, or True.

        If ``trusted`` is ``None``, we return the ``default``. If a list of
        types are being passed, those types, as well as default trusted types,
        are returned.

        This is a convenience method called by child classes.

        """
        if trusted is None:
            # if trusted is False, we only trust the defaults
            return get_type_paths(default)

        # otherwise, we trust the given list and default trusted types
        return get_type_paths(trusted) + get_type_paths(default)

    def is_self_safe(self) -> bool:
        """True only if the node's type is considered safe.

        This property only checks the type of the node, not its children.
        """
        return check_type(self.module_name, self.class_name, self.trusted)

    def is_safe(self) -> bool:
        """True only if the node and all its children are safe."""
        # if trusted is set to True, we don't do any safety checks.
        if self.trusted is True:
            return True

        return len(self.get_unsafe_set()) == 0

    def get_unsafe_set(self) -> set[str]:
        """Get the set of unsafe types.

        This method returns all types which are not trusted, including this
        node and all its children.

        Returns
        -------
        unsafe_set : set
            A set of unsafe types.
        """
        if hasattr(self, "_computing_unsafe_set"):
            # this means we're already computing this node's unsafe set, so we
            # return an empty set and let the computation of the parent node
            # continue. This is to avoid infinite recursion.
            return set()

        with temp_setattr(self, _computing_unsafe_set=True):
            res = set()
            if not self.is_self_safe():
                res.add(self.module_name + "." + self.class_name)

            for child in self.children.values():
                if child is None:
                    continue

                # Get the safety set based on the type of the child. In most cases
                # other than ListNode and DictNode, children are all of type Node.
                if isinstance(child, list):
                    # iterate through the list
                    for value in child:
                        res.update(value.get_unsafe_set())
                elif isinstance(child, dict):
                    # iterate through the values of the dict only
                    # TODO: should we check the types of the keys?
                    for value in child.values():
                        res.update(value.get_unsafe_set())
                elif isinstance(child, Node):
                    # delegate to the child Node
                    res.update(child.get_unsafe_set())
                elif type(child) is type:
                    # the if condition bellow is not merged with the previous
                    # one because if the above condition is True, the following
                    # conditions about BytesIO, etc should be ignored.
                    if not check_type(get_module(child), child.__name__, self.trusted):
                        # if the child is a type, we check its safety
                        res.add(get_module(child) + "." + child.__name__)
                elif isinstance(child, (io.BytesIO, str)):
                    # We trust BytesIO objects, which are read by other
                    # libraries such as numpy, scipy. We trust str but have to
                    # be careful that anything with str is dealt with
                    # appropriately.
                    continue
                else:
                    raise ValueError(
                        f"Cannot determine the safety of type {type(child)}. Please"
                        " open an issue at https://github.com/skops-dev/skops/issues"
                        " for us to fix the issue."
                    )

        return res

    def format(self) -> str:
        """Representation of the node's content."""
        return f"{self.module_name}.{self.class_name}"


class CachedNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ):
        # we pass memoize as False because we don't want to memoize the cached
        # node.
        super().__init__(state, load_context, trusted, memoize=False)
        self.trusted = self._get_trusted(trusted, default=[])
        # A cached node refers to a node which was loaded earlier in the same
        # context, so its ``__id__`` must be known already.
        saved_id = state.get("__id__")
        cached = None if saved_id is None else load_context.get_object(saved_id)
        if cached is None:
            raise ValueError(
                f"A cached node refers to an unknown object id {saved_id!r}. This "
                "is probably due to a corrupted or a malicious file."
            )
        self.cached = cached
        self.children = {}

    def _construct(self):
        return self.cached.construct()


NODE_TYPE_MAPPING[("CachedNode", PROTOCOL)] = CachedNode


def _check_node_type(
    node_cls: type[Node], allowed_types: tuple[type[Node], ...] | None
) -> None:
    """Raise ``ValueError`` if ``node_cls`` is not one of ``allowed_types``."""
    if allowed_types is None or issubclass(node_cls, allowed_types):
        return
    expected = " or ".join(cls.__name__ for cls in allowed_types)
    raise ValueError(
        f"Expected a node of type {expected}, got {node_cls.__name__}. This is "
        "probably due to a corrupted or a malicious file."
    )


# The key under which ``get_tree`` keeps, in the memo of the load context,
# the checks of the whole tree, see ``defer_tree_check``: an object no file can
# name as an ``__id__``.
_TREE_CHECKS = object()


def defer_tree_check(load_context: LoadContext, check: Callable[[], None]) -> None:
    """Run ``check`` once the whole tree is read, before it is returned.

    For checks of a node's descendants that need every node complete, which
    they are not while the file is read: a node may refer to an ancestor still
    being read, through its ``__id__``.
    """
    cast(Any, load_context.memo)[_TREE_CHECKS].append(check)


def get_tree(
    state: dict[str, Any],
    load_context: LoadContext,
    trusted: TrustedTypes | None,
    *,
    allowed_types: tuple[type[Node], ...] | None = None,
) -> Node:
    """Get the tree of nodes.

    This function returns the root node of the tree of nodes. The tree is
    constructed recursively by traversing the state tree. No instances are
    created during this process. One would need to call ``construct`` on the
    root node to create the instances.

    This function also handles memoization of the nodes. If a node has already
    been created, it is returned instead of creating a new one.

    Parameters
    ----------
    state : dict
        The state of the dumped object.

    load_context : LoadContext
        The context of the loading process.

    trusted : list of str or type, or None
        The object will be loaded only if there are only trusted objects and
        objects of types listed in ``trusted`` in the dumped file. Types can be
        given by their fully qualified name or as the type itself.

    allowed_types : tuple of Node subclasses, default=None
        If given, the returned node has to be an instance of one of these
        classes, and a ``ValueError`` is raised otherwise. A node passes this
        for the children whose kind its ``_construct`` relies on, e.g. a
        ``PartialNode`` requires its keyword arguments to be a ``DictNode``,
        so that a crafted file cannot put an arbitrary node in that place.
        The loader named in ``state`` is checked before its node is built, so
        nothing in a rejected subtree is read, and a node handed back from the
        memo through its ``__id__`` is checked as well.

    Returns
    -------
    loaded_tree : Node
        The tree containing all its (non-instantiated) child nodes.
    """
    memo = cast(Any, load_context.memo)
    if _TREE_CHECKS in memo:
        return _get_tree(state, load_context, trusted, allowed_types)
    # the root of the tree
    memo[_TREE_CHECKS] = checks = []
    try:
        tree = _get_tree(state, load_context, trusted, allowed_types)
        for check in checks:
            check()
    finally:
        del memo[_TREE_CHECKS]
    return tree


def _get_tree(
    state: dict[str, Any],
    load_context: LoadContext,
    trusted: TrustedTypes | None,
    allowed_types: tuple[type[Node], ...] | None,
) -> Node:
    saved_id = state.get("__id__")
    if saved_id in load_context.memo:
        # This means the node is already loaded, so we return it. Note that the
        # node is not constructed at this point. It will be constructed when
        # the parent node's ``construct`` method is called, and for this node
        # it'll be called more than once. But that's not an issue since the
        # node's ``construct`` method caches the instance.
        loaded_tree = load_context.get_object(saved_id)
        _check_node_type(type(loaded_tree), allowed_types)
        # Within one dump an __id__ belongs to a single object, so a second
        # state with the same __id__ is either that object saved again or a
        # reference back to it, and both name the same type. Two different
        # types sharing an __id__ means the file was not produced by dumping an
        # object; refuse it rather than loading one node in place of the other.
        class_name, module_name = state.get("__class__"), state.get("__module__")
        if (class_name, module_name) != (
            loaded_tree.class_name,
            loaded_tree.module_name,
        ):
            raise ValueError(
                f"The object id {saved_id!r} is used for an object of type"
                f" {loaded_tree.module_name}.{loaded_tree.class_name} and for an"
                f" object of type {module_name}.{class_name}. This is probably due"
                " to a corrupted or a malicious file."
            )
        return loaded_tree

    loader: str = state["__loader__"]
    protocol = load_context.protocol
    key = (loader, protocol)

    if key in NODE_TYPE_MAPPING:
        node_cls = NODE_TYPE_MAPPING[key]
    else:
        # What probably happened here is that we released a new protocol. If
        # there is no specific key for the old protocol, it means it is safe to
        # use the current protocol instead, because this node was not changed.
        key_new = (loader, PROTOCOL)
        try:
            node_cls = NODE_TYPE_MAPPING[key_new]
        except KeyError:
            # If we still cannot find the loader for this key, something went
            # wrong.
            type_name = f"{state['__module__']}.{state['__class__']}"
            raise TypeError(
                f" Can't find loader {state['__loader__']} for type {type_name} and "
                f"protocol {protocol}. You might need to update skops to load this "
                "file."
            )

    # Check the loader before building its node, so that nothing in a rejected
    # subtree is read or parsed.
    _check_node_type(node_cls, allowed_types)
    type_name = f"{state.get('__module__')}.{state.get('__class__')}"
    if not is_allowed_loader(type_name, loader):
        allowed = " or ".join(sorted(RESERVED_TYPE_LOADERS[type_name]))
        if not allowed:
            raise ValueError(
                f"{type_name} is not supported by this version of skops, and not"
                f" loaded by {loader}. This is probably due to a corrupted or a"
                " malicious file, or to a file written by skops before 0.17 with"
                " pandas 3, which this version cannot load."
            )
        raise ValueError(
            f"{type_name} can only be loaded by {allowed}, not by {loader}. This is"
            " probably due to a corrupted or a malicious file, or to a file written"
            " by skops before"
            " 0.17 with pandas 3, which saved pandas objects this way and could"
            " not load most of them back. Save the original objects again with"
            " this version; pandas classes themselves, e.g. a dtype given to a"
            " column selector, cannot be saved, use the dtype's name such as"
            ' "category" instead.'
        )
    return node_cls(state, load_context, trusted=trusted)
