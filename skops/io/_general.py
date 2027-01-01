from __future__ import annotations

import copyreg
import inspect
import io
import json
import operator
import pickle
import struct
import sys
import uuid
import zoneinfo
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from functools import partial
from reprlib import Repr
from types import FunctionType, MemberDescriptorType, MethodType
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


def _set_attrs(instance: Any, attrs: Node | None) -> None:
    """Give ``instance`` its attributes back from the node of their state.

    ``ObjectNode`` creates the instance and then restores its state the way
    pickle does: through ``__setstate__`` when the instance has one, and
    otherwise by updating its ``__dict__``. The default ``__getstate__`` of an object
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


def _check_reduce_class(cls: Any, name: str) -> None:
    """Check what ``ObjectNode`` calls or creates with ``__new__``.

    It does so with arguments from the file, so it has to be what
    ``object_get_state`` stores: a class, and not a NumPy array or scalar type,
    which are saved through ``ndarray_get_state``.
    """
    # Anything else, e.g. a function, must not be called with arguments from
    # the file. ``isinstance`` is not used since it takes ``list[int]`` for a
    # class before Python 3.11.
    if not issubclass(type(cls), type):
        raise ValueError(
            f"Expected a class, got {name}. This is probably due to a corrupted or"
            " a malicious file."
        )
    # A trusted ``numpy.memmap`` would e.g. create or truncate a file named in
    # the file.
    if issubclass(cls, (np.ndarray, np.generic)):
        raise ValueError(
            f"Expected a class other than a NumPy array or scalar type, got {name}."
            " This is probably due to a corrupted or a malicious file."
        )


# The types which ``JsonNode`` saves exactly. Anything else that ``json.dumps``
# accepts, e.g. a tuple, a dict with int keys or an int subclass, would load as
# another type or with other keys.
_JSON_TYPES = (str, int, float, bool, type(None))


@dataclass
class _Reduced:
    """An object as pickle's reduce protocol describes it, see ``_reduce``.

    The object is ``cls(*args, **kwargs)`` if ``call`` is ``"type"``, and
    ``cls.__new__(cls, *args, **kwargs)`` if it is ``"new"``, where ``cls`` is
    the type of the object. A ``defaultdict`` (subclass) uses ``"defaultdict"``:
    ``cls.__new__(cls)``, initialized with ``defaultdict.__init__(obj, *args)``,
    where ``args`` is its default factory, if it has one. ``listitems`` are
    then added to it, ``dictitems`` set on it, and ``state`` given to it, in
    this order, as pickle does.
    """

    call: str
    args: tuple[Any, ...] = ()
    kwargs: dict[str, Any] = field(default_factory=dict)
    state: Any = None
    listitems: list[Any] | None = None
    dictitems: list[tuple[Any, Any]] | None = None
    # whether the items were given by a reduce the class defines in Python
    items_from_own_reduce: bool = False


def _default_state(obj: Any) -> Any:
    """The state pickle saves for ``obj`` by default, or ``None`` if empty."""
    if hasattr(obj, "__getstate__"):
        return obj.__getstate__()
    # Python < 3.11, where only a custom ``__getstate__`` exists
    return getattr(obj, "__dict__", None) or None


_DICT_REDUCE_BASES = (OrderedDict, Counter, defaultdict)


def _has_inherited_dict_reduce(obj: Any) -> bool:
    """Whether ``obj`` is reduced by ``__reduce__`` of one of
    ``_DICT_REDUCE_BASES``, its own or inherited, and is not an exact
    ``OrderedDict``, which is saved as its class reduces it, the form it
    is trusted in by default. An exact ``defaultdict`` is saved like its
    subclasses, so that its default factory can refer back to it.
    """
    cls = type(obj)
    if cls is OrderedDict or not isinstance(obj, _DICT_REDUCE_BASES):
        return False
    if cls.__reduce_ex__ is not object.__reduce_ex__:
        return False
    return any(
        isinstance(obj, base) and cls.__reduce__ is base.__reduce__
        for base in _DICT_REDUCE_BASES
    )


def _new_defaultdict(obj: defaultdict, **kwargs: Any) -> _Reduced:
    """``obj`` created with ``__new__`` and given its default factory by the
    built-in ``defaultdict.__init__``, see ``ObjectNode._construct``, so that
    the constructor of a subclass, whatever it takes, is not called.
    """
    # the built-in attribute, which a subclass could hide
    factory = getattr(defaultdict, "default_factory").__get__(obj)
    args = () if factory is None else (factory,)
    return _Reduced(call="defaultdict", args=args, **kwargs)


def _reduce_override(obj: Any) -> _Reduced | None:
    """The few types whose own reduce value does not fit ``ObjectNode``.

    Returns ``None`` for every other object.
    """
    cls = type(obj)
    if cls is tuple:
        # ``tuple.__reduce_ex__`` gives the tuple itself as the argument of
        # ``tuple.__new__``; pickle has an opcode of its own for tuples.
        return _Reduced(call="type", args=(list(obj),))
    if isinstance(obj, set):
        # A set (subclass) reduces to a call of its class with its items, which
        # a subclass whose constructor takes other arguments does not accept.
        # Like a list or a dict, it is created with ``__new__`` and filled in
        # place instead, which also lets an item refer back to it.
        return _Reduced(call="new", state=_default_state(obj), listitems=list(obj))
    if _has_inherited_dict_reduce(obj):
        # ``OrderedDict``, ``Counter`` and ``defaultdict`` reduce to a call of
        # the class with the arguments of the base class, which a subclass
        # whose constructor takes other arguments does not accept, and without
        # the attributes of a subclass. Like any other dict (subclass), it is
        # created with ``__new__`` and filled in place instead, and given its
        # attributes; a ``defaultdict`` also gets its default factory back.
        # An exact ``defaultdict`` is saved the same way, so that its default
        # factory, given to it once it exists, can refer back to it.
        state = _default_state(obj)
        dictitems = list(obj.items())
        if isinstance(obj, defaultdict):
            return _new_defaultdict(obj, state=state, dictitems=dictitems)
        return _Reduced(call="new", state=state, dictitems=dictitems)
    if cls is operator.methodcaller:
        # With keyword arguments, ``methodcaller`` reduces to a call of
        # ``partial(methodcaller, name, **kwargs)``, not of its class.
        constructor, args = obj.__reduce__()
        kwargs: dict[str, Any] = {}
        if isinstance(constructor, partial):
            args = constructor.args + args
            kwargs = dict(constructor.keywords)
        return _Reduced(call="type", args=args, kwargs=kwargs)
    if isinstance(obj, zoneinfo.ZoneInfo):
        # ``ZoneInfo`` reduces to ``ZoneInfo._unpickle(key, from_cache)``;
        # calling the class with the key is what ``_unpickle`` does. The
        # ``from_cache`` flag only controls whether the object is the
        # process-wide cached instance for its key, and a loaded object always
        # is.
        try:
            obj.__reduce__()
        except pickle.PicklingError as err:
            # Objects created with ``ZoneInfo.from_file`` hold data that did
            # not come from a key, so they cannot be loaded from one. Pickle
            # refuses them for the same reason.
            raise UnsupportedTypeException(
                "ZoneInfo objects created with ZoneInfo.from_file are not supported,"
                " since their time zone data cannot be loaded from a key; create the"
                " object with ZoneInfo(key) instead."
            ) from err
        return _Reduced(call="type", args=(obj.key,))
    return None


# What ``object.__reduce_ex__`` returns as the callable to create an object with
# ``cls.__new__``; the names are not in the stubs of ``copyreg``.
_NEWOBJ = copyreg.__newobj__  # pyrefly: ignore[missing-attribute]
_NEWOBJ_EX = copyreg.__newobj_ex__  # pyrefly: ignore[missing-attribute]


def _reduce(obj: Any) -> _Reduced | None:
    """Return how pickle's reduce protocol rebuilds ``obj``, if it is safe.

    Only the forms which create the object from its own class are accepted:
    ``(cls, args, ...)``, a call of the class, and ``copyreg.__newobj__`` or
    ``copyreg.__newobj_ex__`` with the class, i.e. ``cls.__new__(cls, ...)``,
    each followed by the optional state, list items and dict items. Any other
    callable, e.g. a function such as ``eval``, could do anything when loaded,
    and a state setter is such a callable, so ``None`` is returned for those.
    """
    override = _reduce_override(obj)
    if override is not None:
        return override

    cls = type(obj)
    try:
        rv = obj.__reduce_ex__(4)
    except Exception:
        # E.g. Cython extension types with a ``__cinit__`` and no reduce, such
        # as ``pandas._libs.internals.BlockValuesRefs``.
        return None
    if not isinstance(rv, tuple) or not 2 <= len(rv) <= 6:
        # a string means the object is saved by reference to a global name
        return None
    func, args, state, listitems, dictitems, setter = rv + (None,) * (6 - len(rv))
    if listitems is not None:
        listitems = list(listitems)
    if dictitems is not None:
        dictitems = list(dictitems)

    if setter is None and isinstance(args, tuple):
        if func is cls:
            return _Reduced("type", args, {}, state, listitems, dictitems)
        if func is _NEWOBJ and args[:1] == (cls,):
            return _Reduced(
                "new",
                args[1:],
                {},
                state,
                listitems,
                dictitems,
                items_from_own_reduce=_defines_own_reduce(cls),
            )
        if (
            func is _NEWOBJ_EX
            and len(args) == 3
            and args[0] is cls
            and isinstance(args[1], tuple)
            and isinstance(args[2], dict)
        ):
            return _Reduced(
                "new",
                args[1],
                args[2],
                state,
                listitems,
                dictitems,
                items_from_own_reduce=_defines_own_reduce(cls),
            )
    if (listitems or dictitems) and isinstance(obj, (dict, list)):
        # A dict or list (subclass) keeps its items in ``_fallback_reduce``.
        return None
    if listitems or dictitems:
        # ``object_get_state`` would save the ``__getstate__`` of the object
        # instead, which does not hold its items, and they would be lost.
        raise UnsupportedTypeException(
            f"Objects of type {cls.__name__} are not supported, since they reduce"
            f" to a call of {func!r}{' and a state setter' if setter else ''} with"
            " items."
        )
    return None


def _immutable_value(obj: Any) -> tuple[Any, ...]:
    """The arguments of ``__new__`` which give an immutable built-in its value.

    The value of e.g. a ``str`` subclass is fixed when it is created, so it has
    to be passed to ``cls.__new__``. It is read with the methods of the
    built-in type, which an override of e.g. ``__str__`` does not change.
    Returns ``()`` for any other object.
    """
    if isinstance(obj, tuple):
        return (list(tuple.__iter__(obj)),)
    if isinstance(obj, frozenset):
        return (list(frozenset.__iter__(obj)),)
    if isinstance(obj, str):
        return (str.__str__(obj),)
    if isinstance(obj, bytes):
        # not ``memoryview``, which ``__buffer__`` of a subclass can change
        return (bytes.__getitem__(obj, slice(None)),)
    if isinstance(obj, int):
        return (int.__int__(obj),)
    if isinstance(obj, float):
        return (float.__float__(obj),)
    if isinstance(obj, complex):
        return (complex(complex.real.__get__(obj), complex.imag.__get__(obj)),)
    return ()


def _fallback_reduce(obj: Any) -> _Reduced:
    """How an object is saved when ``_reduce`` cannot use its reduce value.

    It is created with ``__new__`` and given its ``__getstate__`` or
    ``__dict__``, plus the data its first class implemented in C keeps, if
    any, see ``_add_c_base_value``. Nothing of the object's class is called.
    """
    cls = type(obj)
    _check_findable(cls)
    state = _default_state(obj)
    if isinstance(obj, defaultdict):
        reduced = _new_defaultdict(obj, state=state, dictitems=list(dict.items(obj)))
    else:
        reduced = _Reduced(call="new", state=state)
        base = _c_base(cls)
        if base is not None:
            _add_c_base_value(obj, base, reduced)
    _check_fallback(obj, reduced)
    return reduced


def _c_base(cls: type) -> type | None:
    """The class not written in Python which the instances of ``cls`` are laid
    out as.

    It is implemented in C, Cython or the like, by Python itself or by a third
    party, and may keep data in fields ``__dict__`` does not show. It is found
    through ``__base__``, not the MRO: with several bases, e.g. ``tzinfo`` and
    ``list``, the one whose fields the instances have is the ``__base__``.
    ``None`` if that is ``object``.
    """
    base: type | None = cls
    while base is not None and _defined_in_python(base) and not _adds_c_fields(base):
        base = base.__base__
    return None if base is None or base is object else base


_POINTER_SIZE = struct.calcsize("P")


def _adds_c_fields(cls: type) -> bool:
    # Some extension classes, e.g. of Cython, have the flags of a class written
    # in Python; they are told apart by the size of their instances. A class
    # written in Python adds to its base no more than a pointer for each of
    # its ``__slots__``, and for its ``__dict__`` and ``__weakref__``.
    base = cls.__base__
    if base is None:
        return False
    names = vars(cls)
    # ``type``, not ``isinstance``, which would read ``__class__`` of the value
    pointers = sum(type(value) is MemberDescriptorType for value in names.values())
    pointers += ("__dict__" in names) + ("__weakref__" in names)
    return (
        cls.__basicsize__ - base.__basicsize__ > pointers * _POINTER_SIZE
        or cls.__itemsize__ != base.__itemsize__
    )


def _defined_in_python(cls: type) -> bool:
    # A class written in Python is a heap type, and not immutable. Classes of
    # C extensions are either static types or, e.g. ``collections.deque``
    # since Python 3.12, immutable heap types (the flag exists since 3.10).
    return bool(cls.__flags__ & _HEAP_TYPE) and not cls.__flags__ & _IMMUTABLE_TYPE


_HEAP_TYPE = 1 << 9  # Py_TPFLAGS_HEAPTYPE
_IMMUTABLE_TYPE = 1 << 8  # Py_TPFLAGS_IMMUTABLETYPE
_IMMUTABLE_BASES = (tuple, frozenset, str, bytes, int, float, complex)


def _add_c_base_value(obj: Any, base: type, reduced: _Reduced) -> None:
    """Add the data ``obj`` keeps as an instance of ``base``, see ``_c_base``.

    The items of a list or dict, the bytes of a bytearray, and the value of an
    immutable type, which is passed to ``__new__``, are read with the methods
    of ``base``, which an override in the class of ``obj`` does not change.
    The value of an immutable type is only saved if the class creates it like
    ``base`` does, or like a named tuple, one argument per item. Any other
    data the base keeps outside of a ``__dict__``, e.g. the items of a
    ``deque``, cannot be saved and the object is refused; nothing of the
    object's class is called to find out. The arguments of an exception are
    passed to ``__new__`` the same way. Any other base, compared by identity,
    e.g. a Cython class, has to save its data itself, through ``__getstate__``
    and ``__setstate__``.
    """
    cls = type(obj)
    if issubclass(base, BaseException):
        # Its arguments, which ``__new__`` sets, are not in its ``__dict__``.
        # A built-in exception with fields of its own, e.g. ``OSError``, has a
        # larger struct; its ``__init__`` sets them, which loading does not
        # call.
        if (
            cls.__new__ is not base.__new__
            or base.__basicsize__ != BaseException.__basicsize__
        ):
            raise UnsupportedTypeException(
                f"Objects of type {cls.__name__} are not supported, since they"
                " reduce to a call skops does not use, and their __new__ does"
                f" not take the arguments of {base.__name__}."
            )
        reduced.args = tuple(getattr(BaseException, "args").__get__(obj))
    elif base.__eq__ is object.__eq__:
        # Compared by identity, e.g. a Cython class: what it keeps in its C
        # fields cannot be read here. It is kept if it has no fields of its
        # own, e.g. ``pandas.NA``, or if its ``__getstate__`` and
        # ``__setstate__`` save them, see ``_state_saves_c_base``, e.g. of
        # scikit-learn's ``KDTree``. Otherwise, e.g. for a lock, an
        # ``itertools.count``, a Cython class which pickles itself through a
        # function of its own, or one given a ``__setstate__`` by an unrelated
        # Python class, they would be lost, and it is
        # refused, as pickle refuses a lock. ``_check_fallback`` also refuses
        # one which cannot be created without arguments, e.g. a
        # ``functools.partial``.
        has_fields = base.__basicsize__ > object.__basicsize__ or base.__itemsize__ > 0
        if has_fields and (reduced.state is None or not _state_saves_c_base(cls, base)):
            raise UnsupportedTypeException(
                f"Objects of type {cls.__name__} are not supported, since they"
                " reduce to a call skops does not use, and the data of"
                f" {base.__name__} they hold cannot be saved without it."
            )
    elif base is list:
        reduced.listitems = list(list.__iter__(obj))
    elif base is bytearray:
        reduced.listitems = list(bytearray.__iter__(obj))
    elif issubclass(base, dict):
        # e.g. ``OrderedDict``, whose order its own ``items`` gives
        reduced.dictitems = list(getattr(base, "items")(obj))
    elif base in _IMMUTABLE_BASES:
        if cls.__new__ is base.__new__:
            reduced.args = _immutable_value(obj)
        elif base is tuple and _has_named_tuple_new(cls):
            reduced.args = tuple(tuple.__iter__(obj))
        else:
            raise UnsupportedTypeException(
                f"Objects of type {cls.__name__} are not supported, since they"
                " reduce to a call skops does not use, and their __new__ does"
                f" not take the value of {base.__name__}."
            )
    elif not base.__dictoffset__:
        raise UnsupportedTypeException(
            f"Objects of type {cls.__name__} are not supported, since they"
            " reduce to a call skops does not use, and the data of"
            f" {base.__name__} they hold cannot be saved without it."
        )


def _read_items_of_c_base(obj: Any, reduced: _Reduced) -> None:
    # The items of a set, list or dict are put back with the methods of its C
    # base, see ``ObjectNode``, so they are saved as the C base stores them,
    # not as e.g. an overridden ``items`` shows them. Not for an object created
    # by calling its class, whose ``__init__`` has run, and whose own methods
    # are used, as by pickle. Items given by a reduce the class defines itself
    # are kept, e.g. none if it keeps them in its state, but they must be ones
    # the C base stores: in its order, for a list, and under the same key.
    if reduced.call == "type" or not isinstance(obj, (set, list, dict)):
        return
    cls = type(obj)
    base = _c_base(cls)
    own = reduced.items_from_own_reduce
    if reduced.listitems is not None and isinstance(obj, (set, list)):
        builtin = set if isinstance(obj, set) else list
        stored = list(_c_method(base, builtin, "__iter__")(obj))
        if not own or isinstance(obj, set):
            # a set is saved by ``_reduce_override``, not by its reduce
            reduced.listitems = stored
        else:
            # each item the next one stored, possibly after skipped ones
            remaining = iter(stored)
            for item in reduced.listitems:
                if not any(candidate is item for candidate in remaining):
                    raise _items_not_stored(cls)
    if reduced.dictitems is not None and isinstance(obj, dict):
        stored_items = list(_c_method(base, dict, "items")(obj))
        if not own:
            reduced.dictitems = stored_items
            return
        by_key = {id(key): value for key, value in stored_items}
        for key, value in reduced.dictitems:
            if id(key) not in by_key or by_key[id(key)] is not value:
                raise _items_not_stored(cls)


def _defines_own_reduce(cls: type) -> bool:
    # Whether a class written in Python defines the reduce of ``cls``.
    return any(
        _defined_in_python(klass)
        and ("__reduce__" in vars(klass) or "__reduce_ex__" in vars(klass))
        for klass in cls.__mro__
    )


def _items_not_stored(cls: type) -> UnsupportedTypeException:
    return UnsupportedTypeException(
        f"Objects of type {cls.__name__} are not supported, since their reduce"
        " gives items they do not store, which skops would not put back as"
        " they were."
    )


def _c_method(base: type | None, builtin: type, name: str) -> Any:
    # The method ``name`` of the C ``base`` if it derives from ``builtin``,
    # e.g. of ``OrderedDict`` for ``dict``, else of ``builtin``.
    if base is not None and issubclass(base, builtin):
        return getattr(base, name)
    return getattr(builtin, name)


def _state_saves_c_base(cls: type, base: type) -> bool:
    # Whether ``__getstate__`` and ``__setstate__``, as ``cls`` finds them, are
    # both defined by a C class other than ``object``, or by a subclass of the
    # C ``base``, which can save its fields, e.g. through ``super()``, as with
    # pickle, unless Cython pickles the base; not by an unrelated class, e.g.
    # a mixin. They are looked up in
    # the class dicts, so no ``__getattr__`` of a metaclass runs.
    for name in ("__getstate__", "__setstate__"):
        owner = next((klass for klass in cls.__mro__ if name in vars(klass)), None)
        if owner is None or owner is object:
            return False
        if _defined_in_python(owner) and (
            not issubclass(owner, base) or _pickled_by_cython(base)
        ):
            return False
    return True


def _pickled_by_cython(base: type) -> bool:
    # A Cython class pickled by the code Cython generates for it, which does
    # not call ``__getstate__``: one of a Python subclass cannot be relied on
    # to save its fields, as pickle does not use it either.
    return any("__setstate_cython__" in vars(klass) for klass in base.__mro__)


def _has_named_tuple_new(cls: type) -> bool:
    # The ``__new__`` a named tuple class is created with, which takes one
    # argument per field, not overridden by a subclass.
    for klass in cls.__mro__:
        if "_fields" in vars(klass) and "__new__" in vars(klass):
            new = vars(klass)["__new__"]
            return cls.__new__ is getattr(new, "__func__", new)
    return False


def _takes_arguments(func: FunctionType, count: int) -> bool:
    """Whether ``func`` can be called with ``count`` positional arguments."""
    code = func.__code__
    defaults = len(func.__defaults__ or ())
    if count < code.co_argcount - defaults:
        return False
    if count > code.co_argcount and not code.co_flags & inspect.CO_VARARGS:
        return False
    # keyword-only arguments without a default
    return code.co_kwonlyargcount <= len(func.__kwdefaults__ or {})


def _check_findable(cls: type) -> None:
    # A class which cannot be found by its module and name, such as the one of
    # ``...`` or ``NotImplemented``, cannot be loaded at all.
    module = sys.modules.get(get_module(cls))
    if getattr(module, cls.__name__, None) is not cls:
        raise UnsupportedTypeException(
            f"Objects of type {cls.__name__} are not supported, since the type"
            f" cannot be found as {get_module(cls)}.{cls.__name__} when loading."
        )


def _check_fallback(obj: Any, reduced: _Reduced) -> None:
    """Refuse an object the fallback would save but could not load.

    Loading creates it with ``__new__``, so its own ``__new__`` must take the
    saved arguments, and its C base, see ``_c_base``, must be created without
    any if none are saved, which e.g. a ``functools.partial`` subclass cannot.
    """
    cls = type(obj)
    # A ``__new__`` written in Python must take the arguments loading passes:
    # none for a ``defaultdict``, whose factory is set by its ``__init__``.
    # Its code object is read; it is not called, and its annotations, which
    # Python 3.14 evaluates lazily, are not evaluated.
    args = () if reduced.call == "defaultdict" else reduced.args
    new = cls.__new__
    if isinstance(new, FunctionType) and not _takes_arguments(new, 1 + len(args)):
        raise UnsupportedTypeException(
            f"Objects of type {cls.__name__} are not supported, since they"
            " reduce to a call skops does not use, and their __new__ needs"
            " arguments which are not saved without it."
        )
    base = _c_base(cls)
    # The ``__new__`` loading calls is the first one in the MRO. One of a C
    # class which is not the layout of the object, e.g. of ``tzinfo`` for a
    # class derived from ``tzinfo`` and ``list``, refuses to create it.
    owner = next(klass for klass in cls.__mro__ if "__new__" in vars(klass))
    if not _defined_in_python(owner) and owner not in (base or object).__mro__:
        raise UnsupportedTypeException(
            f"Objects of type {cls.__name__} are not supported, since they reduce"
            " to a call skops does not use, and cannot be created without it."
        )
    if reduced.args or base is None:
        return
    # Loading calls ``__new__`` without arguments. The C base is tried on its
    # own, so no instance of the object's class is made, whose
    # ``__del__`` would run.
    try:
        base.__new__(base)  # pyrefly: ignore[no-matching-overload]
    except Exception as err:
        raise UnsupportedTypeException(
            f"Objects of type {cls.__name__} are not supported, since they reduce"
            " to a call skops does not use, and cannot be created without it."
        ) from err


def object_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # This is the state of every object which has no ``get_state`` function of
    # its own: the built-in containers, the objects of the standard library,
    # scikit-learn estimators, and objects of other libraries. JSON values are
    # saved as such, and everything else the way pickle's reduce protocol
    # describes it, see ``_reduce`` and ``ObjectNode``.
    if type(obj) in _JSON_TYPES:
        return {
            "__class__": "str",
            "__module__": "builtins",
            "__loader__": "JsonNode",
            "content": json.dumps(obj),
            "is_json": True,
        }

    res: dict[str, Any] = {
        "__class__": type(obj).__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "ObjectNode",
    }
    reduced = _reduce(obj)
    if reduced is None:
        # Some objects reduce to a call of something other than their class,
        # e.g. scikit-learn's Cython types to a module level helper, and some
        # cannot be reduced at all. They are created with ``__new__`` and given
        # their ``__getstate__`` or ``__dict__``, as before protocol 3.
        reduced = _fallback_reduce(obj)
    elif reduced.state is None and isinstance(obj, (dict, list)):
        # Some containers, e.g. a dict subclass whose ``__reduce__`` returns
        # its class without a state, reduce without their attributes, which
        # pickle then loses. Save them as their state, as for any other dict
        # or list subclass.
        reduced.state = _default_state(obj)
    _read_items_of_c_base(obj, reduced)

    res["call"] = reduced.call
    # Constructor arguments are needed before the object exists, so they
    # cannot refer back to it, see ``Node.construct``; the default factory of
    # a ``defaultdict`` is given to it after it exists, see
    # ``ObjectNode._construct``.
    __id__ = id(obj)
    if reduced.args:
        res["args"] = [get_state(arg, save_context) for arg in reduced.args]
    if reduced.kwargs:
        res["kwargs"] = {
            key: get_state(value, save_context) for key, value in reduced.kwargs.items()
        }
    if save_context.in_progress.get(__id__) and reduced.call != "defaultdict":
        raise UnsupportedTypeException(
            f"Objects of type {type(obj).__name__} which contain a reference to"
            " themselves in their constructor arguments are not supported yet."
        )
    if reduced.listitems is not None:
        res["listitems"] = [get_state(item, save_context) for item in reduced.listitems]
    if reduced.dictitems is not None:
        res["dictitems"] = [
            [get_state(key, save_context), get_state(value, save_context)]
            for key, value in reduced.dictitems
        ]
    if reduced.state is not None:
        res["state"] = get_state(reduced.state, save_context)
    return res


@dataclass(frozen=True)
class _Form:
    """A form in which ``object_get_state`` writes a built-in container."""

    call: str
    max_args: int = 0
    listitems: bool = False
    dictitems: bool = False
    state: bool = False


# The types ``ObjectNode`` trusts by default, each only in the form
# ``object_get_state`` writes it: the items of a container are nodes of their
# own, and its constructor gets no argument it would iterate. Otherwise e.g.
# ``tuple`` called with a large NumPy array of a zero-sized dtype, which takes
# no space in the file, would create one Python object per cell, and items or
# state the type cannot take would fail when loading. Any other form requires
# the type to be trusted explicitly. A tuple's one argument must be a list.
OBJECT_TRUSTED_FORMS: dict[str, _Form] = {
    "builtins.dict": _Form(call="new", dictitems=True),
    "builtins.list": _Form(call="new", listitems=True),
    "builtins.set": _Form(call="new", listitems=True),
    "builtins.tuple": _Form(call="type", max_args=1),
    "builtins.slice": _Form(call="type", max_args=3),
    # an ``OrderedDict`` with attributes is given them as its state
    "collections.OrderedDict": _Form(call="type", dictitems=True, state=True),
    "collections.defaultdict": _Form(call="defaultdict", max_args=1, dictitems=True),
}
# The types ``ObjectNode`` trusts by default only when the file creates them
# with ``__new__`` and no arguments, and then gives them their state; this is
# how scikit-learn estimators are saved, and all a file could ever do with them
# before protocol 3. Creating them any other way needs them to be trusted
# explicitly.
OBJECT_TRUSTED_NEW_TYPES: list[str] = (
    SKLEARN_ESTIMATOR_TYPE_NAMES + SKLEARN_INTERNAL_TYPE_NAMES
)


def _get_tree_list(
    states: Any, load_context: LoadContext, trusted: TrustedTypes | None, name: str
) -> list[Node]:
    if not isinstance(states, list):
        raise ValueError(
            f"Expected a list as the {name} of an object, got {type(states).__name__}."
            " This is probably due to a corrupted or a malicious file."
        )
    return [get_tree(state, load_context, trusted=trusted) for state in states]


class ObjectNode(Node):
    """An object rebuilt the way pickle's reduce protocol describes it.

    The state is written by ``object_get_state``, with these entries:

    - ``call``: ``"type"`` to call the class with ``args`` and ``kwargs``, and
      ``"new"`` to call its ``__new__`` with them instead. ``"defaultdict"``
      creates a ``defaultdict`` (subclass) with ``__new__`` alone and gives it
      its default factory, the one argument if any, with the built-in
      ``defaultdict.__init__``, so that its own constructor is not called.
    - ``args`` and ``kwargs``, optional: the arguments of that call.
    - ``listitems``, optional: items added to the object with ``extend``, or
      ``append`` if it has no ``extend``; a set gets them with ``set.update``.
    - ``dictitems``, optional: ``[key, value]`` pairs set on the object.
    - ``state``, optional: given to ``__setstate__``, or else to ``__dict__``
      and the slots of the object, see ``_set_attrs``.

    The object is stored as soon as it is created, so that its items and state
    can refer back to it.
    """

    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        # The types trusted by default are checked with their form, see
        # ``is_self_safe``.
        self.trusted = self._get_trusted(trusted, [])
        self.call = state.get("call")
        if self.call not in ("type", "new", "defaultdict"):
            raise ValueError(
                "Expected 'type', 'new' or 'defaultdict' as the call of an object,"
                f" got {self.call!r}. This is probably due to a corrupted or a"
                " malicious file."
            )
        self.args = _get_tree_list(
            state.get("args", []), load_context, trusted, "arguments"
        )
        kwargs = state.get("kwargs", {})
        if not isinstance(kwargs, dict):
            raise ValueError(
                "Expected a dict as the keyword arguments of an object, got "
                f"{type(kwargs).__name__}. This is probably due to a corrupted or a "
                "malicious file."
            )
        self.kwargs = {
            key: get_tree(value, load_context, trusted=trusted)
            for key, value in kwargs.items()
        }
        if self.call == "defaultdict" and (len(self.args) > 1 or self.kwargs):
            # ``defaultdict.__init__`` would take more as items
            raise ValueError(
                "Expected at most the default factory as the argument of the call"
                " 'defaultdict'. This is probably due to a corrupted or a malicious"
                " file."
            )
        self.listitems = _get_tree_list(
            state.get("listitems", []), load_context, trusted, "list items"
        )
        dictitems = state.get("dictitems", [])
        if not isinstance(dictitems, list) or not all(
            isinstance(pair, list) and len(pair) == 2 for pair in dictitems
        ):
            raise ValueError(
                "Expected a list of [key, value] pairs as the dict items of an "
                "object. This is probably due to a corrupted or a malicious file."
            )
        self.dictitems = [
            (
                get_tree(key, load_context, trusted=trusted),
                get_tree(value, load_context, trusted=trusted),
            )
            for key, value in dictitems
        ]
        self.state: Node | None = None
        if "state" in state:
            self.state = get_tree(state["state"], load_context, trusted=trusted)

        self.children = {}
        if self.args:
            self.children["args"] = self.args
        if self.kwargs:
            self.children["kwargs"] = self.kwargs
        if self.listitems:
            self.children["listitems"] = self.listitems
        if self.dictitems:
            # keys and values alternate, so that both are audited and shown
            self.children["dictitems"] = [
                node for pair in self.dictitems for node in pair
            ]
        if self.state is not None:
            self.children["state"] = self.state

    @classmethod
    def accepts_type(cls, required: type, module_name: str, class_name: str) -> bool:
        # A node of a built-in type constructs exactly that type, see
        # ``_construct``.
        return (module_name, class_name) == (get_module(required), required.__name__)

    def _is_new_with_state_only(self) -> bool:
        return (
            self.call == "new"
            and not self.args
            and not self.kwargs
            and not self.listitems
            and not self.dictitems
        )

    def _is_trusted_form(self, name: str) -> bool:
        form = OBJECT_TRUSTED_FORMS.get(name)
        if (
            form is None
            or self.call != form.call
            or self.kwargs
            or len(self.args) > form.max_args
            or (self.listitems and not form.listitems)
            or (self.dictitems and not form.dictitems)
            or (self.state is not None and not form.state)
        ):
            return False
        if name == "builtins.tuple" and self.args:
            # the tuple of the items of a list, which are nodes of their own
            arg = self.args[0]
            return isinstance(arg, ObjectNode) and (
                arg.module_name,
                arg.class_name,
            ) == ("builtins", "list")
        return True

    def is_self_safe(self) -> bool:
        if super().is_self_safe():
            return True
        name = f"{self.module_name}.{self.class_name}"
        if self._is_trusted_form(name):
            return True
        return self._is_new_with_state_only() and name in OBJECT_TRUSTED_NEW_TYPES

    def _construct(self):
        cls = gettype(self.module_name, self.class_name)
        _check_reduce_class(cls, self.format())
        if self.call == "defaultdict":
            if not (isinstance(cls, type) and issubclass(cls, defaultdict)):
                raise ValueError(
                    f"Expected a defaultdict for the call 'defaultdict', got"
                    f" {self.format()}. This is probably due to a corrupted or a"
                    " malicious file."
                )
            instance = cls.__new__(cls)  # pyrefly: ignore[bad-argument-count, bad-specialization]
            # Make the instance available to its default factory, items and
            # state, which can refer back to it, see ``Node.construct``.
            self._constructed = instance
            defaultdict.__init__(instance, *[arg.construct() for arg in self.args])
        else:
            args = [arg.construct() for arg in self.args]
            kwargs = {key: value.construct() for key, value in self.kwargs.items()}
            if self.call == "type":
                instance = cls(*args, **kwargs)
            else:
                instance = cls.__new__(cls, *args, **kwargs)
            # Make the instance available to items and state which refer back
            # to it, see ``Node.construct``.
            self._constructed = instance

        # The items of a set, list or dict are put back with the methods of
        # its C base, e.g. ``OrderedDict.__setitem__``, as they were stored:
        # an override, e.g. of ``__setitem__`` in an LRU cache, would run on an
        # instance whose attributes are not set yet.
        base = _c_base(type(instance))
        by_base = self.call != "type"
        if self.listitems:
            items = [item.construct() for item in self.listitems]
            if by_base and isinstance(instance, set):
                set.update(instance, items)
            elif by_base and isinstance(instance, list):
                _c_method(base, list, "extend")(instance, items)
            elif hasattr(instance, "extend"):
                instance.extend(items)
            else:
                for item in items:
                    instance.append(item)  # pyrefly: ignore[missing-attribute]
        if self.dictitems:
            setitem = (
                _c_method(base, dict, "__setitem__")
                if by_base and isinstance(instance, dict)
                else type(instance).__setitem__
            )
            for key, value in self.dictitems:
                setitem(instance, key.construct(), value.construct())
        _set_attrs(instance, self.state)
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


def descriptor_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # A property, staticmethod or classmethod is refused, as pickle does: its
    # function is not saved by reference, and the fallback would lose it. A
    # subclass whose reduce creates it from its class is saved as usual.
    if _reduce(obj) is None:
        raise UnsupportedTypeException(
            f"Objects of type {type(obj).__name__} are not supported."
        )
    return object_get_state(obj, save_context)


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
        if not isinstance(self.content, str):
            raise ValueError(
                "Expected a str as the content of a JSON node, got"
                f" {type(self.content).__name__}. This is probably due to a"
                " corrupted or a malicious file."
            )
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
        # ``json`` returns one shared object for every NaN; a new float each
        # time, as for every other number, keeps two NaN dict keys apart.
        return json.loads(self.content, parse_constant=float)

    def format(self) -> str:
        """Representation of the node's content.

        Since no module is used, just show the content.

        """
        return f"json-type({self.content})"


def bytes_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    if type(obj) is not bytes:
        # a subclass, saved with its type and attributes
        return object_get_state(obj, save_context)
    return _write_bytes(obj, save_context)


def _write_bytes(obj: Any, save_context: SaveContext) -> dict[str, Any]:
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
    if type(obj) is not bytearray:
        # a subclass, saved with its type and attributes
        return object_get_state(obj, save_context)
    res = _write_bytes(obj, save_context)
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


# <class 'builtin_function_or_method'>
builtin_function_or_method = type(len)


# tuples of type and function that gets the state of that type
GET_STATE_DISPATCH_FUNCTIONS = [
    (bytes, bytes_get_state),
    (bytearray, bytearray_get_state),
    (FunctionType, function_get_state),
    (MethodType, method_get_state),
    (type, type_get_state),
    (builtin_function_or_method, type_get_state),
    (property, descriptor_get_state),
    (staticmethod, descriptor_get_state),
    (classmethod, descriptor_get_state),
    (object, object_get_state),
]

NODE_TYPE_MAPPING = {
    ("BytesNode", PROTOCOL): BytesNode,
    ("BytearrayNode", PROTOCOL): BytearrayNode,
    ("FunctionNode", PROTOCOL): FunctionNode,
    ("MethodNode", PROTOCOL): MethodNode,
    ("TypeNode", PROTOCOL): TypeNode,
    ("ObjectNode", PROTOCOL): ObjectNode,
    ("JsonNode", PROTOCOL): JsonNode,
}
