from __future__ import annotations

import ast
import io
import json
import math
from typing import Any

import numpy as np

from ._audit import Node, get_tree
from ._general import DictNode, TupleNode, function_get_state
from ._protocol import PROTOCOL
from ._trusted_types import (
    NUMPY_DTYPE_TYPE_NAMES,
    NUMPY_RANDOM_BIT_GENERATOR_TYPE_NAMES,
)
from ._utils import (
    LoadContext,
    SaveContext,
    TrustedTypes,
    get_module,
    get_state,
    gettype,
)
from .exceptions import UnsupportedTypeException


def ndarray_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    res = {
        "__class__": obj.__class__.__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "NdArrayNode",
    }

    try:
        # If the dtype is object, np.save should not work with
        # allow_pickle=False, therefore we convert them to a list and
        # recursively call get_state on it.
        if obj.dtype == object:
            obj_serialized = get_state(obj.tolist(), save_context)
            res["content"] = obj_serialized["content"]
            res["type"] = "json"
            res["shape"] = get_state(obj.shape, save_context)
        else:
            data_buffer = io.BytesIO()
            np.save(data_buffer, obj, allow_pickle=False)
            # Memoize the object and then check if it's file name (containing
            # the object id) already exists. If it does, there is no need to
            # save the object again. Memoizitation is necessary since for
            # ephemeral objects, the same id might otherwise be reused.
            obj_id = save_context.memoize(obj)
            f_name = f"{obj_id}.npy"
            if f_name not in save_context.zip_file.namelist():
                save_context.zip_file.writestr(f_name, data_buffer.getbuffer())
            res.update(type="numpy", file=f_name)
    except ValueError:
        # Couldn't save the numpy array with either method
        raise UnsupportedTypeException(
            f"numpy arrays of dtype {obj.dtype} are not supported yet, please "
            "open an issue at https://github.com/skops-dev/skops/issues and "
            "report your error"
        )

    return res


def _get_object_array_cells(
    items: list[Any], shape: tuple[Any, ...]
) -> list[Any] | None:
    """Return the cells of an object array in C order, given its saved items.

    ``items`` is the nested list returned by ``ndarray.tolist()``: one level of
    lists per axis, each list having the length of its axis. ``shape`` is read
    from the file as well, and nothing makes the two agree: a file can declare
    a shape of billions of cells and store a single one. So ``items`` is
    checked against ``shape`` here, and ``None`` is returned if it is not a
    nested list of that shape.

    The lists also have to be distinct objects, as the ones returned by
    ``tolist()`` are. A file can use the same ``__id__`` to have a list stand
    for all the rows of the list containing it, and a few such lists nested
    into each other would describe an array of any size.

    This way there are never more cells than what the lists constructed from
    the file hold. The dimensions following a zero-length axis are the
    exception, since there is nothing to check them against, but an array
    with such an axis has no cells, whatever they are.
    """
    if not all(type(dim) is int and dim >= 0 for dim in shape):
        return None

    seen: set[int] = set()
    cells = [items]
    for dim in shape:
        rows, cells = cells, []
        for row in rows:
            if type(row) is not list or len(row) != dim or id(row) in seen:
                return None
            seen.add(id(row))
            cells.extend(row)
    return cells


def _read_npy_dtype(buffer: io.BytesIO) -> np.dtype:
    """Return the dtype in the header of an npy file, read as NumPy reads it.

    NumPy has no public function for the header of version 3.0, which is the
    one of version 2.0 in UTF-8. The function for 2.0 reads Latin-1, in which
    two field names of a 3.0 header can be the same one, and then returns
    another dtype than the one the array is read with.
    """
    version = np.lib.format.read_magic(buffer)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(buffer)[2]
    if version == (2, 0):
        return np.lib.format.read_array_header_2_0(buffer)[2]
    try:
        if version != (3, 0):
            raise ValueError(f"version {version} is not supported")
        header = buffer.read(int.from_bytes(buffer.read(4), "little")).decode("utf8")
        # NumPy refuses a longer header as well
        if len(header) > 10_000:
            raise ValueError(f"the header has {len(header)} characters")
        return np.lib.format.descr_to_dtype(ast.literal_eval(header)["descr"])
    except (LookupError, SyntaxError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Cannot read the header of a NumPy array: {exc}. This is probably due"
            " to a corrupted or a malicious file."
        ) from exc


def _dtype_fits(dtype: np.dtype) -> bool:
    """Return whether the parts of a dtype lie within the size of its items.

    NumPy keeps the size of an item and the offsets of its fields in a C int,
    and does not always check that they fit: four fields of 2**30 bytes each
    make a dtype of 0 bytes. Through such fields an array is read, and
    written, outside its buffer. So the sizes are added up here, where they do
    not overflow: each field has to lie within the item, and so do the items
    of a sub-array.
    """
    if dtype.itemsize < 0:
        return False
    if dtype.subdtype is not None:
        base, shape = dtype.subdtype
        return math.prod(shape) * base.itemsize <= dtype.itemsize and _dtype_fits(base)
    return all(
        0 <= offset <= dtype.itemsize - field.itemsize and _dtype_fits(field)
        for field, offset, *_ in (dtype.fields or {}).values()
    )


# The classes of the NumPy scalars, e.g. ``np.float64``, as opposed to the
# classes they derive from, e.g. ``np.floating``, which have no dtype.
_SCALAR_TYPES = tuple(set(np.sctypeDict.values()))


class NdArrayNode(Node):
    # TODO: NdArrayNode is not only responsible for np.arrays
    #  but also for np.generics, thus the confusion with DTypeNode.
    #  See PR-336

    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.type = state["type"]
        self.trusted = self._get_trusted(trusted, [np.ndarray] + NUMPY_DTYPE_TYPE_NAMES)
        if self.type == "numpy":
            # the array is stored in the zip file in numpy's own format
            self.buffer = io.BytesIO(load_context.src.read(state["file"]))
            self.children = {"content": self.buffer}
        elif self.type == "json":
            # object arrays are stored as a list of their items
            self.items = [
                get_tree(o, load_context, trusted=trusted) for o in state["content"]
            ]
            self.shape = get_tree(
                state["shape"],
                load_context,
                trusted=trusted,
                allowed_types=(TupleNode,),
            )
            self.children = {"content": self.items, "shape": self.shape}
        else:
            raise ValueError(f"Unknown type {self.type}.")

    def _construct(self):
        # Dealing with a regular numpy array, where dtype != object
        if self.type == "numpy":
            # The dtype comes from the file, so it is checked before NumPy
            # reads any item with it.
            if not _dtype_fits(_read_npy_dtype(self.buffer)):
                raise ValueError(
                    "A NumPy array is saved with a dtype whose fields do not fit in"
                    " the size of its items. This is probably due to a corrupted or"
                    " a malicious file."
                )
            self.buffer.seek(0)
            # ``np.load`` would also open a zip file, as an ``NpzFile``
            content = np.lib.format.read_array(self.buffer, allow_pickle=False)
            if f"{self.module_name}.{self.class_name}" != "numpy.ndarray":
                content = self._as_saved_class(content)
            return content

        if self.type == "json":
            # Object arrays are stored as the nested list returned by
            # ``ndarray.tolist()``, along with the original shape. The array is
            # allocated with that shape and the cells are assigned one at a
            # time, since ``np.array(nested_list, dtype="O")`` would let NumPy
            # infer extra axes from cells which are themselves sequences of
            # equal length, such as lists, tuples, or arrays (gh-561), and
            # would lose the dimensions following a zero-length axis (gh-558).
            shape = self.shape.construct()
            items = [o.construct() for o in self.items]
            # The shape comes from the file, so it is only used to allocate
            # after it is checked against the items, which is what getting the
            # cells does.
            cells = _get_object_array_cells(items, shape)
            if cells is None:
                raise ValueError(
                    f"A NumPy object array is saved with the shape {shape!r}, which"
                    " is not the shape of its saved items. This is probably due to"
                    " a corrupted or a malicious file."
                )
            content = np.empty(shape, dtype="O")
            flat = content.reshape(-1)
            for i, cell in enumerate(cells):
                flat[i] = cell

            return content

        raise ValueError(f"Unknown type for a numpy object: {self.type}.")

    def _as_saved_class(self, content: np.ndarray) -> Any:
        """Return the array read from the file as the class the file names.

        The class is an ndarray subclass, or the class of a NumPy scalar, which
        is saved as a 0-d array. It is not called, since what a call returns is
        up to the class: ``np.bytes_`` returns as many bytes as an integer
        says, and an ndarray subclass takes the values as a shape. An array is
        viewed as its class instead, and a scalar is read from a 0-d array of
        the dtype of its class.
        """
        cls = gettype(self.module_name, self.class_name)
        is_class = isinstance(cls, type)
        # a masked array has a node of its own, and a view of one gets a mask
        if (
            is_class
            and issubclass(cls, np.ndarray)
            and not issubclass(cls, np.ma.MaskedArray)
        ):
            return content.view(cls)
        if is_class and issubclass(cls, _SCALAR_TYPES) and content.ndim == 0:
            scalar = content[()]
            dtype = np.dtype(cls)
            if (
                dtype.kind in "iufc"
                and content.dtype.kind == dtype.kind
                and np.can_cast(content.dtype, dtype, "safe")
            ):
                # A number is not always saved with the dtype of its class:
                # np.longlong shares the one of np.int64 on Linux, and
                # np.longdouble is a double on Windows.
                scalar = content.astype(dtype)[()]
            if type(scalar) is cls:
                return scalar
            if issubclass(cls, type(scalar)):
                # A subclass of a scalar class has no dtype of its own. The
                # class it derives from creates it, as a copy of the scalar.
                return type(scalar).__new__(cls, scalar)
        raise ValueError(
            f"Cannot load a NumPy array of dtype {content.dtype} and shape"
            f" {content.shape} as {self.module_name}.{self.class_name}. This is"
            " probably due to a corrupted or a malicious file."
        )


def maskedarray_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    res = {
        "__class__": obj.__class__.__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "MaskedArrayNode",
        "content": {
            "data": get_state(obj.data, save_context),
            "mask": get_state(obj.mask, save_context),
        },
    }
    return res


class MaskedArrayNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.trusted = self._get_trusted(trusted, [np.ma.MaskedArray])
        # ``mask`` is an array, or the ``numpy.bool_`` scalar ``nomask``; both
        # are saved as an ``NdArrayNode``
        self.data = get_tree(
            state["content"]["data"],
            load_context,
            trusted=trusted,
            allowed_types=(NdArrayNode,),
        )
        self.mask = get_tree(
            state["content"]["mask"],
            load_context,
            trusted=trusted,
            allowed_types=(NdArrayNode,),
        )
        self.children = {"data": self.data, "mask": self.mask}

    def _construct(self):
        data = self.data.construct()
        mask = self.mask.construct()
        return np.ma.MaskedArray(data, mask)


def random_state_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    content = get_state(obj.get_state(legacy=False), save_context)
    res = {
        "__class__": obj.__class__.__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "RandomStateNode",
        "content": content,
    }
    return res


class RandomStateNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        # TODO
        self.content = get_tree(
            state["content"], load_context, trusted=trusted, allowed_types=(DictNode,)
        )
        self.children = {"content": self.content}
        self.trusted = self._get_trusted(trusted, [np.random.RandomState])

    def _construct(self):
        random_state = gettype(self.module_name, self.class_name)()
        random_state.set_state(self.content.construct())
        return random_state


def random_generator_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    bit_generator_state = get_state(obj.bit_generator.state, save_context)
    seed_seq_state = get_state(obj.bit_generator.seed_seq.state, save_context)
    res = {
        "__class__": obj.__class__.__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "RandomGeneratorNode",
        "content": {"bit_generator": bit_generator_state, "seed_seq": seed_seq_state},
    }
    return res


class RandomGeneratorNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.bit_generator_state = get_tree(
            state["content"]["bit_generator"],
            load_context,
            trusted=trusted,
            allowed_types=(DictNode,),
        )
        self.seed_seq_state = get_tree(
            state["content"]["seed_seq"],
            load_context,
            trusted=trusted,
            allowed_types=(DictNode,),
        )
        self.children = {
            "bit_generator_state": self.bit_generator_state,
            "seed_seq_state": self.seed_seq_state,
        }
        self.trusted = self._get_trusted(trusted, [np.random.Generator])
        # Security note. To rebuild a Generator we need its bit generator, and
        # numpy identifies that by class name: the name (e.g. "PCG64") is stored
        # by numpy as a plain string inside ``bit_generator.state``. At load
        # time ``_construct`` turns that string back into a class via
        # ``getattr(numpy.random, <name>)`` and *calls* it.
        #
        # skops' safety check works by having every node declare, through
        # ``get_unsafe_set``, which types it will materialise; the user reviews
        # that list (``get_untrusted_types``) before trusting a file. The
        # problem is that this class name is not declared anywhere: it rides
        # along as an ordinary ``str`` inside a ``dict``, both trusted by
        # default, so the audit never sees it. A hand-crafted file can put *any*
        # ``numpy.random`` attribute name there (``seed``, ``set_bit_generator``,
        # ...) and have it called on load, while ``get_untrusted_types`` still
        # reports the file as containing nothing untrusted.
        #
        # We close that gap by pulling the name out here and declaring it in
        # ``get_unsafe_set`` as ``numpy.random.<name>``, so it goes through the
        # same trust review as every other type we load.
        self.bit_generator_name = self._get_bit_generator_name(
            state["content"]["bit_generator"]
        )
        if self.bit_generator_name is None:
            # A genuine file always stores the name where we expect it, so not
            # finding it means the file is corrupted or has been tampered with.
            # We can't build the object and there is no meaningful type to put
            # in front of the user, so we refuse the file outright rather than
            # reporting a fake untrusted type. This mirrors how ``MethodNode``
            # and ``OperatorFuncNode`` reject a malformed state.
            raise ValueError(
                "Could not find the bit generator name in the "
                "numpy.random.Generator state. This is probably due to a "
                "corrupted or a malicious file."
            )

    @staticmethod
    def _get_bit_generator_name(bit_generator_state: dict[str, Any]) -> str | None:
        # Read the class name out of the raw (not-yet-constructed) state. numpy
        # stores it under the ``bit_generator`` key of the state dict, which we
        # serialise as a ``DictNode`` whose values are ``JsonNode``s -- hence
        # the ``["content"]["bit_generator"]["content"]`` path and ``json.loads``
        # of the stored literal. Return ``None`` if the file doesn't have that
        # exact shape; the caller turns that into an error.
        try:
            name_state = bit_generator_state["content"]["bit_generator"]
            name = json.loads(name_state["content"])
        except (KeyError, TypeError, ValueError):
            return None
        return name if isinstance(name, str) else None

    def get_unsafe_set(self) -> set[str]:
        res = super().get_unsafe_set()
        # Declare the bit generator as a type to be reviewed. Real bit
        # generators are trusted by default, so genuine files stay clean;
        # anything else shows up in ``get_untrusted_types``.
        full_name = f"numpy.random.{self.bit_generator_name}"
        if full_name not in NUMPY_RANDOM_BIT_GENERATOR_TYPE_NAMES:
            res.add(full_name)
        return res

    def _construct(self):
        # first restore the state of the bit generator
        seed_seq_cls = gettype(
            "numpy.random.bit_generator",
            "SeedSequence",
        )
        seed_seq_state = self.seed_seq_state.construct()
        seed_seq = seed_seq_cls(**seed_seq_state)

        bit_generator_state = self.bit_generator_state.construct()
        bit_generator_name = bit_generator_state["bit_generator"]
        bit_generator_cls = gettype("numpy.random", bit_generator_name)
        # Second line of defence, independent of the audit above. ``gettype`` is
        # just ``getattr(numpy.random, name)``; retrieving the attribute is
        # harmless, but the next line *calls* it, and that is the only dangerous
        # step. So even if the audit was satisfied (for instance the user
        # explicitly trusted the name) we refuse to call anything that isn't an
        # actual bit generator, rather than invoking an arbitrary callable.
        if not (
            isinstance(bit_generator_cls, type)
            and issubclass(bit_generator_cls, np.random.BitGenerator)
        ):
            raise ValueError(
                f"Expected a numpy.random bit generator, got {bit_generator_name!r}."
                " This is probably due to a corrupted or a malicious file."
            )
        bit_generator = bit_generator_cls(seed_seq)
        bit_generator.state = bit_generator_state

        # next create the generator instance
        return gettype(self.module_name, self.class_name)(bit_generator=bit_generator)


def dtype_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # we use numpy's internal save mechanism to store the dtype by
    # saving/loading an empty array with that dtype.
    tmp: np.typing.NDArray = np.ndarray(0, dtype=obj)
    res = {
        "__class__": "dtype",
        "__module__": "numpy",
        "__loader__": "DTypeNode",
        "content": get_state(tmp, save_context),
    }
    return res


class DTypeNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        # the dtype is stored through an empty array of that dtype
        self.content = get_tree(
            state["content"],
            load_context,
            trusted=trusted,
            allowed_types=(NdArrayNode,),
        )
        self.children = {"content": self.content}
        # TODO: what should we trust?
        self.trusted = self._get_trusted(trusted, [])

    def _construct(self):
        # we use numpy's internal save mechanism to store the dtype by
        # saving/loading an empty array with that dtype.
        return self.content.construct().dtype


# tuples of type and function that gets the state of that type
GET_STATE_DISPATCH_FUNCTIONS = [
    (np.generic, ndarray_get_state),
    (np.ndarray, ndarray_get_state),
    (np.ma.MaskedArray, maskedarray_get_state),
    (np.ufunc, function_get_state),
    (np.dtype, dtype_get_state),
    (np.random.RandomState, random_state_get_state),
    (np.random.Generator, random_generator_get_state),
]

try:
    # From numpy=1.25.0 dispatching for `__array_function__` is done via
    # a C wrapper: https://github.com/numpy/numpy/pull/23020
    try:
        # numpy>=2
        from numpy._core._multiarray_umath import (
            _ArrayFunctionDispatcher,
        )
    except ImportError:
        from numpy.core._multiarray_umath import (
            _ArrayFunctionDispatcher,
        )

    GET_STATE_DISPATCH_FUNCTIONS.append((_ArrayFunctionDispatcher, function_get_state))
except ImportError:
    pass


# tuples of type and function that creates the instance of that type
NODE_TYPE_MAPPING = {
    ("NdArrayNode", PROTOCOL): NdArrayNode,
    ("MaskedArrayNode", PROTOCOL): MaskedArrayNode,
    ("DTypeNode", PROTOCOL): DTypeNode,
    ("RandomStateNode", PROTOCOL): RandomStateNode,
    ("RandomGeneratorNode", PROTOCOL): RandomGeneratorNode,
}
