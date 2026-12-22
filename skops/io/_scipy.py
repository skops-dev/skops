from __future__ import annotations

import io
import math
import zipfile
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse import load_npz, save_npz, spmatrix

from skops.utils._fixes import get_scipy_ufunc_wrapper_type, get_sparray_type

from ._audit import Node
from ._general import function_get_state
from ._numpy import _dtype_fits, _read_npy_dtype
from ._protocol import PROTOCOL
from ._utils import LoadContext, SaveContext, TrustedTypes, get_module
from .exceptions import UnsupportedTypeException

_SPARRAY = get_sparray_type()
_SCIPY_UFUNC_WRAPPER = get_scipy_ufunc_wrapper_type()

# The formats ``scipy.sparse.load_npz`` can build.
_SPARSE_FORMATS = ("csr", "csc", "bsr", "coo", "dia")
_COMPRESSED_FORMATS = ("csr", "csc", "bsr")


def _get_supported_types() -> dict[str, type]:
    """Return the sparse classes ``load_npz`` can build, by class name."""
    supported = {}
    for fmt in _SPARSE_FORMATS:
        for kind in ("matrix", "array"):
            cls = getattr(sparse, f"{fmt}_{kind}", None)
            if isinstance(cls, type):
                supported[cls.__name__] = cls
    return supported


_SUPPORTED_TYPES = _get_supported_types()


def _get_accepted_type_names() -> dict[str, str]:
    """Return the accepted type names, mapped to the class name.

    The module of a sparse class differs across scipy versions (e.g.
    ``scipy.sparse._arrays`` on 1.10, ``scipy.sparse.csr`` before 1.8), so all of
    them are accepted.
    """
    accepted = {}
    for class_name, cls in _SUPPORTED_TYPES.items():
        fmt, kind = class_name.split("_")
        modules = {get_module(cls), f"scipy.sparse._{fmt}"}
        if kind == "matrix":
            modules.add(f"scipy.sparse.{fmt}")
        else:
            modules.add("scipy.sparse._arrays")
        for module in modules:
            accepted[f"{module}.{class_name}"] = class_name
    return accepted


_ACCEPTED_TYPE_NAMES = _get_accepted_type_names()


def _dia_offsets_out_of_range(obj: Any) -> bool:
    """Whether a dia matrix has offsets outside ``-n_rows < k < n_cols``.

    scipy computes with offsets in their own dtype, so a shape whose dimensions
    add up past that dtype's range is refused too.
    """
    n_rows, n_cols = obj.shape
    offsets = obj.offsets
    if n_rows + n_cols > np.iinfo(offsets.dtype).max:
        return True
    return bool(offsets.size) and bool(
        offsets.min() <= -n_rows or offsets.max() >= n_cols
    )


def sparse_matrix_get_state(obj: Any, save_context: SaveContext) -> dict[str, Any]:
    # Only the exact scipy classes round-trip through ``load_npz``.
    if _SUPPORTED_TYPES.get(type(obj).__name__) is not type(obj):
        raise UnsupportedTypeException(
            f"Objects of type {get_module(type(obj))}.{type(obj).__name__} are not "
            "supported. Only the scipy.sparse classes "
            f"{', '.join(sorted(_SUPPORTED_TYPES))} can be persisted; subclasses "
            "and other sparse formats are not supported. Convert the object to one "
            "of these classes first."
        )

    if obj.format == "dia" and _dia_offsets_out_of_range(obj):
        # the loader refuses these, see ``SparseMatrixNode._construct``
        raise UnsupportedTypeException(
            "dia sparse matrices with diagonals outside their shape, or whose "
            "dimensions add up past the range of their offsets' dtype, are not "
            "supported; diagonals outside the shape hold nothing, remove them, or "
            "convert the matrix to another format before saving."
        )

    res = {
        "__class__": obj.__class__.__name__,
        "__module__": get_module(type(obj)),
        "__loader__": "SparseMatrixNode",
    }

    data_buffer = io.BytesIO()
    save_npz(data_buffer, obj)
    # Memoize the object and then check if it's file name (containing
    # the object id) already exists. If it does, there is no need to
    # save the object again. Memoizitation is necessary since for
    # ephemeral objects, the same id might otherwise be reused.
    obj_id = save_context.memoize(obj)
    f_name = f"{obj_id}.npz"
    if f_name not in save_context.zip_file.namelist():
        save_context.zip_file.writestr(f_name, data_buffer.getbuffer())

    res["type"] = "scipy"
    res["file"] = f_name
    return res


def _corrupted(msg: str) -> ValueError:
    return ValueError(f"{msg} This is probably due to a corrupted or a malicious file.")


class SparseMatrixNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        self.type = state["type"]
        if not isinstance(self.module_name, str) or not isinstance(
            self.class_name, str
        ):
            raise _corrupted(
                "Expected the type of a sparse matrix to be given as strings, got "
                f"{self.module_name!r} and {self.class_name!r}."
            )
        # Only types ``load_npz`` can build are accepted.
        declared = f"{self.module_name}.{self.class_name}"
        if declared not in _ACCEPTED_TYPE_NAMES:
            raise _corrupted(
                f"Expected a scipy.sparse type that can be loaded from an npz file "
                f"({', '.join(sorted(_SUPPORTED_TYPES))}), got {declared}."
            )
        # Sparse types are trusted by default only for this node, which
        # validates what it builds.
        self.trusted = self._get_trusted(trusted, list(_ACCEPTED_TYPE_NAMES))
        if self.type != "scipy":
            raise TypeError(f"Cannot load object of type {declared}")

        if not isinstance(state["file"], str):
            raise _corrupted(f"Expected a file name, got {state['file']!r}.")
        self.content = io.BytesIO(load_context.src.read(state["file"]))
        self.children = {"content": self.content}

    def _check_npz(self, class_name: str) -> None:
        """Check the stored npz against the declared type, before building it.

        Each member must have a dtype whose fields fit in its items, and hold
        as much data as its header declares. scipy 1.10 writes no ``_is_array``
        entry, so a declared array may lack it, while a declared matrix never
        has it.
        """
        fmt, kind = class_name.split("_")
        try:
            # ``np.load`` goes by the first bytes of a file: an npy file with a
            # zip file after it is read as an array.
            if self.content.getvalue()[:4] != b"PK\x03\x04":
                raise ValueError("not an npz file")
            with zipfile.ZipFile(self.content) as npz:
                for info in npz.infolist():
                    with npz.open(info) as member:
                        version = np.lib.format.read_magic(member)
                        if version == (1, 0):
                            header = np.lib.format.read_array_header_1_0(member)
                        # A 3.0 header is a 2.0 one in UTF-8, read here as
                        # Latin-1: only its shape is used.
                        elif version in ((2, 0), (3, 0)):
                            header = np.lib.format.read_array_header_2_0(member)
                        else:
                            raise ValueError(f"unsupported npy version {version}")
                        # the dtype is read again, as NumPy reads it
                        header_size = member.tell()
                        member.seek(0)
                        dtype = _read_npy_dtype(io.BytesIO(member.read(header_size)))
                    if not _dtype_fits(dtype):
                        raise ValueError(
                            f"the fields of the dtype of {info.filename} do not fit "
                            "in the size of its items"
                        )
                    nbytes = math.prod(header[0]) * dtype.itemsize
                    if nbytes > info.file_size:
                        raise ValueError(
                            f"{info.filename} declares {nbytes} bytes but holds "
                            f"{info.file_size}"
                        )
            self.content.seek(0)
            with np.load(self.content, allow_pickle=False) as loaded:
                stored_format = loaded["format"].item()
                is_array = "_is_array" in loaded.files and bool(
                    loaded["_is_array"].item()
                )
            if isinstance(stored_format, bytes):
                stored_format = stored_format.decode("ascii")
        except Exception as e:
            raise _corrupted(f"Cannot read the stored sparse matrix: {e}.") from e
        finally:
            self.content.seek(0)

        if stored_format != fmt or (is_array and kind == "matrix"):
            stored = f"{stored_format}_{'array' if is_array else 'matrix or array'}"
            raise _corrupted(
                f"Expected a stored sparse matrix of type {class_name}, got {stored}."
            )

    def _construct(self):
        class_name = _ACCEPTED_TYPE_NAMES[f"{self.module_name}.{self.class_name}"]
        expected_type = _SUPPORTED_TYPES[class_name]
        self._check_npz(class_name)

        # scipy load_npz uses numpy.save with allow_pickle=False under the
        # hood, so we're safe using it
        try:
            obj: Any = load_npz(self.content)
        except Exception as e:
            raise _corrupted(f"Invalid {class_name} structure: {e}.") from e

        # The result must be exactly the declared type, except that an array
        # saved by scipy 1.10 loads as a matrix and is converted back.
        fmt, kind = class_name.split("_")
        built_type = type(obj)
        convert = kind == "array" and built_type is _SUPPORTED_TYPES.get(
            f"{fmt}_matrix"
        )
        if built_type is not expected_type and not convert:
            raise _corrupted(
                f"Expected object of type {self.module_name}.{self.class_name}, got "
                f"{get_module(built_type)}.{built_type.__name__}."
            )

        # Validate the index values; the coo constructor already checks them.
        if fmt in _COMPRESSED_FORMATS:
            try:
                obj.check_format(full_check=True)
            except Exception as e:
                raise _corrupted(f"Invalid {class_name} structure: {e}.") from e
        elif fmt == "dia" and _dia_offsets_out_of_range(obj):
            raise _corrupted(
                f"Invalid {class_name} structure: offsets {obj.offsets} of dtype "
                f"{obj.offsets.dtype} do not fit shape {obj.shape}."
            )

        if convert:
            # the same format, so this shares the validated arrays
            obj = expected_type(obj)
        return obj


# tuples of type and function that gets the state of that type
GET_STATE_DISPATCH_FUNCTIONS = [
    # use 'spmatrix' to check if a matrix is a sparse matrix because that is
    # what scipy.sparse.issparse checks
    (spmatrix, sparse_matrix_get_state),
]
if _SPARRAY is not None:
    # scipy sparse *arrays* (e.g. csr_array) are the modern, NumPy-compatible
    # replacement for sparse matrices; they round-trip through the same npz node.
    GET_STATE_DISPATCH_FUNCTIONS.append((_SPARRAY, sparse_matrix_get_state))
if _SCIPY_UFUNC_WRAPPER is not None:
    # as of scipy 2.0, some scipy.special ufuncs are wrapper objects that are no
    # longer numpy.ufunc instances; persist them like any other ufunc/function.
    GET_STATE_DISPATCH_FUNCTIONS.append((_SCIPY_UFUNC_WRAPPER, function_get_state))
# tuples of type and function that creates the instance of that type
NODE_TYPE_MAPPING = {
    # use 'spmatrix' to check if a matrix is a sparse matrix because that is
    # what scipy.sparse.issparse checks
    ("SparseMatrixNode", PROTOCOL): SparseMatrixNode,
}
