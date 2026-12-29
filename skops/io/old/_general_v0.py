from __future__ import annotations

from typing import Any

from skops.io._audit import Node
from skops.io._trusted_types import SCIPY_UFUNC_TYPE_NAMES
from skops.io._utils import (
    LoadContext,
    TrustedTypes,
    _import_obj,
    is_allowed_loader,
)

PROTOCOL = 0


class FunctionNode(Node):
    def __init__(
        self,
        state: dict[str, Any],
        load_context: LoadContext,
        trusted: TrustedTypes | None = None,
    ) -> None:
        super().__init__(state, load_context, trusted)
        # TODO: what do we trust?
        self.trusted = self._get_trusted(trusted, default=SCIPY_UFUNC_TYPE_NAMES)
        content = state["content"]
        module_path, function = content["module_path"], content["function"]
        # The name this node imports is not the one it declares, so the check
        # of reserved names in get_tree does not see it: e.g. pandas.Series,
        # which only the pandas loaders may build, as a function.
        if (
            not isinstance(module_path, str)
            or not isinstance(function, str)
            or not is_allowed_loader(f"{module_path}.{function}", "FunctionNode")
        ):
            raise ValueError(
                f"{module_path}.{function} cannot be loaded as a function. This"
                " is probably due to a corrupted or a malicious file."
            )
        self.children: dict = {"content": content}

    def _construct(self):
        return _import_obj(
            self.children["content"]["module_path"],
            self.children["content"]["function"],
        )

    def _get_function_name(self) -> str:  # pragma: no cover
        return (
            self.children["content"]["module_path"]
            + "."
            + self.children["content"]["function"]
        )

    def get_unsafe_set(self) -> set[str]:  # pragma: no cover
        if (self.trusted is True) or (self._get_function_name() in self.trusted):
            return set()

        return {self._get_function_name()}


NODE_TYPE_MAPPING = {
    ("FunctionNode", PROTOCOL): FunctionNode,
}
