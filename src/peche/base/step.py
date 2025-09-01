"""
Core Step abstraction - minimal and clean.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal, TypeVar, override

import polars as pl

# Core type variables
DataT = TypeVar("DataT", bound=pl.DataFrame)


class Step[DataT: pl.DataFrame](ABC):
    """Minimal abstract step - just data transformation contract."""

    def __init__(
        self,
        col: str | None = None,  # New column name (if applicable)
        requires: set[str] | None = None,  # User-specified requirements
        emoji: str = "⚙️",
        description: str | None = None,  # Human-readable description
        continue_on_error: bool = True,
    ):
        self.col = col
        self.requires = requires or set()
        self.emoji = emoji
        self.description = description or self._default_description()
        self.continue_on_error = continue_on_error

        # Auto-computed provides (implemented by subclasses)
        self.provides = self._compute_provides()

        # Auto-detect additional requirements (e.g., from templates)
        self.requires.update(self._auto_detect_requires_())

    @abstractmethod
    def transform(self, df: DataT) -> DataT:
        """Core transformation logic - pure function."""
        ...

    def _compute_provides(self) -> set[str]:
        """Compute what columns this step provides. Override in subclasses."""
        return {self.col} if self.col else set()

    def _default_description(self) -> str:
        """Generate default description if none provided."""
        if self.col:
            return f"Generate {self.col}"
        return f"{self.__class__.__name__} operation"

    @override
    def _auto_detect_requires_(self) -> set[str]:
        """Auto-detect requirements (e.g., from Jinja templates). Override in subclasses."""
        return set()

    @property
    @abstractmethod
    def operation_type(self) -> Literal["add_column", "filter_rows", "multiply_rows"]:
        """What kind of DataFrame operation this step performs."""
        ...

    def __repr__(self) -> str:
        req_str = f"requires={sorted(self.requires)}" if self.requires else ""
        prov_str = f"provides={sorted(self.provides)}" if self.provides else ""
        parts = [p for p in [req_str, prov_str] if p]
        details = f"({', '.join(parts)})" if parts else ""
        return f"{self.__class__.__name__}{details}"
