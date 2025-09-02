"""
Core Step abstraction - minimal and clean.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal, TypeVar, override

import polars as pl
from rich.console import Console
from rich.panel import Panel
from rich.pretty import Pretty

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

    def peek(
        self,
        data: pl.DataFrame | dict[str, Any] | list[dict[str, Any]],
        return_new_only: bool = False,
        print_results: bool = False,
        only_print_new: bool = False,
    ) -> pl.DataFrame | dict[str, Any] | list[dict[str, Any]]:
        """
        Quick test of step transformation for experimentation.

        Args:
            data: Input data - DataFrame, single row dict, or list of row dicts
            return_new_only: If True, return only the new columns added by this step
            print_results: If True, print the results with rich formatting
            only_print_new: If True, print only new columns (independent of return_new_only)

        Returns:
            Transformed data in the same format as input, optionally filtered to new columns only

        """
        # Convert input to DataFrame
        if isinstance(data, dict):
            input_df = pl.DataFrame([data])
        elif isinstance(data, list):
            input_df = pl.DataFrame(data)
        else:
            input_df = data

        # Transform the data
        result_df = self.transform(input_df)

        # Filter to new columns if requested
        if return_new_only and self.provides:
            result_df = result_df.select(sorted(self.provides))

        # Print results if requested
        if print_results:
            self._print_peek_result(data, result_df, only_print_new)

        # Convert back to original format
        if isinstance(data, dict):
            return result_df.to_dicts()[0]
        if isinstance(data, list):
            return result_df.to_dicts()
        return result_df

    def _print_peek_result(
        self,
        original_data: pl.DataFrame | dict[str, Any] | list[dict[str, Any]],
        result_df: pl.DataFrame,
        only_print_new: bool,
    ) -> None:
        """Print peek result with rich formatting."""
        console = Console()

        # Create title
        step_name = f"{self.emoji} {self.__class__.__name__}"
        title = step_name if only_print_new else {step_name}

        # Show provides info
        provides_str = (
            f"Provides: {sorted(self.provides)}" if self.provides else "Provides: none"
        )

        # Filter display data if only_print_new is requested
        display_df = result_df
        if only_print_new and self.provides:
            display_df = result_df.select(sorted(self.provides))

        # Convert result to display format
        if isinstance(original_data, dict):
            display_data = display_df.to_dicts()[0]
            content = Pretty(display_data)
        elif isinstance(original_data, list):
            display_data = display_df.to_dicts()
            content = Pretty(display_data)
        else:
            content = display_df

        # Create panel with result
        panel = Panel(
            content,
            title=title,
            subtitle=provides_str,
            border_style="green",
            expand=False,
        )

        console.print(panel)

    def __repr__(self) -> str:
        req_str = f"requires={sorted(self.requires)}" if self.requires else ""
        prov_str = f"provides={sorted(self.provides)}" if self.provides else ""
        parts = [p for p in [req_str, prov_str] if p]
        details = f"({', '.join(parts)})" if parts else ""
        return f"{self.__class__.__name__}{details}"
