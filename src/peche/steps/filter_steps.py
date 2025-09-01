"""
Filtering steps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from ..base import DataFrameOperationStep

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal


class FilterWhereStep(DataFrameOperationStep):
    """Filter rows based on predicate."""

    def __init__(
        self,
        predicate: Callable[[pl.DataFrame], pl.Series],
        requires: set[str],
        name: str = "filter",
        **kwargs,
    ):
        super().__init__(requires=requires, emoji="🔍", **kwargs)

        self.predicate = predicate
        self.name = name

    @property
    def operation_type(self) -> Literal["filter_rows"]:
        return "filter_rows"

    def _compute_provides(self) -> set[str]:
        """Filter doesn't add columns."""
        return set()

    def _transform_impl(self, df: pl.DataFrame) -> pl.DataFrame:
        """Filter rows based on predicate."""
        mask = self.predicate(df)

        # Convert to boolean Series if needed
        if isinstance(mask, pl.Series):
            return df.filter(mask)
        if isinstance(mask, list):
            return df.filter(pl.Series("__mask", mask))
        if isinstance(mask, bool):
            return df if mask else df.head(0)  # Empty DataFrame with same schema
        return df.filter(mask)

    def __repr__(self) -> str:
        return f"FilterWhereStep({self.name})"
