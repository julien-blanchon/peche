"""
Steps that generate/multiply rows.
"""

from __future__ import annotations

from typing import Any, Literal

import polars as pl

from ..base import DataFrameOperationStep


class CrossWithStep(DataFrameOperationStep):
    """Cross join with new column using specified dtype."""

    def __init__(
        self,
        col: str,
        values: list[Any],
        requires: set[str] | None = None,
        dtype: Literal["auto", "categorical", "enum"] = "auto",
        **kwargs,
    ):
        super().__init__(col=col, requires=requires, emoji="✚", **kwargs)

        self.values = values
        self.dtype = dtype

        # Validate parameters
        if not values:
            msg = "CrossWith values cannot be empty"
            raise ValueError(msg)
        if dtype == "enum" and not all(isinstance(v, str) for v in values):
            msg = "CrossWith with enum dtype only supports string values"
            raise ValueError(msg)

    @property
    def operation_type(self) -> Literal["multiply_rows"]:
        return "multiply_rows"

    def _transform_impl(self, df: pl.DataFrame) -> pl.DataFrame:
        """Cross join with values using specified dtype."""
        # Create the cross-join DataFrame with specified dtype
        if self.dtype == "enum":
            # Use enum type for maximum efficiency
            enum_dtype = pl.Enum(self.values)
            cross_df = pl.DataFrame({
                self.col: pl.Series(self.values, dtype=enum_dtype)
            })
        elif self.dtype == "categorical":
            # Use categorical type
            cross_df = pl.DataFrame({
                self.col: pl.Series(self.values, dtype=pl.Categorical)
            })
        # Auto-detect: use categorical for strings, otherwise infer
        elif all(isinstance(v, str) for v in self.values):
            cross_df = pl.DataFrame({
                self.col: pl.Series(self.values, dtype=pl.Categorical)
            })
        else:
            cross_df = pl.DataFrame({self.col: self.values})

        return df.join(cross_df, how="cross")


class ExpandByStep(DataFrameOperationStep):
    """Duplicate rows by a factor."""

    def __init__(self, factor: int, requires: set[str] | None = None, **kwargs):
        super().__init__(requires=requires, emoji="🔁", **kwargs)

        self.factor = factor

        if factor < 1:
            msg = "ExpandBy factor must be >= 1"
            raise ValueError(msg)

    @property
    def operation_type(self) -> Literal["multiply_rows"]:
        return "multiply_rows"

    def _compute_provides(self) -> set[str]:
        """Expand doesn't add columns."""
        return set()

    def _transform_impl(self, df: pl.DataFrame) -> pl.DataFrame:
        """Duplicate each row factor times."""
        return pl.concat([df] * self.factor, how="vertical_relaxed")

    def __repr__(self) -> str:
        return f"ExpandByStep(×{self.factor})"  # noqa: RUF001
