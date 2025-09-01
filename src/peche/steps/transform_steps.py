"""
Basic transformation steps.
"""

from __future__ import annotations

import hashlib
from typing import Any, Literal, override

import numpy as np
import polars as pl

from ..base import DataFrameOperationStep, RowIndependentStep
from ..mixins import ErrorRecoveryMixin, TemplatingMixin


class TemplateStep(RowIndependentStep, TemplatingMixin, ErrorRecoveryMixin):
    """Add column using Jinja template."""

    def __init__(
        self, col: str, template: str, requires: set[str] | None = None, **kwargs
    ):
        # Set template first so _auto_detect_requires_ can access it
        self.template = template

        # Initialize mixins
        TemplatingMixin.__init__(self)
        ErrorRecoveryMixin.__init__(self)

        super().__init__(col=col, requires=requires, emoji="📨", **kwargs)

    @property
    def operation_type(self) -> Literal["add_column"]:
        return "add_column"

    @override
    def _auto_detect_requires_(self) -> set[str]:
        """Extract variables from Jinja template."""
        return self.extract_template_vars(self.template)

    def transform_row(self, row: dict[str, Any]) -> dict[str, Any]:
        """Transform a single row with template rendering."""
        value = self.render_template(self.template, row)
        result = row.copy()
        result[self.col] = value
        return result


class SampleCategoryStep(RowIndependentStep, ErrorRecoveryMixin):
    """Sample from values using specified dtype."""

    def __init__(
        self,
        col: str,
        values: list[Any],
        weights: list[float] | None = None,
        requires: set[str] | None = None,
        dtype: Literal["auto", "categorical", "enum"] = "auto",
        **kwargs,
    ):
        ErrorRecoveryMixin.__init__(self)

        super().__init__(col=col, requires=requires, emoji="🎲", **kwargs)

        self.values = values
        self.weights = weights
        self.dtype = dtype

        # Validate parameters
        if not values:
            msg = "SampleCategory values cannot be empty"
            raise ValueError(msg)
        if dtype == "enum" and not all(isinstance(v, str) for v in values):
            msg = "SampleCategory with enum dtype only supports string values"
            raise ValueError(msg)

    @property
    def operation_type(self) -> Literal["add_column"]:
        return "add_column"

    def _seed_for(self, pipeline_seed: int, row_id: int) -> np.random.Generator:
        """Create deterministic RNG seed for this column."""
        h = hashlib.sha256(f"{pipeline_seed}:{self.col}:{row_id}".encode()).digest()
        seed = int.from_bytes(h[:8], "little", signed=False)
        return np.random.default_rng(seed)

    def transform_row(self, row: dict[str, Any]) -> dict[str, Any]:
        """Transform a single row with sampling."""
        # Use row id for deterministic sampling
        row_id = row.get("id", 0)
        # Use a fixed seed for now - deterministic behavior will work within same pipeline
        pipeline_seed = 42  # TODO: Pass from pipeline context
        rng = self._seed_for(pipeline_seed, row_id)

        if self.weights:
            p = np.array(self.weights, dtype=float)
            p = p / p.sum()
            idx = rng.choice(len(self.values), p=p)
        else:
            idx = rng.integers(0, len(self.values))

        result = row.copy()
        result[self.col] = self.values[idx]
        return result

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Override to handle dtype conversion after row processing."""
        # First process all rows using the parent implementation
        result_df = super().transform(df)

        # Then apply dtype conversion if needed
        if self.col in result_df.columns:
            if self.dtype == "enum":
                # Convert to enum type
                enum_dtype = pl.Enum(self.values)
                result_df = result_df.with_columns(pl.col(self.col).cast(enum_dtype))
            elif self.dtype == "categorical":
                # Convert to categorical type
                result_df = result_df.with_columns(
                    pl.col(self.col).cast(pl.Categorical)
                )
            elif self.dtype == "auto" and all(isinstance(v, str) for v in self.values):
                # Auto-detect: use categorical for strings
                result_df = result_df.with_columns(
                    pl.col(self.col).cast(pl.Categorical)
                )

        return result_df


class AddExprStep(DataFrameOperationStep):
    """Add column using Polars expression - properly vectorized."""

    def __init__(
        self,
        col: str,
        expr: pl.Expr,
        requires: set[str] | None = None,
        dtype: pl.DataType = None,
        **kwargs,
    ):
        super().__init__(col=col, requires=requires, emoji="🧩", **kwargs)

        self.expr = expr
        self.dtype = dtype

    @property
    def operation_type(self) -> Literal["add_column"]:
        return "add_column"

    def _transform_impl(self, df: pl.DataFrame) -> pl.DataFrame:
        """Transform DataFrame using Polars expression."""
        if self.dtype:
            return df.with_columns(self.expr.cast(self.dtype).alias(self.col))
        return df.with_columns(self.expr.alias(self.col))
