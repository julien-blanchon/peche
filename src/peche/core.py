"""
Core utilities for Peche pipeline.
"""

from __future__ import annotations

from typing import Any

import polars as pl


def seed(n: int = 1000, seed: int = 42) -> pl.DataFrame:
    """Create a seeded DataFrame."""
    # Create base DataFrame with id column
    df = pl.DataFrame({"id": range(1, n + 1)})

    return df


def append_row(df: pl.DataFrame, row_data: dict[str, Any]) -> pl.DataFrame:
    """Append a summary row to the DataFrame."""
    # Create single-row DataFrame from row_data
    new_row_df = pl.DataFrame([row_data])

    # Use diagonal concatenation to handle mismatched columns
    return pl.concat([df, new_row_df], how="diagonal")
