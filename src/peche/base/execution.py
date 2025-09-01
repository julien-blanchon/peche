"""
Execution patterns for different types of steps.
"""

from __future__ import annotations

from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import StrEnum
from typing import Any

import polars as pl

from .step import Step


class ExecutionPattern(StrEnum):
    """How a step should be executed."""

    ROW_INDEPENDENT = (
        "row_independent"  # Can process rows independently (parallelizable)
    )
    DATAFRAME_OPERATION = "dataframe_operation"  # Needs whole DataFrame (vectorized)


class RowIndependentStep(Step):
    """Base for steps that process rows independently (parallelizable)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._max_workers = 1  # Default: no parallelization

    def parallel(self, max_workers: int) -> "RowIndependentStep":
        """Enable parallelization with specified worker count."""
        if max_workers < 1:
            msg = "max_workers must be >= 1"
            raise ValueError(msg)
        self._max_workers = max_workers
        return self

    @property
    def is_parallel(self) -> bool:
        return self._max_workers > 1

    @property
    def execution_pattern(self) -> ExecutionPattern:
        return ExecutionPattern.ROW_INDEPENDENT

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Transform DataFrame using row-by-row processing with ThreadPoolExecutor."""
        from ..progress import get_progress_tracker

        rows = df.to_dicts()
        results = [None] * len(rows)
        total_rows = len(rows)

        # Get progress tracker
        progress_tracker = get_progress_tracker()

        with progress_tracker.step_context(self, total_rows) as step_context:
            # Use ThreadPoolExecutor with max_workers (1 for sequential, >1 for parallel)
            with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
                # Submit all tasks
                future_to_idx = {
                    executor.submit(self.transform_row, row): i
                    for i, row in enumerate(rows)
                }

                completed_count = 0
                # Collect results
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    row = rows[idx]

                    try:
                        results[idx] = future.result()
                    except (
                        ValueError,
                        KeyError,
                        TypeError,
                        pl.PolarsError,
                        ImportError,
                        RuntimeError,
                    ) as e:
                        if self.continue_on_error:
                            # Handle error gracefully
                            failed_row = row.copy()
                            for col in self.provides:
                                failed_row[col] = None
                            results[idx] = failed_row
                        else:
                            raise

                    # Update progress
                    completed_count += 1
                    step_context.update(completed_count)

        return pl.DataFrame(results)

    @abstractmethod
    def transform_row(self, row: dict[str, Any]) -> dict[str, Any]:
        """Transform a single row - pure function."""
        ...


class DataFrameOperationStep(Step):
    """Base for steps that need the whole DataFrame (vectorized)."""

    @property
    def execution_pattern(self) -> ExecutionPattern:
        return ExecutionPattern.DATAFRAME_OPERATION

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Transform DataFrame with progress tracking for vectorized operations."""
        from ..progress import get_progress_tracker

        progress_tracker = get_progress_tracker()

        with progress_tracker.step_context(self, None) as step_context:
            # Call the actual transform implementation
            result = self._transform_impl(df)
            step_context.complete()
            return result

    @abstractmethod
    def _transform_impl(self, df: pl.DataFrame) -> pl.DataFrame:
        """Actual transform implementation - override this in subclasses."""
        ...
