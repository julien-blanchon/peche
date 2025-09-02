"""
Execution patterns for different types of steps.
"""

from __future__ import annotations

from abc import abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from enum import StrEnum
from typing import Any

import polars as pl
from rich.console import Console
from rich.panel import Panel
from rich.pretty import Pretty

from ..progress import get_progress_tracker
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
        rows = df.to_dicts()
        results = [None] * len(rows)
        total_rows = len(rows)

        # Get progress tracker
        progress_tracker = get_progress_tracker()

        with (
            progress_tracker.step_context(self, total_rows) as step_context,
            ThreadPoolExecutor(max_workers=self._max_workers) as executor,
        ):
            # Submit all tasks
            future_to_idx = {
                executor.submit(self.transform_row, row): i
                for i, row in enumerate(rows)
            }

            # Collect results
            for completed_count, future in enumerate(as_completed(future_to_idx), 1):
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
                step_context.update(completed_count)

        return pl.DataFrame(results)

    def peek(
        self,
        data: pl.DataFrame | dict[str, Any] | list[dict[str, Any]],
        return_new_only: bool = False,
        print_results: bool = False,
        only_print_new: bool = False,
    ) -> pl.DataFrame | dict[str, Any] | list[dict[str, Any]]:
        """
        Quick test without progress tracking or parallelization for experimentation.

        Args:
            data: Input data - DataFrame, single row dict, or list of row dicts
            return_new_only: If True, return only the new columns added by this step
            print_results: If True, print the results with rich formatting
            only_print_new: If True, print only new columns (independent of return_new_only)

        Returns:
            Transformed data in the same format as input, optionally filtered to new columns only

        """
        # Handle single row dict directly
        if isinstance(data, dict):
            try:
                result_row = self.transform_row(data)

                # Print results if requested
                if print_results:
                    self._print_row_peek_result(result_row, only_print_new)

                # Prepare return data
                if return_new_only and self.provides:
                    return {
                        col: result_row[col]
                        for col in sorted(self.provides)
                        if col in result_row
                    }
                return result_row
            except Exception as e:
                if self.continue_on_error:
                    result_row = data.copy()
                    for col in self.provides:
                        print(e)
                        result_row[col] = None
                    if return_new_only and self.provides:
                        return {col: result_row[col] for col in sorted(self.provides)}
                    return result_row
                raise

        # Handle list of dicts
        if isinstance(data, list):
            results = []
            for row in data:
                try:
                    result_row = self.transform_row(row)
                    results.append(result_row)
                except Exception as e:
                    if self.continue_on_error:
                        result_row = row.copy()
                        for col in self.provides:
                            print(e)
                            result_row[col] = None
                        results.append(result_row)
                    else:
                        raise

            # Print results if requested
            if print_results:
                self._print_list_peek_result(results, only_print_new)

            # Prepare return data
            if return_new_only and self.provides:
                return [
                    {
                        col: result_row[col]
                        for col in sorted(self.provides)
                        if col in result_row
                    }
                    for result_row in results
                ]
            return results

        # Handle DataFrame - use parent implementation
        result = super().peek(data, return_new_only, print_results, only_print_new)
        return result

    def _print_row_peek_result(
        self,
        result_row: dict[str, Any],
        only_print_new: bool,
    ) -> None:
        """Print single row peek result with rich formatting."""
        console = Console()

        # Create title
        step_name = f"{self.emoji} {self.__class__.__name__}"
        title = step_name if only_print_new else f"{step_name}"

        # Prepare display data
        if only_print_new and self.provides:
            display_data = {
                col: result_row[col]
                for col in sorted(self.provides)
                if col in result_row
            }
        else:
            display_data = result_row

        # Show provides info
        provides_str = (
            f"Provides: {sorted(self.provides)}" if self.provides else "Provides: none"
        )

        # Create panel
        panel = Panel(
            Pretty(display_data),
            title=title,
            subtitle=provides_str,
            border_style="cyan",
            expand=False,
        )

        console.print(panel)

    def _print_list_peek_result(
        self,
        results: list[dict[str, Any]],
        only_print_new: bool,
    ) -> None:
        """Print list peek result with rich formatting."""
        console = Console()

        # Create title
        step_name = f"{self.emoji} {self.__class__.__name__}"
        title = step_name if only_print_new else f"{step_name} ({len(results)} Rows)"

        # Prepare display data
        if only_print_new and self.provides:
            display_data = [
                {
                    col: result_row[col]
                    for col in sorted(self.provides)
                    if col in result_row
                }
                for result_row in results
            ]
        else:
            display_data = results

        # Show provides info
        provides_str = (
            f"Provides: {sorted(self.provides)}" if self.provides else "Provides: none"
        )

        # Create panel
        panel = Panel(
            Pretty(display_data),
            title=title,
            subtitle=provides_str,
            border_style="cyan",
            expand=False,
        )

        console.print(panel)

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
        progress_tracker = get_progress_tracker()

        with progress_tracker.step_context(self, None) as step_context:
            # Call the actual transform implementation
            result = self._transform_impl(df)
            step_context.complete()
            return result

    def peek(
        self,
        data: pl.DataFrame | dict[str, Any] | list[dict[str, Any]],
        return_new_only: bool = False,
        print_results: bool = False,
        only_print_new: bool = False,
    ) -> pl.DataFrame | dict[str, Any] | list[dict[str, Any]]:
        """
        Quick test without progress tracking for experimentation.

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

        # Transform without progress tracking
        result_df = self._transform_impl(input_df)

        # Print results if requested
        if print_results:
            self._print_peek_result(data, result_df, only_print_new)

        # Filter to new columns if requested
        if return_new_only and self.provides:
            result_df = result_df.select(sorted(self.provides))

        # Convert back to original format
        if isinstance(data, dict):
            return result_df.to_dicts()[0]
        if isinstance(data, list):
            return result_df.to_dicts()
        return result_df

    @abstractmethod
    def _transform_impl(self, df: pl.DataFrame) -> pl.DataFrame:
        """Actual transform implementation - override this in subclasses."""
        ...
