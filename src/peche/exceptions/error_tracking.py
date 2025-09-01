"""
Error tracking and summary for row-level errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RowError:
    """Information about a row-level error during processing."""

    row_index: int
    row_data: dict[str, Any]
    step_name: str
    step_index: int
    error_type: str
    error_message: str
    original_error: Exception


class ErrorSummary:
    """Summary of all row-level errors that occurred during pipeline processing."""

    def __init__(self):
        self.errors: list[RowError] = []

    def add_error(self, error: RowError):
        """Add a row error to the summary."""
        self.errors.append(error)

    def get_errors_by_step(self, step_name: str) -> list[RowError]:
        """Get all errors for a specific step."""
        return [error for error in self.errors if error.step_name == step_name]

    def get_failed_row_indices(self) -> list[int]:
        """Get list of all row indices that had errors."""
        return list({error.row_index for error in self.errors})

    def __len__(self) -> int:
        return len(self.errors)

    def __bool__(self) -> bool:
        return len(self.errors) > 0
