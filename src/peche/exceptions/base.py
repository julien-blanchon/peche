"""
Base exception classes and error context.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ErrorContext:
    """Rich context information for debugging and resume."""

    step_name: str
    step_index: int
    row_index: int | None = None
    row_data: dict[str, Any] | None = None
    available_columns: list[str] | None = None
    expected_columns: list[str] | None = None
    partial_results: Any | None = None
    additional_info: dict[str, Any] | None = None


class PecheError(Exception):
    """Base exception for all Peche pipeline errors."""

    def __init__(
        self,
        message: str,
        context: ErrorContext,
        original_error: Exception | None = None,
    ):
        self.message = message
        self.context = context
        self.original_error = original_error

        # Create detailed error message
        detailed_message = self._build_detailed_message()
        super().__init__(detailed_message)

    def _build_detailed_message(self) -> str:
        """Build a comprehensive error message with all context."""
        lines = [f"❌ {self.context.step_name} Error: {self.message}"]

        if self.context.step_index is not None:
            lines.append(f"   📍 Step: {self.context.step_index + 1}")

        if self.context.row_index is not None:
            lines.append(f"   📄 Row: {self.context.row_index + 1}")

        if self.context.row_data:
            # Truncate row data if too long
            row_str = str(self.context.row_data)
            if len(row_str) > 200:
                row_str = row_str[:200] + "..."
            lines.append(f"   📊 Data: {row_str}")

        if self.context.available_columns:
            lines.append(f"   ✅ Available: {sorted(self.context.available_columns)}")

        if self.context.expected_columns:
            lines.append(f"   ❓ Expected: {sorted(self.context.expected_columns)}")

        if self.context.additional_info:
            for key, value in self.context.additional_info.items():
                lines.append(f"     {key}: {value}")

        if self.original_error:
            lines.append(
                f"   🔍 Root cause: {type(self.original_error).__name__}: {self.original_error}"
            )

        return "\n".join(lines)

    @property
    def is_resumable(self) -> bool:
        """Whether this error allows pipeline resume."""
        return True  # Most errors are resumable by default

    @property
    def resume_info(self) -> dict[str, Any]:
        """Information needed for pipeline resume."""
        return {
            "step_index": self.context.step_index,
            "step_name": self.context.step_name,
            "error_type": type(self).__name__,
            "message": self.message,
            "resumable": self.is_resumable,
        }


# Convenience functions for creating exceptions with context
def create_error_context(
    step_name: str,
    step_index: int,
    row_index: int | None = None,
    row_data: dict[str, Any] | None = None,
    available_columns: list[str] | None = None,
    expected_columns: list[str] | None = None,
    **kwargs,
) -> ErrorContext:
    """Create error context with common parameters."""
    return ErrorContext(
        step_name=step_name,
        step_index=step_index,
        row_index=row_index,
        row_data=row_data,
        available_columns=available_columns,
        expected_columns=expected_columns,
        additional_info=kwargs or None,
    )
