"""
Error recovery capability mixin.
"""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class HasErrorRecovery(Protocol):
    """Capability for graceful error handling."""

    def handle_error(self, error: Exception, context: Any) -> Any: ...
    def should_continue_on_error(self) -> bool: ...


class ErrorRecoveryMixin:
    """Concrete implementation of error recovery capability."""

    def __init__(self, *args, continue_on_error: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.continue_on_error = continue_on_error

    def handle_error(self, error: Exception, context: dict[str, Any]) -> dict[str, Any]:  # noqa: ARG002
        """Handle error by setting provided columns to None."""
        result = context.copy()
        for col in getattr(self, "provides", set()):
            result[col] = None
        return result

    def should_continue_on_error(self) -> bool:
        """Whether to continue processing on error."""
        return self.continue_on_error
