"""
Exception hierarchy for Peche pipeline.
"""

from .base import ErrorContext, PecheError, create_error_context
from .error_tracking import ErrorSummary, RowError
from .pipeline_errors import ConfigurationError, DependencyError
from .step_errors import LLMError, StepExecutionError, TemplateError, ValidationError

__all__ = [
    "ConfigurationError",
    "DependencyError",
    "ErrorContext",
    "ErrorSummary",
    "LLMError",
    "PecheError",
    "RowError",
    "StepExecutionError",
    "TemplateError",
    "ValidationError",
    "create_error_context",
]
