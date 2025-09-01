"""
Step-level execution errors.
"""

from __future__ import annotations

from typing import Any

from .base import ErrorContext, PecheError


class StepExecutionError(PecheError):
    """Error during step execution (most common case)."""


class TemplateError(StepExecutionError):
    """Error in template rendering with variable context."""

    def __init__(
        self,
        message: str,
        context: ErrorContext,
        template_content: str,
        original_error: Exception,
    ):
        self.template_content = template_content

        # Add template-specific info
        if context.additional_info is None:
            context.additional_info = {}
        context.additional_info["template"] = template_content[:100] + (
            "..." if len(template_content) > 100 else ""
        )

        super().__init__(message, context, original_error)


class LLMError(StepExecutionError):
    """Error in LLM processing with prompt and model context."""

    def __init__(
        self,
        message: str,
        context: ErrorContext,
        prompt: str,
        model_name: str,
        original_error: Exception,
    ):
        self.prompt = prompt
        self.model_name = model_name

        # Add LLM-specific info
        if context.additional_info is None:
            context.additional_info = {}
        context.additional_info["model"] = model_name
        context.additional_info["prompt_preview"] = prompt[:150] + (
            "..." if len(prompt) > 150 else ""
        )

        super().__init__(message, context, original_error)


class ValidationError(StepExecutionError):
    """Error in data validation with schema context."""

    def __init__(
        self,
        message: str,
        context: ErrorContext,
        validation_rules: dict[str, Any] | None = None,
        original_error: Exception | None = None,
    ):
        self.validation_rules = validation_rules

        # Add validation-specific info
        if context.additional_info is None:
            context.additional_info = {}
        if validation_rules:
            context.additional_info["validation_rules"] = str(validation_rules)

        super().__init__(message, context, original_error)
