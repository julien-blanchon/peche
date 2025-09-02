"""
LLM-powered steps using the new architecture.
"""

from __future__ import annotations

from typing import Any, Literal, override

from pydantic import BaseModel

from ..base import RowIndependentStep
from ..mixins import ErrorRecoveryMixin, LLMClientMixin, TemplatingMixin


class LLMJsonStep(
    RowIndependentStep, LLMClientMixin, TemplatingMixin, ErrorRecoveryMixin
):
    """Generate structured JSON using LLM with Pydantic validation."""

    def __init__(
        self,
        col: str,
        prompt_template: str,
        response_model: type[BaseModel],
        requires: set[str] | None = None,
        temperature: float = 0.2,
        flatten: bool = False,
        image_columns: list[str] | None = None,
        **kwargs,
    ):
        # Set attributes first so _auto_detect_requires_ and _compute_provides can access them
        self.prompt_template = prompt_template
        self.response_model = response_model
        self.temperature = temperature
        self.flatten = flatten
        self.image_columns = image_columns or []

        # Initialize mixins
        LLMClientMixin.__init__(self)
        TemplatingMixin.__init__(self)
        ErrorRecoveryMixin.__init__(
            self, continue_on_error=kwargs.get("continue_on_error", True)
        )

        super().__init__(col=col, requires=requires, emoji="🤖", **kwargs)

        # Add image columns to requires
        self.requires.update(set(self.image_columns))

    @property
    def operation_type(self) -> Literal["add_column"]:
        return "add_column"

    def _compute_provides(self) -> set[str]:
        """Compute provides based on flatten setting."""
        if self.flatten:
            return self._get_flattened_columns(self.col, self.response_model)
        return {self.col}

    def _get_flattened_columns(self, base_col: str, model: type[BaseModel]) -> set[str]:
        """Get flattened column names from Pydantic model schema."""
        columns = set()

        def _flatten_fields(fields: dict[str, Any], prefix: str = ""):
            for field_name, field_info in fields.items():
                current_path = f"{prefix}_{field_name}" if prefix else field_name

                if hasattr(field_info, "annotation"):
                    field_type = field_info.annotation

                    # Handle nested BaseModel
                    if isinstance(field_type, type) and issubclass(
                        field_type, BaseModel
                    ):
                        _flatten_fields(field_type.model_fields, current_path)
                    else:
                        columns.add(f"{base_col}_{current_path}")
                else:
                    columns.add(f"{base_col}_{current_path}")

        _flatten_fields(model.model_fields)
        return columns

    @override
    def _auto_detect_requires_(self) -> set[str]:
        """Extract variables from Jinja template."""
        return self.extract_template_vars(self.prompt_template)

    def _create_multimodal_content(
        self, prompt: str, row: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Create multimodal content with text and images."""
        content = [{"type": "text", "text": prompt}]

        # Add images if specified
        for img_col in self.image_columns:
            if row.get(img_col):
                img_url = row[img_col]
                if not (img_url.startswith(("http://", "https://"))):
                    msg = (
                        f"Image URL must start with http:// or https://, got: {img_url}"
                    )
                    raise ValueError(msg)
                content.append({"type": "image_url", "image_url": {"url": img_url}})

        return content

    def _flatten_dict(self, data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
        """Flatten a nested dictionary."""
        result = {}
        for key, value in data.items():
            new_key = f"{prefix}_{key}" if prefix else key
            if isinstance(value, dict):
                result.update(self._flatten_dict(value, new_key))
            else:
                result[new_key] = value
        return result

    def transform_row(self, row: dict[str, Any]) -> dict[str, Any]:
        """Transform a single row using LLM."""
        # Create prompt and content
        prompt = self.render_template(self.prompt_template, row)
        content = self._create_multimodal_content(prompt, row)

        # Process with LLM
        client = self.get_llm_client()
        has_images = any(item["type"] == "image_url" for item in content)
        model_name = "gpt-4o" if has_images else "gpt-4o-mini"

        response = client.chat.completions.create(
            model=model_name,
            response_model=self.response_model,
            messages=[{"role": "user", "content": content}],
            temperature=self.temperature,
        )

        result_data = response.model_dump()

        # Update row data
        result = row.copy()
        if self.flatten:
            result.update(self._flatten_dict(result_data, self.col))
        else:
            result[self.col] = result_data

        return result


class TextResponse(BaseModel):
    """Simple wrapper for text responses to work with instructor."""

    text: str


class LLMTextStep(
    RowIndependentStep, LLMClientMixin, TemplatingMixin, ErrorRecoveryMixin
):
    """Generate text using LLM with instructor."""

    def __init__(
        self,
        col: str,
        prompt_template: str,
        requires: set[str] | None = None,
        temperature: float = 0.7,
        image_columns: list[str] | None = None,
        **kwargs,
    ):
        # Set attributes first so _auto_detect_requires_ can access them
        self.prompt_template = prompt_template
        self.temperature = temperature
        self.image_columns = image_columns or []

        # Initialize mixins
        LLMClientMixin.__init__(self)
        TemplatingMixin.__init__(self)
        ErrorRecoveryMixin.__init__(
            self, continue_on_error=kwargs.get("continue_on_error", True)
        )

        super().__init__(col=col, requires=requires, emoji="✍️", **kwargs)

        # Add image columns to requires
        self.requires.update(set(self.image_columns))

    @property
    def operation_type(self) -> Literal["add_column"]:
        return "add_column"

    @override
    def _auto_detect_requires_(self) -> set[str]:
        """Extract variables from Jinja template."""
        return self.extract_template_vars(self.prompt_template)

    def _create_multimodal_content(
        self, prompt: str, row: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Create multimodal content with text and images."""
        content = [{"type": "text", "text": prompt}]

        # Add images if specified
        for img_col in self.image_columns:
            if row.get(img_col):
                img_url = row[img_col]
                if not (img_url.startswith(("http://", "https://"))):
                    msg = (
                        f"Image URL must start with http:// or https://, got: {img_url}"
                    )
                    raise ValueError(msg)
                content.append({"type": "image_url", "image_url": {"url": img_url}})

        return content

    def transform_row(self, row: dict[str, Any]) -> dict[str, Any]:
        """Transform a single row using LLM."""
        # Create prompt and content
        prompt = self.render_template(self.prompt_template, row)
        content = self._create_multimodal_content(prompt, row)

        # Process with LLM
        client = self.get_llm_client()
        has_images = any(item["type"] == "image_url" for item in content)
        model_name = "gpt-4o" if has_images else "gpt-4o-mini"

        response = client.chat.completions.create(
            model=model_name,
            response_model=TextResponse,
            messages=[{"role": "user", "content": content}],
            temperature=self.temperature,
        )

        # Extract text from response
        text_result = response.text

        # Update row data
        result = row.copy()
        result[self.col] = text_result

        return result
