"""
Steps that interact with external services or use arbitrary functions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

import polars as pl
from dotenv import load_dotenv

from ..base import DataFrameOperationStep, RowIndependentStep
from ..mixins import ErrorRecoveryMixin, TemplatingMixin
from .fal_extractors import get_model_type
from .fal_utils import (
    compile_templates,
    extract_template_variables,
    get_default_extractor,
    render_parameters,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

# Import fal_client for media generation
try:
    import fal_client

    FAL_AVAILABLE = True
except ImportError:
    FAL_AVAILABLE = False


class FalMediaGenerateStep(RowIndependentStep, TemplatingMixin, ErrorRecoveryMixin):
    """Generate images, videos, or audio using fal.ai models with flexible parameter templating."""

    def __init__(
        self,
        col: str,
        model: str = "fal-ai/flux-pro/kontext",
        parameters: dict[str, Any] | None = None,
        output_extractor: Callable[[dict[str, Any]], str] | None = None,
        requires: set[str] | None = None,
        **kwargs,
    ):
        # Set attributes first so _auto_detect_requires_ can access them
        self.model = model
        self.parameters = parameters or {}
        self.output_extractor = output_extractor

        # Initialize mixins
        TemplatingMixin.__init__(self)
        ErrorRecoveryMixin.__init__(
            self, continue_on_error=kwargs.get("continue_on_error", True)
        )

        super().__init__(
            col=col, requires=requires, emoji=self._get_model_emoji(model), **kwargs
        )

        # Import fal utilities

        # Set up output extractor (either custom or default based on model)
        self._extractor = self.output_extractor or get_default_extractor(self.model)

        # Pre-compile templates recursively
        self._compiled_templates = compile_templates(self.parameters)

    @property
    def operation_type(self) -> Literal["add_column"]:
        return "add_column"

    def _get_model_emoji(self, model: str) -> str:
        """Get appropriate emoji for model type using proper model detection."""
        model_type = get_model_type(model)

        if model_type == "video":
            return "🎬"
        if model_type == "audio":
            return "🎵"
        if model_type == "image":
            return "🎨"
        return "🤖"

    @override
    def _auto_detect_requires_(self) -> set[str]:
        """Extract template variables from parameters."""
        return extract_template_variables(self.parameters)

    def _render_parameters(self, row_data: dict[str, Any]) -> dict[str, Any]:
        """Render all parameters with Jinja templating recursively."""
        return render_parameters(self._compiled_templates, row_data)

    def _generate_media_sync(self, parameters: dict[str, Any]) -> dict[str, Any]:
        """Generate media using fal.ai sync API."""
        if not FAL_AVAILABLE:
            msg = "fal-client is required for FAL media generation"
            raise ImportError(msg)
        return fal_client.run(self.model, arguments=parameters)

    def _extract_media_url(self, result: dict[str, Any]) -> str:
        """Extract media URL from API result using the configured extractor function."""
        return self._extractor(result)

    def transform_row(self, row: dict[str, Any]) -> dict[str, Any]:
        """Transform a single row to generate media."""
        load_dotenv()

        # Render parameters with Jinja
        rendered_params = self._render_parameters(row)

        # Generate media
        result = self._generate_media_sync(rendered_params)

        # Extract media URL from result
        media_url = self._extract_media_url(result)

        # Update row data
        updated_row = row.copy()
        updated_row[self.col] = media_url
        return updated_row


class MapGenerateStep(DataFrameOperationStep):
    """Generate single column with arbitrary function."""

    def __init__(
        self,
        col: str,
        fn: Callable[[pl.DataFrame], pl.Series | list],
        requires: set[str] | None = None,
        **kwargs,
    ):
        super().__init__(col=col, requires=requires, emoji="📈", **kwargs)

        self.fn = fn

    @property
    def operation_type(self) -> Literal["add_column"]:
        return "add_column"

    def _transform_impl(self, df: pl.DataFrame) -> pl.DataFrame:
        """Apply function to generate new column."""
        result = self.fn(df)

        # Convert result to Series if needed
        if isinstance(result, pl.Series):
            series = result
        elif isinstance(result, list):
            series = pl.Series(self.col, result)
        elif hasattr(result, "to_list"):
            # Handle Polars expressions by converting to list first
            series = pl.Series(self.col, result.to_list())
        elif isinstance(result, pl.Expr):
            # Handle Polars expressions directly
            return df.with_columns(result.alias(self.col))
        else:
            # Handle scalar values by broadcasting
            series = pl.Series(self.col, [result] * len(df))

        return df.with_columns(series.alias(self.col))


class RowMapStep(RowIndependentStep, ErrorRecoveryMixin):
    """Generate single column by applying function to each row independently."""

    def __init__(
        self,
        col: str,
        fn: Callable[[dict[str, Any]], Any],
        requires: set[str] | None = None,
        **kwargs,
    ):
        # Initialize mixins
        ErrorRecoveryMixin.__init__(
            self, continue_on_error=kwargs.get("continue_on_error", True)
        )

        super().__init__(col=col, requires=requires, emoji="🔄", **kwargs)
        self.fn = fn

    @property
    def operation_type(self) -> Literal["add_column"]:
        return "add_column"

    def transform_row(self, row: dict[str, Any]) -> dict[str, Any]:
        """Transform a single row using the provided function."""
        result = row.copy()
        result[self.col] = self.fn(row)
        return result


class MapGenerateMultiStep(DataFrameOperationStep):
    """Generate multiple columns with arbitrary function."""

    def __init__(
        self,
        cols: list[str],
        fn: Callable[[pl.DataFrame], dict[str, Any]],
        requires: set[str] | None = None,
        **kwargs,
    ):
        # Set cols first so _compute_provides can access it
        self.cols = cols
        self.fn = fn

        super().__init__(requires=requires, emoji="📈", **kwargs)

    @property
    def operation_type(self) -> Literal["add_column"]:
        return "add_column"

    def _compute_provides(self) -> set[str]:
        """Provides all specified columns."""
        return set(self.cols)

    def _transform_impl(self, df: pl.DataFrame) -> pl.DataFrame:
        """Apply function to generate multiple columns."""
        result_dict = self.fn(df)

        # Add each column
        result_df = df
        for col_name in self.cols:
            if col_name in result_dict:
                value = result_dict[col_name]
                if isinstance(value, pl.Series):
                    result_df = result_df.with_columns(value.alias(col_name))
                else:
                    # Handle scalar values by broadcasting
                    result_df = result_df.with_columns(
                        pl.Series(col_name, [value] * len(df))
                    )

        return result_df
