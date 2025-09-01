"""
Composite steps that combine multiple operations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import polars as pl

from ..base import DataFrameOperationStep
from .llm_steps import LLMJsonStep

if TYPE_CHECKING:
    from typing import Literal

    from pydantic import BaseModel


class JudgeFilterStep(DataFrameOperationStep):
    """Composite step: LLM judgment + filtering by score threshold."""

    def __init__(
        self,
        out_col: str,
        prompt_template: str,
        judge_model: type[BaseModel],
        threshold: float = 0.5,
        requires: set[str] | None = None,
        temperature: float = 0.0,
        flatten: bool = False,
        **kwargs,
    ):
        # Set attributes first
        self.out_col = out_col
        self.prompt_template = prompt_template
        self.judge_model = judge_model
        self.threshold = threshold
        self.temperature = temperature
        self.flatten = flatten

        # Create internal LLM step first so _compute_provides can access it
        self.llm_step = LLMJsonStep(
            col=out_col,
            prompt_template=prompt_template,
            response_model=judge_model,
            requires=requires,
            temperature=temperature,
            flatten=flatten,
            **kwargs,
        )

        super().__init__(requires=requires, emoji="🧪", **kwargs)

        # Validate threshold
        if not 0 <= threshold <= 10:
            msg = f"threshold should be between 0 and 10, got {threshold}"
            raise ValueError(msg)

    @property
    def operation_type(self) -> Literal["filter_rows"]:
        return "filter_rows"

    def _compute_provides(self) -> set[str]:
        """Provides the judgment columns (but filters rows)."""
        return self.llm_step.provides

    @override
    def _auto_detect_requires_(self) -> set[str]:
        """Auto-detect requirements from LLM step."""
        return self.llm_step._auto_detect_requires_()

    def _transform_impl(self, df: pl.DataFrame) -> pl.DataFrame:
        """Generate judge scores and filter by threshold."""
        # First, generate judge scores using LLM
        df_with_scores = self.llm_step.transform(df)

        # Filter based on whether data is flattened or not
        if self.flatten:
            # Look for flattened score column
            score_col = f"{self.out_col}_score"
            return df_with_scores.filter(pl.col(score_col) >= self.threshold)
        # Filter using struct field access
        return df_with_scores.filter(
            pl.col(self.out_col).struct.field("score") >= self.threshold
        )

    def parallel(self, max_workers: int) -> "JudgeFilterStep":
        """Enable parallelization for the LLM part."""
        self.llm_step.parallel(max_workers)
        return self

    def __repr__(self) -> str:
        preview = (
            self.prompt_template[:30] + "..."
            if len(self.prompt_template) > 30
            else self.prompt_template
        )
        return (
            f"JudgeFilterStep({self.out_col}='{preview}', threshold={self.threshold})"
        )
