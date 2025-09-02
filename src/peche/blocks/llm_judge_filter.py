"""
LLM Judge Filter Block - Combines LLM judgment with filtering based on score.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..block import Block
from ..steps import LLMJsonStep
from ..steps.filter_steps import FilterWhereStep

if TYPE_CHECKING:
    from pydantic import BaseModel


def llm_judge_filter(
    judge_col: str,
    prompt_template: str,
    judge_model: type[BaseModel],
    threshold: float = 0.5,
    threshold_field: str = "score",
    description: str | None = None,
    requires: set[str] | None = None,
    temperature: float = 0.0,
    flatten: bool = True,
    **llm_kwargs: Any,
) -> Block:
    """
    Create a block that judges content with an LLM and filters based on the score.

    Args:
        judge_col: Column name for the judgment result
        prompt_template: Jinja template for the LLM prompt
        judge_model: Pydantic model for structured LLM response
        threshold: Minimum score to pass the filter
        threshold_field: Field name in the judge_model containing the score
        description: Optional description for the block
        requires: Required columns for the prompt template
        temperature: LLM temperature setting
        flatten: Whether to flatten the structured response
        **llm_kwargs: Additional arguments for the LLM step

    Returns:
        Block containing LLM judgment and filtering steps

    Example:
        ```python
        class QualityJudgment(BaseModel):
            score: float = Field(description="Quality score 0-10")
            reason: str = Field(description="Reasoning for the score")

        block = llm_judge_filter(
            judge_col="quality",
            prompt_template="Rate this content: {{content}}",
            judge_model=QualityJudgment,
            threshold=5.0,
            requires={"content"}
        )
        ```

    """
    # Create LLM judgment step
    llm_step = LLMJsonStep(
        col=judge_col,
        prompt_template=prompt_template,
        response_model=judge_model,
        requires=requires,
        temperature=temperature,
        flatten=flatten,
        description=f"Judge content quality using {judge_model.__name__}",
        **llm_kwargs,
    )

    # Create filter step based on flatten setting
    if flatten:
        # Use flattened score column
        score_col = f"{judge_col}_{threshold_field}"
        filter_step = FilterWhereStep(
            predicate=lambda df: df[score_col] >= threshold,
            requires={score_col},
            name=f"filter_{score_col}_ge_{threshold}",
            description=f"Filter by {threshold_field} >= {threshold}",
        )
    else:
        # Use struct field access
        filter_step = FilterWhereStep(
            predicate=lambda df: df[judge_col].struct.field(threshold_field)
            >= threshold,
            requires={judge_col},
            name=f"filter_{judge_col}_{threshold_field}_ge_{threshold}",
            description=f"Filter by {threshold_field} >= {threshold}",
        )

    return Block(
        name=f"llm_judge_filter_{judge_col}",
        steps=[llm_step, filter_step],
        description=description or f"Judge and filter content by {threshold_field}",
        emoji="🧪",
    )
