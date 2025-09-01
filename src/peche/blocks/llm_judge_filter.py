"""
LLM Judge + Filter block - common pattern for scoring and filtering content.
"""

from typing import Any

from pydantic import BaseModel

from ..block import Block
from ..steps import LLMJsonStep
from ..steps.filter_steps import FilterWhereStep


def llm_judge_filter(
    col: str,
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
    Create a block that judges content with LLM and filters by threshold.

    Args:
        col: Column prefix for this block's outputs
        prompt_template: Jinja template for the judgment prompt
        judge_model: Pydantic model for structured judgment output
        threshold: Minimum score to keep rows (default: 0.5)
        threshold_field: Field in the judge_model containing the score (default: "score")
        description: Description of what this block does
        requires: Additional column requirements
        temperature: LLM temperature (default: 0.0 for consistency)
        flatten: Whether to flatten the judgment output (default: True)
        **llm_kwargs: Additional arguments for LLMJsonStep

    Returns:
        Block containing LLM judgment + filtering steps

    Example:
        ```python
        from pydantic import BaseModel

        class ContentJudgment(BaseModel):
            score: float  # 0-10 rating
            reason: str   # Why this score

        block = llm_judge_filter(
            col="quality",
            prompt_template="Rate this content (0-10): {{content}}",
            judge_model=ContentJudgment,
            threshold=7.0,
        )
        ```

    """
    # Create LLM judgment step (will be prefixed by Block)
    llm_step = LLMJsonStep(
        col="judgment",  # Will become {col}_judgment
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
        # Use flattened score column (will be prefixed)
        score_col = f"judgment_{threshold_field}"  # Will become {col}_judgment_{threshold_field}
        filter_step = FilterWhereStep(
            predicate=lambda df: df[f"{col}_{score_col}"] >= threshold,
            requires={f"{col}_{score_col}"},
            name=f"filter_{score_col}_ge_{threshold}",
            description=f"Filter by {threshold_field} >= {threshold}",
        )
    else:
        # Use struct field access (will be prefixed)
        judgment_col = "judgment"  # Will become {col}_judgment
        filter_step = FilterWhereStep(
            predicate=lambda df: df[f"{col}_{judgment_col}"].struct.field(
                threshold_field
            )
            >= threshold,
            requires={f"{col}_{judgment_col}"},
            name=f"filter_{judgment_col}.{threshold_field}_ge_{threshold}",
            description=f"Filter by {threshold_field} >= {threshold}",
        )

    return Block(
        col=col,
        steps=[llm_step, filter_step],
        description=description or f"Judge and filter content by {threshold_field}",
        emoji="🧪",
    )
