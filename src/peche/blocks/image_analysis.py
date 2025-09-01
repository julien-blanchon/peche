"""
Image Analysis block - analyze images and create summaries.
"""

from typing import Any

from pydantic import BaseModel, Field

from ..block import Block
from ..steps import LLMJsonStep, TemplateStep
from ..steps.filter_steps import FilterWhereStep


class ImageAnalysis(BaseModel):
    """Standard image analysis output."""

    description: str = Field(description="Detailed description of the image")
    confidence: float = Field(description="Confidence in the analysis (0-1)")
    tags: list[str] = Field(description="Relevant tags for the image")
    quality_score: float = Field(description="Image quality score (0-10)")


def image_analysis_pipeline(
    col: str,
    image_col: str,
    min_confidence: float = 0.7,
    min_quality: float = 5.0,
    description: str | None = None,
    custom_prompt: str | None = None,
    requires: set[str] | None = None,
    **llm_kwargs: Any,
) -> Block:
    """
    Create a block that analyzes images and creates summaries.

    Args:
        col: Column prefix for this block's outputs
        image_col: Column containing image URLs
        min_confidence: Minimum confidence to keep rows (default: 0.7)
        min_quality: Minimum quality score to keep rows (default: 5.0)
        description: Description of what this block does
        custom_prompt: Custom analysis prompt (uses default if None)
        requires: Additional column requirements
        **llm_kwargs: Additional arguments for LLMJsonStep

    Returns:
        Block containing image analysis, summary, and filtering steps

    Example:
        ```python
        block = image_analysis_pipeline(
            col="analysis",
            image_col="image_url",
            min_confidence=0.8,
        )
        ```

    """
    # Default analysis prompt
    if custom_prompt is None:
        custom_prompt = (
            """
        Analyze this image in detail. Provide:
        1. A comprehensive description of what you see
        2. Your confidence in this analysis (0-1)
        3. Relevant tags that describe the image
        4. A quality score for the image (0-10, considering clarity, composition, etc.)

        Image: {{"""
            + image_col
            + """}}
        """.strip()
        )

    # Build requirements
    step_requires = {image_col}
    if requires:
        step_requires.update(requires)

    # Create analysis step (will be prefixed by Block)
    analysis_step = LLMJsonStep(
        col="analysis",  # Will become {col}_analysis
        prompt_template=custom_prompt,
        response_model=ImageAnalysis,
        requires=step_requires,
        image_columns=[image_col],
        flatten=True,  # Flatten for easier filtering
        description="Analyze image content and quality",
        **llm_kwargs,
    )

    # Create summary step (will be prefixed)
    summary_step = TemplateStep(
        col="summary",  # Will become {col}_summary
        template=f"{{{{ {col}_analysis_description }}}} (Quality: {{{{ {col}_analysis_quality_score }}}}/10, Confidence: {{{{ {col}_analysis_confidence }}}})",
        requires={
            f"{col}_analysis_description",
            f"{col}_analysis_quality_score",
            f"{col}_analysis_confidence",
        },
        description="Create readable summary from analysis",
    )

    # Create confidence filter
    confidence_filter = FilterWhereStep(
        predicate=lambda df: df[f"{col}_analysis_confidence"] >= min_confidence,
        requires={f"{col}_analysis_confidence"},
        name=f"confidence_filter_ge_{min_confidence}",
        description=f"Filter by confidence >= {min_confidence}",
    )

    # Create quality filter
    quality_filter = FilterWhereStep(
        predicate=lambda df: df[f"{col}_analysis_quality_score"] >= min_quality,
        requires={f"{col}_analysis_quality_score"},
        name=f"quality_filter_ge_{min_quality}",
        description=f"Filter by quality >= {min_quality}",
    )

    return Block(
        col=col,
        steps=[
            analysis_step,
            summary_step,
            confidence_filter,
            quality_filter,
        ],
        description=description or "Analyze images and filter by quality",
        # Only expose the summary and key analysis fields
        public_columns={
            f"{col}_summary",
            f"{col}_analysis_description",
            f"{col}_analysis_confidence",
            f"{col}_analysis_tags",
            f"{col}_analysis_quality_score",
        },
        emoji="🖼️",
    )
