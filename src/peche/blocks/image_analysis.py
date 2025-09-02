"""
Image Analysis Pipeline Block - Comprehensive image analysis with quality filtering.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ..block import Block
from ..steps import LLMJsonStep
from ..steps.filter_steps import FilterWhereStep


class ImageAnalysis(BaseModel):
    """Structured response for image analysis."""

    description: str = Field(description="Detailed description of the image")
    tags: list[str] = Field(description="Relevant tags for the image")
    confidence: float = Field(description="Confidence in the analysis (0-1)")
    quality_score: float = Field(description="Image quality score (0-10)")


def image_analysis_pipeline(
    image_col: str,
    analysis_col: str,
    summary_col: str,
    min_confidence: float = 0.7,
    min_quality: float = 5.0,
    description: str | None = None,
    **llm_kwargs: Any,
) -> Block:
    """
    Create a comprehensive image analysis pipeline block.

    Args:
        image_col: Column containing image URLs or data
        analysis_col: Column name for the detailed analysis
        summary_col: Column name for the summary
        min_confidence: Minimum confidence threshold for filtering
        min_quality: Minimum quality score for filtering
        description: Optional description for the block
        **llm_kwargs: Additional arguments for LLM steps

    Returns:
        Block containing image analysis and filtering steps

    Example:
        ```python
        block = image_analysis_pipeline(
            image_col="image_url",
            analysis_col="analysis",
            summary_col="summary",
            min_confidence=0.8,
            min_quality=6.0
        )
        ```

    """
    # Step 1: Detailed image analysis
    analysis_step = LLMJsonStep(
        col=analysis_col,
        prompt_template="""
        Analyze this image in detail. Provide:
        - A comprehensive description
        - Relevant tags
        - Your confidence in the analysis (0-1)
        - A quality score for the image (0-10)
        """,
        response_model=ImageAnalysis,
        image_columns=[image_col],
        flatten=True,
        description="Analyze image content and quality",
        **llm_kwargs,
    )

    # Step 2: Create summary
    summary_step = LLMJsonStep(
        col=summary_col,
        prompt_template="Create a concise summary of this analysis: {{"
        f"{analysis_col}_description"
        "}}",
        response_model=str,
        requires={f"{analysis_col}_description"},
        description="Summarize image analysis",
        **llm_kwargs,
    )

    # Step 3: Filter by confidence
    confidence_filter = FilterWhereStep(
        predicate=lambda df: df[f"{analysis_col}_confidence"] >= min_confidence,
        requires={f"{analysis_col}_confidence"},
        name=f"filter_confidence_ge_{min_confidence}",
        description=f"Filter by confidence >= {min_confidence}",
    )

    # Step 4: Filter by quality
    quality_filter = FilterWhereStep(
        predicate=lambda df: df[f"{analysis_col}_quality_score"] >= min_quality,
        requires={f"{analysis_col}_quality_score"},
        name=f"filter_quality_ge_{min_quality}",
        description=f"Filter by quality >= {min_quality}",
    )

    return Block(
        name=f"image_analysis_{analysis_col}",
        steps=[
            analysis_step,
            summary_step,
            confidence_filter,
            quality_filter,
        ],
        description=description or "Analyze images and filter by quality",
        emoji="🖼️",
    )
