"""
Tests for deterministic behavior in the new architecture.
"""

import polars as pl
import pytest
from pydantic import BaseModel, Field
from src.peche import (
    AddExprStep,
    CrossWithStep,
    ExpandByStep,
    JudgeFilterStep,
    LLMJsonStep,
    Pipeline,
    # Backward compatibility
    SampleCategoryStep,
    TemplateStep,
    seed,
)


class SimpleModel(BaseModel):
    """Simple model for testing struct output."""

    text: str
    score: int = Field(..., ge=1, le=10)


class JudgeModel(BaseModel):
    """Judge model for testing struct filtering."""

    score: int = Field(..., ge=0, le=10)
    reason: str


def test_deterministic_sampling():
    """Test that SampleCategory produces deterministic results."""
    df = seed(n=10, seed=42)

    # Run same pipeline twice with same seed
    pipeline1 = Pipeline(
        [SampleCategoryStep("category", ["A", "B", "C"], weights=[0.5, 0.3, 0.2])],
        seed=42,
    )

    pipeline2 = Pipeline(
        [SampleCategoryStep("category", ["A", "B", "C"], weights=[0.5, 0.3, 0.2])],
        seed=42,
    )

    result1 = pipeline1.run(df)
    result2 = pipeline2.run(df)

    # Should be identical
    assert result1.success
    assert result2.success
    assert result1.data["category"].to_list() == result2.data["category"].to_list()


def test_deterministic_different_seeds():
    """Test that different seeds produce different results."""
    df = seed(n=10, seed=42)

    pipeline1 = Pipeline([SampleCategoryStep("category", ["A", "B", "C"])], seed=42)

    pipeline2 = Pipeline([SampleCategoryStep("category", ["A", "B", "C"])], seed=123)

    result1 = pipeline1.run(df)
    result2 = pipeline2.run(df)

    # Should be different
    assert result1.success
    assert result2.success
    assert result1.data["category"].to_list() != result2.data["category"].to_list()


def test_cross_with_simplified():
    """Test simplified CrossWith implementation."""
    df = pl.DataFrame({"id": [1, 2]})

    pipeline = Pipeline([CrossWithStep("variant", ["X", "Y", "Z"])], seed=42)

    result = pipeline.run(df)

    assert result.success
    assert len(result.data) == 6  # 2 * 3
    assert set(result.data["variant"].to_list()) == {"X", "Y", "Z"}
    assert set(result.data["id"].to_list()) == {1, 2}


def test_expand_by_vertical_relaxed():
    """Test ExpandBy uses vertical_relaxed for schema tolerance."""
    df = pl.DataFrame({"id": [1, 2], "value": [10, 20]})

    pipeline = Pipeline([ExpandByStep(factor=3)], seed=42)

    result = pipeline.run(df)

    assert result.success
    assert len(result.data) == 6  # 2 * 3
    assert result.data["id"].to_list() == [1, 2, 1, 2, 1, 2]


@pytest.mark.integration
def test_llm_json_struct_output():
    """Test that LLMJson returns struct, not JSON string."""
    df = pl.DataFrame({"input": ["hello", "world"]})

    pipeline = Pipeline(
        [
            LLMJsonStep(
                "analysis",
                "Analyze this text: {{input}}. Give it a score 1-10.",
                SimpleModel,
                temperature=0.1,
            )
        ],
        verbose=True,
    )

    result = pipeline.run(df)

    assert result.success
    assert "analysis" in result.data.columns

    # Should be struct type, not string
    analysis_col = result.data["analysis"]
    assert analysis_col.dtype == pl.Struct

    # Should be able to access struct fields directly
    text_field = result.data.select(pl.col("analysis").struct.field("text"))
    score_field = result.data.select(pl.col("analysis").struct.field("score"))

    assert len(text_field) == 2
    assert len(score_field) == 2


@pytest.mark.integration
def test_judge_filter_struct_filtering():
    """Test JudgeFilter uses struct field access for filtering."""
    df = pl.DataFrame({
        "content": [
            "This is excellent content!",
            "This is terrible content.",
            "This is mediocre content.",
        ]
    })

    pipeline = Pipeline(
        [
            JudgeFilterStep(
                "quality",
                "Rate this content quality 0-10: {{content}}",
                JudgeModel,
                threshold=6,
                temperature=0.1,
            )
        ],
        verbose=True,
    )

    result = pipeline.run(df)

    assert result.success
    # Should filter out low quality content
    assert len(result.data) <= len(df)
    assert "quality" in result.data.columns

    # Quality column should be struct
    assert result.data["quality"].dtype == pl.Struct

    # All remaining scores should be >= threshold
    scores = (
        result.data.select(pl.col("quality").struct.field("score"))
        .to_series()
        .to_list()
    )
    assert all(score >= 6 for score in scores)


def test_enhanced_preflight_error_message():
    """Test enhanced preflight error messages."""
    df = pl.DataFrame({"id": [1, 2, 3]})

    pipeline = Pipeline(
        [TemplateStep("result", "{{missing_col}}", requires={"missing_col"})], seed=42
    )

    result = pipeline.run(df)

    assert not result.success
    error_msg = str(result.error)

    # Should contain detailed error information
    assert "missing_col" in error_msg


def test_step_emojis_in_repr():
    """Test that steps define their own emojis correctly."""
    steps = [
        ExpandByStep(2),  # 🔁
        CrossWithStep("x", ["A"]),  # ✚
        SampleCategoryStep("y", ["B"]),  # 🎲
        AddExprStep("z", pl.lit(1)),  # 🧩
        TemplateStep("w", "{{id}}"),  # 📨
    ]

    expected_emojis = ["🔁", "✚", "🎲", "🧩", "📨"]

    for step, expected_emoji in zip(steps, expected_emojis, strict=False):
        assert step.emoji == expected_emoji

    # Pipeline should use step emojis
    pipeline = Pipeline(steps, seed=42)
    repr_str = repr(pipeline)

    for emoji in expected_emojis:
        assert emoji in repr_str


def test_backward_compatibility():
    """Test that old API still works via backward compatibility."""
    df = seed(n=3, seed=42)

    # Use old class names
    pipeline = Pipeline(
        [
            ExpandByStep(factor=2),
            SampleCategoryStep("category", ["A", "B"]),
            TemplateStep("label", "{{category}}-{{id}}", requires={"category", "id"}),
        ],
        seed=42,
    )

    result = pipeline.run(df)

    assert result.success
    assert len(result.data) == 6  # 3 * 2
    assert "label" in result.data.columns
