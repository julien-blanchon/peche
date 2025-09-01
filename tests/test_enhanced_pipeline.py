"""
Tests for enhanced Pipeline functionality with the new architecture.
"""

import pathlib
import tempfile

import polars as pl
import pytest
from pydantic import BaseModel
from src.peche import (
    AddExprStep,
    CrossWithStep,
    # Backward compatibility
    ExpandByStep,
    LLMJsonStep,
    MapGenerateStep,
    Pipeline,
    SampleCategoryStep,
    TemplateStep,
    seed,
)


class LLMTestModel(BaseModel):
    """Test model for LLM steps."""

    text: str
    score: int


class JudgeModel(BaseModel):
    """Test model for judge steps."""

    score: int
    reason: str


def test_pipeline_success():
    """Test successful pipeline execution with new API."""
    df = seed(n=3, seed=42)

    pipeline = Pipeline(
        [
            ExpandByStep(factor=2),
            SampleCategoryStep("category", ["A", "B"]),
            TemplateStep("label", "{{category}}-{{id}}"),
        ],
        seed=42,
        verbose=True,
    )

    result = pipeline.run(df)

    assert result.success
    assert result.is_complete
    assert len(result.data) == 6  # 3 * 2
    assert result.completed_steps == 3
    assert result.total_steps == 3
    assert "label" in result.data.columns


def test_pipeline_error_recovery():
    """Test pipeline error handling and partial results."""
    df = pl.DataFrame({"id": [1, 2], "value": [10, 20]})

    # Create a step that will fail
    def failing_fn(df_inner: pl.DataFrame) -> pl.Series:
        msg = "Intentional failure"
        raise ValueError(msg)

    pipeline = Pipeline(
        [
            AddExprStep("doubled", pl.col("value") * 2),
            MapGenerateStep(
                "failing", failing_fn, requires={"value"}
            ),  # This will fail
            TemplateStep("final", "{{doubled}}"),  # Won't reach this
        ],
        seed=42,
        verbose=True,
    )

    result = pipeline.run(df)

    assert not result.success
    assert result.completed_steps == 1  # Only first step completed
    assert result.total_steps == 3
    assert result.error is not None
    assert "doubled" in result.data.columns  # Partial result available
    assert len(result.step_results) == 1  # One step result saved


def test_pipeline_resume():
    """Test pipeline resume capability."""
    df = pl.DataFrame({"id": [1, 2], "value": [10, 20]})

    # Create a pipeline that will fail on step 2
    def failing_fn(df_inner: pl.DataFrame) -> pl.Series:
        msg = "Intentional failure"
        raise ValueError(msg)

    pipeline = Pipeline(
        [
            AddExprStep("doubled", pl.col("value") * 2),
            MapGenerateStep(
                "failing", failing_fn, requires={"value"}
            ),  # This will fail
            TemplateStep("final", "{{doubled}}"),
        ],
        seed=42,
    )

    # First run - should fail
    result1 = pipeline.run(df)
    assert not result1.success
    assert result1.completed_steps == 1

    # Fix the pipeline by replacing the failing step
    fixed_pipeline = Pipeline(
        [
            AddExprStep("doubled", pl.col("value") * 2),
            AddExprStep("working", pl.col("value") + 1),  # Fixed step
            TemplateStep("final", "{{doubled}}"),
        ],
        seed=42,
    )

    # Resume from partial result
    result2 = fixed_pipeline.resume(result1)

    assert result2.success
    assert result2.is_complete
    assert "final" in result2.data.columns


def test_checkpoint_save_load():
    """Test checkpoint save and load functionality."""
    df = seed(n=2, seed=42)

    pipeline = Pipeline(
        [
            CrossWithStep("variant", ["A", "B"]),
            TemplateStep("code", "{{variant}}-{{id}}"),
        ],
        seed=42,
    )

    result = pipeline.run(df)

    # Save checkpoint
    with tempfile.NamedTemporaryFile(
        encoding="utf-8", mode="w", suffix=".json", delete=False
    ) as f:
        checkpoint_path = f.name

    try:
        pipeline.save_checkpoint(result, checkpoint_path)

        # Load checkpoint
        loaded_result = pipeline.load_checkpoint(checkpoint_path)

        assert loaded_result.success == result.success
        assert loaded_result.completed_steps == result.completed_steps
        assert loaded_result.total_steps == result.total_steps
        assert len(loaded_result.data) == len(result.data)

    finally:
        pathlib.Path(checkpoint_path).unlink()


@pytest.mark.integration
def test_llm_pipeline_with_progress():
    """Test LLM pipeline with progress tracking."""
    df = pl.DataFrame({"text": ["Hello world", "Good morning"]})

    pipeline = Pipeline(
        [
            LLMJsonStep(
                "parsed", "Extract info from: {{text}}", LLMTestModel, temperature=0.1
            )
        ],
        seed=42,
        verbose=True,
    )

    result = pipeline.run(df)

    assert result.success
    assert "parsed" in result.data.columns


def test_pipeline_preflight_failure():
    """Test pipeline preflight check failure."""
    df = pl.DataFrame({"id": [1, 2]})

    pipeline = Pipeline(
        [TemplateStep("result", "{{missing_col}}", requires={"missing_col"})], seed=42
    )

    result = pipeline.run(df)

    assert not result.success
    assert result.completed_steps == 0
    assert "missing_col" in str(result.error)


def test_individual_step_functionality():
    """Test each step type individually."""
    base_df = pl.DataFrame({"id": [1, 2], "value": [10, 20]})

    # Test ExpandBy
    expand_pipeline = Pipeline([ExpandByStep(factor=2)])
    result = expand_pipeline.run(base_df)
    assert result.success
    assert len(result.data) == 4

    # Test CrossWith
    cross_pipeline = Pipeline([CrossWithStep("type", ["X", "Y"])])
    result = cross_pipeline.run(base_df)
    assert result.success
    assert len(result.data) == 4
    assert "type" in result.data.columns

    # Test SampleCategory
    sample_pipeline = Pipeline([SampleCategoryStep("cat", ["A", "B", "C"])])
    result = sample_pipeline.run(base_df)
    assert result.success
    assert "cat" in result.data.columns

    # Test AddExpr (now properly vectorized!)
    expr_pipeline = Pipeline([AddExprStep("doubled", pl.col("value") * 2)])
    result = expr_pipeline.run(base_df)
    assert result.success
    assert result.data["doubled"].to_list() == [20, 40]

    # Test Template
    template_pipeline = Pipeline([TemplateStep("label", "ID-{{id}}")])
    result = template_pipeline.run(base_df)
    assert result.success
    assert result.data["label"].to_list() == ["ID-1", "ID-2"]


def test_step_parallelization():
    """Test new parallelization functionality."""
    df = pl.DataFrame({"id": [1, 2, 3, 4], "text": ["hello", "world", "test", "data"]})

    # Test parallel template processing
    step = TemplateStep("greeting", "Hello {{text}}!").parallel(2)

    assert step.is_parallel
    assert step._max_workers == 2

    result = step.transform(df)

    assert "greeting" in result.columns
    assert result["greeting"].to_list() == [
        "Hello hello!",
        "Hello world!",
        "Hello test!",
        "Hello data!",
    ]


def test_auto_detection_features():
    """Test auto-detection of requirements."""
    # Template step auto-detects variables
    step = TemplateStep("output", "Hello {{name}}, your score is {{score}}")
    assert step.requires == {"name", "score"}

    # LLM step auto-detects variables
    llm_step = LLMJsonStep("result", "Analyze {{text}} with {{method}}", LLMTestModel)
    assert step.requires == {"name", "score"}  # From template
    assert "text" in llm_step.requires
    assert "method" in llm_step.requires


def test_backward_compatibility_complete():
    """Test complete backward compatibility with old API."""
    df = seed(n=3, seed=42)

    # Use ALL old class names and parameters
    pipeline = Pipeline(
        [
            ExpandByStep(factor=2),
            SampleCategoryStep("category", ["A", "B"], weights=[0.6, 0.4]),
            TemplateStep("label", "{{category}}-{{id}}", requires={"category", "id"}),
            AddExprStep("doubled_id", pl.col("id") * 2, requires={"id"}),
        ],
        seed=42,
        verbose=False,
    )

    result = pipeline.run(df)

    assert result.success
    assert len(result.data) == 6  # 3 * 2
    assert "label" in result.data.columns
    assert "doubled_id" in result.data.columns
