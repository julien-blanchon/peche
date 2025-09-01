"""
Tests for Block system and block compositions.
"""

import polars as pl
import pytest
from peche import (
    PECHE_REPR_CONFIG,
    AddExprStep,
    Block,
    CrossWithStep,
    FilterWhereStep,
    LLMJsonStep,
    Pipeline,
    SampleCategoryStep,
    TemplateStep,
)
from peche.blocks import image_analysis_pipeline, llm_judge_filter
from pydantic import BaseModel, Field


class SimpleJudgment(BaseModel):
    """Simple judgment model for testing."""

    score: float = Field(description="Score from 0-10")
    reason: str = Field(description="Reasoning for the score")


class TestBlockBasics:
    """Test basic Block functionality."""

    def test_block_creation(self):
        """Test basic block creation and interface computation."""
        steps = [
            TemplateStep("greeting", "Hello {{name}}!", requires={"name"}),
            AddExprStep("length", pl.col("greeting").str.len_chars()),
        ]

        block = Block("greeting_block", steps)

        assert block.name == "greeting_block"
        assert block.requires == {"name"}  # Only external requirement
        assert block.provides == {"greeting", "length"}  # All outputs
        assert block.operation_type == "add_column"

    def test_block_public_columns(self):
        """Test block with limited public columns."""
        steps = [
            TemplateStep("greeting", "Hello {{name}}!", requires={"name"}),
            AddExprStep("length", pl.col("greeting").str.len_chars()),
            TemplateStep("summary", "{{greeting}} ({{length}} chars)"),
        ]

        block = Block(
            "greeting_block",
            steps,
            public_columns={"greeting", "summary"},  # Hide length
        )

        assert block.requires == {"name"}
        assert block.provides == {"greeting", "summary"}  # Only public columns
        assert "length" not in block.provides

    def test_block_flattening(self):
        """Test block flattening into individual steps."""
        inner_steps = [
            TemplateStep("greeting", "Hello {{name}}!"),
            AddExprStep("length", pl.col("greeting").str.len_chars()),
        ]

        block = Block("test_block", inner_steps)
        flattened = block.flatten()

        assert len(flattened) == 2
        assert all(not isinstance(step, Block) for step in flattened)
        assert flattened[0].col == "greeting"
        assert flattened[1].col == "length"

    def test_nested_block_flattening(self):
        """Test flattening of nested blocks."""
        # Inner block
        inner_block = Block(
            "inner",
            [
                TemplateStep("temp1", "{{input}}"),
                AddExprStep("temp2", pl.col("temp1").str.len_chars()),
            ],
        )

        # Outer block containing the inner block
        outer_block = Block(
            "outer",
            [
                inner_block,
                TemplateStep("final", "Result: {{temp1}} ({{temp2}})"),
            ],
        )

        flattened = outer_block.flatten()

        assert len(flattened) == 3  # 2 from inner + 1 from outer
        assert all(not isinstance(step, Block) for step in flattened)

    def test_block_operation_type_inference(self):
        """Test operation type inference for blocks."""
        # Block that adds columns
        add_block = Block(
            "add",
            [
                TemplateStep("col1", "{{input}}"),
                AddExprStep("col2", pl.col("col1").str.len_chars()),
            ],
        )
        assert add_block.operation_type == "add_column"

        # Block that filters rows
        filter_block = Block(
            "filter",
            [
                TemplateStep("temp", "{{input}}"),
                FilterWhereStep(lambda df: df["temp"].str.len_chars() > 5, {"temp"}),
            ],
        )
        assert filter_block.operation_type == "filter_rows"

        # Block that multiplies rows
        multiply_block = Block(
            "multiply",
            [
                CrossWithStep("category", ["A", "B", "C"]),
                TemplateStep("result", "{{input}}_{{category}}"),
            ],
        )
        assert multiply_block.operation_type == "multiply_rows"

    def test_block_transform_error(self):
        """Test that Block.transform() raises an error (should never be called)."""
        block = Block("test", [TemplateStep("col", "{{input}}")])
        df = pl.DataFrame({"input": ["test"]})

        with pytest.raises(RuntimeError, match="Block.transform.*should not be called"):
            block.transform(df)


class TestBlockInPipeline:
    """Test blocks used in pipelines."""

    def test_simple_block_in_pipeline(self):
        """Test using a simple block in a pipeline."""
        block = Block(
            "greeting_block",
            [
                TemplateStep("greeting", "Hello {{name}}!"),
                AddExprStep("length", pl.col("greeting").str.len_chars()),
            ],
        )

        pipeline = Pipeline([block])
        df = pl.DataFrame({"name": ["Alice", "Bob"]})

        result = pipeline.run(df)

        assert result.success
        assert "greeting" in result.data.columns
        assert "length" in result.data.columns
        assert result.data["greeting"].to_list() == ["Hello Alice!", "Hello Bob!"]
        assert result.data["length"].to_list() == [12, 10]

    def test_mixed_steps_and_blocks(self):
        """Test pipeline with both individual steps and blocks."""
        block = Block(
            "processing",
            [
                TemplateStep("processed", "Processed: {{input}}"),
                AddExprStep("proc_length", pl.col("processed").str.len_chars()),
            ],
        )

        pipeline = Pipeline([
            SampleCategoryStep("category", ["A", "B"]),
            block,
            TemplateStep("final", "{{category}}: {{processed}}"),
        ])

        df = pl.DataFrame({"input": ["test1", "test2"]})
        result = pipeline.run(df)

        assert result.success
        assert "category" in result.data.columns
        assert "processed" in result.data.columns
        assert "proc_length" in result.data.columns
        assert "final" in result.data.columns

    def test_nested_blocks_in_pipeline(self):
        """Test pipeline with nested blocks."""
        inner_block = Block(
            "inner",
            [
                TemplateStep("temp", "{{input}}_inner"),
            ],
        )

        outer_block = Block(
            "outer",
            [
                inner_block,
                TemplateStep("final", "{{temp}}_outer"),
            ],
        )

        pipeline = Pipeline([outer_block])
        df = pl.DataFrame({"input": ["test"]})

        result = pipeline.run(df)

        assert result.success
        assert result.data["final"].to_list() == ["test_inner_outer"]


class TestBlockRepresentation:
    """Test block representation and display."""

    def test_simple_block_repr(self):
        """Test basic block representation."""
        block = Block(
            "test_block",
            [
                TemplateStep("greeting", "Hello {{name}}!"),
                AddExprStep("length", pl.col("greeting").str.len_chars()),
            ],
        )

        repr_str = repr(block)

        assert "📦 Block(test_block)" in repr_str
        assert "req:['name']" in repr_str
        assert "prov:['greeting', 'length']" in repr_str
        assert "TemplateStep" in repr_str
        assert "AddExprStep" in repr_str

    def test_nested_block_repr(self):
        """Test nested block representation."""
        inner_block = Block(
            "inner",
            [
                TemplateStep("temp", "{{input}}"),
            ],
        )

        outer_block = Block(
            "outer",
            [
                inner_block,
                AddExprStep("final", pl.col("temp").str.len_chars()),
            ],
        )

        repr_str = repr(outer_block)

        assert "📦 Block(outer)" in repr_str
        assert "📦 Block(inner)" in repr_str
        assert "TemplateStep" in repr_str
        assert "AddExprStep" in repr_str

    def test_repr_depth_limiting(self):
        """Test representation depth limiting."""
        # Create deeply nested blocks
        inner_block = Block("inner", [TemplateStep("temp", "{{input}}")])
        middle_block = Block("middle", [inner_block])
        outer_block = Block("outer", [middle_block])

        # Set max depth to 2
        original_depth = PECHE_REPR_CONFIG.max_depth
        PECHE_REPR_CONFIG.max_depth = 2

        try:
            repr_str = repr(outer_block)

            # Should show outer and middle, but inner should be collapsed
            assert "📦 Block(outer)" in repr_str
            assert "📦 Block(middle)" in repr_str
            assert "[+1 steps]" in repr_str  # Inner block collapsed
        finally:
            # Restore original depth
            PECHE_REPR_CONFIG.max_depth = original_depth

    def test_repr_compact_mode(self):
        """Test compact representation mode."""
        block = Block(
            "test",
            [
                TemplateStep("col1", "{{input}}"),
                AddExprStep("col2", pl.col("col1").str.len_chars()),
            ],
        )

        # Test with details
        PECHE_REPR_CONFIG.show_step_details = True
        detailed_repr = repr(block)
        assert "req:" in detailed_repr or "prov:" in detailed_repr

        # Test without details
        PECHE_REPR_CONFIG.show_step_details = False
        simple_repr = repr(block)
        # Should still show block details but not step details
        assert "📦 Block(test)" in simple_repr

        # Restore default
        PECHE_REPR_CONFIG.show_step_details = True


class TestBuiltinBlocks:
    """Test built-in block compositions."""

    def test_llm_judge_filter_block(self):
        """Test LLM judge filter block creation."""
        block = llm_judge_filter(
            judge_col="quality",
            prompt_template="Rate this content: {{content}}",
            judge_model=SimpleJudgment,
            threshold=5.0,
        )

        assert isinstance(block, Block)
        assert "llm_judge_filter" in block.name
        assert len(block.steps) == 2  # LLM step + filter step

        # Check that it flattens correctly
        flattened = block.flatten()
        assert len(flattened) == 2
        assert any(isinstance(step, LLMJsonStep) for step in flattened)
        assert any(isinstance(step, FilterWhereStep) for step in flattened)

    def test_image_analysis_block(self):
        """Test image analysis block creation."""
        block = image_analysis_pipeline(
            image_col="image_url",
            analysis_col="analysis",
            summary_col="summary",
        )

        assert isinstance(block, Block)
        assert "image_analysis" in block.name
        assert len(block.steps) == 4  # Analysis + summary + 2 filters

        # Check public columns
        expected_public = {
            "summary",
            "analysis_description",
            "analysis_confidence",
            "analysis_tags",
            "analysis_quality_score",
        }
        assert block.provides == expected_public

    def test_block_parallel_propagation(self):
        """Test that parallel() method propagates to contained steps."""
        steps = [
            TemplateStep("col1", "{{input}}"),
            LLMJsonStep("col2", "Process: {{col1}}", SimpleJudgment),
        ]

        block = Block("test", steps)
        block.parallel(4)

        # Check that LLM step got parallelization (TemplateStep should too)
        llm_step = next(s for s in block.steps if isinstance(s, LLMJsonStep))
        assert hasattr(llm_step, "_max_workers")
        assert llm_step._max_workers == 4


if __name__ == "__main__":
    pytest.main([__file__])
