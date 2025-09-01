"""
Test pipeline functionality.
"""

import polars as pl
import pytest

from src.peche import Pipeline, seed
from src.peche.steps import TemplateStep, AddExprStep, FilterWhereStep


def test_pipeline_basic(small_df):
    """Test basic pipeline functionality."""
    pipeline = Pipeline([
        TemplateStep(col="greeting", template="Hello {{ name }}!"),
        AddExprStep(col="doubled", expr=pl.col("value") * 2)
    ])
    
    result = pipeline.run(small_df)
    
    assert result.success
    assert len(result.data) == 2
    assert "greeting" in result.data.columns
    assert "doubled" in result.data.columns


def test_pipeline_validation():
    """Test pipeline validation."""
    # Pipeline that requires missing column
    pipeline = Pipeline([
        TemplateStep(col="output", template="Hello {{ missing_col }}!")
    ])
    
    df = pl.DataFrame({"id": [1, 2]})
    result = pipeline.run(df)
    
    assert not result.success
    assert "missing_col" in str(result.error)


def test_pipeline_with_filter(sample_df):
    """Test pipeline with filtering."""
    pipeline = Pipeline([
        AddExprStep(col="text_length", expr=pl.col("text").str.len_chars()),
        FilterWhereStep(
            predicate=lambda df: df["text_length"] > 20,
            requires={"text_length"}
        )
    ])
    
    result = pipeline.run(sample_df)
    
    assert result.success
    assert len(result.data) < len(sample_df)  # Some rows filtered out


def test_pipeline_repr():
    """Test pipeline representation."""
    pipeline = Pipeline([
        TemplateStep(col="greeting", template="Hello {{ name }}!"),
        AddExprStep(col="doubled", expr=pl.col("value") * 2)
    ])
    
    repr_str = repr(pipeline)
    assert "Pipeline" in repr_str
    assert "TemplateStep" in repr_str
    assert "AddExprStep" in repr_str


def test_pipeline_error_recovery():
    """Test pipeline continues on step errors."""
    from src.peche.base import RowIndependentStep
    from typing import Dict, Any, Literal
    
    class FailingStep(RowIndependentStep):
        def __init__(self):
            super().__init__(col="result", continue_on_error=True)
        
        @property
        def operation_type(self) -> Literal["add_column"]:
            return "add_column"
        
        def transform_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
            if row["id"] == 2:
                raise ValueError("Test error")
            result = row.copy()
            result["result"] = f"ok_{row['id']}"
            return result
    
    pipeline = Pipeline([FailingStep()])
    df = pl.DataFrame({"id": [1, 2, 3]})
    
    result = pipeline.run(df)
    
    assert result.success  # Pipeline succeeds despite row errors
    assert result.data["result"].to_list() == ["ok_1", None, "ok_3"]


def test_pipeline_seed():
    """Test pipeline with seed."""
    pipeline = Pipeline([
        TemplateStep(col="greeting", template="ID: {{ id }}")
    ], seed=123)
    
    df = seed(n=3, seed=123)
    result = pipeline.run(df)
    
    assert result.success
    assert len(result.data) == 3
