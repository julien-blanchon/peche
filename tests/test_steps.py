"""
Test step implementations.
"""

import polars as pl
import pytest
from pydantic import BaseModel

from src.peche.steps import (
    TemplateStep,
    AddExprStep,
    FilterWhereStep,
    CrossWithStep,
    ExpandByStep,
    SampleCategoryStep,
    MapGenerateStep,
    MapGenerateMultiStep
)


class DummyModel(BaseModel):
    result: str
    score: float


def test_template_step(small_df):
    """Test TemplateStep."""
    step = TemplateStep(
        col="greeting",
        template="Hello {{ name }}!"
    )
    
    result = step.transform(small_df)
    
    assert "greeting" in result.columns
    assert result["greeting"].to_list() == ["Hello Alice!", "Hello Bob!"]
    assert step.requires == {"name"}  # Auto-detected


def test_template_step_parallel(small_df):
    """Test TemplateStep with parallelization."""
    step = TemplateStep(
        col="greeting",
        template="Hello {{ name }}!"
    ).parallel(2)
    
    assert step.is_parallel
    
    result = step.transform(small_df)
    
    assert "greeting" in result.columns
    assert result["greeting"].to_list() == ["Hello Alice!", "Hello Bob!"]


def test_add_expr_step(small_df):
    """Test AddExprStep (vectorized)."""
    step = AddExprStep(
        col="doubled",
        expr=pl.col("value") * 2
    )
    
    result = step.transform(small_df)
    
    assert "doubled" in result.columns
    assert result["doubled"].to_list() == [20, 40]


def test_filter_where_step(sample_df):
    """Test FilterWhereStep."""
    step = FilterWhereStep(
        predicate=lambda df: df["score"] > 0.5,
        requires={"score"}
    )
    
    result = step.transform(sample_df)
    
    assert len(result) == 3  # Only rows with score > 0.5
    assert all(score > 0.5 for score in result["score"].to_list())


def test_cross_with_step(small_df):
    """Test CrossWithStep."""
    step = CrossWithStep(
        col="version",
        values=["v1", "v2"]
    )
    
    result = step.transform(small_df)
    
    assert len(result) == 4  # 2 original rows × 2 versions
    assert "version" in result.columns
    assert set(result["version"].to_list()) == {"v1", "v2"}


def test_expand_by_step(small_df):
    """Test ExpandByStep."""
    step = ExpandByStep(factor=3)
    
    result = step.transform(small_df)
    
    assert len(result) == 6  # 2 original rows × 3
    assert result["name"].to_list() == ["Alice", "Bob", "Alice", "Bob", "Alice", "Bob"]


def test_sample_category_step():
    """Test SampleCategoryStep."""
    df = pl.DataFrame({"id": [1, 2, 3]})
    
    step = SampleCategoryStep(
        col="category",
        values=["A", "B", "C"]
    )
    
    result = step.transform(df)
    
    assert "category" in result.columns
    assert len(result) == 3
    assert all(cat in ["A", "B", "C"] for cat in result["category"].to_list())


def test_map_generate_step(small_df):
    """Test MapGenerateStep."""
    step = MapGenerateStep(
        col="sum_values",
        fn=lambda df: df["value"].sum()
    )
    
    result = step.transform(small_df)
    
    assert "sum_values" in result.columns
    assert result["sum_values"].to_list() == [30, 30]  # Sum is broadcast


def test_map_generate_multi_step(small_df):
    """Test MapGenerateMultiStep."""
    step = MapGenerateMultiStep(
        cols=["min_value", "max_value"],
        fn=lambda df: {
            "min_value": df["value"].min(),
            "max_value": df["value"].max()
        }
    )
    
    result = step.transform(small_df)
    
    assert "min_value" in result.columns
    assert "max_value" in result.columns
    assert result["min_value"].to_list() == [10, 10]
    assert result["max_value"].to_list() == [20, 20]


def test_step_error_handling():
    """Test error handling in steps."""
    df = pl.DataFrame({"id": [1, 2, 3]})
    
    # Step that will fail on some rows
    def failing_transform_row(row):
        if row["id"] == 2:
            raise ValueError("Test error")
        result = row.copy()
        result["result"] = f"ok_{row['id']}"
        return result
    
    # Create a custom step for testing
    from src.peche.base import RowIndependentStep
    from typing import Dict, Any, Literal
    
    class FailingStep(RowIndependentStep):
        def __init__(self):
            super().__init__(col="result", continue_on_error=True)
        
        @property
        def operation_type(self) -> Literal["add_column"]:
            return "add_column"
        
        def transform_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
            return failing_transform_row(row)
    
    step = FailingStep()
    result = step.transform(df)
    
    assert len(result) == 3
    assert result["result"].to_list() == ["ok_1", None, "ok_3"]  # Failed row has None
