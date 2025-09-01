"""
Test base abstractions.
"""

import polars as pl
import pytest
from typing import Set, Dict, Any, Literal

from src.peche.base import Step, RowIndependentStep, DataFrameOperationStep


class DummyStep(Step):
    """Test implementation of Step."""
    
    def __init__(self, col: str = "test", **kwargs):
        super().__init__(col=col, **kwargs)
    
    @property
    def operation_type(self) -> Literal["add_column"]:
        return "add_column"
    
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(pl.lit("test").alias(self.col))


class DummyRowIndependentStep(RowIndependentStep):
    """Test implementation of RowIndependentStep."""
    
    def __init__(self, col: str = "row_test", **kwargs):
        super().__init__(col=col, **kwargs)
    
    @property
    def operation_type(self) -> Literal["add_column"]:
        return "add_column"
    
    def transform_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        result = row.copy()
        result[self.col] = f"processed_{row.get('id', 0)}"
        return result


class DummyDataFrameOperationStep(DataFrameOperationStep):
    """Test implementation of DataFrameOperationStep."""
    
    def __init__(self, col: str = "df_test", **kwargs):
        super().__init__(col=col, **kwargs)
    
    @property
    def operation_type(self) -> Literal["add_column"]:
        return "add_column"
    
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(pl.len().alias(self.col))


def test_step_basic():
    """Test basic Step functionality."""
    step = DummyStep(col="output")
    
    assert step.col == "output"
    assert step.provides == {"output"}
    assert step.requires == set()
    assert step.operation_type == "add_column"


def test_step_requires_provides():
    """Test requires/provides functionality."""
    step = DummyStep(col="output", requires={"input"})
    
    assert step.requires == {"input"}
    assert step.provides == {"output"}


def test_row_independent_step():
    """Test RowIndependentStep."""
    step = DummyRowIndependentStep(col="processed")
    df = pl.DataFrame({"id": [1, 2, 3]})
    
    result = step.transform(df)
    
    assert "processed" in result.columns
    assert result["processed"].to_list() == ["processed_1", "processed_2", "processed_3"]


def test_row_independent_step_parallel():
    """Test RowIndependentStep with parallelization."""
    step = DummyRowIndependentStep(col="processed").parallel(2)
    df = pl.DataFrame({"id": [1, 2, 3]})
    
    assert step.is_parallel
    assert step._max_workers == 2
    
    result = step.transform(df)
    
    assert "processed" in result.columns
    assert len(result) == 3


def test_dataframe_operation_step():
    """Test DataFrameOperationStep."""
    step = DummyDataFrameOperationStep(col="count")
    df = pl.DataFrame({"id": [1, 2, 3]})
    
    result = step.transform(df)
    
    assert "count" in result.columns
    assert result["count"].to_list() == [3, 3, 3]  # Length of DataFrame


def test_step_repr():
    """Test Step __repr__ method."""
    step = DummyStep(col="output", requires={"input"})
    repr_str = repr(step)
    
    assert "DummyStep" in repr_str
    assert "requires" in repr_str
    assert "provides" in repr_str
