"""
Test core functionality.
"""

import polars as pl
from src.peche import seed, append_row


def test_seed():
    """Test seed function."""
    df = seed(n=10, seed=42)
    
    assert len(df) == 10
    assert "id" in df.columns
    assert df["id"].to_list() == list(range(1, 11))


def test_append_row():
    """Test append_row function."""
    df = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
    
    # Test adding row with same columns
    result = append_row(df, {"a": 5, "b": 6})
    assert len(result) == 3
    assert result["a"].to_list() == [1, 2, 5]
    assert result["b"].to_list() == [3, 4, 6]
    
    # Test adding row with new column
    result = append_row(df, {"a": 5, "c": 7})
    assert len(result) == 3
    assert "c" in result.columns
