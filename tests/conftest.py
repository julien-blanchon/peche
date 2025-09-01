"""
Test configuration and fixtures.
"""

import pytest
import polars as pl
from pydantic import BaseModel

from src.peche import seed


@pytest.fixture
def sample_df():
    """Create a sample DataFrame for testing."""
    df = seed(n=5)
    df = df.with_columns([
        pl.Series("text", [
            "This is great content!",
            "Poor quality text here", 
            "Amazing work, very impressed",
            "Not so good content",
            "Excellent quality material"
        ]),
        pl.Series("score", [0.8, 0.3, 0.9, 0.4, 0.85])
    ])
    return df


@pytest.fixture
def small_df():
    """Create a small DataFrame for testing."""
    return pl.DataFrame({
        "id": [1, 2],
        "name": ["Alice", "Bob"],
        "value": [10, 20]
    })


class SentimentModel(BaseModel):
    """Test model for LLM steps."""
    score: float
    label: str


class SimpleModel(BaseModel):
    """Simple test model."""
    result: str


@pytest.fixture
def sentiment_model():
    """Sentiment analysis model for testing."""
    return SentimentModel


@pytest.fixture
def simple_model():
    """Simple model for testing."""
    return SimpleModel
