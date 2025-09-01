"""
Test LLM steps (requires API keys).
"""

import pytest
import polars as pl
from pydantic import BaseModel

from src.peche.steps import LLMJsonStep, LLMTextStep


class SentimentResult(BaseModel):
    """Test model for sentiment analysis."""
    sentiment: str
    confidence: float


@pytest.mark.integration
def test_llm_json_step():
    """Test LLMJsonStep with real API."""
    df = pl.DataFrame({
        "text": ["I love this product!", "This is terrible."]
    })
    
    step = LLMJsonStep(
        col="sentiment",
        prompt_template="Analyze sentiment of: {{ text }}. Return sentiment (positive/negative) and confidence (0-1).",
        response_model=SentimentResult,
        temperature=0.1
    )
    
    result = step.transform(df)
    
    assert "sentiment" in result.columns
    assert len(result) == 2
    
    # Check that we got valid responses
    sentiments = result["sentiment"].to_list()
    for sentiment in sentiments:
        assert isinstance(sentiment, dict)
        assert "sentiment" in sentiment
        assert "confidence" in sentiment


@pytest.mark.integration
def test_llm_text_step():
    """Test LLMTextStep with real API."""
    df = pl.DataFrame({
        "topic": ["artificial intelligence", "climate change"]
    })
    
    step = LLMTextStep(
        col="summary",
        prompt_template="Write a brief summary about {{ topic }} in one sentence.",
        temperature=0.1
    )
    
    result = step.transform(df)
    
    assert "summary" in result.columns
    assert len(result) == 2
    
    # Check that we got text responses
    summaries = result["summary"].to_list()
    for summary in summaries:
        assert isinstance(summary, str)
        assert len(summary) > 10  # Should be substantial text


@pytest.mark.integration
def test_llm_step_parallel():
    """Test LLM step with parallelization."""
    df = pl.DataFrame({
        "text": ["Good", "Bad", "Okay", "Great"]
    })
    
    step = LLMTextStep(
        col="expanded",
        prompt_template="Expand this word into a sentence: {{ text }}",
        temperature=0.1
    ).parallel(2)
    
    assert step.is_parallel
    assert step._max_workers == 2
    
    result = step.transform(df)
    
    assert "expanded" in result.columns
    assert len(result) == 4


@pytest.mark.integration  
def test_llm_step_auto_requires():
    """Test that LLM steps auto-detect template variables."""
    step = LLMTextStep(
        col="result",
        prompt_template="Process {{ input_text }} with {{ style }} approach.",
        temperature=0.1
    )
    
    assert step.requires == {"input_text", "style"}


def test_llm_step_without_api():
    """Test LLM step behavior without API (should fail gracefully)."""
    df = pl.DataFrame({"text": ["test"]})
    
    step = LLMTextStep(
        col="result",
        prompt_template="Process: {{ text }}",
        continue_on_error=True
    )
    
    # This should handle the error gracefully if no API key
    try:
        result = step.transform(df)
        # If it succeeds, check the result
        assert "result" in result.columns
    except Exception as e:
        # If it fails due to missing API key, that's expected
        assert "api" in str(e).lower() or "key" in str(e).lower() or "openai" in str(e).lower()
