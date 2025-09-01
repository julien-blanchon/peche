"""
Tests for LLMText step with new architecture.
"""

from unittest.mock import Mock, patch

import polars as pl
import pytest
from src.peche import Pipeline
from src.peche.steps import LLMTextStep
from src.peche.steps.llm_steps import TextResponse


class TestLLMText:
    """Test LLMTextStep functionality."""

    def test_init_basic(self):
        """Test basic initialization."""
        step = LLMTextStep("summary", "Summarize: {{text}}")

        assert step.col == "summary"
        assert step.prompt_template == "Summarize: {{text}}"
        assert step.temperature == 0.7
        assert step.image_columns == []
        assert step.provides == {"summary"}
        assert step.requires == {"text"}  # Auto-detected

    def test_init_with_parameters(self):
        """Test initialization with all parameters."""
        step = LLMTextStep(
            col="response",
            prompt_template="Generate: {{prompt}}",
            requires={"prompt"},
            temperature=0.5,
            image_columns=["image_url"],
            continue_on_error=False,
        )

        assert step.col == "response"
        assert step.temperature == 0.5
        assert step.image_columns == ["image_url"]
        assert step.provides == {"response"}
        assert step.requires == {"prompt", "image_url"}
        assert not step.continue_on_error

    def test_emoji(self):
        """Test emoji property."""
        step = LLMTextStep("col", "prompt")
        assert step.emoji == "✍️"

    def test_auto_detect_requires_(self):
        """Test auto-detection of template variables."""
        step = LLMTextStep("result", "Process {{input_text}} with {{style}} approach.")
        assert step.requires == {"input_text", "style"}

    def test_create_multimodal_content_text_only(self):
        """Test multimodal content creation with text only."""
        step = LLMTextStep("col", "prompt")
        content = step._create_multimodal_content("Hello world", {})

        expected = [{"type": "text", "text": "Hello world"}]
        assert content == expected

    def test_create_multimodal_content_with_images(self):
        """Test multimodal content creation with images."""
        step = LLMTextStep("col", "prompt", image_columns=["img1", "img2"])
        row_data = {
            "img1": "https://example.com/image1.jpg",
            "img2": "https://example.com/image2.jpg",
        }
        content = step._create_multimodal_content("Describe images", row_data)

        expected = [
            {"type": "text", "text": "Describe images"},
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/image1.jpg"},
            },
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/image2.jpg"},
            },
        ]
        assert content == expected

    def test_create_multimodal_content_missing_image(self):
        """Test multimodal content creation with missing image."""
        step = LLMTextStep("col", "prompt", image_columns=["img1"])
        row_data = {}  # No image data
        content = step._create_multimodal_content("Describe", row_data)

        # Should only include text when image is missing
        expected = [{"type": "text", "text": "Describe"}]
        assert content == expected

    def test_create_multimodal_content_invalid_url(self):
        """Test multimodal content creation with invalid image URL."""
        step = LLMTextStep("col", "prompt", image_columns=["img1"])
        row_data = {"img1": "invalid-url"}

        with pytest.raises(ValueError, match="Image URL must start with http"):
            step._create_multimodal_content("Describe", row_data)

    @patch("src.peche.mixins.llm.instructor")
    @patch("src.peche.mixins.llm.OpenAI")
    @patch("src.peche.mixins.llm.load_dotenv")
    def test_process_single_row_text_only(
        self, mock_load_dotenv, mock_openai, mock_instructor
    ):
        """Test processing single row with text-only prompt."""
        # Mock the client and response
        mock_client = Mock()
        mock_response = Mock()
        mock_response.text = "Generated text response"
        mock_client.chat.completions.create.return_value = mock_response
        mock_instructor.from_openai.return_value = mock_client

        step = LLMTextStep("summary", "Summarize: {{content}}")

        row_data = {"content": "Original text to summarize"}
        result = step.transform_row(row_data)

        # Verify client was called correctly
        mock_client.chat.completions.create.assert_called_once()

        call_args = mock_client.chat.completions.create.call_args
        assert call_args[1]["model"] == "gpt-4o-mini"  # No images
        assert call_args[1]["response_model"] == TextResponse
        assert call_args[1]["temperature"] == 0.7

        # Check message content
        messages = call_args[1]["messages"]
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == [
            {"type": "text", "text": "Summarize: Original text to summarize"}
        ]

        # Check result
        expected = {
            "content": "Original text to summarize",
            "summary": "Generated text response",
        }
        assert result == expected

    @patch("src.peche.mixins.llm.instructor")
    @patch("src.peche.mixins.llm.OpenAI")
    @patch("src.peche.mixins.llm.load_dotenv")
    def test_process_single_row_with_images(
        self, mock_load_dotenv, mock_openai, mock_instructor
    ):
        """Test processing single row with images."""
        # Mock the client and response
        mock_client = Mock()
        mock_response = Mock()
        mock_response.text = "Image description"
        mock_client.chat.completions.create.return_value = mock_response
        mock_instructor.from_openai.return_value = mock_client

        step = LLMTextStep(
            "description", "Describe: {{prompt}}", image_columns=["image"]
        )

        row_data = {
            "prompt": "What do you see?",
            "image": "https://example.com/image.jpg",
        }
        result = step.transform_row(row_data)

        # Verify correct model was used for images
        call_args = mock_client.chat.completions.create.call_args
        assert call_args[1]["model"] == "gpt-4o"  # Has images

        # Check multimodal content
        messages = call_args[1]["messages"]
        content = messages[0]["content"]
        assert len(content) == 2
        assert content[0]["type"] == "text"
        assert content[1]["type"] == "image_url"

        # Check result
        expected = {
            "prompt": "What do you see?",
            "image": "https://example.com/image.jpg",
            "description": "Image description",
        }
        assert result == expected

    def test_parallelization(self):
        """Test parallelization functionality."""
        step = LLMTextStep("result", "Process: {{text}}").parallel(3)

        assert step.is_parallel
        assert step._max_workers == 3

    def test_text_response_model(self):
        """Test TextResponse Pydantic model."""
        response = TextResponse(text="Hello world")
        assert response.text == "Hello world"

        # Test model dump
        data = response.model_dump()
        assert data == {"text": "Hello world"}

        # Test from dict
        response2 = TextResponse.model_validate({"text": "Another text"})
        assert response2.text == "Another text"


class TestLLMTextIntegration:
    """Integration tests for LLMTextStep."""

    @patch("src.peche.mixins.llm.instructor")
    @patch("src.peche.mixins.llm.OpenAI")
    @patch("src.peche.mixins.llm.load_dotenv")
    def test_pipeline_integration(self, mock_load_dotenv, mock_openai, mock_instructor):
        """Test LLMTextStep in a pipeline."""
        # Mock the client and response
        mock_client = Mock()
        mock_response = Mock()
        mock_response.text = "Mocked response"
        mock_client.chat.completions.create.return_value = mock_response
        mock_instructor.from_openai.return_value = mock_client

        # Create pipeline with LLMTextStep
        step = LLMTextStep("summary", "Summarize: {{text}}")
        pipeline = Pipeline([step], verbose=False)

        # Test data
        df = pl.DataFrame({"id": [1, 2], "text": ["First text", "Second text"]})

        result = pipeline.run(df)

        assert result.success
        assert "summary" in result.data.columns
        assert result.data["summary"].to_list() == [
            "Mocked response",
            "Mocked response",
        ]

    @pytest.mark.integration
    def test_real_llm_text_call(self):
        """Test actual LLM text generation."""
        df = pl.DataFrame({"topic": ["artificial intelligence", "climate change"]})

        step = LLMTextStep(
            col="summary",
            prompt_template="Write a brief summary about {{topic}} in one sentence.",
            temperature=0.1,
        )

        result = step.transform(df)

        assert "summary" in result.columns
        assert len(result) == 2

        # Check that we got text responses
        summaries = result["summary"].to_list()
        for summary in summaries:
            assert isinstance(summary, str)
            assert len(summary) > 10  # Should be substantial text
