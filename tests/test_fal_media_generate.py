"""
Tests for FalMediaGenerate step with new architecture.
"""

import pytest
from unittest.mock import patch, MagicMock
import polars as pl

from src.peche.steps import FalMediaGenerateStep
from src.peche import Pipeline


class TestFalMediaGenerate:
    """Test suite for FalMediaGenerateStep."""
    
    def test_init_basic(self):
        """Test basic initialization."""
        step = FalMediaGenerateStep("media_url")
        assert step.col == "media_url"
        assert step.model == "fal-ai/flux-pro/kontext"
        assert step.parameters == {}
        assert step.output_extractor is None
        assert callable(step._extractor)  # Should have default extractor
        assert step.continue_on_error is True
        assert step.provides == {"media_url"}
        assert step.requires == set()
    
    def test_init_with_parameters(self):
        """Test initialization with custom parameters."""
        parameters = {
            "prompt": "{{description}}",
            "image_url": "{{image}}",
            "duration": "10",
            "cfg_scale": 0.7
        }
        
        def custom_extractor(result):
            return result['custom']['path']
        
        step = FalMediaGenerateStep(
            "video_url",
            model="fal-ai/kling-video/v2.1/master/image-to-video",
            parameters=parameters,
            output_extractor=custom_extractor
        )
        assert step.col == "video_url"
        assert step.model == "fal-ai/kling-video/v2.1/master/image-to-video"
        assert step.parameters == parameters
        assert step.output_extractor == custom_extractor
        assert step._extractor == custom_extractor
        assert step.requires == {"description", "image"}  # Auto-detected from templates
    
    def test_emoji_selection(self):
        """Test emoji selection based on media type."""
        test_cases = [
            ("fal-ai/flux-pro/kontext", "🎨"),  # image
            ("fal-ai/kling-video/v2.1/master/image-to-video", "🎬"),  # video
            ("fal-ai/elevenlabs/tts/eleven-v3", "🎵"),  # audio
            ("unknown/model", "🤖")  # unknown
        ]
        
        for model, expected_emoji in test_cases:
            step = FalMediaGenerateStep("media_url", model=model)
            assert step.emoji == expected_emoji
    
    def test_template_variable_extraction(self):
        """Test template variable extraction."""
        step = FalMediaGenerateStep(
            "media_url",
            parameters={
                "prompt": "{{description}}",
                "image_url": "{{image}}",
                "nested": {
                    "subject": "{{subject}}",
                    "list_param": ["{{item1}}", "{{item2}}"]
                }
            }
        )
        assert step.requires == {"description", "image", "subject", "item1", "item2"}
    
    def test_render_parameters_basic(self):
        """Test basic parameter rendering."""
        step = FalMediaGenerateStep(
            "media_url",
            parameters={"prompt": "{{description}}", "duration": "5"}
        )
        row_data = {"description": "A beautiful sunset"}
        rendered = step._render_parameters(row_data)
        assert rendered["prompt"] == "A beautiful sunset"
        assert rendered["duration"] == "5"
    
    def test_render_parameters_nested(self):
        """Test nested parameter rendering."""
        step = FalMediaGenerateStep(
            "media_url",
            parameters={
                "prompt": "{{description}}",
                "config": {
                    "image_url": "{{image}}",
                    "settings": ["{{setting1}}", "{{setting2}}"]
                }
            }
        )
        row_data = {
            "description": "Test media",
            "image": "http://example.com/image.jpg",
            "setting1": "value1",
            "setting2": "value2"
        }
        rendered = step._render_parameters(row_data)
        assert rendered["prompt"] == "Test media"
        assert rendered["config"]["image_url"] == "http://example.com/image.jpg"
        assert rendered["config"]["settings"] == ["value1", "value2"]
    
    def test_default_extractors(self):
        """Test default extractor functions for different models."""
        test_cases = [
            # Image models
            ("fal-ai/flux-pro/kontext", {"images": [{"url": "test.jpg"}]}, "test.jpg"),
            ("fal-ai/qwen-image", {"image": {"url": "test.jpg"}}, "test.jpg"),
            ("fal-ai/nano-banana", {"images": [{"url": "test.jpg"}]}, "test.jpg"),
            
            # Video models
            ("fal-ai/kling-video/v2.1/master/image-to-video", {"videos": [{"url": "test.mp4"}]}, "test.mp4"),
            ("fal-ai/wan-pro/image-to-video", {"video": {"url": "test.mp4"}}, "test.mp4"),
            ("fal-ai/veo3", {"video": {"url": "test.mp4"}}, "test.mp4"),
            ("moonvalley/marey/i2v", {"output": {"url": "test.mp4"}}, "test.mp4"),
            
            # Audio models
            ("fal-ai/elevenlabs/tts/eleven-v3", {"audio_url": {"url": "test.mp3"}}, "test.mp3"),
            ("fal-ai/lyria2", {"audio": {"url": "test.mp3"}}, "test.mp3"),
            ("sonauto/v2/text-to-music", {"audio_file": {"url": "test.mp3"}}, "test.mp3"),
        ]
        
        for model, test_result, expected_url in test_cases:
            step = FalMediaGenerateStep("media_url", model=model)
            extracted_url = step._extractor(test_result)
            assert extracted_url == expected_url
    
    def test_fallback_extractor(self):
        """Test fallback extractor for unknown models."""
        step = FalMediaGenerateStep("media_url", model="unknown/model")
        
        # Test various formats that fallback should handle
        test_cases = [
            ({"video": {"url": "test1.mp4"}}, "test1.mp4"),
            ({"video": "test2.mp4"}, "test2.mp4"),
            ({"videos": [{"url": "test3.mp4"}]}, "test3.mp4"),
            ({"images": [{"url": "test4.jpg"}]}, "test4.jpg"),
            ({"image": {"url": "test5.jpg"}}, "test5.jpg"),
            ({"audio": {"url": "test6.mp3"}}, "test6.mp3"),
            ({"audio_url": {"url": "test7.mp3"}}, "test7.mp3"),
            ({"output": {"url": "test8.mp4"}}, "test8.mp4"),
            ({"url": "test9.mp4"}, "test9.mp4"),
        ]
        
        for test_result, expected_url in test_cases:
            extracted_url = step._extractor(test_result)
            assert extracted_url == expected_url
    
    def test_custom_extractor(self):
        """Test custom extractor function."""
        def custom_extractor(result):
            return result['custom']['nested']['media_url']
        
        step = FalMediaGenerateStep("media_url", output_extractor=custom_extractor)
        test_result = {"custom": {"nested": {"media_url": "custom.mp4"}}}
        extracted_url = step._extractor(test_result)
        assert extracted_url == "custom.mp4"
    
    @patch('src.peche.steps.external_steps.fal_client')
    @patch('src.peche.steps.external_steps.load_dotenv')
    def test_process_single_row_success(self, mock_load_dotenv, mock_fal_client):
        """Test successful single row processing."""
        # Mock fal_client response
        mock_fal_client.run.return_value = {
            "images": [{"url": "http://example.com/generated_image.jpg"}]
        }
        
        step = FalMediaGenerateStep(
            "image_url",
            parameters={"prompt": "{{description}}"}
        )
        
        row_data = {"id": 1, "description": "A beautiful sunset"}
        
        result = step.transform_row(row_data)
        
        assert result["id"] == 1
        assert result["description"] == "A beautiful sunset"
        assert result["image_url"] == "http://example.com/generated_image.jpg"
        
        # Verify fal_client was called with correct parameters
        mock_fal_client.run.assert_called_once_with(
            "fal-ai/flux-pro/kontext",
            arguments={"prompt": "A beautiful sunset"}
        )
    
    @patch('src.peche.steps.external_steps.fal_client')
    @patch('src.peche.steps.external_steps.load_dotenv')
    def test_integration_with_pipeline(self, mock_load_dotenv, mock_fal_client):
        """Test integration with pipeline execution."""
        # Mock fal_client response
        mock_fal_client.run.return_value = {
            "images": [{"url": "http://example.com/image1.jpg"}]
        }
        
        step = FalMediaGenerateStep(
            "image_url",
            parameters={"prompt": "{{description}}"},
            continue_on_error=False
        )
        
        df = pl.DataFrame({
            "id": [1, 2],
            "description": ["Sunset over mountains", "Ocean waves"]
        })
        
        pipeline = Pipeline([step], verbose=False)
        result = pipeline.run(df)
        
        assert result.success
        assert len(result.data) == 2
        assert "image_url" in result.data.columns
        assert result.data["image_url"].to_list() == [
            "http://example.com/image1.jpg",
            "http://example.com/image1.jpg"
        ]
    
    @patch('src.peche.steps.external_steps.fal_client')
    @patch('src.peche.steps.external_steps.load_dotenv')
    def test_parallel_processing(self, mock_load_dotenv, mock_fal_client):
        """Test parallel processing with multiple workers."""
        # Mock fal_client response
        mock_fal_client.run.return_value = {
            "images": [{"url": "http://example.com/image.jpg"}]
        }
        
        step = FalMediaGenerateStep(
            "image_url",
            parameters={"prompt": "{{description}}"}
        ).parallel(3)
        
        assert step.is_parallel
        assert step._max_workers == 3
        
        df = pl.DataFrame({
            "id": list(range(1, 6)),
            "description": [f"Image {i}" for i in range(1, 6)]
        })
        
        pipeline = Pipeline([step], verbose=False)
        result = pipeline.run(df)
        
        assert result.success
        assert len(result.data) == 5
        assert all(url == "http://example.com/image.jpg" for url in result.data["image_url"])
        
        # Verify fal_client was called 5 times
        assert mock_fal_client.run.call_count == 5


def test_fal_media_generate_repr():
    """Test string representation."""
    step = FalMediaGenerateStep("media_url")
    repr_str = repr(step)
    assert "FalMediaGenerateStep" in repr_str
    assert "media_url" in repr_str
