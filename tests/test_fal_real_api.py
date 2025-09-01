"""
Real API integration tests for FAL media generation using the new architecture.
"""

import pytest
import polars as pl
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.peche.steps import FalMediaGenerateStep
from src.peche import Pipeline


# Model configurations using EXACT examples from documentation
REAL_API_CONFIGS = [
    # Image Models (fast and reliable)
    {
        "name": "flux-pro-kontext",
        "model": "fal-ai/flux-pro/kontext",
        "data": {
            "prompt": "A beautiful sunset over the mountains"
        },
        "media_type": "image"
    },
    {
        "name": "nano-banana",
        "model": "fal-ai/nano-banana",
        "data": {
            "prompt": "A serene lake at dawn"
        },
        "media_type": "image"
    },
    
    # Video Models (slower)
    {
        "name": "kling-video-v2-master",
        "model": "fal-ai/kling-video/v2/master/image-to-video",
        "data": {
            "prompt": "slow-motion sequence captures the catastrophic implosion of a skyscraper",
            "image_url": "https://fal.media/files/elephant/test-image.jpg"
        },
        "media_type": "video"
    },
    {
        "name": "veo3-fast",
        "model": "fal-ai/veo3/fast",
        "data": {
            "prompt": "A bird flying over a calm ocean"
        },
        "media_type": "video"
    },
    
    # Audio Models
    {
        "name": "elevenlabs-tts-v3",
        "model": "fal-ai/elevenlabs/tts/eleven-v3",
        "data": {
            "text": "Hello, this is a test of the text-to-speech system.",
            "voice": "pNInz6obpgDQGcFmaJgB"  # Adam voice
        },
        "media_type": "audio"
    },
]


class TestRealAPIIntegration:
    """Integration tests with real fal.ai API calls."""
    
    @pytest.mark.slow
    @pytest.mark.integration
    @pytest.mark.real_api
    def test_single_fast_model(self):
        """Test one fast model to verify basic functionality."""
        # Use nano-banana as it's typically fast and cheap
        config = next(c for c in REAL_API_CONFIGS if c["name"] == "nano-banana")
        
        step = FalMediaGenerateStep(
            f"{config['media_type']}_url",
            model=config["model"],
            parameters=config["data"],
            continue_on_error=False
        )
        
        df = pl.DataFrame({"id": [1]})
        pipeline = Pipeline([step], verbose=True)
        
        result = pipeline.run(df)
        
        assert result.success, f"Pipeline failed: {result.error}"
        assert len(result.data) == 1
        
        # Verify the URL is valid
        media_url = result.data[f"{config['media_type']}_url"][0]
        assert media_url is not None
        assert isinstance(media_url, str)
        assert media_url.startswith("http")
        
        print(f"✅ {config['name']} generated: {media_url}")
    
    @pytest.mark.slow
    @pytest.mark.integration
    @pytest.mark.real_api
    def test_parallel_fal_generation(self):
        """Test parallel FAL media generation."""
        # Test with multiple image models in parallel
        df = pl.DataFrame({
            "id": [1, 2],
            "prompt": ["A mountain landscape", "A city skyline"]
        })
        
        step = FalMediaGenerateStep(
            "image_url",
            model="fal-ai/nano-banana",
            parameters={"prompt": "{{prompt}}"}
        ).parallel(2)  # Use 2 workers
        
        assert step.is_parallel
        assert step._max_workers == 2
        
        pipeline = Pipeline([step], verbose=True)
        result = pipeline.run(df)
        
        assert result.success, f"Pipeline failed: {result.error}"
        assert len(result.data) == 2
        
        # Verify both URLs are valid
        urls = result.data["image_url"].to_list()
        for url in urls:
            assert url is not None
            assert isinstance(url, str)
            assert url.startswith("http")
        
        print(f"✅ Parallel generation completed: {urls}")
    
    @pytest.mark.slow
    @pytest.mark.integration
    @pytest.mark.real_api
    def test_template_parameter_rendering(self):
        """Test template parameter rendering with real API."""
        df = pl.DataFrame({
            "style": ["photorealistic", "cartoon"],
            "subject": ["cat", "dog"],
            "setting": ["garden", "beach"]
        })
        
        step = FalMediaGenerateStep(
            "image_url",
            model="fal-ai/nano-banana",
            parameters={
                "prompt": "A {{style}} {{subject}} in a {{setting}}"
            }
        )
        
        # Verify auto-detection
        assert step.requires == {"style", "subject", "setting"}
        
        pipeline = Pipeline([step], verbose=True)
        result = pipeline.run(df)
        
        assert result.success, f"Pipeline failed: {result.error}"
        assert len(result.data) == 2
        
        # Verify URLs
        urls = result.data["image_url"].to_list()
        for url in urls:
            assert url is not None
            assert url.startswith("http")
        
        print(f"✅ Template rendering test: {urls}")
    
    def test_media_type_detection(self):
        """Test that media type detection works correctly for all models."""
        for config in REAL_API_CONFIGS:
            step = FalMediaGenerateStep("media_url", model=config["model"])
            
            # Verify media type is detected correctly (using emoji as proxy)
            expected_emojis = {"image": "🎨", "video": "🎬", "audio": "🎵"}
            expected_emoji = expected_emojis[config["media_type"]]
            assert step.emoji == expected_emoji, \
                f"Emoji mismatch for {config['name']}: expected {expected_emoji}, got {step.emoji}"
            
            # Verify extractor is callable
            assert callable(step._extractor), f"Extractor not callable for {config['name']}"
            
            print(f"✅ {config['name']}: {config['media_type']} -> {step.emoji}")
    
    @pytest.mark.slow
    @pytest.mark.integration
    @pytest.mark.real_api
    def test_error_recovery_with_real_api(self):
        """Test error recovery with real API calls."""
        df = pl.DataFrame({
            "prompt": ["Valid prompt", ""],  # Empty prompt might cause error
        })
        
        step = FalMediaGenerateStep(
            "image_url",
            model="fal-ai/nano-banana",
            parameters={"prompt": "{{prompt}}"},
            continue_on_error=True
        )
        
        pipeline = Pipeline([step], verbose=True)
        result = pipeline.run(df)
        
        # Should succeed with error recovery
        assert result.success
        assert len(result.data) == 2
        
        # Check that at least one succeeded
        urls = result.data["image_url"].to_list()
        successful_urls = [url for url in urls if url is not None]
        assert len(successful_urls) >= 1
        
        print(f"✅ Error recovery test: {len(successful_urls)}/2 succeeded")


# Helper function to run real API tests manually
def run_real_api_tests():
    """Helper function to run real API tests manually."""
    import sys
    import os
    
    # Check if API key is set
    if not os.getenv("FAL_KEY"):
        print("❌ FAL_KEY environment variable not set!")
        print("   Please set your fal.ai API key:")
        print("   export FAL_KEY='your-api-key-here'")
        sys.exit(1)
    
    print("🧪 Running Real fal.ai API Integration Tests")
    print("=" * 80)
    print(f"📊 Testing {len(REAL_API_CONFIGS)} models with documentation examples")
    print("⚠️  This will make real API calls and may take several minutes")
    print("💰 This will consume API credits")
    print()
    
    try:
        test_instance = TestRealAPIIntegration()
        
        print("1. Testing media type detection...")
        test_instance.test_media_type_detection()
        print("✅ Media type detection test passed\n")
        
        print("2. Testing single fast model...")
        test_instance.test_single_fast_model()
        print("✅ Single model test passed\n")
        
        print("3. Testing parallel generation...")
        test_instance.test_parallel_fal_generation()
        print("✅ Parallel generation test passed\n")
        
        print("4. Testing template rendering...")
        test_instance.test_template_parameter_rendering()
        print("✅ Template rendering test passed\n")
        
        print("5. Testing error recovery...")
        test_instance.test_error_recovery_with_real_api()
        print("✅ Error recovery test passed\n")
        
        print("🎉 All real API integration tests completed!")
        
    except Exception as e:
        print(f"❌ Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    run_real_api_tests()
