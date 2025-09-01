#!/usr/bin/env python3
"""
FAL Unified Media Generation Demo - New Peche Architecture
==========================================================

Demonstrates the unified FalMediaGenerateStep for all media types:
- Image generation with various models
- Video generation (text-to-video and image-to-video)
- Audio generation (text-to-speech and music)
- Mixed media pipelines with sequential dependencies
- Auto-detection of template variables from parameters
- Clean parallelization with .parallel() API
"""

import os
import pathlib
import sys

import polars as pl

sys.path.append(os.path.join(pathlib.Path(__file__).parent, "..", "src"))

from peche import FalMediaGenerateStep, Pipeline, SampleCategoryStep, TemplateStep, seed


def demo_image_generation():
    """Demo image generation with different models using new architecture."""
    print("🎨 Demo 1: Image Generation - New Architecture")
    print("=" * 48)

    # Create sample prompts for image generation
    df = pl.DataFrame({
        "id": range(1, 4),
        "prompt": [
            "A majestic dragon flying over a medieval castle at sunset",
            "A futuristic city with flying cars and neon lights",
            "A serene forest path with dappled sunlight filtering through trees",
        ],
        "style": ["fantasy", "sci-fi", "nature"],
    })

    print("📊 Input data:")
    print(df)
    print()

    # Create pipeline with image generation
    pipeline = Pipeline(
        [
            # Enhance prompts with style information (auto-detects variables!)
            TemplateStep(
                "enhanced_prompt", "{{prompt}}, {{style}} style, high quality, detailed"
            ),
            FalMediaGenerateStep(
                col="image_url",
                model="fal-ai/qwen-image",
                parameters={
                    "prompt": "{{enhanced_prompt}}",  # Auto-detects requirement!
                    "image_size": "square_hd",
                    "num_inference_steps": 20,
                },
            ).parallel(2),  # Clean parallelization API!
        ],
        verbose=True,
    )

    print("🎣 Pipeline:")
    print(pipeline)
    print()

    # Run pipeline
    result = pipeline.run(df)

    if result.success:
        print("✅ Pipeline completed successfully!")
        print("📊 Generated images:")
        print(result.data.select(["id", "style", "enhanced_prompt", "image_url"]))

        result.data.write_csv("demo/output/unified_image_generation.csv")
        print("💾 Results saved to demo/output/unified_image_generation.csv")
    else:
        print(f"❌ Pipeline failed: {result.error}")

    return result


def demo_mixed_media_pipeline():
    """Demo mixed media pipeline generating multiple types with new architecture."""
    print("\n🎭 Demo 2: Mixed Media Pipeline - New Architecture")
    print("=" * 52)

    # Create smaller data (limit to 2 for video generation)
    df = seed(2)

    # Add content descriptions
    pipeline_setup = Pipeline(
        [
            SampleCategoryStep("content_type", ["product", "nature", "abstract"]),
            # Generate descriptions based on content type (auto-detects variables!)
            TemplateStep(
                "description",
                """
                {%- if content_type == "product" -%}
                A sleek, modern {{["smartphone", "laptop", "watch", "headphones"]|random}} with elegant lighting and premium materials
                {%- elif content_type == "nature" -%}
                A {{["forest", "mountain", "ocean", "desert"]|random}} landscape with dramatic {{["sunrise", "sunset", "storm clouds", "rainbow"]|random}}
                {%- else -%}
                An abstract composition of {{["flowing colors", "geometric shapes", "light patterns", "particle systems"]|random}} in motion
                {%- endif -%}
                """,
            ),
            TemplateStep(
                "narration",
                "This is a {{content_type}} showcase featuring {{description|lower}}.",
            ),
        ],
        verbose=True,
    )

    setup_result = pipeline_setup.run(df)
    if not setup_result.success:
        print(f"❌ Setup failed: {setup_result.error}")
        return df

    df_prepared = setup_result.data
    print("📊 Prepared data:")
    print(df_prepared.select(["id", "content_type", "description"]))
    print()

    # Create mixed media pipeline with sequential dependencies
    mixed_pipeline = Pipeline(
        [
            # Step 1: Generate images first
            FalMediaGenerateStep(
                col="image_url",
                model="fal-ai/qwen-image",
                parameters={
                    "prompt": "{{description}}",  # Auto-detects requirement!
                    "image_size": "landscape_4_3",
                },
            ).parallel(2),  # Clean parallelization API!
            # Step 2: Generate videos from images (sequential - depends on image_url)
            FalMediaGenerateStep(
                col="video_url",
                model="fal-ai/kling-video/v2.1/master/image-to-video",
                parameters={
                    "prompt": "Cinematic movement showcasing {{description}}",  # Auto-detects!
                    "image_url": "{{image_url}}",  # Auto-detects! Depends on previous step
                    "duration": "5",  # Valid for kling-video (5 or 10 only)
                },
            ),  # No parallelization - depends on previous step
            # Step 3: Generate narration audio (can be parallel - doesn't depend on video)
            FalMediaGenerateStep(
                col="audio_url",
                model="fal-ai/elevenlabs/tts/eleven-v3",
                parameters={
                    "text": "{{narration}}",  # Auto-detects requirement!
                    "voice": "pNInz6obpgDQGcFmaJgB",
                },
            ).parallel(2),  # Can be parallel - independent of video generation
        ],
        verbose=True,
    )

    print("🎣 Mixed media pipeline:")
    print(mixed_pipeline)
    print()

    # Run the mixed media pipeline
    result = mixed_pipeline.run(df_prepared)

    if result.success:
        print("✅ Mixed media pipeline completed!")
        print("📊 Generated multimedia content:")
        print(
            result.data.select([
                "id",
                "content_type",
                "description",
                "image_url",
                "video_url",
                "audio_url",
            ])
        )

        result.data.write_csv("demo/output/mixed_media_generation.csv")
        print("💾 Results saved to demo/output/mixed_media_generation.csv")

        # Show error summary if any
        if result.has_row_errors:
            print("\n⚠️ Some rows had errors:")
            print(f"   {len(result.error_summary.errors)} errors occurred")
    else:
        print(f"❌ Mixed media pipeline failed: {result.error}")

    return result


def demo_audio_generation():
    """Demo audio generation with new architecture."""
    print("\n🎵 Demo 3: Audio Generation - New Architecture")
    print("=" * 47)

    # Create sample data for audio generation
    df = pl.DataFrame({
        "id": range(1, 4),
        "content": [
            "Welcome to the future of artificial intelligence and machine learning.",
            "The quick brown fox jumps over the lazy dog.",
            "In a world where technology advances rapidly, we must adapt and innovate.",
        ],
        "voice_style": ["professional", "casual", "dramatic"],
    })

    print("📊 Input data:")
    print(df)
    print()

    # Create pipeline for TTS generation
    pipeline = Pipeline(
        [
            # Enhance content with voice style (auto-detects variables!)
            TemplateStep(
                "enhanced_content",
                """
                {%- if voice_style == "professional" -%}
                {{content}}
                {%- elif voice_style == "casual" -%}
                Hey there! {{content}} Pretty cool, right?
                {%- else -%}
                {{content}} *dramatic pause*
                {%- endif -%}
                """,
            ),
            FalMediaGenerateStep(
                col="audio_url",
                model="fal-ai/elevenlabs/tts/eleven-v3",
                parameters={
                    "text": "{{enhanced_content}}",  # Auto-detects requirement!
                    "voice": "pNInz6obpgDQGcFmaJgB",  # Adam voice
                    "model_id": "eleven_turbo_v2",
                },
            ).parallel(2),  # Clean parallelization API!
        ],
        verbose=True,
    )

    print("🎣 Pipeline:")
    print(pipeline)
    print()

    # Run pipeline
    result = pipeline.run(df)

    if result.success:
        print("✅ Pipeline completed successfully!")
        print("📊 Generated audio:")
        print(
            result.data.select(["id", "voice_style", "enhanced_content", "audio_url"])
        )

        result.data.write_csv("demo/output/audio_generation.csv")
        print("💾 Results saved to demo/output/audio_generation.csv")
    else:
        print(f"❌ Pipeline failed: {result.error}")

    return result


def demo_unified_api_benefits():
    """Demo the benefits of the unified API approach."""
    print("\n🚀 Demo 4: Unified API Benefits - New Architecture")
    print("=" * 52)

    print("🎯 The new FalMediaGenerateStep provides a unified interface:")
    print()

    # Show different usage patterns with new architecture
    examples = [
        (
            "Image Generation",
            "FalMediaGenerateStep('image_url', model='fal-ai/qwen-image').parallel(3)",
            "🎨",
        ),
        (
            "Video Generation",
            "FalMediaGenerateStep('video_url', model='fal-ai/veo3/fast').parallel(2)",
            "🎬",
        ),
        (
            "Audio Generation",
            "FalMediaGenerateStep('audio_url', model='fal-ai/elevenlabs/tts/eleven-v3').parallel(2)",
            "🎵",
        ),
        (
            "Auto-Detection",
            "# Template variables automatically detected from parameters",
            "🧠",
        ),
        (
            "Clean Parallelization",
            "# Use .parallel(n) instead of max_workers parameter",
            "🚀",
        ),
    ]

    for name, code, emoji in examples:
        print(f"{emoji} {name}:")
        print(f"   {code}")
        print()

    print("✨ Benefits of the unified approach with new architecture:")
    print("   • Single step type for all fal.ai models")
    print("   • Automatic media type detection and emoji selection")
    print("   • Auto-detection of template variables from parameters")
    print("   • Clean .parallel(n) API for performance optimization")
    print("   • Consistent parameter templating across all media types")
    print("   • Flexible output extraction with proper model-specific extractors")
    print("   • Backward compatibility with old API names")
    print("   • Easy integration of new models with fallback extractors")

    return pl.DataFrame({"demo": ["completed"]})


if __name__ == "__main__":
    print("🎣 New Peche - FAL Unified Media Generation Demos")
    print("🚀 Learn unified AI-powered media generation with new architecture")
    print("=" * 75)

    # Ensure output directory exists
    os.makedirs("demo/output", exist_ok=True)

    try:
        # Run demos
        demo1 = demo_image_generation()
        demo2 = demo_mixed_media_pipeline()
        demo3 = demo_audio_generation()
        demo4 = demo_unified_api_benefits()

        print("\n🎉 All unified media generation demos completed!")
        print(
            "Check the demo/output/ directory for generated CSV files with media URLs."
        )

        print("\n✨ New Architecture Benefits:")
        print("  🧠 Auto-detection eliminates manual parameter specification")
        print("  🚀 Clean .parallel(n) API for optimal performance")
        print("  🎯 Unified interface across all media types")
        print("  ⚡ Proper model-specific extractors and emoji selection")
        print("  🛡️ Robust error handling with continue_on_error")

    except KeyboardInterrupt:
        print("\n⏹️  Demos interrupted by user.")
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback

        traceback.print_exc()
