#!/usr/bin/env python3
"""
FAL Video Generation Demo - New Peche Architecture
==================================================

Demonstrates video generation using fal.ai models with new architecture:
- Text-to-video generation with clean API
- Image-to-video generation with different models
- Advanced parameter templating with auto-detection
- Error handling and parallel processing with .parallel()
- Multiple model comparison
- Custom extractors for different video formats
"""

import os
import pathlib
import sys

import polars as pl

sys.path.append(os.path.join(pathlib.Path(__file__).parent, "..", "src"))

from peche import FalMediaGenerateStep, Pipeline, SampleCategoryStep, TemplateStep, seed


def demo_text_to_video():
    """Demo basic text-to-video generation with new architecture."""
    print("🎬 Demo 1: Text-to-Video Generation - New Architecture")
    print("=" * 58)

    # Create sample prompts for video generation
    df = pl.DataFrame({
        "id": range(1, 4),
        "prompt": [
            "A majestic eagle soaring over snow-capped mountains at sunset",
            "Ocean waves crashing against rocky cliffs in slow motion",
            "A field of sunflowers swaying gently in the summer breeze",
        ],
    })

    print("📊 Input data:")
    print(df)
    print()

    # Create pipeline with text-to-video generation using new architecture
    pipeline = Pipeline(
        [
            FalMediaGenerateStep(
                col="video_url",
                model="fal-ai/veo3/fast",  # Fast model for demo
                parameters={
                    "prompt": "{{prompt}}"  # Auto-detects requirement! No duration for veo3/fast
                },
            ).parallel(2)  # Clean parallelization API!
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
        print("📊 Generated videos:")
        print(result.data.select(["id", "prompt", "video_url"]))

        result.data.write_csv("demo/output/text_to_video_results.csv")
        print("💾 Results saved to demo/output/text_to_video_results.csv")
    else:
        print(f"❌ Pipeline failed: {result.error}")

    return result


def demo_image_to_video():
    """Demo image-to-video generation with new architecture."""
    print("\n🎬 Demo 2: Image-to-Video Generation - New Architecture")
    print("=" * 58)

    # Create sample data with image URLs and animation prompts
    df = pl.DataFrame({
        "id": range(1, 4),
        "image_url": [
            "https://picsum.photos/800/600?random=1",
            "https://picsum.photos/800/600?random=2",
            "https://picsum.photos/800/600?random=3",
        ],
        "animation_prompt": [
            "The camera slowly zooms in while gentle wind moves the elements",
            "Add subtle parallax motion to create depth and movement",
            "Animate with a cinematic pan from left to right",
        ],
    })

    print("📊 Input data:")
    print(df)
    print()

    # Create pipeline with image-to-video generation
    pipeline = Pipeline(
        [
            FalMediaGenerateStep(
                col="video_url",
                model="fal-ai/kling-video/v2.1/master/image-to-video",
                parameters={
                    "prompt": "{{animation_prompt}}",  # Auto-detects requirements!
                    "image_url": "{{image_url}}",  # Auto-detects requirements!
                    "duration": "5",  # Valid for kling-video (5 or 10 only)
                },
            )  # Sequential for resource-intensive model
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
        print("📊 Generated videos:")
        print(result.data.select(["id", "animation_prompt", "video_url"]))

        result.data.write_csv("demo/output/image_to_video_results.csv")
        print("💾 Results saved to demo/output/image_to_video_results.csv")
    else:
        print(f"❌ Pipeline failed: {result.error}")

    return result


def demo_advanced_templating():
    """Demo advanced parameter templating with conditional logic - new architecture."""
    print("\n🎬 Demo 3: Advanced Parameter Templating - New Architecture")
    print("=" * 62)

    # Create data with different video requirements
    df = pl.DataFrame({
        "id": range(1, 5),
        "content_type": ["product", "landscape", "portrait", "abstract"],
        "style": ["cinematic", "documentary", "artistic", "commercial"],
        "duration_preference": ["short", "medium", "long", "short"],
        "subject": [
            "A luxury watch on a marble surface",
            "Rolling hills under a dramatic sky",
            "A person reading in golden hour light",
            "Flowing liquid metal patterns",
        ],
    })

    print("📊 Input data:")
    print(df)
    print()

    # Create pipeline with advanced templating (auto-detects all variables!)
    pipeline = Pipeline(
        [
            TemplateStep(
                "image_url", "https://picsum.photos/800/600?random={{id}}"
            ),  # Auto-detects id
            FalMediaGenerateStep(
                col="video_url",
                model="fal-ai/kling-video/v2.1/master/image-to-video",
                parameters={
                    "prompt": """
                {%- if content_type == "product" -%}
                {{subject}} with smooth camera movement, professional lighting, and elegant transitions. {{style}} style with focus on details and textures.
                {%- elif content_type == "landscape" -%}
                {{subject}} with sweeping camera movements and natural lighting. {{style}} cinematography with atmospheric depth.
                {%- elif content_type == "portrait" -%}
                {{subject}} with subtle camera movement and natural lighting. {{style}} approach with emotional depth.
                {%- else -%}
                {{subject}} with dynamic movement and creative transitions. {{style}} visual style with experimental elements.
                {%- endif -%}
                """,
                    "image_url": "{{image_url}}",
                    "duration": """
                {%- if duration_preference == "short" -%}5
                {%- elif duration_preference == "medium" -%}5
                {%- else -%}10
                {%- endif -%}
                """,
                },
            ),  # Auto-detects all template variables from complex parameters!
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
        print("📊 Generated videos with custom parameters:")
        print(
            result.data.select([
                "id",
                "content_type",
                "style",
                "duration_preference",
                "video_url",
            ])
        )

        result.data.write_csv("demo/output/advanced_video_templating.csv")
        print("💾 Results saved to demo/output/advanced_video_templating.csv")

        # Show error summary if any
        if result.has_row_errors:
            print("\n⚠️ Some rows had errors:")
            print(f"   {len(result.error_summary.errors)} errors occurred")
    else:
        print(f"❌ Pipeline failed: {result.error}")

    return result


def demo_video_batch_generation():
    """Demo batch video generation with different themes and styles."""
    print("\n🎬 Demo 4: Batch Video Generation - New Architecture")
    print("=" * 55)

    # Create smaller dataset for batch processing (limit to 2 videos)
    df = seed(2, seed=456)

    pipeline = Pipeline(
        [
            # Add variety to prompts
            SampleCategoryStep(
                "scene_type", ["nature", "urban", "abstract"], weights=[0.5, 0.3, 0.2]
            ),
            SampleCategoryStep(
                "mood", ["peaceful", "dramatic", "energetic"], weights=[0.4, 0.3, 0.3]
            ),
            SampleCategoryStep(
                "time_of_day",
                ["sunrise", "midday", "sunset", "night"],
                weights=[0.3, 0.2, 0.3, 0.2],
            ),
            # Generate detailed prompts (auto-detects all template variables!)
            TemplateStep(
                "detailed_prompt",
                """
                {%- if scene_type == "nature" -%}
                A {{mood}} {{["forest", "mountain", "ocean", "desert"]|random}} scene during {{time_of_day}} with cinematic movement
                {%- elif scene_type == "urban" -%}
                A {{mood}} {{["city street", "marketplace", "rooftop", "plaza"]|random}} during {{time_of_day}} with dynamic camera work
                {%- else -%}
                A {{mood}} abstract composition of {{["flowing colors", "geometric shapes", "light patterns"]|random}} with smooth transitions
                {%- endif -%}
                """,
            ),
            # Generate with parallel workers for better performance
            FalMediaGenerateStep(
                col="batch_video",
                model="fal-ai/veo3/fast",
                parameters={
                    "prompt": "{{detailed_prompt}}"  # Auto-detects requirement! No duration for veo3/fast
                },
            ).parallel(2),  # Limit to 2 videos max
        ],
        verbose=True,
    )

    import time

    start_time = time.time()
    result = pipeline.run(df)
    end_time = time.time()

    if result.success:
        print(
            f"✅ Generated {len(result.data)} videos in {end_time - start_time:.2f} seconds!"
        )
        print(
            f"📊 Average time per video: {(end_time - start_time) / len(result.data):.2f}s"
        )
        print(
            result.data.select([
                "id",
                "scene_type",
                "mood",
                "time_of_day",
                "batch_video",
            ])
        )

        result.data.write_csv("demo/output/batch_video_generation.csv")
        print("💾 Results saved to demo/output/batch_video_generation.csv")
    else:
        print(f"❌ Pipeline failed: {result.error}")

    return result


if __name__ == "__main__":
    print("🎣 New Peche - FAL Video Generation Demos")
    print("🚀 Learn AI-powered video generation with new architecture")
    print("=" * 70)

    # Ensure output directory exists
    os.makedirs("demo/output", exist_ok=True)

    try:
        # Run demos
        demo1 = demo_text_to_video()
        demo2 = demo_image_to_video()
        demo3 = demo_advanced_templating()
        demo4 = demo_video_batch_generation()

        print("\n🎉 All video generation demos completed!")
        print(
            "Check the demo/output/ directory for generated CSV files with video URLs."
        )

        print("\n✨ New Architecture Benefits:")
        print("  🧠 Auto-detection of template variables from complex parameters")
        print("  🚀 Clean .parallel(n) API for concurrent video generation")
        print("  🎯 Proper emoji selection based on model type (🎬 for video)")
        print("  ⚡ Unified interface for all FAL video models")
        print("  🛡️ Robust error handling for failed video generation")

    except KeyboardInterrupt:
        print("\n⏹️  Demos interrupted by user.")
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback

        traceback.print_exc()
