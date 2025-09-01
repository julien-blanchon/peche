#!/usr/bin/env python3
"""
FAL Image Generation Demo - New Peche Architecture
==================================================

Demonstrates FalMediaGenerateStep for creating images using fal.ai models:
- Basic image generation with prompt templating
- Advanced parameter templating with custom settings
- Multiple models comparison
- Batch generation with different styles
- Clean parallelization with .parallel()
- Auto-detection of template variables
"""

import polars as pl
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from peche import (
    Pipeline, 
    seed, 
    FalMediaGenerateStep, 
    CrossWithStep,
    TemplateStep,
    SampleCategoryStep
)

def demo_basic_image_generation():
    """Demo 1: Basic image generation with prompt templating."""
    print("🎨 Demo 1: Basic Image Generation - New Architecture")
    print("=" * 55)
    
    # Create simple dataset
    df = pl.DataFrame({
        "subject": ["cat", "dog", "bird"],
        "color": ["orange", "brown", "blue"],
        "setting": ["garden", "park", "sky"]
    })
    
    print("📊 Input data:")
    print(df)
    print()
    
    # Basic image generation (auto-detects template variables!)
    pipeline = Pipeline([
        FalMediaGenerateStep(
            col="generated_image",
            model="fal-ai/qwen-image",
            parameters={
                "prompt": "A {{color}} {{subject}} in a {{setting}}, photorealistic, high quality",
                "image_size": "square_hd",
                "num_images": 1,
                "guidance_scale": 2.5
            }
        )  # No requires needed - auto-detected from template!
    ], verbose=True)
    
    result = pipeline.run(df)
    
    if result.success:
        print(f"✅ Generated {len(result.data)} images successfully!")
        print(result.data.select(["subject", "color", "setting", "generated_image"]))
        
        # Save results
        result.data.write_csv("demo/output/basic_image_generation.csv")
        print("💾 Results saved to demo/output/basic_image_generation.csv")
    else:
        print(f"❌ Pipeline failed: {result.error}")
    
    return result

def demo_batch_art_generation():
    """Demo 2: Batch art generation with style variations and parallelization."""
    print("\n🎨 Demo 2: Batch Art Generation - New Architecture")
    print("=" * 55)
    
    # Start with seed data
    df = seed(5)
    
    # Build comprehensive art generation pipeline
    pipeline = Pipeline([
        # Add art subjects
        SampleCategoryStep(
            col="subject",
            values=["portrait", "landscape", "abstract", "still life", "architecture"],
            dtype="enum"
        ),
        
        # Add art styles
        SampleCategoryStep(
            col="art_style", 
            values=["impressionist", "surreal", "minimalist", "baroque", "modern"],
            dtype="enum"
        ),
        
        # Add color palettes
        SampleCategoryStep(
            col="palette",
            values=["warm tones", "cool blues", "monochrome", "vibrant", "pastel"],
            dtype="enum"
        ),
        
        # Create detailed prompt (auto-detects template variables!)
        TemplateStep(
            col="detailed_prompt",
            template="{{subject}} artwork in {{art_style}} style using {{palette}}, museum quality, masterpiece"
        ),
        
        # Generate images with dynamic parameters and parallelization!
        FalMediaGenerateStep(
            col="artwork_url",
            model="fal-ai/qwen-image",
            parameters={
                "prompt": "{{detailed_prompt}}",
                "image_size": "square_hd",
                "guidance_scale": 2.5,
                "num_inference_steps": 30,
                "seed": "{{id}}",  # Use row ID for reproducible results
                "negative_prompt": "blurry, low quality, amateur"
            }
        ).parallel(3)  # Clean parallelization API!
    ], verbose=True)
    
    result = pipeline.run(df)
    
    if result.success:
        print(f"✅ Generated {len(result.data)} artworks!")
        print(result.data.select(["subject", "art_style", "palette", "detailed_prompt", "artwork_url"]))
        
        result.data.write_csv("demo/output/batch_art_generation.csv")
        print("💾 Results saved to demo/output/batch_art_generation.csv")
        
        # Show error summary if any
        if result.has_row_errors:
            print(f"\n⚠️  {len(result.error_summary.errors)} rows had errors:")
            for error in result.error_summary.errors:
                print(f"  Row {error.row_index + 1}: {error.error_type} - {error.error_message[:50]}...")
    else:
        print(f"❌ Pipeline failed: {result.error}")
    
    return result

def demo_parallel_generation():
    """Demo 3: Parallel image generation for performance."""
    print("\n🎨 Demo 3: Parallel Image Generation - New Architecture")
    print("=" * 60)
    
    # Create larger dataset for parallel processing
    df = seed(6)
    
    # Add variety to prompts
    pipeline = Pipeline([
        SampleCategoryStep(
            col="theme",
            values=["nature", "technology", "abstract", "portrait", "architecture"],
            dtype="enum"
        ),
        
        SampleCategoryStep(
            col="mood",
            values=["peaceful", "dramatic", "energetic", "mysterious", "joyful"],
            dtype="enum"
        ),
        
        # Generate with parallel workers (clean API!)
        FalMediaGenerateStep(
            col="parallel_image",
            model="fal-ai/qwen-image",
            parameters={
                "prompt": "{{theme}} scene with {{mood}} mood, high quality",
                "image_size": "landscape_4_3",
                "guidance_scale": 2.0,
                "seed": "{{id}}"
            }
        ).parallel(3)  # Clean parallelization!
    ], verbose=True)
    
    import time
    start_time = time.time()
    result = pipeline.run(df)
    end_time = time.time()
    
    if result.success:
        print(f"✅ Generated {len(result.data)} images in {end_time - start_time:.2f} seconds!")
        print(f"📊 Average time per image: {(end_time - start_time) / len(result.data):.2f}s")
        print(result.data.select(["id", "theme", "mood", "parallel_image"]).head())
        
        result.data.write_csv("demo/output/parallel_image_generation.csv")
        print("💾 Results saved to demo/output/parallel_image_generation.csv")
    else:
        print(f"❌ Pipeline failed: {result.error}")
    
    return result

if __name__ == "__main__":
    print("🎣 New Peche - FAL Image Generation Demos")
    print("🚀 Learn AI-powered image generation with new architecture")
    print("=" * 70)
    
    # Ensure output directory exists
    os.makedirs("demo/output", exist_ok=True)
    
    try:
        # Run demos
        demo1 = demo_basic_image_generation()
        demo2 = demo_batch_art_generation()
        demo3 = demo_parallel_generation()
        
        print("\n🎉 All image generation demos completed!")
        print("Check the demo/output/ directory for generated CSV files with image URLs.")
        
        print("\n✨ New Architecture Benefits:")
        print("  🧠 Auto-detection of template variables from parameters")
        print("  🚀 Clean .parallel(n) API for concurrent image generation")
        print("  🎯 Proper emoji selection based on model type")
        print("  ⚡ Unified interface for all FAL media types")
        
    except KeyboardInterrupt:
        print("\n⏹️  Demos interrupted by user.")
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
