#!/usr/bin/env python3
"""
Multimodal LLM Demo - New Peche Architecture
============================================

Demonstrates multimodal LLM integration with new architecture:
- LLMJsonStep with image analysis and structured outputs
- Combining text prompts with image URLs
- Fashion/style analysis from images
- Product categorization from visual data
- Auto-detection of template variables
- Error handling for image processing
"""

import os
import polars as pl
from pydantic import BaseModel, Field
from typing import List
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from peche import Pipeline, seed, LLMJsonStep, FilterWhereStep

# Pydantic models for multimodal LLM generation
class ImageAnalysis(BaseModel):
    """Basic image analysis model."""
    description: str = Field(min_length=10, max_length=200, description="Brief description of what's in the image")
    colors: List[str] = Field(min_items=1, max_items=5, description="Main colors visible in the image")
    objects: List[str] = Field(min_items=1, max_items=10, description="Objects or items visible in the image")
    mood: str = Field(pattern="^(happy|serious|professional|casual|energetic|calm|other)$", description="Overall mood/vibe")

class FashionAnalysis(BaseModel):
    """Fashion/style analysis model."""
    clothing_items: List[str] = Field(min_items=1, max_items=8, description="Clothing items visible")
    style_category: str = Field(pattern="^(casual|business|formal|sporty|trendy|vintage|other)$", description="Overall style")
    colors: List[str] = Field(min_items=1, max_items=5, description="Main colors in the outfit")
    occasion: str = Field(description="Suitable occasion for this outfit")
    rating: int = Field(ge=1, le=10, description="Style rating from 1-10")

def demo_basic_image_analysis():
    """Demo basic image analysis with multimodal LLM."""
    print("🎣 Basic Image Analysis Demo - New Architecture")
    print("=" * 50)
    
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Skipping multimodal demo - OPENAI_API_KEY not set")
        print("💡 Set OPENAI_API_KEY environment variable to run multimodal demos")
        return None
    
    # Sample data with image URLs (using picsum.photos for reliable test images)
    df = pl.DataFrame({
        "id": [1, 2, 3],
        "image_url": [
            "https://fastly.picsum.photos/id/312/400/400.jpg?hmac=8hI9poYLrBZpqYL1JPzcaKroAgaXj4mcFjlj7wS2IAs",
            "https://fastly.picsum.photos/id/117/400/300.jpg?hmac=QcxLy5iNjE-8sXw7ae6Wd1bxBWLp-IIJScSsTItXk94",
            "https://fastly.picsum.photos/id/374/400/300.jpg?hmac=zf_79HrZK20aZfIXMtyuSL6-lNQazWlZNsjf3v3eMOs",
        ],
        "context": ["first image", "second image", "third image"]
    })
    
    print("🖼️ Images to analyze:")
    for row in df.iter_rows(named=True):
        print(f"  {row['id']}: {row['context']} - {row['image_url']}")
    print()
    
    pipeline = Pipeline([
        # Analyze images with multimodal LLM (auto-detects template variables!)
        LLMJsonStep(
            col="analysis",
            prompt_template="Analyze this image in the context of: {{context}}. Describe what you see, identify main colors, objects, and the overall mood.",
            response_model=ImageAnalysis,
            image_columns=["image_url"],  # Specify which columns contain image URLs
            temperature=0.3
        )  # No requires needed - auto-detected from template and image_columns!
    ], seed=42, verbose=True)
    
    print("🤖 Analyzing images with multimodal AI...")
    result = pipeline.run(df)
    
    if result.success:
        print("✅ Image analysis completed!")
        print(f"📈 Analyzed {len(result.data)} images")
        
        print("\n🔍 AI Image Analysis Results:")
        for row in result.data.iter_rows(named=True):
            analysis = row['analysis']
            print(f"\n🖼️ Image {row['id']} ({row['context']}):")
            print(f"   📝 Description: {analysis['description']}")
            print(f"   🎨 Colors: {', '.join(analysis['colors'])}")
            print(f"   🔍 Objects: {', '.join(analysis['objects'])}")
            print(f"   😊 Mood: {analysis['mood']}")
        
        # Save results to CSV (flatten the nested analysis data)
        flattened_data = []
        for row in result.data.iter_rows(named=True):
            analysis = row['analysis']
            flattened_data.append({
                "id": row['id'],
                "context": row['context'],
                "image_url": row['image_url'],
                "description": analysis['description'],
                "colors": ', '.join(analysis['colors']),
                "objects": ', '.join(analysis['objects']),
                "mood": analysis['mood']
            })
        
        flattened_df = pl.DataFrame(flattened_data)
        flattened_df.write_csv("demo/output/basic_image_analysis.csv")
        print(f"\n💾 Results saved to demo/output/basic_image_analysis.csv")
        
        return result
    else:
        print(f"❌ Image analysis failed: {result.error}")
        return None

def demo_fashion_analysis():
    """Demo fashion/style analysis from images."""
    print("\n🎣 Fashion Analysis Demo - New Architecture")
    print("=" * 45)
    
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Skipping multimodal demo - OPENAI_API_KEY not set")
        return None
    
    # Fashion-focused image URLs (using picsum.photos for reliable images)
    df = pl.DataFrame({
        "person": ["Alex", "Jordan", "Casey"],
        "photo_url": [
            "https://fastly.picsum.photos/id/719/400/600.jpg?hmac=wHEnxfKZRTUG7LQLpniuvLh5uADJqFo-lMMBLEnqA5U",
            "https://fastly.picsum.photos/id/546/400/600.jpg?hmac=ah0OHZociouwR1JIka9PgWma-U55tuWPIMRyI6A3ndY",
            "https://fastly.picsum.photos/id/119/400/600.jpg?hmac=CQUOkA4wYD1HbPxsyd254_MO7AG8M5I1xFtr404s-SY",
        ],
        "setting": ["office", "casual outing", "formal event"]
    })
    
    print("👗 Fashion photos to analyze:")
    for row in df.iter_rows(named=True):
        print(f"  {row['person']} at {row['setting']}: {row['photo_url']}")
    print()
    
    pipeline = Pipeline([
        # Fashion analysis with multimodal LLM (auto-detects all requirements!)
        LLMJsonStep(
            col="fashion_analysis",
            prompt_template="""Analyze the fashion/style in this photo of {{person}} at a {{setting}}. 

Focus on:
- What clothing items are visible
- Overall style category (casual, business, formal, etc.)
- Main colors in the outfit
- What occasion this outfit would be suitable for
- Rate the overall style from 1-10

Be specific and detailed about the fashion elements.""",
            response_model=FashionAnalysis,
            image_columns=["photo_url"],
            temperature=0.4
        ),
        
        # Filter for high-rated styles (DataFrame operation)
        FilterWhereStep(
            predicate=lambda df: df.select(
                pl.col("fashion_analysis").map_elements(
                    lambda x: x.get("rating", 0) >= 6 if x else False,
                    return_dtype=pl.Boolean
                )
            ).to_series(),
            requires={"fashion_analysis"},
            name="high_rated_styles"
        )
    ], seed=42, verbose=True)
    
    print("👔 Analyzing fashion with multimodal AI...")
    result = pipeline.run(df)
    
    if result.success:
        print("✅ Fashion analysis completed!")
        print(f"📈 Found {len(result.data)} well-styled outfits (rating ≥ 6)")
        
        print("\n✨ Fashion Analysis Results:")
        for row in result.data.iter_rows(named=True):
            fashion = row['fashion_analysis']
            print(f"\n👤 {row['person']} at {row['setting']}:")
            print(f"   👗 Items: {', '.join(fashion['clothing_items'])}")
            print(f"   🎯 Style: {fashion['style_category']}")
            print(f"   🎨 Colors: {', '.join(fashion['colors'])}")
            print(f"   🎪 Occasion: {fashion['occasion']}")
            print(f"   ⭐ Rating: {fashion['rating']}/10")
        
        # Save results to CSV (flatten the nested fashion data)
        flattened_data = []
        for row in result.data.iter_rows(named=True):
            fashion = row['fashion_analysis']
            flattened_data.append({
                "person": row['person'],
                "setting": row['setting'],
                "photo_url": row['photo_url'],
                "clothing_items": ', '.join(fashion['clothing_items']),
                "style_category": fashion['style_category'],
                "colors": ', '.join(fashion['colors']),
                "occasion": fashion['occasion'],
                "rating": fashion['rating']
            })
        
        flattened_df = pl.DataFrame(flattened_data)
        flattened_df.write_csv("demo/output/fashion_analysis.csv")
        print(f"\n💾 Results saved to demo/output/fashion_analysis.csv")
        
        return result
    else:
        print(f"❌ Fashion analysis failed: {result.error}")
        return None

if __name__ == "__main__":
    print("🎣 New Peche - Multimodal LLM Demos")
    print("🖼️ Learn AI-powered image analysis with new architecture")
    print("=" * 70)
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not found in environment variables")
        print("💡 To run multimodal demos:")
        print("   1. Get an OpenAI API key from https://platform.openai.com/")
        print("   2. Set it as an environment variable: export OPENAI_API_KEY='your-key-here'")
        print("   3. Or create a .env file with: OPENAI_API_KEY=your-key-here")
        print("\n🔄 Running demos in API key detection mode...")
    
    try:
        # Run multimodal demos
        demo1 = demo_basic_image_analysis()
        demo2 = demo_fashion_analysis()
        
        print("\n🎉 Multimodal LLM Demos Completed!")
        
        if any([demo1, demo2]):
            print(f"Analysis Results:")
            if demo1 and demo1.success:
                print(f"  📷 Image Analysis: {len(demo1.data)} images analyzed")
            if demo2 and demo2.success:
                print(f"  👗 Fashion Analysis: {len(demo2.data)} stylish outfits")
            
            print("\n✨ New Architecture Benefits:")
            print("  🧠 Auto-detection of template variables and image columns")
            print("  🎯 Clear LLMJsonStep interface for structured multimodal data")
            print("  🖼️ Seamless integration of text and image processing")
            print("  🛡️ Robust error handling for invalid image URLs")
        else:
            print("All multimodal demos skipped - OPENAI_API_KEY not set")
            print("Set up your API key to experience AI-powered image analysis!")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
