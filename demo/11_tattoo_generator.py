#!/usr/bin/env python3
"""
Tattoo Description Generator Demo - New Peche Architecture
==========================================================

Demonstrates creative content generation for tattoo descriptions:
- Multi-style tattoo description generation with LLM
- Complex attribute combinations (properly vectorized!)
- Style-specific prompt engineering
- Quality filtering for creative content
- Structured creative data models
- Auto-detection of template variables
"""

import os
import pathlib
import sys

import polars as pl
from pydantic import BaseModel, Field

sys.path.append(os.path.join(pathlib.Path(__file__).parent, "..", "src"))

from peche import (
    AddExprStep,
    CrossWithStep,
    FilterWhereStep,
    JudgeFilterStep,
    LLMJsonStep,
    Pipeline,
    SampleCategoryStep,
    TemplateStep,
    seed,
)


# Pydantic models for tattoo descriptions
class TattooDescription(BaseModel):
    """Detailed tattoo description for image generation."""

    title: str = Field(
        min_length=10, max_length=60, description="Creative tattoo title"
    )
    detailed_description: str = Field(
        min_length=100, max_length=300, description="Detailed visual description"
    )
    style_elements: list[str] = Field(
        min_items=3, max_items=6, description="Key style elements"
    )
    color_palette: list[str] = Field(
        min_items=1, max_items=5, description="Main colors (or 'black and gray')"
    )
    placement_suggestions: list[str] = Field(
        min_items=2, max_items=4, description="Recommended body placements"
    )
    symbolism: str = Field(
        min_length=20, max_length=100, description="Symbolic meaning and significance"
    )


class TattooQuality(BaseModel):
    """Quality assessment for tattoo descriptions."""

    creativity_score: int = Field(ge=1, le=10, description="Creativity and originality")
    visual_clarity: int = Field(
        ge=1, le=10, description="How clear and vivid the description is"
    )
    feasibility: int = Field(
        ge=1, le=10, description="How realistic the tattoo would be to create"
    )
    overall_score: int = Field(ge=1, le=10, description="Overall quality score")
    feedback: str = Field(
        min_length=20, max_length=100, description="Brief improvement suggestions"
    )


class TattooVariation(BaseModel):
    """Alternative variations of a tattoo concept."""

    variation_name: str = Field(
        min_length=5, max_length=40, description="Name of this variation"
    )
    key_differences: list[str] = Field(
        min_items=2, max_items=4, description="What makes this variation unique"
    )
    difficulty_level: str = Field(
        pattern="^(beginner|intermediate|advanced|expert)$",
        description="Tattoo difficulty",
    )
    estimated_hours: int = Field(
        ge=1, le=20, description="Estimated tattooing time in hours"
    )


def demo_basic_tattoo_generation():
    """Demo basic tattoo description generation with new architecture."""
    print("🎣 Basic Tattoo Generation Demo - New Architecture")
    print("=" * 52)

    df = seed(n=4, seed=42)

    # Comprehensive tattoo generation pipeline with proper vectorization
    pipeline = Pipeline(
        [
            # Core tattoo attributes
            SampleCategoryStep(
                "style",
                [
                    "Traditional",
                    "Neo-Traditional",
                    "Realism",
                    "Watercolor",
                    "Geometric",
                    "Minimalist",
                    "Blackwork",
                    "Japanese",
                    "Biomechanical",
                    "Dotwork",
                    "Abstract",
                    "Tribal",
                ],
                weights=[
                    0.12,
                    0.12,
                    0.15,
                    0.08,
                    0.10,
                    0.08,
                    0.08,
                    0.10,
                    0.05,
                    0.07,
                    0.03,
                    0.02,
                ],
            ),
            SampleCategoryStep(
                "theme",
                [
                    "Nature",
                    "Animals",
                    "Mythology",
                    "Space",
                    "Portraits",
                    "Abstract Art",
                    "Religious",
                    "Cultural",
                    "Fantasy",
                    "Horror",
                    "Music",
                    "Travel",
                    "Family",
                    "Memorial",
                ],
                weights=[
                    0.15,
                    0.12,
                    0.10,
                    0.08,
                    0.08,
                    0.08,
                    0.06,
                    0.06,
                    0.09,
                    0.04,
                    0.05,
                    0.04,
                    0.03,
                    0.02,
                ],
            ),
            SampleCategoryStep(
                "size_category",
                ["Small", "Medium", "Large", "Full Piece"],
                weights=[0.3, 0.4, 0.2, 0.1],
            ),
            # Generate concept complexity (properly vectorized!)
            AddExprStep(
                "complexity_score",
                pl.when(pl.col("style").is_in(["Realism", "Biomechanical", "Japanese"]))
                .then(pl.lit(8))
                .when(pl.col("style").is_in(["Neo-Traditional", "Watercolor"]))
                .then(pl.lit(6))
                .when(pl.col("style").is_in(["Traditional", "Geometric"]))
                .then(pl.lit(5))
                .otherwise(pl.lit(4)),
            ),  # Minimalist, etc.
            # Size multiplier for complexity (vectorized)
            AddExprStep(
                "size_multiplier",
                pl.when(pl.col("size_category") == "Full Piece")
                .then(pl.lit(2.0))
                .when(pl.col("size_category") == "Large")
                .then(pl.lit(1.5))
                .when(pl.col("size_category") == "Medium")
                .then(pl.lit(1.2))
                .otherwise(pl.lit(1.0)),
            ),  # Small
            # Calculate final complexity (vectorized)
            AddExprStep(
                "final_complexity",
                (pl.col("complexity_score") * pl.col("size_multiplier")).round(1),
            ),
            # Generate unique tattoo ID (auto-detects template variables!)
            TemplateStep(
                "tattoo_id",
                "{{style|replace(' ', '')|upper}}_{{theme|replace(' ', '')|upper}}_{{id}}",
            ),
            # Expand with color schemes (DataFrame operation)
            CrossWithStep(
                "color_approach",
                ["Full Color", "Black & Gray", "Limited Color", "Monochromatic"],
            ),
            # Expand with artistic elements (DataFrame operation)
            CrossWithStep(
                "artistic_element",
                ["Realistic Shading", "Bold Lines", "Soft Gradients", "High Contrast"],
            ),
            # Adjust complexity based on color approach (vectorized)
            AddExprStep(
                "color_complexity_adj",
                pl.when(pl.col("color_approach") == "Full Color")
                .then(pl.lit(1.3))
                .when(pl.col("color_approach") == "Limited Color")
                .then(pl.lit(1.1))
                .otherwise(pl.lit(1.0)),
            ),  # B&G or Mono
            # Adjust for artistic elements (vectorized)
            AddExprStep(
                "artistic_complexity_adj",
                pl.when(pl.col("artistic_element") == "Realistic Shading")
                .then(pl.lit(1.2))
                .when(pl.col("artistic_element") == "High Contrast")
                .then(pl.lit(1.1))
                .otherwise(pl.lit(1.0)),
            ),
            # Final complexity with all adjustments (vectorized)
            AddExprStep(
                "adjusted_complexity",
                (
                    pl.col("final_complexity")
                    * pl.col("color_complexity_adj")
                    * pl.col("artistic_complexity_adj")
                ).round(1),
            ),
            # Generate variant SKU (auto-detects requirements)
            TemplateStep(
                "variant_id",
                "{{tattoo_id}}_{{color_approach|replace(' ', '')|replace('&', 'AND')}}_{{artistic_element|replace(' ', '')|upper}}",
            ),
            # Estimate session time (vectorized)
            AddExprStep(
                "estimated_hours",
                pl.when(pl.col("adjusted_complexity") >= 8)
                .then(pl.lit(6))
                .when(pl.col("adjusted_complexity") >= 6)
                .then(pl.lit(4))
                .when(pl.col("adjusted_complexity") >= 4)
                .then(pl.lit(2))
                .otherwise(pl.lit(1)),
            ),
            # Price estimation (vectorized)
            AddExprStep(
                "estimated_price", pl.col("estimated_hours") * 150 + 100
            ),  # $150/hour + $100 base
            # Difficulty category (vectorized)
            AddExprStep(
                "difficulty",
                pl.when(pl.col("adjusted_complexity") >= 8)
                .then(pl.lit("Expert"))
                .when(pl.col("adjusted_complexity") >= 6)
                .then(pl.lit("Advanced"))
                .when(pl.col("adjusted_complexity") >= 4)
                .then(pl.lit("Intermediate"))
                .otherwise(pl.lit("Beginner")),
            ),
            # Generate basic description (auto-detects all variables)
            TemplateStep(
                "basic_description",
                "{{size_category}} {{style}} {{theme}} tattoo with {{color_approach|lower}} and {{artistic_element|lower}}",
            ),
            # Filter for reasonable complexity (DataFrame operation)
            FilterWhereStep(
                predicate=lambda df: (df["adjusted_complexity"] >= 3)
                & (df["adjusted_complexity"] <= 12),
                requires={"adjusted_complexity"},
                name="reasonable_complexity",
            ),
        ],
        seed=42,
        verbose=True,
    )

    result = pipeline.run(df)

    if result.success:
        print("✅ Basic tattoo generation completed!")
        print(
            f"📈 Generated {len(result.data)} tattoo concepts from {len(df)} base ideas"
        )
        print(f"🔍 Expansion factor: {len(result.data) / len(df):.0f}x")

        # Show sample concepts
        print("\n🎨 Sample Tattoo Concepts:")
        sample_cols = [
            "variant_id",
            "style",
            "theme",
            "size_category",
            "difficulty",
            "estimated_price",
        ]
        print(result.data.head(8).select(sample_cols))

        # Analytics
        print("\n📊 Tattoo Concept Analytics:")
        style_stats = (
            result.data.group_by(["style", "difficulty"])
            .agg([
                pl.col("variant_id").count().alias("concepts"),
                pl.col("estimated_price").mean().round(0).alias("avg_price"),
                pl.col("adjusted_complexity").mean().round(1).alias("avg_complexity"),
            ])
            .sort(["style", "avg_complexity"], descending=[False, True])
        )
        print(style_stats.head(10))

        return result
    print(f"❌ Basic tattoo generation failed: {result.error}")
    return None


def demo_llm_tattoo_descriptions():
    """Demo LLM-powered detailed tattoo descriptions with new architecture."""
    print("\n🎣 LLM-Powered Tattoo Descriptions - New Architecture")
    print("=" * 57)

    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Skipping LLM demo - OPENAI_API_KEY not set")
        return None

    # Start with fewer concepts for LLM demo (cost consideration)
    df = seed(n=3, seed=123)

    pipeline = Pipeline(
        [
            # Basic tattoo setup
            SampleCategoryStep("style", ["Neo-Traditional", "Watercolor", "Geometric"]),
            SampleCategoryStep("theme", ["Dragon", "Rose Garden", "Sacred Geometry"]),
            SampleCategoryStep("size", ["Medium", "Large"]),
            SampleCategoryStep("placement", ["Forearm", "Shoulder", "Back"]),
            # Generate detailed descriptions with parallelization!
            LLMJsonStep(
                col="tattoo_description",
                prompt_template="""Create a detailed tattoo description for image generation:

Style: {{style}}
Theme: {{theme}}
Size: {{size}}
Placement: {{placement}}

Generate a comprehensive description that includes:
- A creative title
- Detailed visual description (100-300 words)
- Key style elements
- Color palette recommendations
- Body placement suggestions
- Symbolic meaning

Make it vivid and specific enough for an AI image generator to create the tattoo design.""",
                response_model=TattooDescription,
                temperature=0.8,  # Higher creativity
            ).parallel(2),  # Clean parallelization API!
            # Quality assessment with filtering
            JudgeFilterStep(
                out_col="quality_assessment",
                prompt_template="""Rate this tattoo description for image generation quality:

Title: {{tattoo_description.title}}
Description: {{tattoo_description.detailed_description}}
Style Elements: {{tattoo_description.style_elements}}

Assess creativity, visual clarity, and feasibility for actual tattooing.""",
                judge_model=TattooQuality,
                threshold=6,  # Only keep high-quality descriptions
                temperature=0.3,
            ),
        ],
        seed=123,
        verbose=True,
    )

    print("🤖 Generating AI-powered tattoo descriptions...")
    result = pipeline.run(df)

    if result.success:
        print("✅ LLM tattoo descriptions completed!")
        print(f"📈 Generated {len(result.data)} high-quality tattoo descriptions")

        print("\n🎨 AI-Generated Tattoo Descriptions:")
        for i, row in enumerate(result.data.iter_rows(named=True), 1):
            desc = row["tattoo_description"]
            quality = row["quality_assessment"]

            print(f"\n🖋️ Tattoo Concept {i}: {desc['title']}")
            print(f"   🎨 Style: {row['style']} | Theme: {row['theme']}")
            print(f"   📏 Size: {row['size']} | Placement: {row['placement']}")
            print(f"   📝 Description: {desc['detailed_description'][:100]}...")
            print(f"   ✨ Elements: {', '.join(desc['style_elements'][:3])}")
            print(f"   🎨 Colors: {', '.join(desc['color_palette'])}")
            print(f"   📍 Placements: {', '.join(desc['placement_suggestions'])}")
            print(f"   🔮 Symbolism: {desc['symbolism'][:60]}...")
            print(
                f"   📊 Quality: {quality['overall_score']}/10 (Creativity: {quality['creativity_score']}, Clarity: {quality['visual_clarity']})"
            )

        return result
    print(f"❌ LLM tattoo descriptions failed: {result.error}")
    return None


def demo_tattoo_style_explorer():
    """Demo exploring different tattoo styles with the same theme - new architecture."""
    print("\n🎣 Tattoo Style Explorer - New Architecture")
    print("=" * 45)

    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Skipping LLM demo - OPENAI_API_KEY not set")
        return None

    # One theme explored across multiple styles
    df = pl.DataFrame({
        "theme": ["Wolf Spirit"] * 6,
        "style": [
            "Traditional",
            "Realism",
            "Geometric",
            "Watercolor",
            "Minimalist",
            "Tribal",
        ],
    })

    print("🐺 Exploring 'Wolf Spirit' theme across different styles:")
    print(df)
    print()

    pipeline = Pipeline(
        [
            # Generate style-specific descriptions with parallelization!
            LLMJsonStep(
                col="style_description",
                prompt_template="""Create a detailed tattoo description for "{{theme}}" in {{style}} style:

Theme: {{theme}}
Style: {{style}}

Describe how this theme would be interpreted in this specific tattoo style. Include:
- Visual elements unique to this style
- Color approach typical for this style
- Technical considerations
- Symbolic elements that work well in this style
- Recommended placements for this style

Make it distinct and authentic to the {{style}} tattoo tradition.""",
                response_model=TattooDescription,
                temperature=0.6,
            ).parallel(2),  # Clean parallelization API!
            # Style complexity scoring (vectorized)
            AddExprStep(
                "style_complexity",
                pl.when(pl.col("style").is_in(["Realism", "Traditional"]))
                .then(pl.lit(8))
                .when(pl.col("style").is_in(["Geometric", "Watercolor"]))
                .then(pl.lit(6))
                .when(pl.col("style") == "Tribal")
                .then(pl.lit(5))
                .otherwise(pl.lit(3)),
            ),  # Minimalist
            # Generate comparison summary (auto-detects all variables)
            TemplateStep(
                "style_summary",
                "{{theme}} in {{style}} style: {{style_description.title}} - {{style_description.symbolism|truncate(50)}}",
            ),
        ],
        seed=789,
        verbose=True,
    )

    print("🎨 Exploring style interpretations...")
    result = pipeline.run(df)

    if result.success:
        print("✅ Style exploration completed!")
        print(f"📈 Generated {len(result.data)} style interpretations")

        print("\n🐺 Wolf Spirit Across Tattoo Styles:")
        for row in result.data.iter_rows(named=True):
            desc = row["style_description"]
            print(f"\n🎨 {row['style']} Style:")
            if desc:  # Check for null description
                print(f"   📝 Title: {desc['title']}")
                print(f"   🎯 Elements: {', '.join(desc['style_elements'][:3])}")
                print(f"   🎨 Colors: {', '.join(desc['color_palette'])}")
                print(
                    f"   📍 Best Placements: {', '.join(desc['placement_suggestions'][:2])}"
                )
                print(f"   🔮 Symbolism: {desc['symbolism'][:80]}...")
            else:
                print("   ❌ Description generation failed")
            print(f"   📊 Complexity: {row['style_complexity']}/10")

        print("\n📊 Style Comparison:")
        style_comparison = result.data.select([
            "style",
            "style_complexity",
            pl.col("style_description")
            .struct.field("color_palette")
            .list.len()
            .alias("color_count"),
        ]).sort("style_complexity", descending=True)
        print(style_comparison)

        return result
    print(f"❌ Style exploration failed: {result.error}")
    return None


if __name__ == "__main__":
    print("🎣 New Peche - Tattoo Description Generator Demo")
    print(
        "🎨 Generate creative tattoo descriptions for image generation with new architecture"
    )
    print("=" * 85)

    # Create output directory
    os.makedirs("demo/output", exist_ok=True)

    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("💡 For AI-powered descriptions, set OPENAI_API_KEY environment variable")
        print("   Basic generation will work without API key\n")

    try:
        # Run tattoo generation demos
        demo1 = demo_basic_tattoo_generation()
        demo2 = demo_llm_tattoo_descriptions()
        demo3 = demo_tattoo_style_explorer()

        print("\n🎉 Tattoo Generator Demos Completed!")

        print("Generation Results:")
        if demo1 and demo1.success:
            print(f"  📊 Basic Generation: {len(demo1.data)} tattoo concepts")
            demo1.data.write_csv("demo/output/tattoo_concepts.csv")
            print("  💾 Exported demo/output/tattoo_concepts.csv")

        if demo2 and demo2.success:
            print(f"  🤖 AI Descriptions: {len(demo2.data)} detailed descriptions")
            # Flatten for CSV export
            flattened_data = []
            for row in demo2.data.iter_rows(named=True):
                desc = row["tattoo_description"]
                quality = row["quality_assessment"]
                flattened_data.append({
                    "style": row["style"],
                    "theme": row["theme"],
                    "size": row["size"],
                    "placement": row["placement"],
                    "title": desc["title"],
                    "detailed_description": desc["detailed_description"],
                    "style_elements": ", ".join(desc["style_elements"]),
                    "color_palette": ", ".join(desc["color_palette"]),
                    "placement_suggestions": ", ".join(desc["placement_suggestions"]),
                    "symbolism": desc["symbolism"],
                    "creativity_score": quality["creativity_score"],
                    "visual_clarity": quality["visual_clarity"],
                    "overall_score": quality["overall_score"],
                })
            pl.DataFrame(flattened_data).write_csv(
                "demo/output/llm_tattoo_descriptions.csv"
            )
            print("  💾 Exported demo/output/llm_tattoo_descriptions.csv")

        if demo3 and demo3.success:
            print(f"  🎨 Style Explorer: {len(demo3.data)} style interpretations")
            # Flatten for CSV export with null handling
            flattened_data = []
            for row in demo3.data.iter_rows(named=True):
                desc = row["style_description"]
                flattened_data.append({
                    "theme": row["theme"],
                    "style": row["style"],
                    "style_complexity": row["style_complexity"],
                    "title": desc["title"] if desc else "",
                    "style_elements": ", ".join(desc["style_elements"]) if desc else "",
                    "color_palette": ", ".join(desc["color_palette"]) if desc else "",
                    "symbolism": desc["symbolism"] if desc else "",
                })
            pl.DataFrame(flattened_data).write_csv(
                "demo/output/tattoo_style_explorer.csv"
            )
            print("  💾 Exported demo/output/tattoo_style_explorer.csv")

        print("\n✨ Perfect for Image Generation!")
        print("  • Detailed visual descriptions")
        print("  • Style-specific elements")
        print("  • Color palette guidance")
        print("  • Placement recommendations")
        print("  • Symbolic meaning context")

        print("\n✨ New Architecture Benefits:")
        print("  ⚡ Proper vectorization makes complex calculations instant")
        print("  🧠 Auto-detection eliminates manual template variable specification")
        print("  🚀 Clean .parallel() API for LLM creative content generation")
        print("  🎯 Clear execution patterns improve creative workflow maintainability")

    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback

        traceback.print_exc()
