#!/usr/bin/env python3
"""
LLM Basics Demo - New Peche Architecture
=========================================

Demonstrates basic LLM integration with new architecture:
- LLMJsonStep for structured data generation with Pydantic
- LLMTextStep for simple text generation
- JudgeFilterStep for quality assessment
- Auto-detection of template variables
- Clean parallelization with .parallel()
- Error handling and retries
"""

import os
import pathlib
import sys

import polars as pl
from pydantic import BaseModel, Field

sys.path.append(os.path.join(pathlib.Path(__file__).parent, "..", "src"))

from peche import (
    AddExprStep,
    JudgeFilterStep,
    LLMJsonStep,
    LLMTextStep,
    Pipeline,
    SampleCategoryStep,
    seed,
)


# Simple Pydantic models for structured LLM generation
class ProductReview(BaseModel):
    """Simple product review model."""

    rating: int = Field(ge=1, le=10, description="Rating from 1-10")
    sentiment: str = Field(
        pattern="^(positive|negative|neutral)$", description="Overall sentiment"
    )
    summary: str = Field(
        min_length=10, max_length=80, description="Brief review summary"
    )


class QualityScore(BaseModel):
    """Quality assessment model."""

    score: int = Field(ge=0, le=10, description="Quality score 0-10")
    reasoning: str = Field(min_length=5, max_length=60, description="Brief reasoning")


class SkillsProfile(BaseModel):
    """Skills profile for professionals."""

    primary_skills: list[str] = Field(
        min_items=2, max_items=4, description="Main technical skills"
    )
    experience_level: str = Field(
        pattern="^(junior|mid|senior|expert)$", description="Experience level"
    )
    certifications: list[str] = Field(
        max_items=3, description="Professional certifications"
    )


def demo_basic_llm_generation():
    """Demo basic LLM text generation with simple models."""
    print("🎣 Basic LLM Generation Demo - New Architecture")
    print("=" * 50)

    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Skipping LLM demo - OPENAI_API_KEY not set")
        print("💡 Set OPENAI_API_KEY environment variable to run LLM demos")
        return None

    # Simple product data
    df = pl.DataFrame({
        "product": ["Gaming Laptop", "Wireless Mouse", "Bluetooth Speaker"],
        "price": [1299.99, 49.99, 89.99],
        "category": ["Electronics", "Accessories", "Audio"],
    })

    print("📦 Products to review:")
    print(df)
    print()

    pipeline = Pipeline(
        [
            # Generate AI reviews for each product (with clean parallelization!)
            LLMJsonStep(
                col="review",
                prompt_template="Write a brief product review for {{product}} ({{category}}) priced at ${{price}}. Keep it concise and helpful.",
                response_model=ProductReview,
                temperature=0.7,
            ).parallel(2),  # Clean parallelization API!
            # Quality filter using AI judge
            JudgeFilterStep(
                out_col="quality_check",
                prompt_template="Rate the quality of this product review (0-10): {{review.summary}}",
                judge_model=QualityScore,
                threshold=6,
                temperature=0.2,
            ),
        ],
        seed=42,
        verbose=True,
    )

    print("🤖 Generating AI-powered product reviews...")
    result = pipeline.run(df)

    if result.success:
        print("✅ Basic LLM generation completed!")
        print(f"📈 Generated {len(result.data)} high-quality reviews")

        print("\n📝 AI-Generated Reviews:")
        for row in result.data.iter_rows(named=True):
            review = row["review"]
            quality = row["quality_check"]
            print(f"\n🔍 {row['product']} (${row['price']})")
            print(f"   ⭐ Rating: {review['rating']}/10")
            print(f"   😊 Sentiment: {review['sentiment']}")
            print(f"   📄 Review: {review['summary']}")
            print(f"   ✅ Quality: {quality['score']}/10 - {quality['reasoning']}")

        return result
    print(f"❌ LLM generation failed: {result.error}")
    return None


def demo_text_generation():
    """Demo simple text generation using LLMTextStep."""
    print("\n🎣 Text Generation Demo - New Architecture")
    print("=" * 43)

    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Skipping LLM demo - OPENAI_API_KEY not set")
        return None

    # Create sample data for text generation
    df = pl.DataFrame({
        "topic": ["Artificial Intelligence", "Climate Change", "Space Exploration"],
        "style": ["academic", "conversational", "inspiring"],
        "length": ["short", "medium", "long"],
    })

    print("📝 Topics for text generation:")
    print(df)
    print()

    pipeline = Pipeline(
        [
            # Generate creative introductions (auto-detects template variables!)
            LLMTextStep(
                col="introduction",
                prompt_template="Write a {{style}} {{length}} introduction about {{topic}}. Make it engaging and informative.",
                temperature=0.8,  # Higher creativity
            ).parallel(2),  # Clean parallelization!
            # Generate key takeaways (auto-detects requirements)
            LLMTextStep(
                col="key_takeaway",
                prompt_template="Based on the topic '{{topic}}', provide one key insight or takeaway in a {{style}} tone. Keep it concise.",
                temperature=0.6,
            ).parallel(2),
            # Generate call-to-action (auto-detects requirements)
            LLMTextStep(
                col="call_to_action",
                prompt_template="Write a compelling call-to-action related to {{topic}} in a {{style}} style.",
                temperature=0.7,
            ).parallel(2),
        ],
        seed=42,
        verbose=True,
    )

    print("✍️ Generating creative text content...")
    result = pipeline.run(df)

    if result.success:
        print("✅ Text generation completed!")
        print(f"📄 Generated content for {len(result.data)} topics")

        print("\n📝 Generated Content:")
        for row in result.data.iter_rows(named=True):
            print(f"\n🎯 Topic: {row['topic']} ({row['style']} style)")
            print(f"📖 Introduction: {row['introduction']}")
            print(f"💡 Key Takeaway: {row['key_takeaway']}")
            print(f"🚀 Call-to-Action: {row['call_to_action']}")

        return result
    print(f"❌ Text generation failed: {result.error}")
    return None


def demo_structured_data_generation():
    """Demo structured data generation with more complex models."""
    print("\n🎣 Structured Data Generation Demo - New Architecture")
    print("=" * 57)

    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Skipping LLM demo - OPENAI_API_KEY not set")
        return None

    df = seed(n=4, seed=42)

    pipeline = Pipeline(
        [
            # Add basic professional data
            SampleCategoryStep(
                "role",
                [
                    "Software Engineer",
                    "Data Scientist",
                    "Product Manager",
                    "DevOps Engineer",
                ],
            ),
            SampleCategoryStep("company_type", ["Startup", "Enterprise", "Consulting"]),
            AddExprStep("years_experience", pl.col("id") + 2),  # Vectorized
            # Generate detailed skills profile using LLM (auto-detects all template variables!)
            LLMJsonStep(
                col="skills_profile",
                prompt_template="""Generate a skills profile for a {{role}} with {{years_experience}} years of experience working at a {{company_type}} company.

Include:
- 2-4 primary technical skills relevant to the role
- Experience level (junior/mid/senior/expert)
- Up to 3 relevant certifications

Make it realistic and role-appropriate.""",
                response_model=SkillsProfile,
                temperature=0.6,
            ).parallel(2),  # Clean parallelization!
            # Calculate estimated salary based on skills (vectorized)
            AddExprStep(
                "estimated_salary",
                pl.when(pl.col("role") == "Software Engineer")
                .then(pl.lit(85000))
                .when(pl.col("role") == "Data Scientist")
                .then(pl.lit(95000))
                .when(pl.col("role") == "Product Manager")
                .then(pl.lit(110000))
                .otherwise(pl.lit(90000))  # DevOps
                + (pl.col("years_experience") * 8000),
            ),  # Experience bonus
        ],
        seed=42,
        verbose=True,
    )

    print("🤖 Generating structured professional profiles...")
    result = pipeline.run(df)

    if result.success:
        print("✅ Structured data generation completed!")
        print(f"📈 Generated {len(result.data)} professional profiles")

        print("\n👥 AI-Generated Professional Profiles:")
        for i, row in enumerate(result.data.iter_rows(named=True), 1):
            skills = row["skills_profile"]
            print(f"\n👤 Professional {i}: {row['role']}")
            print(f"   🏢 Company Type: {row['company_type']}")
            print(f"   📅 Experience: {row['years_experience']} years")
            print(f"   💰 Est. Salary: ${row['estimated_salary']:,}")
            if skills:
                print(f"   🛠️  Skills: {', '.join(skills['primary_skills'])}")
                print(f"   📊 Level: {skills['experience_level']}")
                if skills["certifications"]:
                    print(f"   🏆 Certs: {', '.join(skills['certifications'])}")

        # Skills analysis
        print("\n📊 Skills Analysis:")
        all_skills = []
        for row in result.data.iter_rows(named=True):
            skills = row["skills_profile"]
            if skills and skills["primary_skills"]:
                all_skills.extend(skills["primary_skills"])

        # Count skill frequency
        from collections import Counter

        skill_counts = Counter(all_skills)
        print("Most common skills:")
        for skill, count in skill_counts.most_common(5):
            print(f"  🔧 {skill}: {count} professionals")

        return result
    print(f"❌ Structured data generation failed: {result.error}")
    return None


def demo_llm_error_handling():
    """Demo LLM error handling and retry mechanisms."""
    print("\n🎣 LLM Error Handling Demo - New Architecture")
    print("=" * 50)

    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Skipping LLM demo - OPENAI_API_KEY not set")
        return None

    # Create data that might cause validation issues
    df = pl.DataFrame({
        "text": [
            "x",  # Very short - might cause validation issues
            "This is a reasonable length text for analysis",
            "ok",  # Also very short
            "Here's a properly sized text that should work fine for analysis",
        ]
    })

    class StrictAnalysis(BaseModel):
        """Model with strict validation that might fail."""

        analyzed_text: str = Field(
            min_length=8, max_length=100, description="Analysis of the text"
        )
        word_count: int = Field(gt=0, description="Number of words")
        category: str = Field(
            pattern="^(very_short|short|medium|long)$",
            description="Text length category",
        )

    print("📝 Text data (some may cause validation issues):")
    print(df)
    print()

    pipeline = Pipeline(
        [
            LLMJsonStep(
                col="analysis",
                prompt_template="Analyze this text: '{{text}}'. Categorize length as very_short/short/medium/long and count words.",
                response_model=StrictAnalysis,
                temperature=0.1,  # Low temperature for consistency
                continue_on_error=True,  # Handle errors gracefully
            )
        ],
        seed=42,
        verbose=True,
    )

    print("🤖 Running LLM with strict validation (will demonstrate error recovery)...")
    result = pipeline.run(df)

    if result.success:
        print("✅ LLM error handling demo completed!")
        print(f"📈 Successfully processed {len(result.data)} texts")

        print("\n📊 Analysis Results:")
        for row in result.data.iter_rows(named=True):
            analysis = row["analysis"]
            if analysis:  # Check if analysis succeeded
                print(f"📝 Text: '{row['text']}'")
                print(f"   Analysis: {analysis['analyzed_text']}")
                print(f"   Words: {analysis['word_count']}")
                print(f"   Category: {analysis['category']}")
            else:
                print(f"❌ Text: '{row['text']}' - Analysis failed")
            print()

        return result
    print("⚠️ Some texts failed validation (expected behavior)")
    print(f"📊 Processed {result.completed_steps}/{result.total_steps} steps")
    print(f"💾 Partial results: {len(result.data)} rows")
    if result.data is not None and len(result.data) > 0:
        print("Successful analyses:")
        for row in result.data.iter_rows(named=True):
            if row.get("analysis"):
                print(f"  ✅ '{row['text']}' → {row['analysis']['category']}")
    return result


if __name__ == "__main__":
    print("🎣 New Peche - LLM Basics Demos")
    print("🚀 Learn AI-powered data generation with new architecture")
    print("=" * 65)

    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not found in environment variables")
        print("💡 To run LLM demos:")
        print("   1. Get an OpenAI API key from https://platform.openai.com/")
        print(
            "   2. Set it as an environment variable: export OPENAI_API_KEY='your-key-here'"
        )
        print("   3. Or create a .env file with: OPENAI_API_KEY=your-key-here")
        print("\n🔄 Running demos in API key detection mode...")

    try:
        # Run LLM demos
        demo1 = demo_basic_llm_generation()
        demo2 = demo_text_generation()
        demo3 = demo_structured_data_generation()
        demo4 = demo_llm_error_handling()

        print("\nLLM Basics Demos Completed!")

        if any([demo1, demo2, demo3, demo4]):
            print("Generation Results:")
            if demo1 and demo1.success:
                print(f"  Basic Generation: {len(demo1.data)} product reviews")
                # Flatten nested data for CSV export
                flattened_data = []
                for row in demo1.data.iter_rows(named=True):
                    review = row["review"]
                    quality = row["quality_check"]
                    flattened_data.append({
                        "product": row["product"],
                        "price": row["price"],
                        "category": row["category"],
                        "review_rating": review["rating"],
                        "review_sentiment": review["sentiment"],
                        "review_summary": review["summary"],
                        "quality_score": quality["score"],
                        "quality_reasoning": quality["reasoning"],
                    })
                pl.DataFrame(flattened_data).write_csv(
                    "demo/output/llm_product_reviews.csv"
                )
                print("  Exported demo/output/llm_product_reviews.csv")
            if demo2 and demo2.success:
                print(f"  Text Generation: {len(demo2.data)} creative content pieces")
                demo2.data.write_csv("demo/output/llm_text_content.csv")
                print("  Exported demo/output/llm_text_content.csv")
            if demo3 and demo3.success:
                print(f"  Structured Data: {len(demo3.data)} professional profiles")
                # Flatten nested data for CSV export
                flattened_data = []
                for row in demo3.data.iter_rows(named=True):
                    skills = row["skills_profile"]
                    flattened_data.append({
                        "id": row["id"],
                        "role": row["role"],
                        "company_type": row["company_type"],
                        "years_experience": row["years_experience"],
                        "estimated_salary": row["estimated_salary"],
                        "primary_skills": ", ".join(skills["primary_skills"])
                        if skills
                        else "",
                        "experience_level": skills["experience_level"]
                        if skills
                        else "",
                        "certifications": ", ".join(skills["certifications"])
                        if skills and skills["certifications"]
                        else "",
                    })
                pl.DataFrame(flattened_data).write_csv(
                    "demo/output/llm_professional_profiles.csv"
                )
                print("  Exported demo/output/llm_professional_profiles.csv")
            if demo4:
                print("  Error Handling: Demonstrated retry mechanisms")
                if demo4.data is not None:
                    # Export as JSON to handle nested data
                    with open(
                        "demo/output/llm_error_handling.json", "w", encoding="utf-8"
                    ) as f:
                        f.write(demo4.data.write_json())
                    print("  Exported demo/output/llm_error_handling.json")
        else:
            print("All LLM demos skipped - OPENAI_API_KEY not set")
            print("Set up your API key to experience AI-powered data generation!")

        print("\n✨ New Architecture Benefits:")
        print("  🚀 Clean .parallel(n) API for parallelization")
        print("  🧠 Auto-detection of template variables")
        print("  🎯 Clear separation: LLMJsonStep vs LLMTextStep")
        print("  🛡️ Robust error handling with continue_on_error")

    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback

        traceback.print_exc()
