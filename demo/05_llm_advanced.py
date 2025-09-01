#!/usr/bin/env python3
"""
Advanced LLM Demo - New Peche Architecture
==========================================

Demonstrates advanced LLM features with new architecture:
- Sequential vs parallel processing performance comparison
- Multi-stage LLM workflows with dependencies
- Complex Pydantic models with nested structures
- Flatten feature for easier data access
- Performance optimization with clean .parallel() API
"""

import os
import pathlib
import sys
import time

import polars as pl
from pydantic import BaseModel, Field

sys.path.append(os.path.join(pathlib.Path(__file__).parent, "..", "src"))

from peche import (
    AddExprStep,
    FilterWhereStep,
    JudgeFilterStep,
    LLMJsonStep,
    Pipeline,
    SampleCategoryStep,
    seed,
)


# Complex Pydantic models
class CompanyAnalysis(BaseModel):
    """Comprehensive company analysis."""

    industry_assessment: str = Field(
        min_length=20, max_length=100, description="Industry analysis"
    )
    competitive_advantages: list[str] = Field(
        min_items=2, max_items=4, description="Key advantages"
    )
    growth_potential: str = Field(
        pattern="^(low|medium|high|very_high)$", description="Growth potential"
    )
    risk_factors: list[str] = Field(min_items=1, max_items=3, description="Main risks")
    investment_recommendation: str = Field(
        pattern="^(avoid|hold|buy|strong_buy)$", description="Investment rec"
    )


class MarketingStrategy(BaseModel):
    """Marketing strategy recommendations."""

    target_demographics: list[str] = Field(
        min_items=2, max_items=4, description="Target audiences"
    )
    key_messages: list[str] = Field(
        min_items=2, max_items=3, description="Core messages"
    )
    recommended_channels: list[str] = Field(
        min_items=2, max_items=5, description="Marketing channels"
    )
    budget_allocation: str = Field(
        min_length=30, max_length=80, description="Budget recommendations"
    )


class QualityAssessment(BaseModel):
    """Quality assessment for filtering."""

    score: int = Field(ge=0, le=10, description="Quality score")
    reasoning: str = Field(
        min_length=10, max_length=100, description="Assessment reasoning"
    )
    actionable: bool = Field(description="Whether recommendations are actionable")


def demo_sequential_vs_parallel():
    """Demo sequential vs parallel LLM processing performance with new architecture."""
    print("🎣 Sequential vs Parallel LLM Processing - New Architecture")
    print("=" * 60)

    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Skipping LLM demo - OPENAI_API_KEY not set")
        return None

    # Create company data for analysis
    df = pl.DataFrame({
        "company": ["TechCorp", "DataFlow", "CloudFirst", "AIVentures"],
        "industry": ["Software", "Analytics", "Cloud Services", "AI/ML"],
        "employees": [250, 150, 400, 80],
        "revenue_millions": [25, 18, 45, 12],
    })

    print("🏢 Companies to analyze:")
    print(df)
    print()

    # Sequential processing (no parallelization)
    print("🔄 Sequential Processing:")
    sequential_pipeline = Pipeline(
        [
            LLMJsonStep(
                col="analysis_seq",
                prompt_template="Analyze {{company}} in the {{industry}} industry with {{employees}} employees and ${{revenue_millions}}M revenue. Provide comprehensive business analysis.",
                response_model=CompanyAnalysis,
                temperature=0.4,
            )  # No .parallel() - defaults to sequential
        ],
        verbose=True,
    )

    start_time = time.time()
    result_seq = sequential_pipeline.run(df)
    seq_time = time.time() - start_time

    print(f"Sequential time: {seq_time:.2f}s")
    print()

    # Parallel processing with clean new API
    print("⚡ Parallel Processing (new .parallel() API):")
    parallel_pipeline = Pipeline(
        [
            LLMJsonStep(
                col="analysis_par",
                prompt_template="Analyze {{company}} in the {{industry}} industry with {{employees}} employees and ${{revenue_millions}}M revenue. Provide comprehensive business analysis.",
                response_model=CompanyAnalysis,
                temperature=0.4,
            ).parallel(3)  # Clean parallelization API!
        ],
        verbose=True,
    )

    start_time = time.time()
    result_par = parallel_pipeline.run(df)
    par_time = time.time() - start_time

    print(f"Parallel time: {par_time:.2f}s")
    if seq_time > 0 and par_time > 0:
        speedup = seq_time / par_time
        print(f"🚀 Speedup: {speedup:.1f}x faster with new .parallel() API!")

    if result_par and result_par.success:
        print("\n📊 Analysis Results:")
        for row in result_par.data.iter_rows(named=True):
            analysis = row["analysis_par"]
            if analysis:  # Check for null analysis
                print(f"\n🏢 {row['company']} ({row['industry']})")
                print(f"   📈 Growth: {analysis['growth_potential']}")
                print(f"   💡 Recommendation: {analysis['investment_recommendation']}")
                print(
                    f"   💪 Advantages: {', '.join(analysis['competitive_advantages'][:2])}"
                )
            else:
                print(f"\n🏢 {row['company']} ({row['industry']}): Analysis failed")

    return result_par


def demo_multi_stage_workflow():
    """Demo multi-stage LLM workflow with dependencies using new architecture."""
    print("\n🎣 Multi-Stage LLM Workflow - New Architecture")
    print("=" * 50)

    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Skipping LLM demo - OPENAI_API_KEY not set")
        return None

    df = seed(n=3, seed=42)

    pipeline = Pipeline(
        [
            # Stage 1: Basic company data
            SampleCategoryStep(
                "company_name",
                ["InnovateAI", "DataDriven Corp", "CloudScale Solutions"],
            ),
            SampleCategoryStep(
                "industry", ["AI/ML", "Data Analytics", "Cloud Computing"]
            ),
            AddExprStep(
                "employee_count", pl.col("id") * 100 + 50
            ),  # Auto-detects requirements
            AddExprStep(
                "annual_revenue", pl.col("employee_count") * 150
            ),  # Auto-detects requirements
            # Stage 2: Company analysis (first LLM step with parallelization)
            LLMJsonStep(
                col="company_analysis",
                prompt_template="""Analyze {{company_name}} in the {{industry}} sector.

Company Details:
- Employees: {{employee_count}}
- Revenue: ${{annual_revenue}}K annually

Provide comprehensive business analysis including competitive advantages, growth potential, and risks.""",
                response_model=CompanyAnalysis,
                temperature=0.5,
            ).parallel(2),  # Clean parallelization API!
            # Stage 3: Marketing strategy (depends on company analysis - must be sequential)
            LLMJsonStep(
                col="marketing_strategy",
                prompt_template="""Create a marketing strategy for {{company_name}}.

Company Context:
- Industry: {{industry}}
- Size: {{employee_count}} employees
- Analysis: {{company_analysis.industry_assessment}}
- Advantages: {{company_analysis.competitive_advantages}}
- Growth Potential: {{company_analysis.growth_potential}}

Develop targeted marketing recommendations.""",
                response_model=MarketingStrategy,
                temperature=0.6,
            ),  # No parallelization - depends on previous LLM output
            # Stage 4: Quality filter (depends on both previous stages)
            JudgeFilterStep(
                out_col="strategy_quality",
                prompt_template="""Assess the quality of this marketing strategy:

Company: {{company_name}}
Strategy: {{marketing_strategy.key_messages}}
Channels: {{marketing_strategy.recommended_channels}}
Budget: {{marketing_strategy.budget_allocation}}

Rate comprehensiveness and actionability.""",
                judge_model=QualityAssessment,
                threshold=6,
                temperature=0.2,
            ),
        ],
        seed=42,
        verbose=True,
    )

    print("🤖 Running multi-stage LLM workflow...")
    result = pipeline.run(df)

    if result.success:
        print("✅ Multi-stage workflow completed!")
        print(f"📈 Generated {len(result.data)} complete business strategies")

        print("\n📋 Complete Business Analysis & Strategy:")
        for i, row in enumerate(result.data.iter_rows(named=True), 1):
            analysis = row["company_analysis"]
            strategy = row["marketing_strategy"]
            quality = row["strategy_quality"]

            print(f"\n🏢 Company {i}: {row['company_name']}")
            print(
                f"   📊 Industry: {row['industry']} ({row['employee_count']} employees)"
            )

            if analysis:
                print(f"   📈 Growth Potential: {analysis['growth_potential']}")
                print(f"   💡 Investment Rec: {analysis['investment_recommendation']}")
            else:
                print("   ❌ Analysis failed")

            if strategy:
                print(
                    f"   🎯 Target Demographics: {', '.join(strategy['target_demographics'][:2])}"
                )
                print(f"   📢 Key Messages: {', '.join(strategy['key_messages'][:2])}")
                print(
                    f"   📺 Channels: {', '.join(strategy['recommended_channels'][:3])}"
                )
            else:
                print("   ❌ Strategy failed")

            if quality:
                print(
                    f"   ✅ Strategy Quality: {quality['score']}/10 ({'Actionable' if quality['actionable'] else 'Needs Work'})"
                )
            else:
                print("   ❌ Quality assessment failed")

        return result
    print(f"❌ Multi-stage workflow failed: {result.error}")
    return None


def demo_flatten_feature():
    """Demo the flatten feature for easier data access with new architecture."""
    print("\n🎣 Flatten Feature Demo - New Architecture")
    print("=" * 45)

    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Skipping LLM demo - OPENAI_API_KEY not set")
        return None

    df = pl.DataFrame({
        "product": ["Smart Watch", "Wireless Earbuds"],
        "price": [299, 149],
        "category": ["Wearables", "Audio"],
    })

    print("📦 Products for flattened analysis:")
    print(df)
    print()

    pipeline = Pipeline(
        [
            # Generate analysis with flatten=True
            LLMJsonStep(
                col="analysis",
                prompt_template="Analyze {{product}} ({{category}}) at ${{price}}. Provide detailed business analysis.",
                response_model=CompanyAnalysis,  # Reusing for demo
                temperature=0.5,
                flatten=True,  # 🆕 Flatten into separate columns!
            ),
            # Now we can easily use the flattened data in downstream steps (vectorized!)
            AddExprStep(
                "investment_score",
                pl.when(pl.col("analysis_investment_recommendation") == "strong_buy")
                .then(pl.lit(10))
                .when(pl.col("analysis_investment_recommendation") == "buy")
                .then(pl.lit(8))
                .when(pl.col("analysis_investment_recommendation") == "hold")
                .then(pl.lit(5))
                .otherwise(pl.lit(2)),
            ),  # avoid
            # Filter based on flattened data (DataFrame operation)
            FilterWhereStep(
                predicate=lambda df: df["analysis_growth_potential"].is_in([
                    "high",
                    "very_high",
                ]),
                requires={"analysis_growth_potential"},
                name="high_growth_products",
            ),
        ],
        seed=42,
        verbose=True,
    )

    print("🤖 Running pipeline with flatten=True...")
    result = pipeline.run(df)

    if result.success:
        print("✅ Flatten feature demo completed!")
        print(f"📈 Filtered to {len(result.data)} high-growth products")

        print("\n📊 Flattened Analysis Data:")
        flattened_cols = [
            col for col in result.data.columns if col.startswith("analysis_")
        ]
        print(f"Flattened columns: {len(flattened_cols)}")
        for col in flattened_cols:
            print(f"  📋 {col}")

        print("\n🎯 High-Growth Product Analysis:")
        for row in result.data.iter_rows(named=True):
            print(f"\n📦 {row['product']} (${row['price']})")
            print(f"   📈 Growth Potential: {row['analysis_growth_potential']}")
            print(f"   💡 Investment Rec: {row['analysis_investment_recommendation']}")
            print(f"   📊 Investment Score: {row['investment_score']}/10")
            # Handle list fields safely
            advantages = row.get("analysis_competitive_advantages", [])
            if advantages and isinstance(advantages, list):
                print(f"   💪 Advantages: {', '.join(advantages[:2])}")

        print("\n✨ Flatten Benefits Demonstrated:")
        print("  🔧 Easy downstream operations with flattened columns")
        print("  📊 Direct column access: analysis_growth_potential")
        print("  🎯 Simple filtering on LLM-generated fields")
        print("  🔄 Automatic 'provides' column detection")

        return result
    print(f"❌ Flatten demo failed: {result.error}")
    return None


if __name__ == "__main__":
    print("🎣 New Peche - Advanced LLM Demos")
    print("🚀 Master complex AI workflows and optimization with new architecture")
    print("=" * 70)

    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not found")
        print("💡 Advanced LLM demos require OpenAI API access")
        print("   Set OPENAI_API_KEY environment variable to continue")

    try:
        # Run advanced LLM demos
        demo1 = demo_sequential_vs_parallel()
        demo2 = demo_multi_stage_workflow()
        demo3 = demo_flatten_feature()

        print("\n🎉 Advanced LLM Demos Completed!")

        if any([demo1, demo2, demo3]):
            print("✨ Advanced LLM Features Demonstrated:")
            print("  ⚡ Clean .parallel(n) API vs sequential processing")
            print("  🔗 Multi-stage workflows with LLM dependencies")
            print("  🧩 Complex Pydantic models for structured data")
            print("  📊 Flatten feature for easier downstream processing")
            print("  🎯 Quality filtering with sophisticated criteria")
            print("  🔄 Auto-detection eliminates manual dependency management")
            print("  🛡️ Robust error handling in complex workflows")

            # Export results if available
            if demo2 and demo2.success:
                # Flatten complex nested data for CSV export
                flattened_data = []
                for row in demo2.data.iter_rows(named=True):
                    analysis = row["company_analysis"]
                    strategy = row["marketing_strategy"]
                    quality = row["strategy_quality"]
                    flattened_data.append({
                        "company_name": row["company_name"],
                        "industry": row["industry"],
                        "employee_count": row["employee_count"],
                        "growth_potential": analysis["growth_potential"],
                        "investment_recommendation": analysis[
                            "investment_recommendation"
                        ],
                        "competitive_advantages": ", ".join(
                            analysis["competitive_advantages"]
                        ),
                        "target_demographics": ", ".join(
                            strategy["target_demographics"]
                        ),
                        "key_messages": ", ".join(strategy["key_messages"]),
                        "recommended_channels": ", ".join(
                            strategy["recommended_channels"]
                        ),
                        "quality_score": quality["score"],
                        "actionable": quality["actionable"],
                    })

                pl.DataFrame(flattened_data).write_csv(
                    "demo/output/business_strategies.csv"
                )
                print("\n💾 Exported demo/output/business_strategies.csv")
        else:
            print("⚠️ All advanced LLM demos skipped - OPENAI_API_KEY not set")

        print("\n🎯 Advanced LLM Best Practices with New Architecture:")
        print("  • Use .parallel(n) for independent LLM calls")
        print("  • Use sequential processing for dependent workflows")
        print("  • Flatten complex structures for easier analysis")
        print("  • Auto-detection reduces configuration errors")
        print("  • Implement quality filters to ensure valuable output")
        print("  • Design Pydantic models with proper validation")

    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback

        traceback.print_exc()
