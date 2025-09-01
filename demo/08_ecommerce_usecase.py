#!/usr/bin/env python3
"""
E-commerce Use Case Demo - New Peche Architecture
=================================================

Real-world e-commerce scenario demonstrating:
- Product catalog generation with variants
- Pricing strategies and calculations (properly vectorized!)
- Inventory management simulation
- SEO-friendly content generation with LLM
- Customer segmentation and targeting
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
    LLMJsonStep,
    LLMTextStep,
    Pipeline,
    SampleCategoryStep,
    TemplateStep,
    seed,
)


# Pydantic models for structured data
class ProductDescription(BaseModel):
    """Product description for SEO and marketing."""

    title: str = Field(min_length=10, max_length=60, description="SEO-optimized title")
    description: str = Field(
        min_length=50, max_length=150, description="Product description"
    )
    key_features: list[str] = Field(
        min_items=3, max_items=5, description="Key product features"
    )
    target_keywords: list[str] = Field(
        min_items=2, max_items=4, description="SEO keywords"
    )


def demo_basic_catalog_generation():
    """Demo basic e-commerce catalog generation with new architecture."""
    print("🎣 Basic E-commerce Catalog Generation - New Architecture")
    print("=" * 60)

    df = seed(n=3, seed=42)  # Start with 3 base products

    # Build comprehensive catalog generation pipeline
    pipeline = Pipeline(
        [
            # Product base information
            SampleCategoryStep(
                "brand", ["TechCorp", "InnovateMax", "QualityFirst", "ProGear"]
            ),
            SampleCategoryStep(
                "category",
                ["Electronics", "Home & Garden", "Sports", "Fashion"],
                weights=[0.4, 0.25, 0.2, 0.15],
            ),
            # Base cost calculation (properly vectorized!)
            AddExprStep(
                "base_cost",
                pl.when(pl.col("category") == "Electronics")
                .then(pl.lit(50) + pl.col("id") * 20)
                .when(pl.col("category") == "Home & Garden")
                .then(pl.lit(25) + pl.col("id") * 15)
                .when(pl.col("category") == "Sports")
                .then(pl.lit(30) + pl.col("id") * 18)
                .otherwise(pl.lit(20) + pl.col("id") * 12),
            ),  # Fashion
            # Generate base SKU (auto-detects template variables!)
            TemplateStep(
                "base_sku", "{{brand|upper}}-{{category|replace(' ', '')|upper}}-{{id}}"
            ),
            # Size variants (DataFrame operation)
            CrossWithStep("size", ["XS", "S", "M", "L", "XL"]),
            # Color variants (DataFrame operation)
            CrossWithStep("color", ["Black", "White", "Red", "Blue", "Green", "Gray"]),
            # Size-based pricing adjustments (properly vectorized!)
            AddExprStep(
                "size_multiplier",
                pl.when(pl.col("size") == "XL")
                .then(pl.lit(1.15))
                .when(pl.col("size") == "L")
                .then(pl.lit(1.10))
                .when(pl.col("size") == "M")
                .then(pl.lit(1.0))
                .when(pl.col("size") == "S")
                .then(pl.lit(0.95))
                .otherwise(pl.lit(0.90)),
            ),  # XS
            # Color-based pricing adjustments (vectorized)
            AddExprStep(
                "color_premium",
                pl.when(pl.col("color").is_in(["Red", "Blue"]))
                .then(pl.lit(5))
                .when(pl.col("color") == "White")
                .then(pl.lit(3))
                .otherwise(pl.lit(0)),
            ),
            # Generate variant SKUs (auto-detects requirements)
            TemplateStep("variant_sku", "{{base_sku}}-{{size}}-{{color}}"),
            # Calculate retail price (cost + margin) - vectorized!
            AddExprStep(
                "retail_price",
                (
                    pl.col("base_cost") * pl.col("size_multiplier")
                    + pl.col("color_premium")
                )
                * 2.2,
            ),
            # Add seasonal pricing (vectorized)
            AddExprStep(
                "season_factor",
                pl.when(pl.col("category") == "Sports")
                .then(pl.lit(1.1))  # Sports premium
                .when(pl.col("category") == "Fashion")
                .then(pl.lit(1.05))  # Fashion premium
                .otherwise(pl.lit(1.0)),
            ),
            AddExprStep(
                "final_price",
                (pl.col("retail_price") * pl.col("season_factor")).round(2),
            ),
            # Determine pricing tier (vectorized)
            AddExprStep(
                "price_tier",
                pl.when(pl.col("final_price") >= 200)
                .then(pl.lit("Premium"))
                .when(pl.col("final_price") >= 100)
                .then(pl.lit("Mid-Range"))
                .when(pl.col("final_price") >= 50)
                .then(pl.lit("Budget"))
                .otherwise(pl.lit("Economy")),
            ),
            # Calculate profit margin (vectorized)
            AddExprStep(
                "profit_margin",
                (
                    (pl.col("final_price") - pl.col("base_cost"))
                    / pl.col("final_price")
                    * 100
                ).round(1),
            ),
            # Inventory simulation (vectorized)
            AddExprStep(
                "initial_stock",
                pl.when(pl.col("price_tier") == "Premium")
                .then(pl.lit(25))
                .when(pl.col("price_tier") == "Mid-Range")
                .then(pl.lit(50))
                .when(pl.col("price_tier") == "Budget")
                .then(pl.lit(100))
                .otherwise(pl.lit(150)),
            ),  # Economy
            # Demand estimation (vectorized)
            AddExprStep(
                "weekly_demand",
                pl.when(pl.col("final_price") < 50)
                .then(pl.lit(20))
                .when(pl.col("final_price") < 100)
                .then(pl.lit(12))
                .when(pl.col("final_price") < 200)
                .then(pl.lit(8))
                .otherwise(pl.lit(4)),
            ),
            # Stock weeks calculation (vectorized)
            AddExprStep(
                "weeks_of_stock",
                (pl.col("initial_stock") / pl.col("weekly_demand")).round(1),
            ),
            # Stock status (vectorized)
            AddExprStep(
                "stock_status",
                pl.when(pl.col("weeks_of_stock") < 2)
                .then(pl.lit("Low"))
                .when(pl.col("weeks_of_stock") < 4)
                .then(pl.lit("Medium"))
                .when(pl.col("weeks_of_stock") < 8)
                .then(pl.lit("Good"))
                .otherwise(pl.lit("High")),
            ),
            # Reorder recommendation (vectorized)
            AddExprStep("reorder_needed", pl.col("weeks_of_stock") < 4),
        ],
        seed=42,
        verbose=True,
    )

    result = pipeline.run(df)

    if result.success:
        print("✅ Basic catalog generation completed!")
        print(
            f"📈 Generated {len(result.data)} product variants from {len(df)} base products"
        )
        print(f"🔍 Expansion factor: {len(result.data) / len(df):.0f}x")

        # Show sample products
        print("\n🛍️ Sample Product Variants:")
        sample_cols = [
            "variant_sku",
            "brand",
            "category",
            "size",
            "color",
            "final_price",
            "price_tier",
        ]
        print(result.data.head(10).select(sample_cols))

        # Catalog analytics
        print("\n📊 Catalog Analytics:")
        category_stats = (
            result.data.group_by(["category", "price_tier"])
            .agg([
                pl.col("variant_sku").count().alias("variants"),
                pl.col("final_price").mean().round(2).alias("avg_price"),
                pl.col("profit_margin").mean().round(1).alias("avg_margin"),
            ])
            .sort(["category", "avg_price"], descending=[False, True])
        )
        print(category_stats)

        # Inventory summary
        print("\n📦 Inventory Summary:")
        inventory_stats = (
            result.data.group_by("stock_status")
            .agg([
                pl.col("variant_sku").count().alias("products"),
                pl.col("reorder_needed").sum().alias("need_reorder"),
            ])
            .sort("products", descending=True)
        )
        print(inventory_stats)

        return result
    print(f"❌ Basic catalog generation failed: {result.error}")
    return None


def demo_llm_enhanced_catalog():
    """Demo LLM-enhanced catalog with SEO content using new architecture."""
    print("\n🎣 LLM-Enhanced Catalog Generation - New Architecture")
    print("=" * 57)

    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Skipping LLM demo - OPENAI_API_KEY not set")
        return None

    # Start with fewer products for LLM demo (cost consideration)
    df = seed(n=2, seed=123)

    # Create enhanced pipeline with LLM content
    enhanced_pipeline = Pipeline(
        [
            # Basic product setup
            SampleCategoryStep(
                "product_name", ["Smart Fitness Tracker", "Wireless Bluetooth Speaker"]
            ),
            SampleCategoryStep("category", ["Electronics", "Electronics"]),
            SampleCategoryStep("brand", ["TechCorp", "InnovateMax"]),
            AddExprStep(
                "base_price", pl.col("id") * 50 + 99
            ),  # Auto-detects requirements
            # Single variant for LLM demo (to control costs)
            CrossWithStep("color", ["Black", "White"]),
            AddExprStep(
                "final_price", pl.col("base_price") + 25
            ),  # Auto-detects requirements
            TemplateStep(
                "variant_sku",
                "{{brand|upper}}-{{product_name|replace(' ', '')|upper}}-{{color|upper}}",
            ),
            # Generate SEO-optimized product content with parallelization!
            LLMJsonStep(
                col="seo_content",
                prompt_template="""Create SEO-optimized e-commerce content for:

Product: {{product_name}} ({{color}})
Brand: {{brand}}
Category: {{category}}
Price: ${{final_price}}

Generate compelling title, description, key features, and SEO keywords for online marketplace.""",
                response_model=ProductDescription,
                temperature=0.7,
            ).parallel(2),  # Clean parallelization API!
            # Generate marketing tagline using LLMTextStep with parallelization
            LLMTextStep(
                col="marketing_tagline",
                prompt_template="Create a catchy, memorable marketing tagline for {{brand}} {{product_name}} in {{color}}. Make it punchy and brand-appropriate.",
                temperature=0.8,  # Higher creativity for marketing
            ).parallel(2),  # Clean parallelization API!
            # Generate social media caption with parallelization
            LLMTextStep(
                col="social_caption",
                prompt_template="Write an engaging social media caption for {{brand}} {{product_name}} ({{color}}) priced at ${{final_price}}. Include relevant hashtags and call-to-action.",
                temperature=0.7,
            ).parallel(2),  # Clean parallelization API!
            # Add SEO score based on content quality (vectorized)
            AddExprStep(
                "seo_score", pl.lit(7) + (pl.col("id") % 3)
            ),  # Simulate 7-9 score
            # Filter for high-quality content (DataFrame operation)
            FilterWhereStep(
                predicate=lambda df: df["seo_score"] >= 7,
                requires={"seo_score"},
                name="high_quality_seo",
            ),
        ],
        seed=123,
        verbose=True,
    )

    print("🤖 Generating LLM-enhanced catalog...")
    result = enhanced_pipeline.run(df)

    if result.success:
        print("✅ LLM-enhanced catalog completed!")
        print(f"📈 Generated {len(result.data)} high-quality product listings")

        print("\n🛍️ AI-Enhanced Product Listings:")
        for i, row in enumerate(result.data.iter_rows(named=True), 1):
            seo_content = row["seo_content"]
            print(f"\n📦 Product {i}: {row['product_name']} ({row['color']})")
            print(f"   🏷️  SKU: {row['variant_sku']}")
            print(f"   💰 Price: ${row['final_price']}")
            print(f"   📊 SEO Score: {row['seo_score']}/10")

            if seo_content:
                print(f"   📝 Title: {seo_content['title']}")
                print(f"   📄 Description: {seo_content['description'][:80]}...")
                print(f"   ✨ Features: {', '.join(seo_content['key_features'][:3])}")
                print(f"   🔍 Keywords: {', '.join(seo_content['target_keywords'])}")
                print(f"   🎯 Tagline: {row['marketing_tagline']}")
                print(f"   📱 Social: {row['social_caption'][:60]}...")

        return result
    print(f"❌ LLM-enhanced catalog failed: {result.error}")
    return None


def demo_customer_segmentation():
    """Demo customer segmentation for targeted marketing with new architecture."""
    print("\n🎣 Customer Segmentation - New Architecture")
    print("=" * 47)

    # Generate customer data
    customers_df = seed(n=8, seed=456)

    pipeline = Pipeline(
        [
            # Customer demographics
            SampleCategoryStep(
                "age_group",
                ["18-25", "26-35", "36-45", "46-55", "55+"],
                weights=[0.2, 0.3, 0.25, 0.15, 0.1],
            ),
            SampleCategoryStep(
                "income_bracket",
                ["Low", "Medium", "High", "Premium"],
                weights=[0.3, 0.4, 0.25, 0.05],
            ),
            SampleCategoryStep(
                "shopping_frequency",
                ["Weekly", "Monthly", "Quarterly", "Rarely"],
                weights=[0.1, 0.4, 0.3, 0.2],
            ),
            # Calculate customer lifetime value (properly vectorized!)
            AddExprStep(
                "annual_spend",
                pl.when(pl.col("income_bracket") == "Premium")
                .then(pl.lit(2000) + pl.col("id") * 100)
                .when(pl.col("income_bracket") == "High")
                .then(pl.lit(800) + pl.col("id") * 50)
                .when(pl.col("income_bracket") == "Medium")
                .then(pl.lit(400) + pl.col("id") * 25)
                .otherwise(pl.lit(200) + pl.col("id") * 10),
            ),
            # Shopping frequency multiplier (vectorized)
            AddExprStep(
                "frequency_multiplier",
                pl.when(pl.col("shopping_frequency") == "Weekly")
                .then(pl.lit(1.5))
                .when(pl.col("shopping_frequency") == "Monthly")
                .then(pl.lit(1.2))
                .when(pl.col("shopping_frequency") == "Quarterly")
                .then(pl.lit(1.0))
                .otherwise(pl.lit(0.7)),
            ),
            AddExprStep(
                "adjusted_clv",
                (pl.col("annual_spend") * pl.col("frequency_multiplier")).round(0),
            ),
            # Customer segment (vectorized)
            AddExprStep(
                "customer_segment",
                pl.when(pl.col("adjusted_clv") >= 1500)
                .then(pl.lit("VIP"))
                .when(pl.col("adjusted_clv") >= 800)
                .then(pl.lit("High Value"))
                .when(pl.col("adjusted_clv") >= 400)
                .then(pl.lit("Regular"))
                .otherwise(pl.lit("Budget")),
            ),
            # Recommended product categories (vectorized)
            AddExprStep(
                "recommended_category",
                pl.when(pl.col("customer_segment") == "VIP")
                .then(pl.lit("Premium Electronics"))
                .when(pl.col("customer_segment") == "High Value")
                .then(pl.lit("Electronics"))
                .when(pl.col("customer_segment") == "Regular")
                .then(pl.lit("Home & Garden"))
                .otherwise(pl.lit("Fashion")),
            ),
            # Marketing message (auto-detects all template variables!)
            TemplateStep(
                "marketing_message",
                "{{age_group}} customer ({{customer_segment}}): Target {{recommended_category}} - CLV ${{adjusted_clv}}",
            ),
            # Generate customer ID (auto-detects requirements)
            TemplateStep(
                "customer_id", "CUST_{{id}}_{{customer_segment|replace(' ', '')|upper}}"
            ),
        ],
        seed=456,
        verbose=True,
    )

    result = pipeline.run(customers_df)

    if result.success:
        print("✅ Customer segmentation completed!")
        print(f"📈 Segmented {len(result.data)} customers")

        print("\n👥 Customer Segments:")
        segment_cols = [
            "customer_id",
            "age_group",
            "income_bracket",
            "customer_segment",
            "adjusted_clv",
        ]
        print(result.data.select(segment_cols))

        print("\n📊 Segment Analysis:")
        segment_stats = (
            result.data.group_by("customer_segment")
            .agg([
                pl.col("customer_id").count().alias("customers"),
                pl.col("adjusted_clv").mean().round(0).alias("avg_clv"),
                pl.col("adjusted_clv").sum().alias("total_value"),
            ])
            .sort("avg_clv", descending=True)
        )
        print(segment_stats)

        print("\n📢 Marketing Messages:")
        for message in result.data["marketing_message"].to_list()[:5]:
            print(f"  🎯 {message}")

        return result
    print(f"❌ Customer segmentation failed: {result.error}")
    return None


def demo_advanced_pricing_strategies():
    """Demo advanced pricing strategies with complex business logic."""
    print("\n🎣 Advanced Pricing Strategies - New Architecture")
    print("=" * 53)

    # Start with product data
    df = pl.DataFrame({
        "product_line": ["Premium", "Standard"],
        "base_cost": [500, 200],
    })

    pipeline = Pipeline(
        [
            # Multi-dimensional expansion (DataFrame operations)
            CrossWithStep("region", ["US", "EU", "APAC"]),
            CrossWithStep("season", ["Q1", "Q2", "Q3", "Q4"]),
            CrossWithStep("channel", ["Online", "Retail", "B2B"]),
            # Regional pricing multipliers (properly vectorized!)
            AddExprStep(
                "region_multiplier",
                pl.when(pl.col("region") == "EU")
                .then(pl.lit(1.2))  # Higher due to regulations
                .when(pl.col("region") == "APAC")
                .then(pl.lit(0.8))  # Lower for market penetration
                .otherwise(pl.lit(1.0)),
            ),  # US baseline
            # Seasonal demand multipliers (vectorized)
            AddExprStep(
                "season_multiplier",
                pl.when(pl.col("season") == "Q4")
                .then(pl.lit(1.3))  # Holiday boost
                .when(pl.col("season") == "Q1")
                .then(pl.lit(0.9))  # Post-holiday dip
                .otherwise(pl.lit(1.0)),
            ),
            # Channel cost adjustments (vectorized)
            AddExprStep(
                "channel_cost_adj",
                pl.when(pl.col("channel") == "Retail")
                .then(pl.lit(0.3))  # 30% markup for retail
                .when(pl.col("channel") == "B2B")
                .then(pl.lit(0.15))  # 15% markup for B2B
                .otherwise(pl.lit(0.0)),
            ),  # Online - no markup
            # Calculate final price (complex vectorized calculation)
            AddExprStep(
                "final_price",
                (
                    pl.col("base_cost")
                    * pl.col("region_multiplier")
                    * pl.col("season_multiplier")
                    * (1 + pl.col("channel_cost_adj"))
                ).round(2),
            ),
            # Estimate demand (vectorized conditional)
            AddExprStep(
                "estimated_demand",
                pl.when(pl.col("final_price") < 300)
                .then(pl.lit(1000))
                .when(pl.col("final_price") < 600)
                .then(pl.lit(500))
                .when(pl.col("final_price") < 900)
                .then(pl.lit(200))
                .otherwise(pl.lit(50)),
            ),
            # Create comprehensive product codes (auto-detects variables)
            TemplateStep(
                "product_code",
                "{{product_line|upper}}_{{region}}_{{season}}_{{channel|upper}}",
            ),
            # Filter for profitable combinations (DataFrame operation)
            FilterWhereStep(
                predicate=lambda df: (df["final_price"] >= 150)
                & (df["estimated_demand"] >= 100),
                requires={"final_price", "estimated_demand"},
                name="profitable_combinations",
            ),
        ],
        seed=42,
        verbose=True,
    )

    result = pipeline.run(df)

    if result.success:
        print("✅ Advanced pricing strategies completed!")
        print(f"📈 Potential combinations: {len(df) * 3 * 4 * 3} = {len(df) * 36}")
        print(f"🔍 After filtering: {len(result.data)} profitable combinations")
        print(
            f"📊 Kept: {len(result.data) / (len(df) * 36) * 100:.1f}% of combinations"
        )

        print("\n💰 Top Profitable Combinations:")
        top_combinations = (
            result.data.sort("final_price", descending=True)
            .head(8)
            .select(["product_code", "final_price", "estimated_demand"])
        )
        print(top_combinations)

        print("\n🌍 Regional Performance:")
        regional_stats = (
            result.data.group_by("region")
            .agg([
                pl.col("product_code").count().alias("combinations"),
                pl.col("final_price").mean().round(2).alias("avg_price"),
                pl.col("estimated_demand").sum().alias("total_demand"),
            ])
            .sort("total_demand", descending=True)
        )
        print(regional_stats)

        return result
    print(f"❌ Advanced pricing demo failed: {result.error}")
    return None


if __name__ == "__main__":
    print("🎣 New Peche - E-commerce Use Case Demo")
    print("🚀 Complete product catalog and customer management with new architecture")
    print("=" * 80)

    # Create output directory
    os.makedirs("demo/output", exist_ok=True)

    try:
        # Run e-commerce demos
        demo1 = demo_basic_catalog_generation()
        demo2 = demo_llm_enhanced_catalog()
        demo3 = demo_customer_segmentation()
        demo4 = demo_advanced_pricing_strategies()

        print("\nE-commerce Use Case Demos Completed!")

        print("Generation Results:")
        if demo1 and demo1.success:
            print(f"  📦 Product Catalog: {len(demo1.data)} variants generated")
            demo1.data.write_csv("demo/output/ecommerce_catalog.csv")
            print("  💾 Exported demo/output/ecommerce_catalog.csv")

        if demo2 and demo2.success:
            print(f"  🤖 LLM-Enhanced: {len(demo2.data)} AI-optimized listings")
            # Flatten for CSV export with null handling
            flattened_data = []
            for row in demo2.data.iter_rows(named=True):
                seo = row["seo_content"]
                flattened_data.append({
                    "product_name": row["product_name"],
                    "brand": row["brand"],
                    "color": row["color"],
                    "final_price": row["final_price"],
                    "variant_sku": row["variant_sku"],
                    "seo_title": seo["title"] if seo else "",
                    "seo_description": seo["description"] if seo else "",
                    "key_features": ", ".join(seo["key_features"]) if seo else "",
                    "target_keywords": ", ".join(seo["target_keywords"]) if seo else "",
                    "marketing_tagline": row["marketing_tagline"] or "",
                    "social_caption": row["social_caption"] or "",
                })
            pl.DataFrame(flattened_data).write_csv(
                "demo/output/llm_enhanced_products.csv"
            )
            print("  💾 Exported demo/output/llm_enhanced_products.csv")

        if demo3 and demo3.success:
            print(f"  👥 Customer Segments: {len(demo3.data)} customers segmented")
            demo3.data.write_csv("demo/output/customer_segments.csv")
            print("  💾 Exported demo/output/customer_segments.csv")

        if demo4 and demo4.success:
            print(f"  💰 Pricing Strategies: {len(demo4.data)} profitable combinations")
            demo4.data.write_csv("demo/output/pricing_strategies.csv")
            print("  💾 Exported demo/output/pricing_strategies.csv")

        print("\n✨ New Architecture Benefits:")
        print("  ⚡ Proper vectorization makes complex calculations instant")
        print("  🧠 Auto-detection eliminates manual requires specifications")
        print("  🚀 Clean .parallel() API for LLM content generation")
        print("  🎯 Clear execution patterns improve maintainability")

    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback

        traceback.print_exc()
