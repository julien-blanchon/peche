#!/usr/bin/env python3
"""
Expansion Patterns Demo - New Peche Architecture
================================================

Demonstrates data expansion techniques with new architecture:
- CrossWithStep for combinatorial expansion
- ExpandByStep for simple multiplication
- Complex multi-dimensional expansion
- FilterWhereStep for filtering expanded data
- Proper vectorization and auto-detection
"""

import polars as pl
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from peche import Pipeline, seed, CrossWithStep, ExpandByStep, SampleCategoryStep, AddExprStep, TemplateStep, FilterWhereStep

def demo_cross_with_expansion():
    """Demo CrossWithStep for creating product variants."""
    print("🎣 CrossWith Expansion Demo - New Architecture")
    print("=" * 50)
    
    # Start with base products
    df = pl.DataFrame({
        "product": ["Laptop", "Mouse", "Keyboard"],
        "base_price": [999, 49, 89]
    })
    
    print("📦 Base products:")
    print(df)
    print()
    
    pipeline = Pipeline([
        # Expand with sizes (DataFrame operation)
        CrossWithStep("size", ["Small", "Medium", "Large"]),
        
        # Expand with colors (DataFrame operation)
        CrossWithStep("color", ["Black", "White", "Silver"]),
        
        # Calculate size adjustment (properly vectorized!)
        AddExprStep("size_adj",
                pl.when(pl.col("size") == "Large").then(pl.lit(100))
                .when(pl.col("size") == "Medium").then(pl.lit(50))
                .otherwise(pl.lit(0))),  # Small
        
        # Calculate color adjustment (vectorized)
        AddExprStep("color_adj",
                pl.when(pl.col("color") == "Silver").then(pl.lit(25))
                .when(pl.col("color") == "White").then(pl.lit(15))
                .otherwise(pl.lit(0))),  # Black
        
        # Final price (vectorized calculation)
        AddExprStep("final_price",
                pl.col("base_price") + pl.col("size_adj") + pl.col("color_adj")),
        
        # Create SKUs (auto-detects template variables)
        TemplateStep("sku", "{{product|upper}}-{{size}}-{{color}}")
    ], seed=42, verbose=True)
    
    result = pipeline.run(df)
    
    if result.success:
        print("✅ CrossWith expansion completed!")
        print(f"📈 Expansion: {len(df)} → {len(result.data)} variants")
        print(f"🔍 Expansion factor: {len(result.data)/len(df):.0f}x")
        
        print("\n🛍️ Sample Variants:")
        sample = result.data.head(9).select(["product", "size", "color", "final_price", "sku"])
        print(sample)
        
        print("\n💰 Price Range by Product:")
        price_stats = (result.data
            .group_by("product")
            .agg([
                pl.col("sku").count().alias("variants"),
                pl.col("final_price").min().alias("min_price"),
                pl.col("final_price").max().alias("max_price")
            ])
            .sort("max_price", descending=True)
        )
        print(price_stats)
        
        return result
    else:
        print(f"❌ CrossWith demo failed: {result.error}")
        return None

def demo_expand_by_multiplication():
    """Demo ExpandByStep for simple row multiplication."""
    print("\n🎣 ExpandBy Multiplication Demo - New Architecture")
    print("=" * 55)
    
    df = pl.DataFrame({
        "campaign": ["Summer Sale", "Winter Promo"],
        "budget": [10000, 15000]
    })
    
    print("📢 Base campaigns:")
    print(df)
    print()
    
    # Add ID column first since ExpandBy doesn't create it
    df = df.with_row_index("id", offset=1)
    
    pipeline = Pipeline([
        # Expand each campaign by factor of 4 (for A/B/C/D testing)
        ExpandByStep(factor=4),
        
        # Add test variants (vectorized calculations)
        AddExprStep("variant_index", pl.col("id") % 4),
        
        AddExprStep("variant_name",
                pl.when(pl.col("variant_index") == 0).then(pl.lit("Control"))
                .when(pl.col("variant_index") == 1).then(pl.lit("Variant A"))
                .when(pl.col("variant_index") == 2).then(pl.lit("Variant B"))
                .otherwise(pl.lit("Variant C"))),
        
        # Split budget equally among variants (vectorized)
        AddExprStep("variant_budget", pl.col("budget") / 4),
        
        # Add different expected performance (vectorized)
        AddExprStep("expected_ctr",
                pl.when(pl.col("variant_name") == "Variant B").then(pl.lit(3.2))
                .when(pl.col("variant_name") == "Variant A").then(pl.lit(2.8))
                .when(pl.col("variant_name") == "Variant C").then(pl.lit(2.5))
                .otherwise(pl.lit(2.0))),  # Control
        
        # Create variant IDs (auto-detects template variables)
        TemplateStep("variant_id", "{{campaign|replace(' ', '_')|upper}}_{{variant_name|replace(' ', '')|upper}}")
    ], seed=42, verbose=True)
    
    result = pipeline.run(df)
    
    if result.success:
        print("✅ ExpandBy multiplication completed!")
        print(f"📈 Expansion: {len(df)} → {len(result.data)} variants")
        print(f"🔍 Expansion factor: {len(result.data)/len(df):.0f}x")
        
        print("\n🧪 A/B Test Variants:")
        variants = result.data.select(["variant_id", "variant_budget", "expected_ctr"])
        print(variants)
        
        print("\n📊 Performance Expectations:")
        perf_stats = (result.data
            .group_by("variant_name")
            .agg([
                pl.col("variant_id").count().alias("campaigns"),
                pl.col("expected_ctr").mean().round(2).alias("avg_ctr"),
                pl.col("variant_budget").sum().alias("total_budget")
            ])
            .sort("avg_ctr", descending=True)
        )
        print(perf_stats)
        
        return result
    else:
        print(f"❌ ExpandBy demo failed: {result.error}")
        return None

def demo_complex_expansion_with_filtering():
    """Demo complex multi-dimensional expansion with filtering."""
    print("\n🎣 Complex Expansion with Filtering - New Architecture")
    print("=" * 60)
    
    # Start with minimal data
    df = pl.DataFrame({
        "product_line": ["Premium", "Standard"],
        "base_cost": [500, 200]
    })
    
    print("🏭 Product lines:")
    print(df)
    print()
    
    pipeline = Pipeline([
        # Multiple expansion dimensions (DataFrame operations)
        CrossWithStep("region", ["US", "EU", "APAC"]),
        CrossWithStep("season", ["Q1", "Q2", "Q3", "Q4"]),
        CrossWithStep("channel", ["Online", "Retail", "B2B"]),
        
        # Regional pricing multipliers (vectorized calculations)
        AddExprStep("region_multiplier",
                pl.when(pl.col("region") == "EU").then(pl.lit(1.2))   # Higher due to regulations
                .when(pl.col("region") == "APAC").then(pl.lit(0.8))  # Lower for market penetration
                .otherwise(pl.lit(1.0))),  # US baseline
        
        # Seasonal demand multipliers (vectorized)
        AddExprStep("season_multiplier",
                pl.when(pl.col("season") == "Q4").then(pl.lit(1.3))   # Holiday boost
                .when(pl.col("season") == "Q1").then(pl.lit(0.9))    # Post-holiday dip
                .otherwise(pl.lit(1.0))),
        
        # Channel cost adjustments (vectorized)
        AddExprStep("channel_cost_adj",
                pl.when(pl.col("channel") == "Retail").then(pl.lit(0.3))  # 30% markup for retail
                .when(pl.col("channel") == "B2B").then(pl.lit(0.15))      # 15% markup for B2B
                .otherwise(pl.lit(0.0))),  # Online - no markup
        
        # Calculate final price (complex vectorized calculation)
        AddExprStep("final_price",
                (pl.col("base_cost") * pl.col("region_multiplier") * pl.col("season_multiplier") * 
                 (1 + pl.col("channel_cost_adj"))).round(2)),
        
        # Estimate demand (vectorized conditional)
        AddExprStep("estimated_demand",
                pl.when(pl.col("final_price") < 300).then(pl.lit(1000))
                .when(pl.col("final_price") < 600).then(pl.lit(500))
                .when(pl.col("final_price") < 900).then(pl.lit(200))
                .otherwise(pl.lit(50))),
        
        # Create comprehensive product codes (auto-detects variables)
        TemplateStep("product_code", 
                "{{product_line|upper}}_{{region}}_{{season}}_{{channel|upper}}"),
        
        # Filter for profitable combinations (DataFrame operation)
        FilterWhereStep(
            predicate=lambda df: (df["final_price"] >= 150) & (df["estimated_demand"] >= 100),
            requires={"final_price", "estimated_demand"},
            name="profitable_combinations"
        )
    ], seed=42, verbose=True)
    
    result = pipeline.run(df)
    
    if result.success:
        print("✅ Complex expansion with filtering completed!")
        print(f"📈 Potential combinations: {len(df) * 3 * 4 * 3} = {len(df) * 36}")
        print(f"🔍 After filtering: {len(result.data)} profitable combinations")
        print(f"📊 Kept: {len(result.data)/(len(df) * 36)*100:.1f}% of combinations")
        
        print("\n💰 Top Profitable Combinations:")
        top_combinations = (result.data
            .sort("final_price", descending=True)
            .head(8)
            .select(["product_code", "final_price", "estimated_demand"])
        )
        print(top_combinations)
        
        print("\n🌍 Regional Performance:")
        regional_stats = (result.data
            .group_by("region")
            .agg([
                pl.col("product_code").count().alias("combinations"),
                pl.col("final_price").mean().round(2).alias("avg_price"),
                pl.col("estimated_demand").sum().alias("total_demand")
            ])
            .sort("total_demand", descending=True)
        )
        print(regional_stats)
        
        return result
    else:
        print(f"❌ Complex expansion demo failed: {result.error}")
        return None

if __name__ == "__main__":
    print("🎣 New Peche - Expansion Patterns Demos")
    print("🚀 Learn how to multiply and expand your data with new architecture")
    print("=" * 70)
    
    try:
        # Run expansion demos
        demo1 = demo_cross_with_expansion()
        demo2 = demo_expand_by_multiplication()
        demo3 = demo_complex_expansion_with_filtering()
        
        print("\nExpansion Demos Completed!")
        
        print(f"Expansion Results:")
        if demo1 and demo1.success:
            print(f"  CrossWith: {len(demo1.data)} product variants")
            demo1.data.write_csv("demo/output/crosswith_results.csv")
            print(f"  Exported demo/output/crosswith_results.csv")
        if demo2 and demo2.success:
            print(f"  ExpandBy: {len(demo2.data)} A/B test variants")
            demo2.data.write_csv("demo/output/expandby_results.csv")
            print(f"  Exported demo/output/expandby_results.csv")
        if demo3 and demo3.success:
            print(f"  Complex: {len(demo3.data)} profitable combinations")
            demo3.data.write_csv("demo/output/expansion_results.csv")
            print(f"  Exported demo/output/expansion_results.csv")
        
        print("\n✨ New Architecture Benefits:")
        print("  ⚡ Proper vectorization - much faster calculations")
        print("  🧠 Auto-detection - no manual requires specifications")
        print("  🎯 Clear execution patterns - DataFrame ops vs row-independent")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
