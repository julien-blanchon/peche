#!/usr/bin/env python3
"""
Basic Pipeline Demo - New Peche Architecture
============================================

Demonstrates core Peche functionality with the new architecture:
- Creating seed data
- Basic pipeline construction
- SampleCategoryStep for categorical data
- AddExprStep for computed columns (properly vectorized!)
- TemplateStep for string generation
- Auto-detection of requirements
- Clean parallelization with .parallel()
"""

import polars as pl
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from peche import Pipeline, seed, SampleCategoryStep, AddExprStep, TemplateStep

def demo_basic_pipeline():
    """Demo the most basic Peche pipeline functionality."""
    print("🎣 Basic Pipeline Demo - New Architecture")
    print("=" * 45)
    
    # Create seed data
    df = seed(n=5, seed=42)
    print("📊 Starting data:")
    print(df)
    print()
    
    # Create a simple pipeline using new architecture
    pipeline = Pipeline([
        # Add random categories
        SampleCategoryStep("category", ["Electronics", "Books", "Clothing"], 
                          weights=[0.5, 0.3, 0.2]),
        
        # Calculate a price based on ID (now properly vectorized!)
        AddExprStep("price", pl.col("id") * 25 + 50),  # No requires needed - auto-detected
        
        # Create product codes using templates (auto-detects template variables!)
        TemplateStep("product_code", "{{category|upper}}-{{id}}"),
        
        # Add a description (auto-detects all template variables)
        TemplateStep("description", "{{category}} item #{{id}} - ${{price}}")
    ], seed=42, verbose=True)  # show_progress always True now
    
    print("🔧 Pipeline structure:")
    print(pipeline)
    print()
    
    # Run the pipeline
    result = pipeline.run(df)
    
    if result.success:
        print("✅ Pipeline completed successfully!")
        print(f"📈 Generated {len(result.data)} records")
        print("\n📦 Results:")
        print(result.data)
        
        # Simple analytics
        print("\n📊 Category Distribution:")
        category_stats = (result.data
            .group_by("category")
            .agg([
                pl.col("product_code").count().alias("count"),
                pl.col("price").mean().round(2).alias("avg_price")
            ])
            .sort("count", descending=True)
        )
        print(category_stats)
        
        return result
    else:
        print(f"❌ Pipeline failed: {result.error}")
        return None

def demo_expressions_and_conditions():
    """Demo more complex expressions and conditional logic."""
    print("\n🎣 Expressions & Conditions Demo - New Architecture")
    print("=" * 55)
    
    df = seed(n=6, seed=123)
    
    pipeline = Pipeline([
        # Add departments with different weights
        SampleCategoryStep("department", ["Engineering", "Sales", "Marketing", "HR"], 
                          weights=[0.4, 0.3, 0.2, 0.1]),
        
        # Complex salary calculation with conditions (properly vectorized!)
        AddExprStep("base_salary",
                pl.when(pl.col("department") == "Engineering").then(pl.lit(95000))
                .when(pl.col("department") == "Sales").then(pl.lit(75000))
                .when(pl.col("department") == "Marketing").then(pl.lit(70000))
                .otherwise(pl.lit(65000))),  # HR
        
        # Add experience bonus based on ID (simulating seniority)
        AddExprStep("experience_bonus",
                pl.when(pl.col("id") >= 4).then(pl.col("base_salary") * 0.2)  # Senior
                .when(pl.col("id") >= 2).then(pl.col("base_salary") * 0.1)    # Mid
                .otherwise(pl.lit(0))),  # Junior
        
        # Calculate total compensation (vectorized)
        AddExprStep("total_salary",
                (pl.col("base_salary") + pl.col("experience_bonus")).round(0)),
        
        # Create employee codes (auto-detects template variables)
        TemplateStep("employee_code", "{{department|upper|truncate(3)}}_{{id}}"),
        
        # Add seniority level for display (vectorized)
        AddExprStep("level",
                pl.when(pl.col("id") >= 4).then(pl.lit("Senior"))
                .when(pl.col("id") >= 2).then(pl.lit("Mid-Level"))
                .otherwise(pl.lit("Junior")))
    ], seed=123, verbose=True)
    
    result = pipeline.run(df)
    
    if result.success:
        print("✅ Complex expressions demo completed!")
        print(f"📈 Generated {len(result.data)} employee records")
        
        print("\n👥 Employee Summary:")
        summary_cols = ["employee_code", "department", "level", "total_salary"]
        print(result.data.select(summary_cols))
        
        print("\n📊 Department Analytics:")
        dept_stats = (result.data
            .group_by("department")
            .agg([
                pl.col("employee_code").count().alias("employees"),
                pl.col("total_salary").mean().round(0).alias("avg_salary"),
                pl.col("total_salary").max().alias("max_salary")
            ])
            .sort("avg_salary", descending=True)
        )
        print(dept_stats)
        
        return result
    else:
        print(f"❌ Complex expressions demo failed: {result.error}")
        return None

if __name__ == "__main__":
    print("🎣 New Peche - Basic Pipeline Demos")
    print("🚀 Learn the fundamentals with the new architecture")
    print("=" * 60)
    
    try:
        # Run basic demos
        demo1 = demo_basic_pipeline()
        demo2 = demo_expressions_and_conditions()
        
        print("\nBasic Demos Completed!")
        
        if demo1 and demo1.success:
            demo1.data.write_csv("demo/output/basic_pipeline_results.csv")
            print(f"Exported demo/output/basic_pipeline_results.csv")
        
        if demo2 and demo2.success:
            demo2.data.write_csv("demo/output/expressions_results.csv")
            print(f"Exported demo/output/expressions_results.csv")
        
        print("\n✨ New Architecture Benefits Demonstrated:")
        print("  🚀 Auto-detection of template variables")
        print("  ⚡ Proper vectorization of AddExpr steps")
        print("  🎯 Simplified API with smart defaults")
        print("  📊 Always-on progress tracking")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
