#!/usr/bin/env python3
"""
Error Recovery Demo - New Peche Architecture
============================================

Demonstrates error handling and recovery with new architecture:
- Pipeline failure and partial results
- Resume capability from failed steps
- Checkpoint saving and loading
- Error context and debugging information
- Graceful degradation strategies
- Auto-detection reducing configuration errors
"""

import polars as pl
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from peche import Pipeline, seed, SampleCategoryStep, AddExprStep, TemplateStep, MapGenerateStep, FilterWhereStep

def failing_function(df: pl.DataFrame) -> pl.Series:
    """A function that intentionally fails to demonstrate error recovery."""
    # Fail if we have more than 3 rows (simulating a processing limit)
    if len(df) > 3:
        raise ValueError("Processing limit exceeded - maximum 3 rows allowed")
    
    # For successful cases, return some computed values
    results = [row["id"] * 100 + 42 for row in df.iter_rows(named=True)]
    return pl.Series("computed_value", results)

def demo_basic_error_recovery():
    """Demo basic error recovery and resume functionality."""
    print("🎣 Basic Error Recovery Demo - New Architecture")
    print("=" * 50)
    
    df = seed(n=5, seed=42)  # This will cause failure in failing_function
    
    # Create a pipeline that will fail
    failing_pipeline = Pipeline([
        SampleCategoryStep("category", ["A", "B", "C"]),
        AddExprStep("doubled", pl.col("id") * 2),  # Properly vectorized!
        TemplateStep("label", "Category {{category}} - Item {{id}}"),  # Auto-detects requirements!
        MapGenerateStep("computed", failing_function, requires={"id"}),  # Will fail here
        AddExprStep("final_score", pl.col("computed") + pl.col("doubled"))
    ], seed=42, verbose=True)
    
    print("🚀 Running pipeline that will fail...")
    result1 = failing_pipeline.run(df)
    
    print(f"\n❌ Pipeline failed as expected")
    print(f"📊 Completed steps: {result1.completed_steps}/{result1.total_steps}")
    print(f"💾 Partial data preserved: {len(result1.data)} rows")
    print(f"📋 Available columns: {result1.data.columns}")
    print(f"🔍 Error: {result1.error}")
    
    print("\n📊 Partial Results:")
    print(result1.data.select(["category", "doubled", "label"]))
    
    # Create a fixed pipeline
    fixed_pipeline = Pipeline([
        SampleCategoryStep("category", ["A", "B", "C"]),
        AddExprStep("doubled", pl.col("id") * 2),
        TemplateStep("label", "Category {{category}} - Item {{id}}"),
        AddExprStep("computed", pl.col("id") * 50),  # Fixed: simple vectorized computation
        AddExprStep("final_score", pl.col("computed") + pl.col("doubled"))
    ], seed=42, verbose=True)
    
    print("\n🔧 Resuming with fixed pipeline...")
    result2 = fixed_pipeline.resume(result1)
    
    if result2.success:
        print("✅ Pipeline resumed and completed successfully!")
        print(f"📈 Final result: {len(result2.data)} rows")
        
        print("\n📊 Complete Results:")
        print(result2.data.select(["category", "label", "computed", "final_score"]))
        
        return result2
    else:
        print(f"❌ Resume also failed: {result2.error}")
        return None

def demo_graceful_degradation():
    """Demo graceful degradation strategies for robust pipelines."""
    print("\n🎣 Graceful Degradation Demo - New Architecture")
    print("=" * 50)
    
    df = seed(n=6, seed=456)
    
    # Strategy: Try complex processing, fall back to simple
    def robust_processing_function(df: pl.DataFrame) -> pl.Series:
        """A function that tries complex processing but falls back gracefully."""
        results = []
        for row in df.iter_rows(named=True):
            try:
                # Try complex calculation (might fail for some data)
                if row["id"] == 4:  # Simulate failure for ID 4
                    raise ValueError("Complex processing failed")
                
                # Complex calculation
                complex_result = row["id"] ** 2 + row["id"] * 10 + 42
                results.append(complex_result)
            except:
                # Graceful fallback to simple calculation
                simple_result = row["id"] * 10  # Simple fallback
                results.append(simple_result)
        
        return pl.Series("processed_value", results)
    
    # Create a robust pipeline with fallback strategies
    robust_pipeline = Pipeline([
        SampleCategoryStep("priority", ["High", "Medium", "Low"], weights=[0.2, 0.5, 0.3]),
        
        AddExprStep("base_value", pl.col("id") * 5),  # Vectorized
        
        # Robust processing with internal fallback
        MapGenerateStep("processed", robust_processing_function, requires={"id"}),
        
        # Add quality indicator based on processing success (vectorized)
        AddExprStep("processing_quality",
                pl.when(pl.col("processed") == pl.col("id") * 10).then(pl.lit("Fallback"))
                .otherwise(pl.lit("Full"))),
        
        # Create summary that handles both cases (auto-detects requirements)
        TemplateStep("summary", 
                "Item {{id}} ({{priority}}): {{processing_quality}} processing → {{processed}}"),
        
        # Final score with quality adjustment (vectorized)
        AddExprStep("final_score",
                pl.when(pl.col("processing_quality") == "Full").then(pl.col("processed"))
                .otherwise(pl.col("processed") * 1.2))  # Slight boost for fallback cases
    ], seed=456, verbose=True)
    
    print("🚀 Running robust pipeline with graceful degradation...")
    result = robust_pipeline.run(df)
    
    if result.success:
        print("✅ Graceful degradation demo completed!")
        print(f"📈 Processed {len(result.data)} items robustly")
        
        print("\n📊 Processing Results:")
        result_cols = ["id", "priority", "processed", "processing_quality", "final_score"]
        print(result.data.select(result_cols))
        
        print("\n📋 Processing Summaries:")
        for summary in result.data["summary"].to_list():
            print(f"  📄 {summary}")
        
        # Analyze processing quality
        quality_stats = (result.data
            .group_by("processing_quality")
            .agg([
                pl.col("id").count().alias("count"),
                pl.col("final_score").mean().round(1).alias("avg_score")
            ])
        )
        print("\n📊 Processing Quality Analysis:")
        print(quality_stats)
        
        return result
    else:
        print(f"❌ Graceful degradation demo failed: {result.error}")
        return None

if __name__ == "__main__":
    print("🎣 New Peche - Error Recovery & Robustness Demos")
    print("🚀 Learn to build resilient, fault-tolerant pipelines with new architecture")
    print("=" * 80)
    
    # Create output directory for checkpoints
    os.makedirs("demo/output", exist_ok=True)
    
    try:
        # Run error recovery demos
        demo1 = demo_basic_error_recovery()
        demo2 = demo_graceful_degradation()
        
        print("\nError Recovery Demos Completed!")
        
        print(f"Recovery Results:")
        if demo1 and demo1.success:
            print(f"  Basic Recovery: Successfully resumed pipeline")
            demo1.data.write_csv("demo/output/error_recovery_results.csv")
            print(f"  Exported demo/output/error_recovery_results.csv")
        if demo2 and demo2.success:
            print(f"  Graceful Degradation: {len(demo2.data)} items processed robustly")
            demo2.data.write_csv("demo/output/graceful_degradation_results.csv")
            print(f"  Exported demo/output/graceful_degradation_results.csv")
        
        print("\n✨ New Architecture Benefits:")
        print("  🧠 Auto-detection reduces configuration errors")
        print("  ⚡ Proper vectorization reduces processing failures")
        print("  🎯 Clear execution patterns improve error isolation")
        print("  🛡️ Robust error handling with detailed context")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
