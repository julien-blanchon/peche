#!/usr/bin/env python3
"""
Templates and Expressions Demo - New Peche Architecture
=======================================================

Demonstrates advanced template and expression features with new architecture:
- TemplateStep with auto-detection of variables
- Complex AddExprStep calculations (properly vectorized)
- MapGenerateStep for custom functions
- Conditional logic and calculations
- String manipulation and formatting
"""

import polars as pl
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from peche import Pipeline, seed, SampleCategoryStep, AddExprStep, TemplateStep, MapGenerateStep

def demo_template_features():
    """Demo advanced template features and filters."""
    print("🎣 Template Features Demo - New Architecture")
    print("=" * 45)
    
    df = seed(n=4, seed=42)
    
    pipeline = Pipeline([
        # Add sample data
        SampleCategoryStep("first_name", ["Alice", "Bob", "Charlie", "Diana"]),
        SampleCategoryStep("last_name", ["Smith", "Johnson", "Williams", "Brown"]),
        SampleCategoryStep("department", ["Engineering", "Marketing", "Sales", "HR"]),
        SampleCategoryStep("company", ["TechCorp Inc", "Data Solutions LLC", "Innovation Labs"]),
        
        # Add numeric data for formatting (vectorized)
        AddExprStep("salary", pl.col("id") * 15000 + 60000),
        AddExprStep("experience_years", pl.col("id") + 2),
        
        # Basic template (auto-detects requirements)
        TemplateStep("full_name", "{{first_name}} {{last_name}}"),
        
        # Template with filters (auto-detects all variables)
        TemplateStep("email", "{{first_name|lower}}.{{last_name|lower}}@{{company|lower|replace(' ', '')|replace('inc', 'com')|replace('llc', 'com')}}.com"),
        
        # Template with string manipulation (auto-detects)
        TemplateStep("username", "{{first_name|lower|truncate(3)}}{{last_name|lower|truncate(3)}}{{id}}"),
        
        # Template with conditional logic and formatting (auto-detects)
        TemplateStep("employee_summary", 
                "{{full_name}} ({{department}}) - ${{salary}} salary, {{experience_years}} years experience"),
        
        # Template with simple formatting (auto-detects)
        TemplateStep("badge_text", 
                "{{department|upper}} | {{first_name|upper}} {{last_name|upper}}. | ID:{{id}}"),
        
        # Multi-line template (auto-detects all variables)
        TemplateStep("profile_card",
                """Name: {{full_name}}
Dept: {{department}}
Email: {{email}}
Years: {{experience_years}}""")
    ], seed=42, verbose=True)
    
    result = pipeline.run(df)
    
    if result.success:
        print("✅ Template features demo completed!")
        print(f"📈 Generated {len(result.data)} employee profiles")
        
        print("\n📧 Email Generation:")
        emails = result.data.select(["full_name", "email"])
        print(emails)
        
        print("\n🏷️ Badge Text:")
        badges = result.data.select(["full_name", "badge_text"])
        print(badges)
        
        print("\n📋 Profile Cards:")
        for i, row in enumerate(result.data.iter_rows(named=True)):
            print(f"\n--- Employee {i+1} ---")
            print(row['profile_card'])
        
        return result
    else:
        print(f"❌ Template demo failed: {result.error}")
        return None

def demo_complex_expressions():
    """Demo complex Polars expressions and calculations."""
    print("\n🎣 Complex Expressions Demo - New Architecture")
    print("=" * 50)
    
    df = seed(n=6, seed=123)
    
    pipeline = Pipeline([
        # Add base data
        SampleCategoryStep("product_type", ["Software", "Hardware", "Service"]),
        SampleCategoryStep("region", ["North", "South", "East", "West"]),
        
        # Base pricing (vectorized)
        AddExprStep("base_price",
                pl.when(pl.col("product_type") == "Software").then(pl.lit(299))
                .when(pl.col("product_type") == "Hardware").then(pl.lit(899))
                .otherwise(pl.lit(199))),  # Service
        
        # Regional multipliers with complex conditions (vectorized)
        AddExprStep("regional_multiplier",
                pl.when(pl.col("region").is_in(["North", "East"])).then(pl.lit(1.15))  # Higher cost regions
                .when(pl.col("region") == "West").then(pl.lit(1.25))  # Premium market
                .otherwise(pl.lit(1.0))),  # South - baseline
        
        # Volume discounts based on ID (vectorized)
        AddExprStep("volume_discount",
                pl.when(pl.col("id") >= 5).then(pl.lit(0.15))  # 15% for large orders
                .when(pl.col("id") >= 3).then(pl.lit(0.10))    # 10% for medium orders
                .when(pl.col("id") >= 2).then(pl.lit(0.05))    # 5% for small orders
                .otherwise(pl.lit(0.0))),  # No discount
        
        # Complex final price calculation (vectorized)
        AddExprStep("final_price",
                (pl.col("base_price") * pl.col("regional_multiplier") * 
                 (1 - pl.col("volume_discount"))).round(2)),
        
        # Tax calculation (vectorized with complex conditions)
        AddExprStep("tax_rate",
                pl.when((pl.col("region") == "West") & (pl.col("product_type") == "Hardware")).then(pl.lit(0.095))
                .when(pl.col("region") == "West").then(pl.lit(0.085))
                .when(pl.col("product_type") == "Software").then(pl.lit(0.065))  # Lower tax on software
                .otherwise(pl.lit(0.075))),  # Standard rate
        
        AddExprStep("tax_amount",
                (pl.col("final_price") * pl.col("tax_rate")).round(2)),
        
        AddExprStep("total_with_tax",
                (pl.col("final_price") + pl.col("tax_amount")).round(2)),
        
        # Profit margin calculation (vectorized)
        AddExprStep("cost_basis", pl.col("base_price") * 0.6),  # Assume 60% cost basis
        
        AddExprStep("profit_margin",
                ((pl.col("final_price") - pl.col("cost_basis")) / pl.col("final_price") * 100).round(1)),
        
        # Categorize deals (vectorized)
        AddExprStep("deal_category",
                pl.when(pl.col("volume_discount") >= 0.15).then(pl.lit("Premium Deal"))
                .when(pl.col("volume_discount") >= 0.10).then(pl.lit("Good Deal"))
                .when(pl.col("volume_discount") >= 0.05).then(pl.lit("Standard Deal"))
                .otherwise(pl.lit("List Price"))),
        
        # Generate detailed pricing summary (auto-detects all variables)
        TemplateStep("pricing_summary",
                "{{product_type}} in {{region}}: ${{base_price}} -> ${{final_price}} ({{deal_category}}, {{profit_margin}}% margin)")
    ], seed=123, verbose=True)
    
    result = pipeline.run(df)
    
    if result.success:
        print("✅ Complex expressions demo completed!")
        print(f"📈 Generated {len(result.data)} pricing scenarios")
        
        print("\n💰 Pricing Analysis:")
        pricing_cols = ["product_type", "region", "final_price", "total_with_tax", "profit_margin", "deal_category"]
        print(result.data.select(pricing_cols))
        
        print("\n📊 Regional Performance:")
        regional_stats = (result.data
            .group_by("region")
            .agg([
                pl.col("final_price").count().alias("deals"),
                pl.col("final_price").mean().round(2).alias("avg_price"),
                pl.col("profit_margin").mean().round(1).alias("avg_margin"),
                pl.col("total_with_tax").sum().round(2).alias("total_revenue")
            ])
            .sort("total_revenue", descending=True)
        )
        print(regional_stats)
        
        print("\n📋 Pricing Summaries:")
        for summary in result.data["pricing_summary"].to_list():
            print(f"  💼 {summary}")
        
        return result
    else:
        print(f"❌ Complex expressions demo failed: {result.error}")
        return None

def demo_custom_functions():
    """Demo custom functions with MapGenerateStep."""
    print("\n🎣 Custom Functions Demo - New Architecture")
    print("=" * 45)
    
    def calculate_compound_interest(df: pl.DataFrame) -> pl.Series:
        """Calculate compound interest for investment scenarios."""
        results = []
        for row in df.iter_rows(named=True):
            principal = row["investment_amount"]
            rate = row["annual_rate"] / 100  # Convert percentage
            years = row["years"]
            
            # Compound interest formula: A = P(1 + r)^t
            final_amount = principal * (1 + rate) ** years
            results.append(round(final_amount, 2))
        
        return pl.Series("final_amount", results)
    
    def generate_investment_grade(df: pl.DataFrame) -> pl.Series:
        """Assign investment grades based on risk factors."""
        grades = []
        for row in df.iter_rows(named=True):
            amount = row["investment_amount"]
            rate = row["annual_rate"]
            years = row["years"]
            
            # Simple risk assessment
            if rate > 12 or years > 10:
                grade = "High Risk"
            elif rate > 8 or years > 5:
                grade = "Medium Risk"
            elif amount > 50000:
                grade = "Conservative"
            else:
                grade = "Low Risk"
            
            grades.append(grade)
        
        return pl.Series("risk_grade", grades)
    
    df = seed(n=5, seed=456)
    
    pipeline = Pipeline([
        # Investment parameters (vectorized calculations)
        AddExprStep("investment_amount", pl.col("id") * 10000 + 5000),
        
        AddExprStep("annual_rate",
                pl.when(pl.col("id") % 3 == 0).then(pl.lit(8.5))
                .when(pl.col("id") % 3 == 1).then(pl.lit(6.2))
                .otherwise(pl.lit(4.1))),
        
        AddExprStep("years", pl.col("id") + 3),
        
        # Use custom functions (DataFrame operations)
        MapGenerateStep("final_amount", calculate_compound_interest, 
                       requires={"investment_amount", "annual_rate", "years"}),
        
        MapGenerateStep("risk_grade", generate_investment_grade, 
                       requires={"investment_amount", "annual_rate", "years"}),
        
        # Calculate returns (vectorized)
        AddExprStep("total_return",
                (pl.col("final_amount") - pl.col("investment_amount")).round(2)),
        
        AddExprStep("return_percentage",
                ((pl.col("total_return") / pl.col("investment_amount")) * 100).round(1)),
        
        # Generate investment summary (auto-detects all variables)
        TemplateStep("investment_summary",
                "${{investment_amount}} at {{annual_rate}}% for {{years}} years -> ${{final_amount}} ({{return_percentage}}% return, {{risk_grade}})")
    ], seed=456, verbose=True)
    
    result = pipeline.run(df)
    
    if result.success:
        print("✅ Custom functions demo completed!")
        print(f"📈 Generated {len(result.data)} investment scenarios")
        
        print("\n💰 Investment Analysis:")
        investment_cols = ["investment_amount", "annual_rate", "years", "final_amount", "return_percentage", "risk_grade"]
        print(result.data.select(investment_cols))
        
        print("\n📊 Risk Analysis:")
        risk_stats = (result.data
            .group_by("risk_grade")
            .agg([
                pl.col("investment_amount").count().alias("investments"),
                pl.col("return_percentage").mean().round(1).alias("avg_return"),
                pl.col("final_amount").sum().alias("total_final_value")
            ])
            .sort("avg_return", descending=True)
        )
        print(risk_stats)
        
        print("\n📋 Investment Summaries:")
        for summary in result.data["investment_summary"].to_list():
            print(f"  💼 {summary}")
        
        return result
    else:
        print(f"❌ Custom functions demo failed: {result.error}")
        return None

if __name__ == "__main__":
    print("🎣 New Peche - Templates & Expressions Demos")
    print("🚀 Master advanced string generation and calculations with new architecture")
    print("=" * 80)
    
    try:
        # Run template and expression demos
        demo1 = demo_template_features()
        demo2 = demo_complex_expressions()
        demo3 = demo_custom_functions()
        
        print("\nTemplates & Expressions Demos Completed!")
        
        print(f"Generation Results:")
        if demo1 and demo1.success:
            print(f"  Templates: {len(demo1.data)} employee profiles with emails")
            demo1.data.write_csv("demo/output/template_profiles.csv")
            print(f"  Exported demo/output/template_profiles.csv")
        if demo2 and demo2.success:
            print(f"  Expressions: {len(demo2.data)} pricing scenarios")
            demo2.data.write_csv("demo/output/pricing_analysis.csv")
            print(f"  Exported demo/output/pricing_analysis.csv")
        if demo3 and demo3.success:
            print(f"  Custom Functions: {len(demo3.data)} investment analyses")
            demo3.data.write_csv("demo/output/investment_analysis.csv")
            print(f"  Exported demo/output/investment_analysis.csv")
        
        print("\n✨ New Architecture Benefits:")
        print("  🧠 Auto-detection eliminates manual requires specifications")
        print("  ⚡ Proper vectorization makes calculations much faster")
        print("  🎯 Clear separation between row-independent and DataFrame operations")
        print("  📊 Always-on progress tracking for better UX")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
