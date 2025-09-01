#!/usr/bin/env python3
"""
HR Analytics Use Case Demo - New Peche Architecture
===================================================

Real-world HR scenario demonstrating:
- Employee profile generation with realistic data
- Performance evaluation and scoring (properly vectorized!)
- Career progression modeling
- Salary benchmarking and equity analysis
- Skills assessment and development planning with LLM
- Organizational analytics and insights
- Auto-detection of template variables
"""

import os
import polars as pl
from pydantic import BaseModel, Field
from typing import List
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from peche import Pipeline, seed, SampleCategoryStep, AddExprStep, TemplateStep, LLMJsonStep, FilterWhereStep

# Pydantic models for HR data
class SkillsAssessment(BaseModel):
    """Skills assessment for professional development."""
    technical_skills: List[str] = Field(min_items=3, max_items=6, description="Primary technical skills")
    soft_skills: List[str] = Field(min_items=2, max_items=4, description="Key soft skills")
    skill_level: str = Field(pattern="^(beginner|intermediate|advanced|expert)$", description="Overall skill level")
    development_areas: List[str] = Field(min_items=1, max_items=3, description="Areas for improvement")

class PerformanceReview(BaseModel):
    """Performance review structure."""
    overall_rating: float = Field(ge=1.0, le=5.0, description="Overall performance rating")
    strengths: List[str] = Field(min_items=2, max_items=4, description="Key strengths")
    improvement_areas: List[str] = Field(min_items=1, max_items=3, description="Areas for improvement")
    goals: List[str] = Field(min_items=2, max_items=4, description="Goals for next period")

def demo_basic_hr_analytics():
    """Demo basic HR analytics with new architecture - properly vectorized."""
    print("🎣 Basic HR Analytics Demo - New Architecture")
    print("=" * 50)
    
    df = seed(n=12, seed=42)
    
    # Comprehensive HR analytics pipeline
    pipeline = Pipeline([
        # Basic demographics
        SampleCategoryStep("first_name", [
            "Alice", "Bob", "Charlie", "Diana", "Eva", "Frank", 
            "Grace", "Henry", "Iris", "Jack", "Kate", "Liam"
        ]),
        SampleCategoryStep("last_name", [
            "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
            "Miller", "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez"
        ]),
        
        # Department and role
        SampleCategoryStep("department", [
            "Engineering", "Product", "Sales", "Marketing", 
            "HR", "Finance", "Operations", "Customer Success"
        ], weights=[0.25, 0.15, 0.15, 0.12, 0.08, 0.08, 0.10, 0.07]),
        
        SampleCategoryStep("level", ["Junior", "Mid", "Senior", "Lead", "Principal"],
                          weights=[0.3, 0.35, 0.25, 0.08, 0.02]),
        
        # Experience and tenure (properly vectorized!)
        AddExprStep("years_experience",
                pl.when(pl.col("level") == "Principal").then(pl.lit(12) + pl.col("id") % 5)
                .when(pl.col("level") == "Lead").then(pl.lit(8) + pl.col("id") % 4)
                .when(pl.col("level") == "Senior").then(pl.lit(5) + pl.col("id") % 3)
                .when(pl.col("level") == "Mid").then(pl.lit(2) + pl.col("id") % 3)
                .otherwise(pl.lit(0) + pl.col("id") % 2)),
        
        AddExprStep("tenure_years",
                pl.when(pl.col("years_experience") > 8).then(pl.col("years_experience") - pl.col("id") % 3)
                .when(pl.col("years_experience") > 4).then(pl.col("years_experience") - pl.col("id") % 2)
                .otherwise(pl.col("years_experience"))),
        
        # Contact information (auto-detects template variables!)
        TemplateStep("email", "{{first_name|lower}}.{{last_name|lower}}@company.com"),
        TemplateStep("employee_id", "EMP{{id}}"),
        
        # Location
        SampleCategoryStep("office_location", [
            "San Francisco", "New York", "Austin", "Seattle", 
            "Boston", "Chicago", "Remote"
        ], weights=[0.2, 0.18, 0.15, 0.12, 0.1, 0.1, 0.15]),
        
        # Compensation calculation (complex vectorized logic!)
        AddExprStep("base_salary",
                pl.when(pl.col("department") == "Engineering")
                .then(
                    pl.when(pl.col("level") == "Principal").then(pl.lit(180000))
                    .when(pl.col("level") == "Lead").then(pl.lit(150000))
                    .when(pl.col("level") == "Senior").then(pl.lit(120000))
                    .when(pl.col("level") == "Mid").then(pl.lit(95000))
                    .otherwise(pl.lit(75000))
                )
                .when(pl.col("department") == "Product")
                .then(
                    pl.when(pl.col("level") == "Principal").then(pl.lit(170000))
                    .when(pl.col("level") == "Lead").then(pl.lit(140000))
                    .when(pl.col("level") == "Senior").then(pl.lit(115000))
                    .when(pl.col("level") == "Mid").then(pl.lit(90000))
                    .otherwise(pl.lit(70000))
                )
                .otherwise(  # Other departments
                    pl.when(pl.col("level") == "Principal").then(pl.lit(150000))
                    .when(pl.col("level") == "Lead").then(pl.lit(120000))
                    .when(pl.col("level") == "Senior").then(pl.lit(95000))
                    .when(pl.col("level") == "Mid").then(pl.lit(75000))
                    .otherwise(pl.lit(55000))
                )),
        
        # Location adjustment (vectorized)
        AddExprStep("location_multiplier",
                pl.when(pl.col("office_location").is_in(["San Francisco", "New York"])).then(pl.lit(1.3))
                .when(pl.col("office_location").is_in(["Seattle", "Boston"])).then(pl.lit(1.2))
                .when(pl.col("office_location") == "Austin").then(pl.lit(1.1))
                .when(pl.col("office_location") == "Remote").then(pl.lit(0.95))
                .otherwise(pl.lit(1.0))),
        
        # Experience bonus (vectorized)
        AddExprStep("experience_bonus", pl.col("years_experience") * 2000),
        
        # Total compensation (vectorized)
        AddExprStep("total_compensation",
                (pl.col("base_salary") * pl.col("location_multiplier") + pl.col("experience_bonus")).round(0)),
        
        # Performance evaluation (vectorized)
        AddExprStep("performance_score",
                pl.when(pl.col("level") == "Principal").then(pl.lit(4.2) + (pl.col("id") % 5) * 0.15)
                .when(pl.col("level") == "Lead").then(pl.lit(4.0) + (pl.col("id") % 5) * 0.15)
                .when(pl.col("level") == "Senior").then(pl.lit(3.8) + (pl.col("id") % 5) * 0.15)
                .when(pl.col("level") == "Mid").then(pl.lit(3.5) + (pl.col("id") % 5) * 0.15)
                .otherwise(pl.lit(3.2) + (pl.col("id") % 5) * 0.15)),
        
        # Performance category (vectorized)
        AddExprStep("performance_category",
                pl.when(pl.col("performance_score") >= 4.5).then(pl.lit("Exceptional"))
                .when(pl.col("performance_score") >= 4.0).then(pl.lit("Exceeds"))
                .when(pl.col("performance_score") >= 3.5).then(pl.lit("Meets"))
                .when(pl.col("performance_score") >= 3.0).then(pl.lit("Developing"))
                .otherwise(pl.lit("Needs Improvement"))),
        
        # Promotion readiness (vectorized)
        AddExprStep("promotion_ready",
                (pl.col("performance_score") >= 4.0) & 
                (pl.col("tenure_years") >= 2) &
                (pl.col("level") != "Principal")),
        
        # Leadership potential (vectorized)
        AddExprStep("leadership_potential",
                pl.when((pl.col("performance_score") >= 4.0) & (pl.col("years_experience") >= 5)).then(pl.lit("High"))
                .when((pl.col("performance_score") >= 3.7) & (pl.col("years_experience") >= 3)).then(pl.lit("Medium"))
                .otherwise(pl.lit("Developing"))),
        
        # Diversity metrics
        SampleCategoryStep("gender", ["Female", "Male", "Non-binary"], weights=[0.45, 0.50, 0.05]),
        SampleCategoryStep("ethnicity", [
            "Asian", "Black/African American", "Hispanic/Latino", 
            "White", "Native American", "Mixed/Other"
        ], weights=[0.25, 0.15, 0.18, 0.35, 0.02, 0.05]),
        
        # Generate comprehensive employee summary (auto-detects all variables!)
        TemplateStep("employee_summary",
                "{{first_name}} {{last_name}} ({{employee_id}}): {{level}} {{department}} - ${{total_compensation}}, {{performance_category}} performer, {{leadership_potential}} leadership potential")
    ], seed=42, verbose=True)
    
    result = pipeline.run(df)
    
    if result.success:
        print("✅ Basic HR analytics completed!")
        print(f"📈 Analyzed {len(result.data)} employees across organization")
        
        # Employee overview
        print("\n👥 Employee Overview:")
        overview_cols = ["employee_id", "first_name", "last_name", "department", "level", "performance_category"]
        print(result.data.head(8).select(overview_cols))
        
        # Department analytics
        print("\n📊 Department Analytics:")
        dept_stats = (result.data
            .group_by("department")
            .agg([
                pl.col("employee_id").count().alias("headcount"),
                pl.col("total_compensation").mean().round(0).alias("avg_compensation"),
                pl.col("performance_score").mean().round(2).alias("avg_performance"),
                pl.col("promotion_ready").sum().alias("promotion_ready_count")
            ])
            .sort("avg_compensation", descending=True)
        )
        print(dept_stats)
        
        # Performance distribution
        print("\n📈 Performance Distribution:")
        perf_stats = (result.data
            .group_by("performance_category")
            .agg([
                pl.col("employee_id").count().alias("employees"),
                pl.col("total_compensation").mean().round(0).alias("avg_comp")
            ])
            .sort("avg_comp", descending=True)
        )
        print(perf_stats)
        
        return result
    else:
        print(f"❌ Basic HR analytics failed: {result.error}")
        return None

def demo_llm_skills_assessment():
    """Demo LLM-powered skills assessment with new architecture."""
    print("\n🎣 LLM-Powered Skills Assessment - New Architecture")
    print("=" * 55)
    
    if not os.getenv("OPENAI_API_KEY"):
        print("⚠️ Skipping LLM demo - OPENAI_API_KEY not set")
        return None
    
    # Use subset of data for LLM demo
    df = seed(n=4, seed=123)
    
    pipeline = Pipeline([
        # Basic employee setup
        SampleCategoryStep("name", ["Alice Chen", "Bob Rodriguez", "Charlie Kim", "Diana Patel"]),
        SampleCategoryStep("role", ["Senior Software Engineer", "Product Manager", "Data Scientist", "UX Designer"]),
        SampleCategoryStep("department", ["Engineering", "Product", "Data", "Design"]),
        
        AddExprStep("years_experience", pl.col("id") + 3),  # Auto-detects requirements
        
        # Generate comprehensive skills assessment with parallelization!
        LLMJsonStep(
            col="skills_assessment",
            prompt_template="""Conduct a skills assessment for {{name}}, a {{role}} in {{department}} with {{years_experience}} years of experience.

Provide:
- 3-6 primary technical skills relevant to their role
- 2-4 key soft skills they demonstrate
- Overall skill level (beginner/intermediate/advanced/expert)
- 1-3 specific areas for professional development

Make it realistic and role-appropriate.""",
            response_model=SkillsAssessment,
            temperature=0.6
        ).parallel(2),  # Clean parallelization API!
        
        # Generate performance review based on skills (sequential - depends on skills_assessment)
        LLMJsonStep(
            col="performance_review",
            prompt_template="""Write a performance review for {{name}} ({{role}}).

Context:
- Experience: {{years_experience}} years
- Technical Skills: {{skills_assessment.technical_skills}}
- Soft Skills: {{skills_assessment.soft_skills}}
- Skill Level: {{skills_assessment.skill_level}}
- Development Areas: {{skills_assessment.development_areas}}

Provide balanced review with strengths, improvement areas, and goals.""",
            response_model=PerformanceReview,
            temperature=0.5
        ),  # No parallelization - depends on previous LLM output
        
        # Calculate development priority score (vectorized)
        AddExprStep("development_priority",
                pl.when(pl.col("skills_assessment").struct.field("skill_level") == "expert").then(pl.lit(3))
                .when(pl.col("skills_assessment").struct.field("skill_level") == "advanced").then(pl.lit(5))
                .when(pl.col("skills_assessment").struct.field("skill_level") == "intermediate").then(pl.lit(7))
                .otherwise(pl.lit(9)))
    ], seed=123, verbose=True)
    
    print("🤖 Generating AI-powered skills assessments...")
    result = pipeline.run(df)
    
    if result.success:
        print("✅ LLM skills assessment completed!")
        print(f"📈 Generated assessments for {len(result.data)} employees")
        
        print("\n👥 AI-Generated Skills Assessments:")
        for i, row in enumerate(result.data.iter_rows(named=True), 1):
            skills = row['skills_assessment']
            review = row['performance_review']
            
            print(f"\n👤 {row['name']} - {row['role']}")
            print(f"   📅 Experience: {row['years_experience']} years")
            print(f"   📊 Development Priority: {row['development_priority']}/10")
            
            if skills:
                print(f"   🛠️  Technical Skills: {', '.join(skills['technical_skills'][:3])}")
                print(f"   🤝 Soft Skills: {', '.join(skills['soft_skills'])}")
                print(f"   📈 Skill Level: {skills['skill_level']}")
                print(f"   🎯 Development Areas: {', '.join(skills['development_areas'])}")
            
            if review:
                print(f"   ⭐ Performance Rating: {review['overall_rating']:.1f}/5.0")
                print(f"   💪 Key Strengths: {', '.join(review['strengths'][:2])}")
                print(f"   📋 Next Goals: {', '.join(review['goals'][:2])}")
        
        return result
    else:
        print(f"❌ LLM skills assessment failed: {result.error}")
        return None

def demo_organizational_insights():
    """Demo comprehensive organizational insights with new architecture."""
    print("\n🎣 Organizational Insights Demo - New Architecture")
    print("=" * 52)
    
    # Generate larger dataset for meaningful insights
    df = seed(n=20, seed=789)
    
    pipeline = Pipeline([
        # Employee profiles (all vectorized calculations!)
        SampleCategoryStep("first_name", [
            "Alice", "Bob", "Charlie", "Diana", "Eva", "Frank", 
            "Grace", "Henry", "Iris", "Jack", "Kate", "Liam",
            "Maya", "Noah", "Olivia", "Paul", "Quinn", "Ruby", "Sam", "Tina"
        ]),
        SampleCategoryStep("last_name", [
            "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
            "Miller", "Davis", "Rodriguez", "Martinez", "Hernandez", "Lopez"
        ]),
        SampleCategoryStep("department", [
            "Engineering", "Product", "Sales", "Marketing", 
            "HR", "Finance", "Operations", "Customer Success"
        ], weights=[0.25, 0.15, 0.15, 0.12, 0.08, 0.08, 0.10, 0.07]),
        SampleCategoryStep("level", ["Junior", "Mid", "Senior", "Lead", "Principal"],
                          weights=[0.3, 0.35, 0.25, 0.08, 0.02]),
        
        # All calculations properly vectorized!
        AddExprStep("years_experience",
                pl.when(pl.col("level") == "Principal").then(pl.lit(12) + pl.col("id") % 5)
                .when(pl.col("level") == "Lead").then(pl.lit(8) + pl.col("id") % 4)
                .when(pl.col("level") == "Senior").then(pl.lit(5) + pl.col("id") % 3)
                .when(pl.col("level") == "Mid").then(pl.lit(2) + pl.col("id") % 3)
                .otherwise(pl.lit(0) + pl.col("id") % 2)),
        
        AddExprStep("tenure_years",
                pl.when(pl.col("years_experience") > 8).then(pl.col("years_experience") - pl.col("id") % 3)
                .otherwise(pl.col("years_experience"))),
        
        TemplateStep("employee_id", "EMP{{id}}"),  # Auto-detects requirements
        
        SampleCategoryStep("office_location", [
            "San Francisco", "New York", "Austin", "Seattle", "Remote"
        ], weights=[0.25, 0.2, 0.15, 0.15, 0.25]),
        
        # Comprehensive compensation (vectorized)
        AddExprStep("base_salary",
                pl.when(pl.col("department") == "Engineering").then(
                    pl.when(pl.col("level") == "Principal").then(pl.lit(180000))
                    .when(pl.col("level") == "Lead").then(pl.lit(150000))
                    .when(pl.col("level") == "Senior").then(pl.lit(120000))
                    .when(pl.col("level") == "Mid").then(pl.lit(95000))
                    .otherwise(pl.lit(75000))
                ).otherwise(pl.lit(85000))),  # Simplified for other departments
        
        AddExprStep("location_multiplier",
                pl.when(pl.col("office_location").is_in(["San Francisco", "New York"])).then(pl.lit(1.3))
                .when(pl.col("office_location") == "Remote").then(pl.lit(0.95))
                .otherwise(pl.lit(1.1))),
        
        AddExprStep("total_compensation",
                (pl.col("base_salary") * pl.col("location_multiplier") + pl.col("years_experience") * 2000).round(0)),
        
        # Performance metrics (vectorized)
        AddExprStep("performance_score",
                pl.lit(3.5) + (pl.col("id") % 5) * 0.2 + 
                pl.when(pl.col("level").is_in(["Lead", "Principal"])).then(pl.lit(0.3)).otherwise(pl.lit(0.0))),
        
        AddExprStep("performance_category",
                pl.when(pl.col("performance_score") >= 4.5).then(pl.lit("Exceptional"))
                .when(pl.col("performance_score") >= 4.0).then(pl.lit("Exceeds"))
                .when(pl.col("performance_score") >= 3.5).then(pl.lit("Meets"))
                .otherwise(pl.lit("Developing"))),
        
        # Risk assessment (vectorized)
        AddExprStep("retention_risk",
                pl.when(pl.col("performance_score") < 3.5).then(pl.lit("High"))
                .when((pl.col("total_compensation") < 80000) & (pl.col("tenure_years") > 3)).then(pl.lit("Medium"))
                .otherwise(pl.lit("Low"))),
        
        # Diversity metrics
        SampleCategoryStep("gender", ["Female", "Male", "Non-binary"], weights=[0.45, 0.50, 0.05]),
        SampleCategoryStep("ethnicity", [
            "Asian", "Black/African American", "Hispanic/Latino", 
            "White", "Native American", "Mixed/Other"
        ], weights=[0.25, 0.15, 0.18, 0.35, 0.02, 0.05]),
        
        # Generate comprehensive employee summary (auto-detects all variables!)
        TemplateStep("employee_summary",
                "{{first_name}} {{last_name}} ({{employee_id}}): {{level}} {{department}} - ${{total_compensation}}, {{performance_category}} performer, {{retention_risk}} retention risk")
    ], seed=789, verbose=True)
    
    result = pipeline.run(df)
    
    if result.success:
        print("✅ Organizational insights completed!")
        print(f"📈 Analyzed {len(result.data)} employees across organization")
        
        # Comprehensive organizational analytics
        print("\n🏢 Organizational Overview:")
        org_overview = {
            "Total Employees": len(result.data),
            "Avg Compensation": f"${result.data['total_compensation'].mean():,.0f}",
            "Avg Performance": f"{result.data['performance_score'].mean():.2f}/5.0",
            "High Performers": len(result.data.filter(pl.col("performance_category").is_in(["Exceptional", "Exceeds"]))),
            "High Retention Risk": len(result.data.filter(pl.col("retention_risk") == "High"))
        }
        
        for key, value in org_overview.items():
            print(f"  📊 {key}: {value}")
        
        # Department insights
        print("\n🏭 Department Insights:")
        dept_insights = (result.data
            .group_by("department")
            .agg([
                pl.col("employee_id").count().alias("headcount"),
                pl.col("total_compensation").mean().round(0).alias("avg_comp"),
                pl.col("performance_score").mean().round(2).alias("avg_perf"),
                (pl.col("retention_risk") == "High").sum().alias("high_risk")
            ])
            .sort("headcount", descending=True)
        )
        print(dept_insights)
        
        return result
    else:
        print(f"❌ Organizational insights failed: {result.error}")
        return None

if __name__ == "__main__":
    print("🎣 New Peche - HR Analytics Use Case Demo")
    print("🚀 Complete employee lifecycle and organizational analytics with new architecture")
    print("=" * 85)
    
    # Create output directory
    os.makedirs("demo/output", exist_ok=True)
    
    try:
        # Run HR analytics demos
        demo1 = demo_basic_hr_analytics()
        demo2 = demo_llm_skills_assessment()
        demo3 = demo_organizational_insights()
        
        print("\nHR Analytics Use Case Demos Completed!")
        
        print(f"Analytics Results:")
        if demo1 and demo1.success:
            print(f"  👥 Employee Analytics: {len(demo1.data)} employees analyzed")
            demo1.data.write_csv("demo/output/hr_employee_analytics.csv")
            print(f"  💾 Exported demo/output/hr_employee_analytics.csv")
        
        if demo2 and demo2.success:
            print(f"  🤖 Skills Assessment: {len(demo2.data)} AI-powered assessments")
            # Flatten for CSV export
            flattened_data = []
            for row in demo2.data.iter_rows(named=True):
                skills = row['skills_assessment']
                review = row['performance_review']
                flattened_data.append({
                    "name": row['name'],
                    "role": row['role'],
                    "department": row['department'],
                    "years_experience": row['years_experience'],
                    "technical_skills": ', '.join(skills['technical_skills']) if skills else '',
                    "soft_skills": ', '.join(skills['soft_skills']) if skills else '',
                    "skill_level": skills['skill_level'] if skills else '',
                    "development_areas": ', '.join(skills['development_areas']) if skills else '',
                    "performance_rating": review['overall_rating'] if review else None,
                    "strengths": ', '.join(review['strengths']) if review else '',
                    "goals": ', '.join(review['goals']) if review else ''
                })
            pl.DataFrame(flattened_data).write_csv("demo/output/llm_skills_assessments.csv")
            print(f"  💾 Exported demo/output/llm_skills_assessments.csv")
        
        if demo3 and demo3.success:
            print(f"  📊 Organizational Insights: {len(demo3.data)} employees with diversity metrics")
            demo3.data.write_csv("demo/output/organizational_insights.csv")
            print(f"  💾 Exported demo/output/organizational_insights.csv")
        
        print("\n✨ New Architecture Benefits:")
        print("  ⚡ Proper vectorization makes complex HR calculations instant")
        print("  🧠 Auto-detection eliminates manual template variable specification")
        print("  🚀 Clean .parallel() API for LLM skills assessment")
        print("  🎯 Clear execution patterns improve code maintainability")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
