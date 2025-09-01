"""
Tests based on real-world usage examples.
"""

import pytest
import polars as pl
from pydantic import BaseModel, create_model
from datetime import date
import os

from src.peche import (
    Pipeline, seed,
    CrossWithStep, AddExprStep, MapGenerateStep, TemplateStep, LLMJsonStep, JudgeFilterStep,
    SampleCategoryStep, FilterWhereStep, ExpandByStep, MapGenerateMultiStep,
    LLMTextStep
)


# Example models
class CopyModel(BaseModel):
    headline: str
    bullets: list[str]


class JudgeModel(BaseModel):
    score: int
    why: str


def test_example_a_ecommerce():
    """Test example A: E-commerce SKU variants and pricing."""
    # Start with a base product
    df = pl.DataFrame({
        "id": [1],
        "category": ["Electronics"]
    })
    steps = [
        CrossWithStep("variant", ["Standard", "Premium", "Limited"]),  # rows x3
        AddExprStep("base_price", pl.lit(50.0)),
        AddExprStep("price", (
            pl.col("base_price") * pl.when(pl.col("variant") == "Premium").then(1.5)
                                 .when(pl.col("variant") == "Limited").then(2.0)
                                 .otherwise(1.0)
        )),
        TemplateStep("sku", "{{category|lower}}-{{id}}-{{variant|lower}}"),
    ]
    
    pipeline = Pipeline(steps, seed=42, verbose=True)
    result_obj = pipeline.run(df)
    assert result_obj.success, f"Pipeline failed: {result_obj.error}"
    result = result_obj.data
    
    assert len(result) == 3  # 1 product x 3 variants
    assert "variant" in result.columns
    assert "price" in result.columns
    assert "sku" in result.columns
    
    # Check SKU format
    skus = result["sku"].to_list()
    assert all("electronics-1-" in sku for sku in skus)
    assert "electronics-1-standard" in skus
    assert "electronics-1-premium" in skus
    assert "electronics-1-limited" in skus


def test_example_b_customer_enrichment():
    """Test example B: Customer enrichment."""
    # Simulate existing users
    df = pl.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "signup_date": [date(2024, 1, 1), date(2023, 6, 15), date(2024, 3, 10)]
    })
    
    steps = [
        SampleCategoryStep("segment", ["Free", "Pro", "Enterprise"], weights=[0.7, 0.25, 0.05]),
        AddExprStep("tenure_days", (pl.lit(date(2025, 1, 1)) - pl.col("signup_date")).dt.total_days()),
        AddExprStep("predicted_clv", (
            (100 + 0.8 * pl.col("tenure_days")) * pl.when(pl.col("segment") == "Enterprise").then(2.5)
                                               .when(pl.col("segment") == "Pro").then(1.5)
                                               .otherwise(0.8)
        )),
        TemplateStep(
            "email_text",
            "Hi {{name}}, thanks for {{tenure_days}} days with us. "
            "As a {{segment}} member, here's a special offer tailored to you!"
        ),
        FilterWhereStep(lambda d: d["segment"].is_in(["Pro", "Enterprise"]), requires={"segment"}, name="keep paying tiers"),
    ]
    
    pipeline = Pipeline(steps, seed=42, verbose=True)
    result_obj = pipeline.run(df)
    assert result_obj.success, f"Pipeline failed: {result_obj.error}"
    result = result_obj.data
    
    # Should only keep Pro and Enterprise users
    segments = result["segment"].to_list()
    assert all(seg in ["Pro", "Enterprise"] for seg in segments)
    assert "email_text" in result.columns


def test_example_c_dataset_seeding():
    """Test example C: Dataset seeding with expansion."""
    df = seed(n=5, seed=11)  # Smaller for testing
    
    steps = [
        ExpandByStep(3),
        SampleCategoryStep("label", [f"L{i}" for i in range(10)]),
        TemplateStep("tag", "{{label}}-{{(id|string)[:4]}}"),
    ]
    
    pipeline = Pipeline(steps, seed=42, verbose=True)
    result_obj = pipeline.run(df)
    assert result_obj.success, f"Pipeline failed: {result_obj.error}"
    result = result_obj.data
    
    assert len(result) == 15  # 5 * 3
    assert "label" in result.columns
    assert "tag" in result.columns
    
    # Check tag format
    tags = result["tag"].to_list()
    assert all("-" in tag for tag in tags)


def test_example_e_research_pipeline():
    """Test example E: Multiple columns from function."""
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    
    def features_fn(d: pl.DataFrame) -> dict[str, pl.Series]:
        mean_x = d["x"].mean()
        std_x = d["x"].std()
        z = (d["x"] - mean_x) / (std_x + 1e-6)
        return {"x_z": z, "x_gt_0": (d["x"] > 0)}
    
    steps = [
        MapGenerateMultiStep(["x_z", "x_gt_0"], fn=features_fn, requires={"x"}),
        FilterWhereStep(lambda d: d["x_gt_0"], requires={"x_gt_0"}, name="keep x>0"),
    ]
    
    pipeline = Pipeline(steps, seed=42, verbose=True)
    result_obj = pipeline.run(df)
    assert result_obj.success, f"Pipeline failed: {result_obj.error}"
    result = result_obj.data
    
    assert "x_z" in result.columns
    assert "x_gt_0" in result.columns
    # All x values are > 0, so no filtering should occur
    assert len(result) == len(df)


def test_example_f_ab_test():
    """Test example F: AB-test dataset."""
    df = pl.DataFrame({
        "name": ["Alice", "Bob"],
        "user_id": [1, 2]
    })
    
    steps = [
        CrossWithStep("arm", ["A", "B"]),
        TemplateStep("subject", "Hi {{name}}, a quick update for arm {{arm}}"),
    ]
    
    pipeline = Pipeline(steps, seed=42, verbose=True)
    result_obj = pipeline.run(df)
    assert result_obj.success, f"Pipeline failed: {result_obj.error}"
    result = result_obj.data
    
    assert len(result) == 4  # 2 users x 2 arms
    assert "arm" in result.columns
    assert "subject" in result.columns
    
    arms = result["arm"].to_list()
    assert arms.count("A") == 2
    assert arms.count("B") == 2


@pytest.mark.integration
def test_example_d_content_moderation():
    """Test example D: Content moderation with LLM."""
    df = pl.DataFrame({
        "text": [
            "This is a great product!",
            "This content is inappropriate and harmful",
            "Just a normal comment about the weather"
        ]
    })
    
    # Create models using create_model as in spec
    Moderation = create_model(
        "Moderation",
        safe=(bool, ...),
        category=(str, ...),
        reason=(str, ...)
    )
    
    Judge = create_model("Judge", score=(int, ...), why=(str, ...))
    
    steps = [
        LLMJsonStep(
            col="moderation",
            prompt_template="Moderate this text as JSON with fields: safe(bool), category, reason:\n'{{text}}'",
            response_model=Moderation,
            temperature=0.0
        ),
        # Turn moderation into a score and filter via judge
        LLMJsonStep(
            col="mod_score",
            prompt_template="Rate 0..10 how safe this is: category={{moderation}}, text={{text}}",
            response_model=Judge,
            temperature=0.0
        ),
        FilterWhereStep(
            predicate=lambda d: [score["score"] >= 7 for score in d["mod_score"].to_list()],
            requires={"mod_score"},
            name="keep safe"
        ),
    ]
    
    pipeline = Pipeline(steps, seed=42, verbose=True)
    result_obj = pipeline.run(df)
    assert result_obj.success, f"Pipeline failed: {result_obj.error}"
    result = result_obj.data
    
    # Should filter out unsafe content
    assert len(result) <= len(df)
    assert "moderation" in result.columns
    assert "mod_score" in result.columns


def test_pipeline_error_handling():
    """Test pipeline error handling with missing requirements."""
    df = pl.DataFrame({"id": [1, 2, 3]})
    
    steps = [
        # This step requires a column that doesn't exist
        TemplateStep("result", "{{missing_col}}", requires={"missing_col"}),
    ]
    
    pipeline = Pipeline(steps)
    
    result_obj = pipeline.run(df)
    assert not result_obj.success
    assert "missing_col" in str(result_obj.error)


def test_step_contracts():
    """Test that step contracts are properly defined."""
    step = CrossWithStep("variant", ["A", "B"])
    
    assert step.requires == set()
    assert step.provides == {"variant"}
    assert step.operation_type == "multiply_rows"
    
    step2 = TemplateStep("greeting", "Hello {{name}}")
    assert step2.requires == {"name"}  # Auto-detected
    assert step2.provides == {"greeting"}
    assert step2.operation_type == "add_column"


def test_new_architecture_benefits():
    """Test benefits of new architecture."""
    df = pl.DataFrame({"text": ["hello", "world", "test"]})
    
    # Test clean parallelization
    step = LLMTextStep("summary", "Summarize: {{text}}", temperature=0.1).parallel(2)
    assert step.is_parallel
    
    # Test auto-detection
    template_step = TemplateStep("output", "Process {{text}} with {{method}}")
    assert template_step.requires == {"text", "method"}
    
    # Test proper vectorization
    expr_step = AddExprStep("length", pl.col("text").str.len_chars())
    result = expr_step.transform(df)
    assert result["length"].to_list() == [5, 5, 4]  # Properly vectorized
