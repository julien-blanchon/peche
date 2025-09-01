# 🎣 Peche v0.2.0 - New Architecture

**Ultra-Light Synthetic & Augmentation Pipeline with Composition-Based Design**

This is the redesigned Peche library implementing the new architecture outlined in `DESIGN_IMPROVEMENTS.md`. The new design features:

- ✨ **Composition over Inheritance**: Capability mixins instead of deep hierarchies
- ⚡ **Smart Parallelization**: `.parallel(n)` method for applicable steps
- 🎯 **Clean Separation**: Execution patterns vs DataFrame operations
- 🔒 **Type Safety**: Proper generics and protocols throughout
- 🧠 **Auto-Detection**: Template variables and dependencies
- 🔄 **Backward Compatibility**: Old step names still work

## Quick Start

```python
import polars as pl
from peche import seed, Pipeline, TemplateStep, AddExprStep, FilterWhereStep

# Create data
df = seed(n=100)
df = df.with_columns(pl.Series("text", ["Sample text"] * 100))

# Build pipeline
pipeline = Pipeline([
    TemplateStep(
        col="description", 
        template="Content: {{ text }} (ID: {{ id }})"
    ),
    AddExprStep(
        col="text_length",
        expr=pl.col("text").str.len_chars()
    ),
    FilterWhereStep(
        predicate=lambda df: df["text_length"] > 10,
        requires={"text_length"},
        name="length_filter"
    )
])

# Run
result = pipeline.run(df)
print(result.data)
```

## New Architecture Overview

### Core Abstractions

```python
from peche.base import Step, RowIndependentStep, DataFrameOperationStep

# All steps inherit from Step
class MyStep(Step):
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        return df  # Your transformation logic
```

### Execution Patterns

**Row-Independent Steps** (Parallelizable):
- Process rows independently
- Can use `.parallel(n)` for concurrent execution
- Examples: LLM, Template, SampleCategory, FAL

**DataFrame Operation Steps** (Vectorized):
- Need the whole DataFrame
- Optimized for Polars operations
- Examples: AddExpr, Filter, CrossWith, ExpandBy

### Capability Mixins

```python
from peche.mixins import LLMClientMixin, TemplatingMixin

class MyLLMStep(RowIndependentStep, LLMClientMixin, TemplatingMixin):
    def transform_row(self, row: dict) -> dict:
        prompt = self.render_TemplateStep(self.template, row)
        client = self.get_llm_client()
        # ... LLM processing
        return row
```

## Step Types

### Row-Independent Steps (Parallelizable)

```python
# Template processing
TemplateStep(col="output", template="Hello {{ name }}!")

# LLM with JSON output
LLMJsonStep(
    col="analysis", 
    prompt_template="Analyze: {{ text }}",
    response_model=MyModel
).parallel(5)  # 5 parallel workers

# LLM with text output  
LLMTextStep(
    col="summary",
    prompt_template="Summarize: {{ content }}"
).parallel(3)

# Random sampling
SampleCategoryStep(
    col="category",
    values=["A", "B", "C"], 
    weights=[0.5, 0.3, 0.2]
)

# FAL.ai media generation
FalMediaGenerateStep(
    col="image_url",
    model="fal-ai/flux-pro/kontext",
    parameters={"prompt": "{{ description }}"}
).parallel(2)
```

### DataFrame Operation Steps (Vectorized)

```python
# Polars expressions (properly vectorized!)
AddExprStep(col="length", expr=pl.col("text").str.len_chars())

# Filtering
FilterWhereStep(
    predicate=lambda df: df["score"] > 0.5,
    requires={"score"}
)

# Cross join (multiply rows)
CrossWithStep(col="version", values=["v1", "v2", "v3"])

# Expand rows
ExpandByStep(factor=3)

# Custom functions
MapGenerateStep(
    col="custom",
    fn=lambda df: df["col1"] + df["col2"]
)
```

### Composite Steps

```python
# LLM judgment + filtering
JudgeFilterStep(
    out_col="judgment",
    prompt_template="Rate this: {{ text }}",
    judge_model=RatingModel,
    threshold=0.7
).parallel(4)
```

## Key Improvements

### 1. Smart Parallelization
```python
# Old way: complex configuration
step = LLMJsonStep(..., max_workers=5)

# New way: clean method chaining
step = LLMJsonStep(...).parallel(5)
```

### 2. Auto-Detection
```python
# Template variables automatically detected
step = TemplateStep(
    col="output",
    template="Hello {{ name }}, your score is {{ score }}"
    # requires={"name", "score"} - automatically inferred!
)
```

### 3. Proper Vectorization
```python
# Old: AddExpr was incorrectly row-based
# New: AddExpr is properly vectorized with Polars
AddExprStep(col="sum", expr=pl.col("a") + pl.col("b"))
```

### 4. Type Safety
```python
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    # Full type hints and IDE support
    step: RowIndependentStep = LLMJsonStep(...)
```

## Migration Guide

### Backward Compatibility
All old step names still work:
```python
# Old names (still supported)
from peche import LLMJson, Template, AddExpr

# New names (recommended)  
from peche import LLMJsonStep, TemplateStep, AddExprStep
```

### Key Changes
1. **AddExpr**: Now properly vectorized (was incorrectly row-based)
2. **Parallelization**: Use `.parallel(n)` instead of `max_workers` parameter
3. **Auto-detection**: `requires` often auto-inferred from templates
4. **Cleaner APIs**: Fewer parameters, more composition

### Migration Steps
1. Replace old imports with new step names
2. Use `.parallel(n)` for parallelizable steps
3. Remove manual `requires` where auto-detected
4. Test that AddExpr steps work correctly (now vectorized)

## File Structure

```
new_peche/src/peche/
├── __init__.py                 # Main exports + backward compatibility
├── core.py                     # seed(), append_row()
├── exceptions.py               # Exception hierarchy
├── base/                       # Base abstractions
│   ├── step.py                # Abstract Step class
│   └── execution.py           # Execution patterns
├── mixins/                     # Capability mixins
│   ├── llm.py                 # LLM client capability
│   ├── templating.py          # Jinja templating
│   └── error_handling.py      # Error recovery
├── steps/                      # Step implementations
│   ├── llm_steps.py           # LLMJsonStep, LLMTextStep
│   ├── transform_steps.py     # TemplateStep, AddExprStep, etc.
│   ├── filter_steps.py        # FilterWhereStep
│   ├── generation_steps.py    # CrossWithStep, ExpandByStep
│   ├── external_steps.py      # FalMediaGenerateStep, MapGenerateStep
│   ├── composite_steps.py     # JudgeFilterStep
│   └── fal_utils.py          # FAL.ai utilities
├── pipeline.py                 # Pipeline execution
└── utils/                      # Utilities (HF, FAL)
```

## Performance Benefits

1. **Proper Vectorization**: AddExpr now uses Polars expressions
2. **Smart Parallelization**: Only where beneficial  
3. **Reduced Overhead**: Cleaner execution paths
4. **Better Memory Usage**: Composition over inheritance

## Example: Complete Pipeline

```python
from peche import *
from pydantic import BaseModel

class Sentiment(BaseModel):
    score: float
    label: str

# Create pipeline with mixed execution patterns
pipeline = Pipeline([
    # Row-independent (parallelizable)
    TemplateStep(
        col="prompt", 
        template="Analyze sentiment: {{ text }}"
    ),
    
    # Row-independent with parallelization
    LLMJsonStep(
        col="sentiment",
        prompt_template="{{ prompt }}",
        response_model=Sentiment
    ).parallel(5),
    
    # DataFrame operation (vectorized)
    AddExprStep(
        col="confidence",
        expr=pl.col("sentiment").struct.field("score").abs()
    ),
    
    # DataFrame operation (filtering)
    FilterWhereStep(
        predicate=lambda df: df["confidence"] > 0.7,
        requires={"confidence"}
    )
])

result = pipeline.run(df)
```

This new architecture provides the same functionality as the original Peche library but with much cleaner code organization, better performance, and enhanced developer experience.
