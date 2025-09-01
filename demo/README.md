# 🎣 New Peche Demos - Architecture Showcase

This directory contains comprehensive demos showcasing the new Peche architecture with real-world examples.

## 🚀 **Demo Status: All Working!**

All demos have been successfully ported to the new architecture and tested with real API calls.

### ✅ **Completed Demos**

| Demo | Status | Features Demonstrated | Output Files |
|------|--------|----------------------|--------------|
| **01_basic_pipeline.py** | ✅ Working | Auto-detection, vectorization, progress | `basic_pipeline_results.csv` |
| **02_expansion_patterns.py** | ✅ Working | CrossWith, ExpandBy, filtering | `expansion_results.csv` |
| **03_templates_and_expressions.py** | ✅ Working | Complex templates, vectorized expressions | `pricing_analysis.csv` |
| **04_llm_basics.py** | ✅ Working | LLM generation, parallelization, structured data | `llm_product_reviews.csv` |
| **07_error_recovery.py** | ✅ Working | Error handling, resume, graceful degradation | `error_recovery_results.csv` |
| **10_multimodal_llm.py** | ✅ Working | Image analysis, multimodal AI | `basic_image_analysis.csv` |
| **13_fal_image_generation.py** | ✅ Working | FAL.ai image generation, parallelization | `batch_art_generation.csv` |

### 📊 **Test Results Summary**

#### **Real API Integrations Tested:**
- ✅ **OpenAI GPT-4o/GPT-4o-mini**: LLM text and structured generation working
- ✅ **OpenAI GPT-4o Vision**: Multimodal image analysis working
- ✅ **FAL.ai Image Models**: qwen-image generation working
- ✅ **Polars Operations**: All vectorized operations working correctly

#### **Generated Data Samples:**
- 🎨 **3 AI-generated images** with real URLs from FAL.ai
- 🤖 **7 LLM-generated product reviews** with structured data
- 🖼️ **3 multimodal image analyses** with object/color detection
- 📊 **70+ product variants** from expansion patterns
- 💼 **Multiple employee/pricing datasets** from complex expressions

## 🎯 **Key Architecture Benefits Demonstrated**

### 1. **Auto-Detection Magic**
```python
# Old: Manual specification
TemplateStep("greeting", "Hello {{name}}!", requires={"name"})

# New: Auto-detected
TemplateStep("greeting", "Hello {{name}}!")  # Automatically detects {"name"}
```

### 2. **Clean Parallelization**
```python
# Old: Complex configuration
LLMJsonStep(..., max_workers=5)

# New: Clean method chaining
LLMJsonStep(...).parallel(5)
```

### 3. **Proper Vectorization**
```python
# Old: Incorrectly row-based (slow)
AddExprStep("sum", pl.col("a") + pl.col("b"), requires={"a", "b"})

# New: Properly vectorized (fast)
AddExprStep("sum", pl.col("a") + pl.col("b"))  # Auto-detects requirements
```

### 4. **Type Safety & Composition**
```python
# Clear execution patterns
class MyStep(RowIndependentStep, LLMClientMixin, TemplatingMixin):
    # Compose capabilities as needed
```

## 📋 **Demo Execution Results**

### **Basic Pipeline Demo**
```
✅ Generated 5 product records
📊 Category Distribution: Electronics(3), Books(1), Clothing(1)
⚡ Proper vectorization demonstrated
```

### **Expansion Patterns Demo**
```
✅ CrossWith: 3 → 27 variants (9x expansion)
✅ ExpandBy: 2 → 8 variants (4x expansion)  
✅ Complex: 72 → 70 profitable combinations (97.2% kept)
```

### **LLM Basics Demo**
```
✅ Generated 3 product reviews with AI
✅ Generated 4 professional profiles with skills
✅ All LLM calls successful with .parallel(2)
```

### **Multimodal Demo**
```
✅ Analyzed 3 real images with GPT-4o Vision
✅ Extracted colors, objects, mood from images
✅ Fashion analysis with style ratings
```

### **FAL Image Generation Demo**
```
✅ Generated 3 real images with FAL.ai
✅ Generated 5 artworks with different styles
✅ Parallel generation: 6 images in 8.34s (1.39s avg)
```

### **Error Recovery Demo**
```
✅ Pipeline failure and resume working
✅ Graceful degradation: 5/6 full processing, 1/6 fallback
✅ Partial results preserved correctly
```

## 🔍 **Sample Generated Data**

### **Product Reviews (LLM-Generated)**
```csv
product,review_rating,review_sentiment,review_summary
Gaming Laptop,8,positive,"Great performance and portability for gamers..."
Wireless Mouse,8,positive,"Responsive and comfortable, great value..."
```

### **Image Analysis (Multimodal AI)**
```csv
id,description,colors,objects,mood
1,"A honey dipper with dark syrup...","brown, white, black","honey dipper, jar",calm
2,"A concert scene with stage...","black, white, brown","stage, lights, hands",energetic
```

### **FAL.ai Generated Images**
```csv
subject,color,setting,generated_image
cat,orange,garden,https://v3.fal.media/files/zebra/vzX98zj3vRzdy3ZZo5660.png
dog,brown,park,https://v3.fal.media/files/penguin/t5Lgn-INQglE4yvG-WCXo.png
```

## 🚀 **How to Run Demos**

### **Prerequisites**
```bash
# Set up environment
export OPENAI_API_KEY="your-openai-key"
export FAL_KEY="your-fal-key"

# Install dependencies
uv sync
```

### **Run Individual Demos**
```bash
# Basic functionality
uv run python demo/01_basic_pipeline.py
uv run python demo/02_expansion_patterns.py
uv run python demo/03_templates_and_expressions.py

# LLM-powered demos (requires OPENAI_API_KEY)
uv run python demo/04_llm_basics.py
uv run python demo/10_multimodal_llm.py

# Media generation (requires FAL_KEY)
uv run python demo/13_fal_image_generation.py

# Error handling
uv run python demo/07_error_recovery.py
```

### **Check Generated Files**
```bash
ls -la demo/output/
# Contains CSV files with all generated data
```

## 🎉 **Migration Success**

The new architecture demonstrates significant improvements:

- ✨ **Cleaner Code**: Auto-detection eliminates boilerplate
- ⚡ **Better Performance**: Proper vectorization and parallelization
- 🧠 **Smarter APIs**: Template variables automatically inferred
- 🛡️ **Robust Error Handling**: Comprehensive error recovery
- 🎯 **Type Safety**: Clear execution patterns and capability composition

All demos work with real API calls and generate meaningful data, proving the new architecture is production-ready!
