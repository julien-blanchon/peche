"""
Utilities for fal.ai integration - ported from original implementation.
"""

# Import the comprehensive extractor system
from .fal_extractors import get_default_extractor
from .fal_template_utils import (
    compile_templates,
    extract_template_variables,
    render_parameters,
)

# Export the proper extractor function
__all__ = [
    "compile_templates",
    "extract_template_variables",
    "get_default_extractor",
    "render_parameters",
]
