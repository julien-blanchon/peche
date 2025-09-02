"""
Peche - Ultra-Light Synthetic & Augmentation Pipeline

A super-light, linear pipeline for augmenting Polars DataFrames with:
- Fast samplers
- Jinja-templated columns
- Polars expressions
- Arbitrary Python functions
- LLM structured generation via Pydantic + instructor

New architecture with composition-based design and smart parallelization.
"""

from .base import DataFrameOperationStep, RowIndependentStep, Step
from .block import PECHE_REPR_CONFIG, Block, ReprConfig
from .core import append_row, seed
from .exceptions import (
    ConfigurationError,
    DependencyError,
    LLMError,
    PecheError,
    StepExecutionError,
    TemplateError,
    ValidationError,
)
from .pipeline import Pipeline, PipelineResult
from .progress import (
    PecheProgressTracker,
    get_progress_tracker,
    reset_progress_tracker,
    set_progress_tracker,
)
from .steps import (
    AddExprStep,
    CrossWithStep,
    ExpandByStep,
    FalMediaGenerateStep,
    FilterWhereStep,
    JudgeFilterStep,
    LLMJsonStep,
    LLMTextStep,
    MapGenerateMultiStep,
    MapGenerateStep,
    RowMapStep,
    SampleCategoryStep,
    TemplateStep,
)
from .utils import (
    fal_upload,
    get_hf_token,
    hf_download,
    upload_bytes_to_hf,
    upload_file_to_hf,
    upload_temp_file_to_hf,
)

__version__ = "0.2.0"
__all__ = [
    "PECHE_REPR_CONFIG",
    "AddExprStep",
    "Block",
    "ConfigurationError",
    "CrossWithStep",
    "DataFrameOperationStep",
    "DependencyError",
    "ExpandByStep",
    "FalMediaGenerateStep",
    "FilterWhereStep",
    "JudgeFilterStep",
    "LLMError",
    "LLMJsonStep",
    "LLMTextStep",
    "MapGenerateMultiStep",
    "MapGenerateStep",
    "PecheError",
    "PecheProgressTracker",
    "Pipeline",
    "PipelineResult",
    "ReprConfig",
    "RowIndependentStep",
    "RowMapStep",
    "SampleCategoryStep",
    "Step",
    "StepExecutionError",
    "TemplateError",
    "TemplateStep",
    "ValidationError",
    "append_row",
    "fal_upload",
    "get_hf_token",
    "get_progress_tracker",
    "hf_download",
    "reset_progress_tracker",
    "seed",
    "set_progress_tracker",
    "upload_bytes_to_hf",
    "upload_file_to_hf",
    "upload_temp_file_to_hf",
]
