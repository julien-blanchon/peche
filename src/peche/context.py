"""
Execution context for sharing pipeline state with steps.
"""

from typing import Any

# Global pipeline context (simple approach for deterministic behavior)
_global_context: dict[str, Any] = {}


def get_pipeline_seed() -> int:
    """Get the current pipeline seed from execution context."""
    return _global_context.get("seed", 42)  # Default fallback


def set_pipeline_context(seed: int) -> None:
    """Set the pipeline execution context."""
    _global_context["seed"] = seed


def get_pipeline_context() -> dict[str, Any]:
    """Get the current pipeline context."""
    return _global_context.copy()
