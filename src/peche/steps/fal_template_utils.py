"""
Shared utilities for fal.ai model steps.
"""

from typing import Any

from jinja2 import Environment, StrictUndefined, meta

from .fal_extractors import get_model_type


def extract_template_variables(parameters: dict[str, Any]) -> set[str]:
    """Extract variable names from Jinja templates recursively."""
    variables = set()
    env = Environment(autoescape=True)

    def extract_from_value(value):
        """Recursively extract variables from nested structures."""
        if isinstance(value, str):
            ast = env.parse(value)
            variables.update(meta.find_undeclared_variables(ast))
        elif isinstance(value, dict):
            for v in value.values():
                extract_from_value(v)
        elif isinstance(value, (list, tuple)):
            for item in value:
                extract_from_value(item)

    # Extract from all parameter templates recursively
    for value in parameters.values():
        extract_from_value(value)

    return variables


def compile_templates(parameters: dict[str, Any]) -> dict[str, Any]:
    """Pre-compile Jinja templates recursively for better performance."""
    env = Environment(undefined=StrictUndefined, autoescape=True)
    compiled_templates = {}

    def compile_recursive(obj, path=""):
        """Recursively compile templates in nested structures."""
        if isinstance(obj, str):
            return env.from_string(obj)
        if isinstance(obj, dict):
            return {
                k: compile_recursive(v, f"{path}.{k}" if path else k)
                for k, v in obj.items()
            }
        if isinstance(obj, (list, tuple)):
            return type(obj)(
                compile_recursive(item, f"{path}[{i}]") for i, item in enumerate(obj)
            )
        return obj

    for key, value in parameters.items():
        compiled_templates[key] = compile_recursive(value, key)

    return compiled_templates


def render_parameters(
    compiled_templates: dict[str, Any], row_data: dict[str, Any]
) -> dict[str, Any]:
    """Render all parameters with Jinja templating recursively."""

    def render_compiled(obj):
        """Recursively render compiled templates."""
        if hasattr(obj, "render"):  # It's a Jinja template
            return obj.render(**row_data)
        if isinstance(obj, dict):
            return {k: render_compiled(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return type(obj)(render_compiled(item) for item in obj)
        return obj

    rendered = {}

    # Render all compiled templates
    for key, compiled_template in compiled_templates.items():
        rendered[key] = render_compiled(compiled_template)

    # Add any missing parameters from row_data if they're commonly expected
    common_params = ["prompt", "image_url", "text", "video_url", "subject", "audio_url"]
    for param in common_params:
        if param not in rendered and param in row_data:
            rendered[param] = row_data[param]

    return rendered


def infer_media_type_from_model(model: str) -> str:
    """Infer media type (image/video/audio) from model name."""
    return get_model_type(model)


def get_model_emoji(model: str) -> str:
    """Get appropriate emoji for model type."""
    media_type = infer_media_type_from_model(model)

    if media_type == "video":
        return "🎬"
    if media_type == "audio":
        return "🎵"
    if media_type == "image":
        return "🎨"
    return "🤖"  # Generic AI emoji for unknown types
