"""
Jinja templating capability mixin.
"""

from typing import Any, Protocol, runtime_checkable

from jinja2 import Environment, StrictUndefined, meta


@runtime_checkable
class HasTemplating(Protocol):
    """Capability for steps that use Jinja templates."""

    def render_TemplateStep(self, template: str, context: dict[str, Any]) -> str: ...
    def extract_template_vars(self, template: str) -> set[str]: ...


class TemplatingMixin:
    """Concrete implementation of templating capability."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._env = Environment(undefined=StrictUndefined, autoescape=True)
        self._meta = meta

    def render_TemplateStep(self, template: str, context: dict[str, Any]) -> str:
        """Render Jinja template with given context."""
        return self._env.from_string(template).render(**context)

    def extract_template_vars(self, template: str) -> set[str]:
        """Extract variable names from Jinja template."""
        ast = self._env.parse(template)
        return self._meta.find_undeclared_variables(ast)
