"""
Block system for composing multiple steps into reusable components.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, override

from rich.console import Console
from rich.text import Text
from rich.tree import Tree

from .base import Step

if TYPE_CHECKING:
    from typing import Self

    import polars as pl


class ReprConfig:
    """Global configuration for representation display."""

    def __init__(
        self,
        max_depth: int = 3,
        show_step_details: bool = True,
        compact_mode: bool = False,
    ):
        self.max_depth = max_depth
        self.show_step_details = show_step_details
        self.compact_mode = compact_mode


# Global representation configuration
PECHE_REPR_CONFIG = ReprConfig()


class Block(Step):
    """
    A composite step that contains multiple sub-steps.

    Blocks automatically compute their requires/provides interface from contained steps
    and can be used anywhere a Step can be used. They flatten into individual steps
    at pipeline execution time.
    """

    def __init__(
        self,
        col: str,  # Column prefix for all outputs from this block
        steps: list[Step | Block],
        description: str | None = None,
        public_columns: set[str] | None = None,
        emoji: str = "📦",
        **kwargs,
    ):
        """
        Initialize a Block with column prefix and steps.

        Args:
            col: Column prefix for all outputs from this block
            steps: List of steps (can include other blocks)
            description: Human-readable description of what this block does
            public_columns: Which output columns to expose (None = expose all)
            emoji: Emoji for display (defaults to 📦)
            **kwargs: Additional Step parameters

        """
        self.col = col
        self.steps = self._prefix_steps(steps, col)
        self.public_columns = public_columns

        # Compute requires/provides from contained steps
        requires, provides = self._compute_interface()

        # Store computed provides for _compute_provides method
        self._computed_provides = provides

        super().__init__(
            col=col,
            requires=requires,
            emoji=emoji,
            description=description,
            **kwargs,
        )

    def _prefix_steps(
        self, steps: list[Step | Block], prefix: str
    ) -> list[Step | Block]:
        """Prefix all step columns with the block prefix and update template references."""
        prefixed_steps = []

        for step in steps:
            if isinstance(step, Block):
                # For nested blocks, prefix their col parameter
                if not step.col.startswith(f"{prefix}_"):
                    step.col = f"{prefix}_{step.col}"
                prefixed_steps.append(step)
            else:
                # For regular steps, prefix their col if they have one
                if step.col and not step.col.startswith(f"{prefix}_"):
                    # Update template references if it's a TemplateStep
                    if hasattr(step, "template"):
                        step.template = self._update_template_references(
                            step.template, prefix
                        )

                    # Update requires to include prefixed columns
                    updated_requires = set()
                    for req in step.requires:
                        # If the required column will be provided by this block, prefix it
                        if any(
                            s.col == req for s in steps if hasattr(s, "col") and s.col
                        ):
                            updated_requires.add(f"{prefix}_{req}")
                        else:
                            updated_requires.add(req)
                    step.requires = updated_requires

                    # Prefix the step's column
                    step.col = f"{prefix}_{step.col}"
                prefixed_steps.append(step)

        return prefixed_steps

    def _update_template_references(self, template: str, prefix: str) -> str:
        """Update Jinja template references to use prefixed column names."""
        import re

        # Find all Jinja variable references like {{ variable_name }}
        pattern = r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}"

        def replace_var(match):
            var_name = match.group(1).strip()
            # Only prefix if it looks like it should be prefixed (not built-in vars like 'id')
            if var_name not in {"id", "index"} and not var_name.startswith(prefix):
                return f"{{{{ {prefix}_{var_name} }}}}"
            return match.group(0)

        return re.sub(pattern, replace_var, template)

    def _compute_interface(self) -> tuple[set[str], set[str]]:
        """Compute the external interface (requires/provides) for this block."""
        all_requires = set()
        all_provides = set()

        # Collect all requires and provides from steps
        for step in self.steps:
            all_requires.update(step.requires)
            all_provides.update(step.provides)

        # External requires = what we need but don't provide internally
        external_requires = all_requires - all_provides

        # External provides = what we provide externally
        if self.public_columns is not None:
            # Only expose specified columns
            external_provides = self.public_columns & all_provides
        else:
            # Expose all outputs
            external_provides = all_provides

        return external_requires, external_provides

    @override
    def _compute_provides(self) -> set[str]:
        """Override to return our computed provides - called by parent __init__."""
        return getattr(self, "_computed_provides", set())

    @override
    def _default_description(self) -> str:
        """Generate default description for block."""
        return f"Process {self.col} data"

    @property
    def operation_type(self) -> Literal["add_column", "filter_rows", "multiply_rows"]:
        """Determine operation type based on contained steps."""
        # Simple heuristic: if any step multiplies rows, block multiplies rows
        # If any step filters rows, block filters rows
        # Otherwise, block adds columns

        has_multiply = any(
            step.operation_type == "multiply_rows" for step in self.steps
        )
        has_filter = any(step.operation_type == "filter_rows" for step in self.steps)

        if has_multiply:
            return "multiply_rows"
        if has_filter:
            return "filter_rows"
        return "add_column"

    def flatten(self) -> list[Step]:
        """Convert block to flat list of steps, recursively flattening nested blocks."""
        result = []
        for step in self.steps:
            if isinstance(step, Block):
                result.extend(step.flatten())
            else:
                result.append(step)
        return result

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Transform method - should not be called directly.

        Blocks are flattened at pipeline level, so this should never execute.
        Raising an error to catch any misuse.
        """
        msg = (
            f"Block.transform() should not be called directly. "
            f"Block '{self.name}' should be flattened by Pipeline."
        )
        raise RuntimeError(msg)

    def parallel(self, max_workers: int) -> Self:
        """Enable parallelization for all parallelizable steps in this block."""
        for step in self.steps:
            if hasattr(step, "parallel"):
                step.parallel(max_workers)
        return self

    def __repr__(self, depth: int = 0) -> str:
        """Rich representation with configurable nesting depth using Rich Tree."""
        # Check if we've reached max depth
        if depth >= PECHE_REPR_CONFIG.max_depth:
            step_count = len(self.flatten())  # Count flattened steps
            req_str = f"req:{sorted(self.requires)}" if self.requires else "req:[]"
            prov_str = f"prov:{sorted(self.provides)}" if self.provides else "prov:[]"
            return (
                f"📦 Block({self.col}) [+{step_count} steps] ({req_str} → {prov_str})"
            )

        # Create Rich Tree representation
        req_str = f"req:{sorted(self.requires)}" if self.requires else "req:[]"
        prov_str = f"prov:{sorted(self.provides)}" if self.provides else "prov:[]"

        # Create block header
        block_text = Text()
        block_text.append("📦 ", style="")
        block_text.append(f"Block({self.col})", style="bold magenta")
        block_text.append(f" ({req_str} → {prov_str})", style="dim")

        tree = Tree(block_text, guide_style="bright_blue")

        for step in self.steps:
            if isinstance(step, Block):
                # Recursive block representation - create subtree
                nested_text = Text()
                nested_text.append("📦 ", style="")
                nested_text.append(f"Block({step.col})", style="bold magenta")
                if step.provides:
                    nested_text.append(f" → [{step.col}_*]", style="green")
                tree.add(nested_text, style="magenta")
            # Regular step representation
            elif PECHE_REPR_CONFIG.show_step_details:
                req_str = f"req:{sorted(step.requires)}" if step.requires else ""
                prov_str = f"prov:{sorted(step.provides)}" if step.provides else ""

                step_text = Text()
                step_text.append(f"{step.emoji} ", style="")
                step_text.append(step.description, style="bold white")
                if prov_str:
                    step_text.append(" → ", style="dim")
                    step_text.append(", ".join(sorted(step.provides)), style="yellow")
                if req_str:
                    step_text.append(f" ({req_str})", style="dim")

                tree.add(step_text, style="white")
            else:
                step_text = Text()
                step_text.append(f"{step.emoji} ", style="")
                step_text.append(step.description, style="bold white")
                tree.add(step_text, style="white")

        # Render the tree to a string
        console = Console(file=None, width=80)
        with console.capture() as capture:
            console.print(tree)

        return capture.get().rstrip()

    def __str__(self) -> str:
        """Simple string representation."""
        return f"Block({self.col}, {len(self.steps)} steps)"
