"""
Block system for composing multiple steps into reusable components.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, override

import polars as pl
from rich.console import Console
from rich.text import Text
from rich.tree import Tree

from .base import Step

if TYPE_CHECKING:
    from typing import Self


@dataclass
class ReprConfig:
    """Global configuration for representation display."""

    max_depth: int = 3
    show_step_details: bool = True
    compact_mode: bool = False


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
        name: str,  # Name of this block
        steps: list[Step | Block],
        description: str | None = None,
        emoji: str = "📦",
        **kwargs,
    ):
        """
        Initialize a Block with steps.

        Args:
            name: Name of this block (for display purposes)
            steps: List of steps (can include other blocks)
            description: Human-readable description of what this block does
            emoji: Emoji for display (defaults to 📦)
            **kwargs: Additional Step parameters

        """
        self.name = name
        self.steps = steps

        # Compute requires/provides from contained steps
        requires, provides = self._compute_interface()

        # Store computed provides for _compute_provides method
        self._computed_provides = provides

        super().__init__(
            col=None,  # Blocks don't produce a single column
            requires=requires,
            emoji=emoji,
            description=description,
            **kwargs,
        )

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

        # External provides = what we provide
        external_provides = all_provides

        return external_requires, external_provides

    @override
    def _compute_provides(self) -> set[str]:
        """Return the computed provides set."""
        return self._computed_provides

    @property
    def operation_type(self) -> Literal["add_column", "filter_rows", "multiply_rows"]:
        """Infer operation type from contained steps."""
        # If any step filters rows, the block filters rows
        for step in self.steps:
            if hasattr(step, "operation_type") and step.operation_type == "filter_rows":
                return "filter_rows"

        # If any step multiplies rows, the block multiplies rows
        for step in self.steps:
            if (
                hasattr(step, "operation_type")
                and step.operation_type == "multiply_rows"
            ):
                return "multiply_rows"

        # Default to add_column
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

    def parallel(self, workers: int = 4) -> Self:
        """Enable parallel execution for all contained steps that support it."""
        for step in self.steps:
            if hasattr(step, "parallel"):
                step.parallel(workers)
        return self

    def peek(
        self,
        data: pl.DataFrame | dict[str, Any] | list[dict[str, Any]],
        return_new_only: bool = False,
        print_results: bool = False,
        only_print_new: bool = False,
    ) -> pl.DataFrame | dict[str, Any] | list[dict[str, Any]]:
        """
        Quick test of block transformation by running flattened steps sequentially.

        Args:
            data: Input data - DataFrame, single row dict, or list of row dicts
            return_new_only: If True, return only the new columns added by this block
            print_results: If True, print the results with rich formatting
            only_print_new: If True, print only new columns (independent of return_new_only)

        Returns:
            Transformed data in the same format as input, optionally filtered to new columns only

        """
        # Convert input to DataFrame for processing
        if isinstance(data, dict):
            current_df = pl.DataFrame([data])
        elif isinstance(data, list):
            current_df = pl.DataFrame(data)
        else:
            current_df = data

        # Run flattened steps sequentially without progress tracking
        flattened_steps = self.flatten()
        for step in flattened_steps:
            current_df = step.peek(
                current_df,
                return_new_only=False,
                print_results=print_results,
                only_print_new=only_print_new,
            )  # Always get full data between steps

        # Filter to new columns if requested
        if return_new_only and self.provides:
            current_df = current_df.select(sorted(self.provides))

        # Convert back to original format
        if isinstance(data, dict):
            return current_df.to_dicts()[0]
        if isinstance(data, list):
            return current_df.to_dicts()
        return current_df

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:  # noqa: ARG002
        """
        Blocks should not be called directly - they should be flattened first.
        This is a safety method that raises an error.
        """
        msg = "Block.transform() should not be called directly. Use Pipeline to flatten blocks first."
        raise RuntimeError(msg)

    def _build_repr_tree(self, max_depth: int = 3, current_depth: int = 0) -> Tree:
        """Build a rich Tree representation of this block."""
        # Create the block node
        req_str = f"req:{sorted(self.requires)}" if self.requires else ""
        prov_str = f"prov:{sorted(self.provides)}" if self.provides else ""
        details = []
        if req_str:
            details.append(req_str)
        if prov_str:
            details.append(prov_str)
        detail_str = f" ({' → '.join(details)})" if details else ""

        block_label = f"{self.emoji} Block({self.name}){detail_str}"
        tree = Tree(Text(block_label, style="bold blue"))

        # Add steps as children if we haven't reached max depth
        if current_depth < max_depth:
            for step in self.steps:
                if isinstance(step, Block):
                    # Recursively build subtree for nested blocks
                    subtree = step._build_repr_tree(max_depth, current_depth + 1)
                    tree.add(subtree)
                else:
                    # Add regular step
                    step_req = f"req:{sorted(step.requires)}" if step.requires else ""
                    step_prov = f"prov:{sorted(step.provides)}" if step.provides else ""
                    step_details = []
                    if step_req:
                        step_details.append(step_req)
                    if step_prov:
                        step_details.append(step_prov)
                    step_detail_str = (
                        f" ({' → '.join(step_details)})" if step_details else ""
                    )

                    step_label = (
                        f"{step.emoji} {step.__class__.__name__}{step_detail_str}"
                    )
                    tree.add(Text(step_label, style="cyan"))
        else:
            # Add placeholder for truncated content
            remaining_steps = len(self.steps)
            tree.add(Text(f"[+{remaining_steps} steps]", style="dim"))

        return tree

    def __repr__(self) -> str:
        """Return a string representation of the block."""
        console = Console(file=None, width=80)
        tree = self._build_repr_tree(max_depth=PECHE_REPR_CONFIG.max_depth)

        # Capture the tree output
        with console.capture() as capture:
            console.print(tree)

        return capture.get().strip()
