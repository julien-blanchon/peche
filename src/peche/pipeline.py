"""
New Pipeline implementation with automatic validation and clean execution.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
from rich.console import Console
from rich.text import Text
from rich.tree import Tree

from .base import Step
from .block import Block
from .context import set_pipeline_context
from .progress import get_progress_tracker, reset_progress_tracker

if TYPE_CHECKING:
    from .exceptions import ErrorSummary


@dataclass
class PipelineResult:
    """Result of pipeline execution with status and partial results."""

    success: bool
    data: pl.DataFrame
    completed_steps: int
    total_steps: int
    error: Exception | None = None
    error_context: dict | None = None
    step_results: list[pl.DataFrame] = field(default_factory=list)
    error_summary: ErrorSummary | None = None

    @property
    def is_complete(self) -> bool:
        return self.completed_steps == self.total_steps

    @property
    def progress_ratio(self) -> float:
        return self.completed_steps / self.total_steps if self.total_steps > 0 else 0.0

    @property
    def has_row_errors(self) -> bool:
        """Check if there were any row-level errors during processing."""
        return self.error_summary is not None and len(self.error_summary.errors) > 0


class Pipeline:
    """Simplified pipeline with automatic validation and clean execution."""

    def __init__(
        self,
        steps: list[Step | Block] | Step | Block,
        seed: int = 42,
        verbose: bool = False,
    ):
        # Handle single step or block
        input_steps = [steps] if isinstance(steps, (Step, Block)) else steps

        # Store original steps for representation
        self._original_steps = input_steps

        # Flatten any blocks into individual steps
        self.steps = self._flatten_steps(input_steps)

        self.seed = seed
        self.verbose = verbose

        # Initialize random seed

        random.seed(self.seed)

        # Validate pipeline consistency at creation time
        self._validate_pipeline_structure()

    def _flatten_steps(self, steps: list[Step | Block]) -> list[Step]:
        """Flatten any blocks in the step list into individual steps."""
        flattened = []
        for step in steps:
            if isinstance(step, Block):
                flattened.extend(step.flatten())
            else:
                flattened.append(step)
        return flattened

    def _validate_pipeline_structure(self):
        """Validate that all step requirements can be satisfied."""
        available_columns = (
            set()
        )  # Start with empty set - user provides initial columns

        for _i, step in enumerate(self.steps):
            # Check if requirements are satisfied by previous steps
            missing_from_pipeline = step.requires - available_columns

            # We can't validate input columns here, only pipeline consistency
            # Input validation happens at runtime in run()

            # Add this step's provides to available columns
            available_columns.update(step.provides)

    def _validate_input(self, df: pl.DataFrame):
        """Validate that input DataFrame has all required columns."""
        # Calculate what columns the pipeline needs from input
        initial_requires = set()
        for step in self.steps:
            initial_requires.update(step.requires)

        # Remove columns that are provided by pipeline steps
        provided_by_pipeline = set()
        for step in self.steps:
            provided_by_pipeline.update(step.provides)
            # Remove requirements that are satisfied by previous steps
            initial_requires -= step.provides

        # Check if input has all required columns
        missing_from_input = initial_requires - set(df.columns)
        if missing_from_input:
            msg = f"Input DataFrame missing required columns: {sorted(missing_from_input)}"
            raise ValueError(msg)

    def _preflight_check(self, df: pl.DataFrame) -> tuple[bool, str]:
        """Check if all step requirements are satisfied."""
        try:
            self._validate_input(df)
        except ValueError as e:
            return False, str(e)
        else:
            return True, "✅ Ready"

    def run(self, df: pl.DataFrame, resume_from: int = 0) -> PipelineResult:
        """Execute pipeline with advanced Rich progress tracking."""
        # Preflight check (only if starting from beginning)
        if resume_from == 0:
            is_valid, message = self._preflight_check(df)
            if not is_valid:
                return PipelineResult(
                    success=False,
                    data=df,
                    completed_steps=0,
                    total_steps=len(self.steps),
                    error=ValueError(f"Preflight failed: {message}"),
                )

        current_df = df
        step_results = []

        reset_progress_tracker()  # Ensure clean state for each pipeline run
        progress_tracker = get_progress_tracker()

        # Set pipeline context for steps to access
        set_pipeline_context(self.seed)

        # Use advanced progress tracking
        with progress_tracker.pipeline_context(
            len(self.steps), "🎣 Processing Pipeline"
        ):
            for i, step in enumerate(self.steps):
                if i < resume_from:
                    progress_tracker.advance_pipeline()
                    continue

                try:
                    current_df = step.transform(current_df)
                    step_results.append(current_df.clone())
                    progress_tracker.advance_pipeline()

                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    pl.PolarsError,
                    ImportError,
                    RuntimeError,
                ) as e:
                    return PipelineResult(
                        success=False,
                        data=current_df,
                        completed_steps=i,
                        total_steps=len(self.steps),
                        error=e,
                        step_results=step_results,
                    )

        # Include error summary in result
        error_summary = getattr(self, "_error_summary", None)

        return PipelineResult(
            success=True,
            data=current_df,
            completed_steps=len(self.steps),
            total_steps=len(self.steps),
            step_results=step_results,
            error_summary=error_summary,
        )

    def peek(
        self,
        data: pl.DataFrame | dict[str, Any] | list[dict[str, Any]],
        steps: int | None = None,
        return_new_only: bool = False,
        print_results: bool = False,
        only_print_new: bool = False,
    ) -> pl.DataFrame | dict[str, Any] | list[dict[str, Any]]:
        """
        Quick test of pipeline or partial pipeline without progress tracking.

        Args:
            data: Input data - DataFrame, single row dict, or list of row dicts
            steps: Number of steps to run (None = all steps)
            return_new_only: If True, return only columns added by the executed steps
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

        # Determine which steps to run
        steps_to_run = self.steps[:steps] if steps is not None else self.steps

        # Track original columns if return_new_only is requested
        original_columns = set(current_df.columns) if return_new_only else set()

        # Run steps sequentially using their peek methods (no progress tracking)
        for step in steps_to_run:
            current_df = step.peek(
                current_df,
                return_new_only=False,
                print_results=print_results,
                only_print_new=only_print_new,
            )  # Always get full data between steps

        # Filter to new columns if requested
        if return_new_only:
            new_columns = set(current_df.columns) - original_columns
            if new_columns:
                current_df = current_df.select(sorted(new_columns))

        # Convert back to original format
        if isinstance(data, dict):
            return current_df.to_dicts()[0]
        if isinstance(data, list):
            return current_df.to_dicts()
        return current_df

    def resume(self, result: PipelineResult) -> PipelineResult:
        """Resume pipeline from a previous partial result."""
        if result.is_complete:
            return result

        return self.run(result.data, resume_from=result.completed_steps)

    def save_checkpoint(self, result: PipelineResult, path: str | Path) -> None:
        """Save pipeline state for later resume."""
        path = Path(path)

        checkpoint_data = {
            "data_json": result.data.write_json(),
            "completed_steps": result.completed_steps,
            "total_steps": result.total_steps,
            "success": result.success,
            "error": str(result.error) if result.error else None,
            "seed": self.seed,
        }

        with path.open("w", encoding="utf-8") as f:
            json.dump(checkpoint_data, f, indent=2)

    def load_checkpoint(self, path: str | Path) -> PipelineResult:
        """Load pipeline state from checkpoint."""
        path = Path(path)

        with path.open(encoding="utf-8") as f:
            checkpoint_data = json.load(f)

        # Read JSON string back to DataFrame

        df = pl.read_json(StringIO(checkpoint_data["data_json"]))

        return PipelineResult(
            success=checkpoint_data["success"],
            data=df,
            completed_steps=checkpoint_data["completed_steps"],
            total_steps=checkpoint_data["total_steps"],
            error=Exception(checkpoint_data["error"])
            if checkpoint_data["error"]
            else None,
        )

    def __repr__(self) -> str:
        """Visual representation of the pipeline using Rich Tree."""
        # Track original steps (before flattening) to show blocks properly
        original_steps = getattr(self, "_original_steps", self.steps)

        # Create the main tree
        tree = Tree(
            Text("🎣 Pipeline Flow", style="bold cyan"), guide_style="bright_blue"
        )

        for step in original_steps:
            if isinstance(step, Block):
                # Create block node with styling
                outputs = ", ".join(sorted(step.provides)) if step.provides else "∅"
                block_text = Text()
                block_text.append(f"{step.emoji} ", style="")
                block_text.append(f"Block({step.name})", style="bold magenta")
                block_text.append(" → ", style="dim")
                block_text.append(f"[{outputs}]", style="green")

                block_branch = tree.add(block_text, style="magenta")

                # Add internal steps to the block
                for substep in step.steps:
                    if isinstance(substep, Block):
                        # Nested block
                        nested_outputs = (
                            ", ".join(sorted(substep.provides))
                            if substep.provides
                            else "∅"
                        )
                        nested_text = Text()
                        nested_text.append(f"{substep.emoji} ", style="")
                        nested_text.append(
                            f"Block({substep.name})", style="bold magenta"
                        )
                        nested_text.append(" → ", style="dim")
                        nested_text.append(f"[{nested_outputs}]", style="green")

                        block_branch.add(nested_text, style="magenta")
                    else:
                        # Regular step in block
                        step_outputs = (
                            ", ".join(sorted(substep.provides))
                            if substep.provides
                            else "∅"
                        )
                        step_text = Text()
                        step_text.append(f"{substep.emoji} ", style="")
                        step_text.append(substep.__class__.__name__, style="bold white")
                        step_text.append(" → ", style="dim")
                        step_text.append(step_outputs, style="yellow")

                        block_branch.add(step_text, style="white")
            else:
                # Individual step
                step_outputs = (
                    ", ".join(sorted(step.provides)) if step.provides else "∅"
                )
                step_text = Text()
                step_text.append(f"{step.emoji} ", style="")
                step_text.append(step.__class__.__name__, style="bold white")
                step_text.append(" → ", style="dim")
                step_text.append(step_outputs, style="yellow")

                tree.add(step_text, style="white")

        # Render the tree to a string
        console = Console(file=None, width=100)
        with console.capture() as capture:
            console.print(tree)

        return capture.get().rstrip()
