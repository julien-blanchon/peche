"""
Advanced Rich-based progress system for Peche pipelines.
"""

from __future__ import annotations

import time
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

if TYPE_CHECKING:
    from .base import Step


class PecheProgressTracker:
    """Advanced progress tracking system for Peche pipelines."""

    def __init__(self, console: Console | None = None):
        self.console = console or Console()

        # Create two-level progress system: Pipeline + Current Step
        self.pipeline_progress = Progress(
            SpinnerColumn("dots"),
            TextColumn("[bold blue]🎣 Pipeline"),
            BarColumn(complete_style="blue"),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=self.console,
        )

        self.step_progress = Progress(
            SpinnerColumn("arc"),
            TextColumn("{task.description}"),
            BarColumn(complete_style="green"),
            MofNCompleteColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeRemainingColumn(),
            TextColumn("•"),
            TextColumn("[cyan]{task.fields[speed]:.1f} rows/sec"),
            console=self.console,
        )

        # Track current tasks
        self.pipeline_task: TaskID | None = None
        self.current_step_task: TaskID | None = None

        # Progress layout - simplified to 2 panels
        self.progress_table = Table.grid()
        self.progress_table.add_row(
            Panel(
                self.pipeline_progress,
                title="[bold blue]Pipeline Progress",
                border_style="blue",
            )
        )
        self.progress_table.add_row(
            Panel(
                self.step_progress,
                title="[bold green]Current Step",
                border_style="green",
            )
        )

        self.live: Live | None = None

    @contextmanager
    def pipeline_context(
        self, total_steps: int, description: str = "Processing Pipeline"
    ):
        """
        Context manager for pipeline-level progress.

        Args:
            total_steps: The total number of steps in the pipeline.
            description: The description of the pipeline.

        Yields:
            PipelineProgressContext: The context for tracking pipeline progress.

        """
        # Clean up any existing state
        self.cleanup()

        try:
            self.live = Live(
                self.progress_table, console=self.console, refresh_per_second=10
            )
            self.live.start()

            self.pipeline_task = self.pipeline_progress.add_task(
                description, total=total_steps
            )
            yield self
        finally:
            self.cleanup()

    def cleanup(self):
        """Clean up progress state."""
        # Stop live display
        if self.live:
            self.live.stop()
            self.live = None

        # Clear all tasks
        if self.pipeline_task is not None:
            with suppress(IndexError, KeyError):
                self.pipeline_progress.remove_task(self.pipeline_task)
            self.pipeline_task = None

        if self.current_step_task is not None:
            with suppress(IndexError, KeyError):
                self.step_progress.remove_task(self.current_step_task)
            self.current_step_task = None

    @contextmanager
    def step_context(self, step: Step, total_rows: int | None = None):
        """
        Context manager for step-level progress.

        Args:
            step: The step to track progress for.
            total_rows: The total number of rows to process. If None, the step is vectorized.

        Yields:
            StepProgressContext: The context for tracking step progress.

        """
        if self.current_step_task is not None:
            with suppress(IndexError, KeyError):
                self.step_progress.remove_task(self.current_step_task)

        # Different progress for different step types
        if total_rows is not None:
            # Row-by-row processing
            description = f"{step.emoji} {step.description}"
            self.current_step_task = self.step_progress.add_task(
                description, total=total_rows, speed=0.0
            )
        else:
            # Vectorized operation
            description = f"{step.emoji} {step.description} (vectorized)"
            self.current_step_task = self.step_progress.add_task(
                description, total=1, speed=0.0
            )

        start_time = time.time()

        try:
            yield StepProgressContext(self, self.current_step_task, start_time)
        finally:
            if self.current_step_task is not None:
                try:
                    # Mark as complete
                    task = self.step_progress.tasks[self.current_step_task]
                    self.step_progress.update(
                        self.current_step_task, completed=task.total
                    )
                except (IndexError, KeyError):
                    pass  # Task already completed or removed

    def advance_pipeline(self, amount: int = 1):
        """Advance pipeline progress."""
        if self.pipeline_task is not None:
            self.pipeline_progress.advance(self.pipeline_task, amount)

    def update_step_description(self, description: str):
        """Update current step description."""
        if self.current_step_task is not None:
            self.step_progress.update(self.current_step_task, description=description)


class StepProgressContext:
    """Context for tracking step progress with speed calculations."""

    def __init__(
        self, tracker: PecheProgressTracker, task_id: TaskID, start_time: float
    ):
        self.tracker = tracker
        self.task_id = task_id
        self.start_time = start_time
        self.last_update = start_time
        self.processed_rows = 0

    def update(self, completed_rows: int):
        """Update step progress with speed calculation."""
        current_time = time.time()
        self.processed_rows = completed_rows

        # Calculate speed (rows per second)
        elapsed = current_time - self.start_time
        speed = completed_rows / elapsed if elapsed > 0 else 0

        self.tracker.step_progress.update(
            self.task_id, completed=completed_rows, speed=speed
        )

    def complete(self):
        """Mark step as complete."""
        try:
            task = self.tracker.step_progress.tasks[self.task_id]
            self.tracker.step_progress.update(
                self.task_id, completed=task.total, speed=0.0
            )
        except (IndexError, KeyError):
            pass  # Task already completed or removed


class _ProgressTrackerManager:
    """Singleton manager for the global progress tracker."""

    def __init__(self):
        self._tracker: PecheProgressTracker | None = None

    def get_tracker(self) -> PecheProgressTracker:
        """Get or create the progress tracker."""
        if self._tracker is None:
            self._tracker = PecheProgressTracker()
        return self._tracker

    def set_tracker(self, tracker: PecheProgressTracker | None):
        """Set the progress tracker."""
        self._tracker = tracker

    def reset_tracker(self):
        """Reset the progress tracker (useful for notebooks)."""
        if self._tracker is not None:
            self._tracker.cleanup()
            self._tracker = None


# Module-level manager instance
_manager = _ProgressTrackerManager()


def get_progress_tracker() -> PecheProgressTracker:
    """Get or create the global progress tracker."""
    return _manager.get_tracker()


def set_progress_tracker(tracker: PecheProgressTracker | None):
    """Set the global progress tracker."""
    _manager.set_tracker(tracker)


def reset_progress_tracker():
    """Reset the global progress tracker (useful for notebooks)."""
    _manager.reset_tracker()
