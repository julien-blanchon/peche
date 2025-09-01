"""
Pipeline-level configuration and dependency errors.
"""

from .base import PecheError


class DependencyError(PecheError):
    """Error in step dependencies (not resumable without fixing pipeline)."""

    @property
    def is_resumable(self) -> bool:
        """Dependency errors require pipeline structure changes."""
        return False


class ConfigurationError(PecheError):
    """Error in step configuration (not resumable without fixing step)."""

    @property
    def is_resumable(self) -> bool:
        """Configuration errors require step parameter changes."""
        return False
