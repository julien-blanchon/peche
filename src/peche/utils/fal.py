"""
Fal.ai utilities for Peche.
"""

from pathlib import Path

try:
    import fal_client

    FAL_AVAILABLE = True
except ImportError:
    FAL_AVAILABLE = False


def _ensure_fal_available():
    """Ensure fal-client is available."""
    if not FAL_AVAILABLE:
        msg = (
            "fal-client is required for fal upload functionality. "
            "Install it with: pip install fal-client"
        )
        raise ImportError(msg)


def fal_upload(file_path: str | Path) -> str:
    """
    Upload a file to fal.ai and return the URL.

    Args:
        file_path: Local path to the file to upload

    Returns:
        URL to the uploaded file

    """
    _ensure_fal_available()

    file_path = Path(file_path)
    if not file_path.exists():
        msg = f"File not found: {file_path}"
        raise FileNotFoundError(msg)

    # Upload file using fal_client
    url = fal_client.upload_file(str(file_path))
    return url
