"""
Hugging Face upload and download utilities for Peche.
"""

import contextlib
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

try:
    from huggingface_hub import HfApi, create_repo, hf_hub_download

    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False


def _ensure_hf_available():
    """Ensure Hugging Face Hub is available."""
    if not HF_AVAILABLE:
        msg = (
            "huggingface_hub is required for upload functionality. "
            "Install it with: pip install huggingface-hub"
        )
        raise ImportError(msg)


def get_hf_token() -> str:
    """Get Hugging Face token from environment."""
    load_dotenv()
    token = os.getenv("HF_TOKEN")
    if not token:
        msg = (
            "HF_TOKEN not found in environment variables. "
            "Please set it in your .env file or environment."
        )
        raise ValueError(msg)
    return token


def upload_file_to_hf(
    file_path: str | Path,
    repo_id: str,
    path_in_repo: str | None = None,
    repo_type: str = "dataset",
    private: bool = False,
    commit_message: str | None = None,
) -> str:
    """
    Upload a file to Hugging Face Hub.

    Args:
        file_path: Local path to the file to upload
        repo_id: Repository ID (e.g., "username/repo-name")
        path_in_repo: Path within the repo (defaults to filename)
        repo_type: Type of repo ("dataset", "model", or "space")
        private: Whether to create a private repo
        commit_message: Commit message for the upload

    Returns:
        URL to the uploaded file

    """
    _ensure_hf_available()

    file_path = Path(file_path)
    if not file_path.exists():
        msg = f"File not found: {file_path}"
        raise FileNotFoundError(msg)

    if path_in_repo is None:
        path_in_repo = file_path.name

    token = get_hf_token()
    api = HfApi()

    # Create repo if it doesn't exist
    with contextlib.suppress(Exception):
        create_repo(
            repo_id=repo_id,
            repo_type=repo_type,
            private=private,
            token=token,
            exist_ok=True,
        )

    # Upload file
    api.upload_file(
        path_or_fileobj=str(file_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=repo_type,
        token=token,
        commit_message=commit_message or f"Upload {file_path.name}",
    )

    # Return URL to the file
    base_url = (
        f"https://huggingface.co/datasets/{repo_id}"
        if repo_type == "dataset"
        else f"https://huggingface.co/{repo_id}"
    )
    return f"{base_url}/resolve/main/{path_in_repo}"


def upload_bytes_to_hf(
    data: bytes,
    filename: str,
    repo_id: str,
    path_in_repo: str | None = None,
    repo_type: str = "dataset",
    private: bool = False,
    commit_message: str | None = None,
) -> str:
    """
    Upload bytes data to Hugging Face Hub via temporary file.

    Args:
        data: Bytes data to upload
        filename: Name for the file
        repo_id: Repository ID (e.g., "username/repo-name")
        path_in_repo: Path within the repo (defaults to filename)
        repo_type: Type of repo ("dataset", "model", or "space")
        private: Whether to create a private repo
        commit_message: Commit message for the upload

    Returns:
        URL to the uploaded file

    """
    with tempfile.NamedTemporaryFile(suffix=f"_{filename}", delete=False) as tmp_file:
        tmp_file.write(data)
        tmp_path = Path(tmp_file.name)

    try:
        url = upload_file_to_hf(
            file_path=tmp_path,
            repo_id=repo_id,
            path_in_repo=path_in_repo or filename,
            repo_type=repo_type,
            private=private,
            commit_message=commit_message,
        )
        return url
    finally:
        # Clean up temp file
        if tmp_path.exists():
            tmp_path.unlink()


def upload_temp_file_to_hf(
    temp_path: str | Path,
    filename: str,
    repo_id: str,
    path_in_repo: str | None = None,
    repo_type: str = "dataset",
    private: bool = False,
    commit_message: str | None = None,
    cleanup: bool = True,
) -> str:
    """
    Upload a temporary file to Hugging Face Hub and optionally clean it up.

    Args:
        temp_path: Path to the temporary file
        filename: Name for the file in the repo
        repo_id: Repository ID (e.g., "username/repo-name")
        path_in_repo: Path within the repo (defaults to filename)
        repo_type: Type of repo ("dataset", "model", or "space")
        private: Whether to create a private repo
        commit_message: Commit message for the upload
        cleanup: Whether to delete the temp file after upload

    Returns:
        URL to the uploaded file

    """
    temp_path = Path(temp_path)

    try:
        url = upload_file_to_hf(
            file_path=temp_path,
            repo_id=repo_id,
            path_in_repo=path_in_repo or filename,
            repo_type=repo_type,
            private=private,
            commit_message=commit_message,
        )
        return url
    finally:
        if cleanup and temp_path.exists():
            temp_path.unlink()


def hf_download(
    url: str, local_path: str | Path | None = None, token: str | None = None
) -> str:
    """
    Download a file from Hugging Face Hub using URL.

    Args:
        url: Hugging Face file URL (e.g., "https://huggingface.co/datasets/repo/raw/main/file.txt")
        local_path: Local path to save the file (if None, creates temp file)
        token: HF token for private repos (if None, uses get_hf_token())

    Returns:
        Path to the downloaded file

    """
    _ensure_hf_available()

    # Parse URL to extract repo_id and filename
    # URL format: https://huggingface.co/datasets/repo_id/raw/main/filename
    # or: https://huggingface.co/repo_id/raw/main/filename
    parts = url.split("/")

    # Determine if it's a dataset or model repo
    if "datasets" in parts:
        repo_type = "dataset"
        repo_id_start = parts.index("datasets") + 1
    else:
        repo_type = "model"
        # Find repo_id by looking for "raw" and going back 2 positions
        raw_idx = parts.index("raw")
        repo_id_start = raw_idx - 2

    # Find the end of repo_id (before "raw")
    repo_id_end = parts.index("raw")
    repo_id = "/".join(parts[repo_id_start:repo_id_end])

    # Get filename (everything after "main/")
    main_idx = parts.index("main")
    filename = "/".join(parts[main_idx + 1 :])

    if token is None:
        token = get_hf_token()

    # Create local directory if path is provided
    if local_path is not None:
        local_path = Path(local_path)
        local_dir = local_path.parent
        local_dir.mkdir(parents=True, exist_ok=True)
        local_file = local_path.name
    else:
        # Use temp directory
        temp_dir = tempfile.mkdtemp()
        local_dir = Path(temp_dir)
        local_file = Path(filename).name

    # Download the file
    downloaded_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        token=token,
        repo_type=repo_type,
    )

    # If user specified a custom filename, rename it
    if local_path is not None and local_path.name != Path(downloaded_path).name:
        final_path = local_dir / local_file
        Path(downloaded_path).rename(final_path)
        return str(final_path)

    return downloaded_path
