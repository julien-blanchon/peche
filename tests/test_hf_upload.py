"""
Tests for HuggingFace and Fal utilities.
"""

import os
import tempfile
from pathlib import Path
import pytest
from unittest.mock import Mock, patch, ANY

from src.peche.utils.hf import (
    get_hf_token,
    upload_file_to_hf,
    upload_bytes_to_hf,
    upload_temp_file_to_hf,
    hf_download,
    _ensure_hf_available
)

from src.peche.utils.fal import (
    fal_upload,
    _ensure_fal_available
)


def test_ensure_hf_available_success():
    """Test that _ensure_hf_available doesn't raise when huggingface_hub is available."""
    # Should not raise since huggingface_hub is available in the test environment
    _ensure_hf_available()


def test_get_hf_token_missing():
    """Test that get_hf_token raises when HF_TOKEN is not set."""
    with patch.dict(os.environ, {}, clear=True), \
         patch('peche.utils.hf.load_dotenv'):
        with pytest.raises(ValueError, match="HF_TOKEN not found"):
            get_hf_token()


def test_get_hf_token_success():
    """Test that get_hf_token returns the token when set."""
    test_token = "hf_test_token_123"
    with patch.dict(os.environ, {"HF_TOKEN": test_token}):
        assert get_hf_token() == test_token


@patch('peche.utils.hf.HfApi')
@patch('peche.utils.hf.create_repo')
@patch('peche.utils.hf.get_hf_token')
def test_upload_file_to_hf(mock_get_token, mock_create_repo, mock_hf_api):
    """Test file upload to HuggingFace."""
    # Setup mocks
    mock_get_token.return_value = "test_token"
    mock_api_instance = Mock()
    mock_hf_api.return_value = mock_api_instance
    
    # Create a temporary test file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as tmp_file:
        tmp_file.write("test content")
        tmp_path = Path(tmp_file.name)
    
    try:
        # Test the upload
        result_url = upload_file_to_hf(
            file_path=tmp_path,
            repo_id="test/repo",
            path_in_repo="test.txt"
        )
        
        # Verify the result
        expected_url = "https://huggingface.co/datasets/test/repo/resolve/main/test.txt"
        assert result_url == expected_url
        
        # Verify mocks were called correctly
        mock_create_repo.assert_called_once()
        mock_api_instance.upload_file.assert_called_once()
        
    finally:
        # Clean up
        if tmp_path.exists():
            tmp_path.unlink()


@patch('peche.utils.hf.upload_file_to_hf')
def test_upload_bytes_to_hf(mock_upload_file):
    """Test bytes upload to HuggingFace."""
    mock_upload_file.return_value = "https://test.url/file.txt"
    
    test_data = b"test binary data"
    result_url = upload_bytes_to_hf(
        data=test_data,
        filename="test.bin",
        repo_id="test/repo"
    )
    
    assert result_url == "https://test.url/file.txt"
    mock_upload_file.assert_called_once()


@patch('peche.utils.hf.upload_file_to_hf')
def test_upload_temp_file_to_hf(mock_upload_file):
    """Test temporary file upload to HuggingFace."""
    mock_upload_file.return_value = "https://test.url/file.txt"
    
    # Create a temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as tmp_file:
        tmp_file.write("test content")
        tmp_path = Path(tmp_file.name)
    
    try:
        result_url = upload_temp_file_to_hf(
            temp_path=tmp_path,
            filename="test.txt",
            repo_id="test/repo",
            cleanup=True
        )
        
        assert result_url == "https://test.url/file.txt"
        mock_upload_file.assert_called_once()
        
        # File should be cleaned up
        assert not tmp_path.exists()
        
    except Exception:
        # Clean up in case of error
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def test_upload_file_to_hf_file_not_found():
    """Test that upload_file_to_hf raises when file doesn't exist."""
    with pytest.raises(FileNotFoundError):
        upload_file_to_hf(
            file_path="/nonexistent/file.txt",
            repo_id="test/repo"
        )


# Tests for hf_download function
@patch('peche.utils.hf.hf_hub_download')
@patch('peche.utils.hf.get_hf_token')
def test_hf_download_dataset_url(mock_get_token, mock_hf_hub_download):
    """Test downloading from a dataset URL."""
    mock_get_token.return_value = "test_token"
    mock_hf_hub_download.return_value = "/tmp/downloaded_file.txt"
    
    url = "https://huggingface.co/datasets/blanchon/bbox_image/raw/main/bbox_visualization_black_smartphone_7.png"
    result_path = hf_download(url)
    
    assert result_path == "/tmp/downloaded_file.txt"
    mock_hf_hub_download.assert_called_once_with(
        repo_id="blanchon/bbox_image",
        filename="bbox_visualization_black_smartphone_7.png",
        local_dir=ANY,
        local_dir_use_symlinks=False,
        token="test_token",
        repo_type="dataset"
    )


@patch('peche.utils.hf.hf_hub_download')
@patch('peche.utils.hf.get_hf_token')
def test_hf_download_model_url(mock_get_token, mock_hf_hub_download):
    """Test downloading from a model URL."""
    mock_get_token.return_value = "test_token"
    mock_hf_hub_download.return_value = "/tmp/config.json"
    
    url = "https://huggingface.co/microsoft/DialoGPT-medium/raw/main/config.json"
    result_path = hf_download(url)
    
    assert result_path == "/tmp/config.json"
    mock_hf_hub_download.assert_called_once_with(
        repo_id="microsoft/DialoGPT-medium",
        filename="config.json",
        local_dir=ANY,
        local_dir_use_symlinks=False,
        token="test_token",
        repo_type="model"
    )


@patch('peche.utils.hf.hf_hub_download')
def test_hf_download_with_custom_path_and_token(mock_hf_hub_download):
    """Test downloading with custom local path and token."""
    mock_hf_hub_download.return_value = "/custom/dir/file.txt"
    
    url = "https://huggingface.co/test/repo/raw/main/file.txt"
    custom_path = "/custom/path/my_file.txt"
    custom_token = "custom_token"
    
    with patch('peche.utils.hf.Path.mkdir'), \
         patch('peche.utils.hf.Path.rename') as mock_rename:
        
        result_path = hf_download(url, local_path=custom_path, token=custom_token)
        
        mock_hf_hub_download.assert_called_once_with(
            repo_id="test/repo",
            filename="file.txt",
            local_dir="/custom/path",
            local_dir_use_symlinks=False,
            token=custom_token,
            repo_type="model"
        )


@patch('peche.utils.hf.hf_hub_download')
@patch('peche.utils.hf.get_hf_token')
def test_hf_download_nested_filename(mock_get_token, mock_hf_hub_download):
    """Test downloading file with nested path in filename."""
    mock_get_token.return_value = "test_token"
    mock_hf_hub_download.return_value = "/tmp/nested/file.txt"
    
    url = "https://huggingface.co/test/repo/raw/main/data/nested/file.txt"
    result_path = hf_download(url)
    
    assert result_path == "/tmp/nested/file.txt"
    mock_hf_hub_download.assert_called_once_with(
        repo_id="test/repo",
        filename="data/nested/file.txt",
        local_dir=ANY,
        local_dir_use_symlinks=False,
        token="test_token",
        repo_type="model"
    )


# Tests for fal_upload function
def test_ensure_fal_available_success():
    """Test that _ensure_fal_available doesn't raise when fal_client is available."""
    # Should not raise since fal_client is available in the test environment
    _ensure_fal_available()


@patch('peche.utils.fal.fal_client')
def test_fal_upload_success(mock_fal_client):
    """Test successful file upload to fal.ai."""
    mock_fal_client.upload_file.return_value = "https://fal.ai/files/test_file_url"
    
    # Create a temporary test file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as tmp_file:
        tmp_file.write("test content")
        tmp_path = Path(tmp_file.name)
    
    try:
        result_url = fal_upload(tmp_path)
        
        assert result_url == "https://fal.ai/files/test_file_url"
        mock_fal_client.upload_file.assert_called_once_with(str(tmp_path))
        
    finally:
        # Clean up
        if tmp_path.exists():
            tmp_path.unlink()


def test_fal_upload_file_not_found():
    """Test that fal_upload raises when file doesn't exist."""
    with pytest.raises(FileNotFoundError):
        fal_upload("/nonexistent/file.txt")
