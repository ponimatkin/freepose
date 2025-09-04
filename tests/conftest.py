"""Shared pytest fixtures for the BOP Toolkit project."""

import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock
import pytest
import numpy as np


@pytest.fixture
def temp_dir():
    """Create a temporary directory that gets cleaned up after the test."""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def sample_image():
    """Create a sample RGB image array for testing."""
    return np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)


@pytest.fixture
def sample_depth_image():
    """Create a sample depth image array for testing."""
    return np.random.randint(0, 1000, (100, 100), dtype=np.uint16)


@pytest.fixture
def sample_camera_matrix():
    """Create a sample 3x3 camera intrinsic matrix."""
    return np.array([
        [500.0, 0.0, 320.0],
        [0.0, 500.0, 240.0],
        [0.0, 0.0, 1.0]
    ])


@pytest.fixture
def sample_pose_matrix():
    """Create a sample 4x4 pose transformation matrix."""
    return np.array([
        [1.0, 0.0, 0.0, 100.0],
        [0.0, 1.0, 0.0, 200.0],
        [0.0, 0.0, 1.0, 300.0],
        [0.0, 0.0, 0.0, 1.0]
    ])


@pytest.fixture
def mock_bop_dataset_config():
    """Create a mock BOP dataset configuration."""
    return {
        "dataset_name": "test_dataset",
        "dataset_path": "/path/to/dataset",
        "models_path": "/path/to/models",
        "test_targets_filename": "test_targets_bop19.json",
        "scene_ids": [1, 2, 3],
        "obj_ids": [1, 2, 3, 4, 5]
    }


@pytest.fixture
def mock_renderer():
    """Create a mock renderer for testing visualization functions."""
    renderer = MagicMock()
    renderer.render_object.return_value = (
        np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8),  # RGB
        np.random.randint(0, 1000, (480, 640), dtype=np.uint16)    # Depth
    )
    return renderer


@pytest.fixture
def sample_bop_results():
    """Create sample BOP evaluation results structure."""
    return {
        "scene_id": 1,
        "im_id": 1,
        "obj_id": 1,
        "score": 0.95,
        "R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "t": [100, 200, 300],
        "time": 0.1
    }


@pytest.fixture
def sample_mesh_info():
    """Create sample 3D model/mesh information."""
    return {
        "obj_id": 1,
        "vertices": np.random.randn(1000, 3).astype(np.float32),
        "faces": np.random.randint(0, 1000, (500, 3)),
        "diameter": 150.0,
        "min_x": -75.0,
        "min_y": -75.0,
        "min_z": -75.0,
        "size_x": 150.0,
        "size_y": 150.0,
        "size_z": 150.0
    }


@pytest.fixture
def mock_file_system(tmp_path):
    """Create a temporary file system structure for testing file operations."""
    # Create directory structure
    (tmp_path / "models").mkdir()
    (tmp_path / "test").mkdir()
    (tmp_path / "train_pbr").mkdir()
    (tmp_path / "train_real").mkdir()
    
    # Create sample files
    (tmp_path / "models" / "models_info.json").write_text('{"1": {"diameter": 100.0}}')
    (tmp_path / "camera.json").write_text('{"1": {"cam_K": [[500, 0, 320], [0, 500, 240], [0, 0, 1]]}}')
    
    return tmp_path


@pytest.fixture
def disable_gpu_rendering(monkeypatch):
    """Disable GPU rendering for tests to avoid OpenGL issues in CI."""
    monkeypatch.setenv("PYOPENGL_PLATFORM", "osmesa")


@pytest.fixture
def sample_detection_results():
    """Create sample object detection results."""
    return [
        {
            "scene_id": 1,
            "im_id": 1,
            "obj_id": 1,
            "bbox": [100, 100, 200, 200],
            "score": 0.9
        },
        {
            "scene_id": 1,
            "im_id": 1,
            "obj_id": 2,
            "bbox": [150, 150, 250, 250],
            "score": 0.8
        }
    ]