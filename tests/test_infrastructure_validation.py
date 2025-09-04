"""Validation tests to ensure the testing infrastructure is working correctly."""

import pytest
import numpy as np
from pathlib import Path


class TestInfrastructureValidation:
    """Test class to validate that the testing infrastructure is properly set up."""
    
    @pytest.mark.unit
    def test_basic_assertion(self):
        """Test that basic assertions work."""
        assert True
        assert 1 == 1
        assert "hello" == "hello"
    
    @pytest.mark.unit
    def test_numpy_import_and_operations(self):
        """Test that numpy is available and working."""
        arr = np.array([1, 2, 3, 4, 5])
        assert arr.sum() == 15
        assert arr.mean() == 3.0
        assert arr.shape == (5,)
    
    @pytest.mark.unit
    def test_fixtures_available(self, temp_dir, sample_image, sample_camera_matrix):
        """Test that common fixtures from conftest.py are working."""
        # Test temp_dir fixture
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        
        # Test sample_image fixture
        assert isinstance(sample_image, np.ndarray)
        assert sample_image.shape == (100, 100, 3)
        assert sample_image.dtype == np.uint8
        
        # Test sample_camera_matrix fixture
        assert isinstance(sample_camera_matrix, np.ndarray)
        assert sample_camera_matrix.shape == (3, 3)
        expected_camera = np.array([
            [500.0, 0.0, 320.0],
            [0.0, 500.0, 240.0],
            [0.0, 0.0, 1.0]
        ])
        np.testing.assert_array_equal(sample_camera_matrix, expected_camera)
    
    @pytest.mark.unit
    def test_mock_functionality(self, mocker):
        """Test that pytest-mock is working correctly."""
        # Create a mock
        mock_function = mocker.Mock(return_value=42)
        
        # Test the mock
        result = mock_function("test_argument")
        assert result == 42
        mock_function.assert_called_once_with("test_argument")
    
    @pytest.mark.integration
    def test_file_operations(self, temp_dir):
        """Test file operations using temporary directory."""
        test_file = temp_dir / "test_file.txt"
        test_content = "This is a test file for validation."
        
        # Write to file
        test_file.write_text(test_content)
        
        # Read from file
        read_content = test_file.read_text()
        assert read_content == test_content
        
        # Check file exists
        assert test_file.exists()
        assert test_file.is_file()
    
    @pytest.mark.unit
    def test_parameterized_test(self, sample_values):
        """Test parameterized testing capability."""
        assert isinstance(sample_values, (int, str, float))
    
    @pytest.fixture(params=[1, "hello", 3.14])
    def sample_values(self, request):
        """Fixture to provide sample values for parameterized testing."""
        return request.param
    
    @pytest.mark.slow
    def test_slow_operation(self):
        """Test marked as slow - can be skipped in fast test runs."""
        # Simulate a slow operation
        result = sum(range(10000))
        assert result == 49995000
    
    def test_exception_handling(self):
        """Test that exception handling works correctly."""
        with pytest.raises(ZeroDivisionError):
            1 / 0
        
        with pytest.raises(ValueError, match="invalid literal"):
            int("not_a_number")
    
    @pytest.mark.unit
    def test_bop_toolkit_imports(self):
        """Test that bop_toolkit modules can be imported."""
        try:
            # Test core bop_toolkit imports
            from bop_toolkit_lib import inout
            from bop_toolkit_lib import misc
            from bop_toolkit_lib import pose_error
            
            # If we get here, imports worked
            assert True
        except ImportError as e:
            # If imports fail, we expect this in the testing environment
            # since dependencies might not be installed yet
            pytest.skip(f"BOP toolkit imports not available: {e}")
    
    @pytest.mark.integration
    def test_project_structure(self):
        """Test that the expected project structure exists."""
        project_root = Path(__file__).parent.parent
        
        # Check key directories exist
        assert (project_root / "src").exists()
        assert (project_root / "bop_toolkit").exists()
        assert (project_root / "tests").exists()
        assert (project_root / "tests" / "unit").exists()
        assert (project_root / "tests" / "integration").exists()
        
        # Check key files exist
        assert (project_root / "pyproject.toml").exists()
        assert (project_root / "README.md").exists()
        
    def test_coverage_tracking(self):
        """Test that code coverage tracking is working."""
        def sample_function(x, y):
            """Sample function for coverage testing."""
            if x > y:
                return x + y
            else:
                return x * y
        
        # Test both branches
        result1 = sample_function(5, 3)  # x > y branch
        result2 = sample_function(2, 4)  # x <= y branch
        
        assert result1 == 8
        assert result2 == 8