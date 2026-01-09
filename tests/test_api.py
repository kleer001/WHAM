"""
Unit tests for WHAM API.

Run with: pytest tests/test_api.py -v
"""

import os
import pytest
from unittest.mock import patch, MagicMock

# Set environment to skip model loading during tests
os.environ["WHAM_SKIP_MODEL_LOAD"] = "1"

from fastapi.testclient import TestClient


@pytest.fixture
def client():
    """Create test client."""
    from api.server import app
    return TestClient(app)


class TestHealthEndpoints:
    """Tests for health check endpoints."""

    def test_health_check(self, client):
        """Test /health endpoint returns valid response."""
        response = client.get("/health")
        assert response.status_code == 200

        data = response.json()
        assert "status" in data
        assert "version" in data
        assert "gpu_available" in data
        assert "uptime_seconds" in data

    def test_system_info(self, client):
        """Test /info endpoint returns system information."""
        response = client.get("/info")
        assert response.status_code == 200

        data = response.json()
        assert "python_version" in data
        assert "pytorch_version" in data
        assert "cuda_available" in data


class TestInferenceEndpoints:
    """Tests for inference endpoints."""

    def test_infer_no_file(self, client):
        """Test /infer without file returns error."""
        response = client.post("/infer")
        assert response.status_code == 422  # Validation error

    def test_infer_invalid_file_type(self, client):
        """Test /infer with invalid file type."""
        response = client.post(
            "/infer",
            files={"video": ("test.txt", b"not a video", "text/plain")},
        )
        assert response.status_code == 400
        assert "Invalid file type" in response.json()["message"]

    def test_infer_valid_request_structure(self, client):
        """Test /infer accepts valid file structure."""
        # Create a minimal valid request (will fail on processing but validates structure)
        fake_video = b"\x00" * 1000  # Minimal bytes

        with patch("api.server.WHAM_MODEL", MagicMock()):
            response = client.post(
                "/infer",
                files={"video": ("test.mp4", fake_video, "video/mp4")},
                params={"run_global": True, "visualize": False},
            )
            # Should return 200 with job_id (processing happens in background)
            assert response.status_code == 200
            assert "job_id" in response.json()


class TestJobEndpoints:
    """Tests for job management endpoints."""

    def test_get_nonexistent_job(self, client):
        """Test getting a job that doesn't exist."""
        response = client.get("/jobs/nonexistent-job-id")
        assert response.status_code == 404

    def test_list_jobs(self, client):
        """Test listing jobs."""
        response = client.get("/jobs")
        assert response.status_code == 200

        data = response.json()
        assert "total" in data
        assert "jobs" in data
        assert isinstance(data["jobs"], list)

    def test_list_jobs_with_filter(self, client):
        """Test listing jobs with status filter."""
        response = client.get("/jobs", params={"status": "pending"})
        assert response.status_code == 200

    def test_cancel_nonexistent_job(self, client):
        """Test cancelling a job that doesn't exist."""
        response = client.delete("/jobs/nonexistent-job-id")
        assert response.status_code == 404


class TestModels:
    """Tests for Pydantic models."""

    def test_inference_request_validation(self):
        """Test InferenceRequest model validation."""
        from api.models import InferenceRequest

        # Valid request
        req = InferenceRequest(run_global=True, visualize=False)
        assert req.run_global is True

        # Invalid URL
        with pytest.raises(ValueError):
            InferenceRequest(video_url="not-a-url")

    def test_job_status_enum(self):
        """Test JobStatus enum values."""
        from api.models import JobStatus

        assert JobStatus.PENDING == "pending"
        assert JobStatus.PROCESSING == "processing"
        assert JobStatus.COMPLETED == "completed"
        assert JobStatus.FAILED == "failed"

    def test_output_format_enum(self):
        """Test OutputFormat enum values."""
        from api.models import OutputFormat

        assert OutputFormat.JSON == "json"
        assert OutputFormat.NPZ == "npz"
        assert OutputFormat.PKL == "pkl"


class TestErrorHandling:
    """Tests for error handling."""

    def test_invalid_endpoint(self, client):
        """Test 404 for invalid endpoint."""
        response = client.get("/nonexistent")
        assert response.status_code == 404

    def test_method_not_allowed(self, client):
        """Test 405 for wrong HTTP method."""
        response = client.put("/health")
        assert response.status_code == 405


# Integration tests (require GPU and model)
@pytest.mark.skipif(
    os.environ.get("WHAM_SKIP_MODEL_LOAD") == "1",
    reason="Skipping integration tests (model not loaded)"
)
class TestIntegration:
    """Integration tests requiring full model."""

    def test_full_inference_pipeline(self, client):
        """Test complete inference pipeline with real video."""
        # This would require a test video file
        pass
