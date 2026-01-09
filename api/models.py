"""
Pydantic models for WHAM API request/response validation.
"""

from enum import Enum
from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field, field_validator
import os


class JobStatus(str, Enum):
    """Status of a processing job."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class OutputFormat(str, Enum):
    """Available output formats."""
    JSON = "json"
    NPZ = "npz"
    PKL = "pkl"


class InferenceRequest(BaseModel):
    """Request model for video inference."""

    video_url: Optional[str] = Field(
        default=None,
        description="URL to download video from (alternative to file upload)"
    )
    run_global: bool = Field(
        default=True,
        description="Estimate motion in global/world coordinates (requires DPVO)"
    )
    visualize: bool = Field(
        default=False,
        description="Generate visualization video"
    )
    run_smplify: bool = Field(
        default=False,
        description="Run temporal SMPLify refinement (slower but more accurate)"
    )
    output_format: OutputFormat = Field(
        default=OutputFormat.JSON,
        description="Output format for results"
    )
    focal_length: Optional[float] = Field(
        default=None,
        description="Camera focal length (if known)"
    )

    @field_validator('video_url')
    @classmethod
    def validate_url(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            if not v.startswith(('http://', 'https://')):
                raise ValueError('video_url must be a valid HTTP(S) URL')
        return v


class JobCreate(BaseModel):
    """Response model when creating a new job."""

    job_id: str = Field(description="Unique job identifier")
    status: JobStatus = Field(default=JobStatus.PENDING)
    message: str = Field(default="Job created successfully")
    created_at: datetime = Field(default_factory=datetime.utcnow)


class JobProgress(BaseModel):
    """Progress information for a job."""

    stage: str = Field(description="Current processing stage")
    progress: float = Field(ge=0, le=100, description="Progress percentage")
    eta_seconds: Optional[int] = Field(default=None, description="Estimated time remaining")


class PersonResult(BaseModel):
    """Results for a single tracked person."""

    person_id: int = Field(description="Tracking ID of the person")
    frame_ids: List[int] = Field(description="Frame IDs where person appears")
    num_frames: int = Field(description="Total number of frames")

    # SMPL parameters
    betas: List[List[float]] = Field(description="Body shape parameters (10 dims)")
    poses_body: Optional[List[List[float]]] = Field(
        default=None,
        description="Body pose parameters per frame (69 dims)"
    )
    poses_root_cam: Optional[List[List[float]]] = Field(
        default=None,
        description="Root pose in camera coordinates per frame"
    )
    poses_root_world: Optional[List[List[float]]] = Field(
        default=None,
        description="Root pose in world coordinates per frame"
    )
    trans_world: Optional[List[List[float]]] = Field(
        default=None,
        description="World translation per frame (3 dims)"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "person_id": 0,
                "frame_ids": [0, 1, 2, 3, 4],
                "num_frames": 5,
                "betas": [[0.1, -0.2, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            }
        }


class InferenceResult(BaseModel):
    """Complete inference results."""

    video_info: Dict[str, Any] = Field(description="Input video metadata")
    num_persons: int = Field(description="Number of tracked persons")
    persons: List[PersonResult] = Field(description="Results per person")
    camera_trajectory: Optional[List[List[float]]] = Field(
        default=None,
        description="Estimated camera trajectory (if run_global=True)"
    )
    visualization_url: Optional[str] = Field(
        default=None,
        description="URL to visualization video (if visualize=True)"
    )


class JobResponse(BaseModel):
    """Full job status response."""

    job_id: str = Field(description="Unique job identifier")
    status: JobStatus
    progress: Optional[JobProgress] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = Field(default=None, description="Error message if failed")
    result: Optional[InferenceResult] = Field(
        default=None,
        description="Results (only present when status=completed)"
    )
    result_url: Optional[str] = Field(
        default=None,
        description="URL to download full results"
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(default="healthy")
    version: str
    gpu_available: bool
    cuda_version: Optional[str] = None
    models_loaded: Dict[str, bool] = Field(
        default_factory=dict,
        description="Status of loaded models"
    )
    uptime_seconds: float


class ErrorResponse(BaseModel):
    """Error response model."""

    error: str = Field(description="Error type")
    message: str = Field(description="Human-readable error message")
    detail: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional error details"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "Invalid video format",
                "detail": {"supported_formats": ["mp4", "mov", "avi"]}
            }
        }


class VideoInfo(BaseModel):
    """Video file information."""

    filename: str
    size_bytes: int
    duration_seconds: Optional[float] = None
    fps: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    num_frames: Optional[int] = None
    format: Optional[str] = None


class SystemInfo(BaseModel):
    """System information response."""

    python_version: str
    pytorch_version: str
    cuda_available: bool
    cuda_version: Optional[str] = None
    gpu_name: Optional[str] = None
    gpu_memory_gb: Optional[float] = None
    dpvo_available: bool
    checkpoint_loaded: str
