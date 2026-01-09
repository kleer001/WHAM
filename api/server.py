"""
WHAM FastAPI REST API Server

Provides endpoints for:
- Video upload and inference
- Async job management
- Health checks and system info
"""

import os
import sys
import uuid
import time
import asyncio
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
from contextlib import asynccontextmanager

import aiofiles
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from .models import (
    JobStatus, JobCreate, JobResponse, JobProgress,
    InferenceRequest, InferenceResult, PersonResult,
    HealthResponse, ErrorResponse, VideoInfo, SystemInfo,
    OutputFormat
)

# Global state
START_TIME = time.time()
JOBS: Dict[str, Dict[str, Any]] = {}
WHAM_MODEL = None
DPVO_AVAILABLE = False

# Configuration from environment
OUTPUT_DIR = os.environ.get("WHAM_OUTPUT_DIR", "output")
UPLOAD_DIR = os.environ.get("WHAM_UPLOAD_DIR", "uploads")
MAX_VIDEO_SIZE_MB = int(os.environ.get("WHAM_MAX_VIDEO_SIZE_MB", "500"))
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def load_wham_model():
    """Lazily load WHAM model."""
    global WHAM_MODEL, DPVO_AVAILABLE

    if os.environ.get("WHAM_SKIP_MODEL_LOAD"):
        return None

    try:
        # Add parent directory to path for imports
        sys.path.insert(0, str(Path(__file__).parent.parent))

        from wham_api import WHAM_API
        WHAM_MODEL = WHAM_API()

        # Check if DPVO is available
        try:
            from lib.models.preproc.slam import SLAMModel
            DPVO_AVAILABLE = True
        except ImportError:
            DPVO_AVAILABLE = False

        return WHAM_MODEL
    except Exception as e:
        print(f"Warning: Failed to load WHAM model: {e}")
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    # Load model in background to not block startup
    load_wham_model()

    yield

    # Shutdown - cleanup temp files
    # Note: In production, you might want to keep results longer


app = FastAPI(
    title="WHAM API",
    description="REST API for World-grounded Human Motion Estimation",
    version="1.0.0",
    lifespan=lifespan,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    }
)

# CORS middleware for web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Health & Info Endpoints
# =============================================================================

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health status."""
    import torch

    cuda_available = torch.cuda.is_available()
    cuda_version = torch.version.cuda if cuda_available else None

    models_loaded = {
        "wham": WHAM_MODEL is not None,
        "dpvo": DPVO_AVAILABLE,
    }

    return HealthResponse(
        status="healthy" if WHAM_MODEL else "degraded",
        version="1.0.0",
        gpu_available=cuda_available,
        cuda_version=cuda_version,
        models_loaded=models_loaded,
        uptime_seconds=time.time() - START_TIME,
    )


@app.get("/info", response_model=SystemInfo, tags=["Health"])
async def system_info():
    """Get detailed system information."""
    import torch

    cuda_available = torch.cuda.is_available()
    gpu_name = None
    gpu_memory = None

    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)

    checkpoint = "none"
    if WHAM_MODEL is not None:
        checkpoint = "wham_vit_bedlam_w_3dpw"  # Default checkpoint

    return SystemInfo(
        python_version=sys.version.split()[0],
        pytorch_version=torch.__version__,
        cuda_available=cuda_available,
        cuda_version=torch.version.cuda if cuda_available else None,
        gpu_name=gpu_name,
        gpu_memory_gb=round(gpu_memory, 2) if gpu_memory else None,
        dpvo_available=DPVO_AVAILABLE,
        checkpoint_loaded=checkpoint,
    )


# =============================================================================
# Inference Endpoints
# =============================================================================

@app.post("/infer", response_model=JobCreate, tags=["Inference"])
async def create_inference_job(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(..., description="Video file to process"),
    run_global: bool = Query(True, description="Estimate world coordinates"),
    visualize: bool = Query(False, description="Generate visualization"),
    run_smplify: bool = Query(False, description="Run SMPLify refinement"),
    output_format: OutputFormat = Query(OutputFormat.JSON),
):
    """
    Upload a video and start inference job.

    Returns a job ID that can be used to check status and retrieve results.
    """
    # Validate file extension
    ext = Path(video.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    # Check file size
    video.file.seek(0, 2)
    size = video.file.tell()
    video.file.seek(0)

    if size > MAX_VIDEO_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {MAX_VIDEO_SIZE_MB}MB"
        )

    # Generate job ID and save video
    job_id = str(uuid.uuid4())
    job_dir = Path(UPLOAD_DIR) / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    video_path = job_dir / f"input{ext}"

    async with aiofiles.open(video_path, 'wb') as f:
        content = await video.read()
        await f.write(content)

    # Create job record
    now = datetime.utcnow()
    JOBS[job_id] = {
        "job_id": job_id,
        "status": JobStatus.PENDING,
        "created_at": now,
        "started_at": None,
        "completed_at": None,
        "video_path": str(video_path),
        "output_dir": str(Path(OUTPUT_DIR) / job_id),
        "settings": {
            "run_global": run_global,
            "visualize": visualize,
            "run_smplify": run_smplify,
            "output_format": output_format,
        },
        "progress": None,
        "result": None,
        "error": None,
    }

    # Start background processing
    background_tasks.add_task(process_video, job_id)

    return JobCreate(
        job_id=job_id,
        status=JobStatus.PENDING,
        message="Job created successfully. Use /jobs/{job_id} to check status.",
        created_at=now,
    )


@app.get("/jobs/{job_id}", response_model=JobResponse, tags=["Jobs"])
async def get_job_status(job_id: str):
    """Get the status and results of a job."""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")

    job = JOBS[job_id]

    return JobResponse(
        job_id=job["job_id"],
        status=job["status"],
        progress=job["progress"],
        created_at=job["created_at"],
        started_at=job["started_at"],
        completed_at=job["completed_at"],
        error=job["error"],
        result=job["result"],
        result_url=f"/jobs/{job_id}/download" if job["result"] else None,
    )


@app.get("/jobs/{job_id}/download", tags=["Jobs"])
async def download_results(job_id: str, format: OutputFormat = Query(OutputFormat.JSON)):
    """Download job results in specified format."""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")

    job = JOBS[job_id]

    if job["status"] != JobStatus.COMPLETED:
        raise HTTPException(status_code=400, detail="Job not completed")

    output_dir = Path(job["output_dir"])

    if format == OutputFormat.JSON:
        result_file = output_dir / "results.json"
        if result_file.exists():
            return FileResponse(result_file, media_type="application/json")
    elif format == OutputFormat.PKL:
        result_file = output_dir / "wham_results.pth"
        if result_file.exists():
            return FileResponse(result_file, media_type="application/octet-stream")

    raise HTTPException(status_code=404, detail="Result file not found")


@app.delete("/jobs/{job_id}", tags=["Jobs"])
async def cancel_job(job_id: str):
    """Cancel a pending or running job."""
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")

    job = JOBS[job_id]

    if job["status"] in [JobStatus.COMPLETED, JobStatus.FAILED]:
        raise HTTPException(status_code=400, detail="Job already finished")

    job["status"] = JobStatus.CANCELLED
    job["completed_at"] = datetime.utcnow()

    return {"message": "Job cancelled", "job_id": job_id}


@app.get("/jobs", tags=["Jobs"])
async def list_jobs(
    status: Optional[JobStatus] = Query(None),
    limit: int = Query(50, ge=1, le=100),
):
    """List all jobs, optionally filtered by status."""
    jobs = list(JOBS.values())

    if status:
        jobs = [j for j in jobs if j["status"] == status]

    # Sort by creation time, newest first
    jobs.sort(key=lambda x: x["created_at"], reverse=True)

    return {
        "total": len(jobs),
        "jobs": [
            {
                "job_id": j["job_id"],
                "status": j["status"],
                "created_at": j["created_at"],
            }
            for j in jobs[:limit]
        ]
    }


# =============================================================================
# Synchronous Inference (for short videos)
# =============================================================================

@app.post("/infer/sync", response_model=InferenceResult, tags=["Inference"])
async def sync_inference(
    video: UploadFile = File(...),
    run_global: bool = Query(True),
    visualize: bool = Query(False),
):
    """
    Synchronous inference for short videos.

    WARNING: This endpoint blocks until processing completes.
    Use /infer for longer videos.
    """
    if WHAM_MODEL is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Save video temporarily
    ext = Path(video.filename).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        content = await video.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Run inference
        output_dir = tempfile.mkdtemp()
        results, tracking_results, slam_results = WHAM_MODEL(
            tmp_path,
            output_dir=output_dir,
            run_global=run_global,
            visualize=visualize,
        )

        # Convert results to response model
        return convert_results_to_response(results, tracking_results, tmp_path)

    finally:
        # Cleanup
        os.unlink(tmp_path)


# =============================================================================
# Background Processing
# =============================================================================

async def process_video(job_id: str):
    """Background task to process video."""
    job = JOBS.get(job_id)
    if not job:
        return

    job["status"] = JobStatus.PROCESSING
    job["started_at"] = datetime.utcnow()
    job["progress"] = JobProgress(stage="initializing", progress=0)

    try:
        if WHAM_MODEL is None:
            raise RuntimeError("WHAM model not loaded")

        video_path = job["video_path"]
        output_dir = job["output_dir"]
        settings = job["settings"]

        os.makedirs(output_dir, exist_ok=True)

        # Update progress
        job["progress"] = JobProgress(stage="preprocessing", progress=10)

        # Run inference
        results, tracking_results, slam_results = WHAM_MODEL(
            video_path,
            output_dir=output_dir,
            run_global=settings["run_global"],
            visualize=settings["visualize"],
        )

        job["progress"] = JobProgress(stage="finalizing", progress=90)

        # Convert and store results
        job["result"] = convert_results_to_response(
            results, tracking_results, video_path
        )

        # Save JSON results
        import json
        result_file = Path(output_dir) / "results.json"
        with open(result_file, 'w') as f:
            json.dump(job["result"].model_dump(), f, default=str)

        job["status"] = JobStatus.COMPLETED
        job["progress"] = JobProgress(stage="completed", progress=100)

    except Exception as e:
        job["status"] = JobStatus.FAILED
        job["error"] = str(e)

    finally:
        job["completed_at"] = datetime.utcnow()


def convert_results_to_response(
    results: Dict,
    tracking_results: Dict,
    video_path: str,
) -> InferenceResult:
    """Convert WHAM results to API response model."""
    import cv2

    # Get video info
    cap = cv2.VideoCapture(video_path)
    video_info = {
        "filename": Path(video_path).name,
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "num_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()

    # Convert per-person results
    persons = []
    for person_id, person_data in results.items():
        frame_ids = person_data.get("frame_id", [])
        if hasattr(frame_ids, "tolist"):
            frame_ids = frame_ids.tolist()

        person_result = PersonResult(
            person_id=int(person_id),
            frame_ids=frame_ids,
            num_frames=len(frame_ids),
            betas=person_data["betas"].tolist() if hasattr(person_data["betas"], "tolist") else person_data["betas"],
        )

        # Add optional fields if present
        if "poses_body" in person_data:
            person_result.poses_body = person_data["poses_body"].tolist()
        if "poses_root_cam" in person_data:
            person_result.poses_root_cam = person_data["poses_root_cam"].tolist()
        if "poses_root_world" in person_data:
            person_result.poses_root_world = person_data["poses_root_world"].tolist()
        if "trans_world" in person_data:
            person_result.trans_world = person_data["trans_world"].tolist()

        persons.append(person_result)

    return InferenceResult(
        video_info=video_info,
        num_persons=len(persons),
        persons=persons,
    )


# =============================================================================
# Error Handlers
# =============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=type(exc).__name__,
            message=exc.detail,
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="InternalError",
            message="An unexpected error occurred",
            detail={"exception": str(exc)} if os.environ.get("DEBUG") else None,
        ).model_dump(),
    )


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
