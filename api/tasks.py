"""
Celery tasks for async video processing.

This module provides Celery-based task queue for processing videos
in the background, allowing the API to handle multiple requests.

Usage:
    # Start worker
    celery -A api.tasks worker --loglevel=info

    # Start with GPU
    CUDA_VISIBLE_DEVICES=0 celery -A api.tasks worker --loglevel=info --concurrency=1
"""

import os
import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

from celery import Celery, states
from celery.exceptions import Ignore

# Redis configuration
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")

# Create Celery app
celery_app = Celery(
    "wham_tasks",
    broker=REDIS_URL,
    backend=REDIS_URL,
)

# Celery configuration
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=3600,  # 1 hour max
    task_soft_time_limit=3300,  # 55 min soft limit
    worker_prefetch_multiplier=1,  # Process one task at a time (GPU constraint)
    task_acks_late=True,
    task_reject_on_worker_lost=True,
)

# Global model reference (loaded once per worker)
_wham_model = None


def get_wham_model():
    """Get or initialize WHAM model (singleton per worker)."""
    global _wham_model

    if _wham_model is None:
        # Add parent to path
        sys.path.insert(0, str(Path(__file__).parent.parent))

        from wham_api import WHAM_API
        _wham_model = WHAM_API()

    return _wham_model


@celery_app.task(bind=True, name="wham.process_video")
def process_video_task(
    self,
    video_path: str,
    output_dir: str,
    run_global: bool = True,
    visualize: bool = False,
    run_smplify: bool = False,
) -> Dict[str, Any]:
    """
    Process a video file with WHAM.

    Args:
        video_path: Path to input video file
        output_dir: Directory for output files
        run_global: Estimate world coordinates
        visualize: Generate visualization
        run_smplify: Run SMPLify refinement

    Returns:
        Dictionary with processing results and metadata
    """
    import cv2

    try:
        # Update state: started
        self.update_state(
            state="PROCESSING",
            meta={
                "stage": "initializing",
                "progress": 0,
                "started_at": datetime.utcnow().isoformat(),
            }
        )

        # Validate input
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")

        os.makedirs(output_dir, exist_ok=True)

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

        # Update state: loading model
        self.update_state(
            state="PROCESSING",
            meta={
                "stage": "loading_model",
                "progress": 10,
                "video_info": video_info,
            }
        )

        # Get model
        model = get_wham_model()

        # Update state: preprocessing
        self.update_state(
            state="PROCESSING",
            meta={
                "stage": "preprocessing",
                "progress": 20,
                "video_info": video_info,
            }
        )

        # Run inference
        results, tracking_results, slam_results = model(
            video_path,
            output_dir=output_dir,
            run_global=run_global,
            visualize=visualize,
        )

        # Update state: postprocessing
        self.update_state(
            state="PROCESSING",
            meta={
                "stage": "postprocessing",
                "progress": 90,
                "video_info": video_info,
            }
        )

        # Convert results to serializable format
        processed_results = {}
        for person_id, person_data in results.items():
            processed_results[str(person_id)] = {
                "person_id": int(person_id),
                "frame_ids": person_data.get("frame_id", []).tolist()
                    if hasattr(person_data.get("frame_id", []), "tolist")
                    else person_data.get("frame_id", []),
                "betas": person_data["betas"].tolist()
                    if hasattr(person_data["betas"], "tolist")
                    else person_data["betas"],
            }

            # Add pose data if available
            for key in ["poses_body", "poses_root_cam", "poses_root_world", "trans_world"]:
                if key in person_data:
                    data = person_data[key]
                    processed_results[str(person_id)][key] = (
                        data.tolist() if hasattr(data, "tolist") else data
                    )

        # Save results to JSON
        result_file = Path(output_dir) / "results.json"
        final_result = {
            "video_info": video_info,
            "num_persons": len(processed_results),
            "persons": list(processed_results.values()),
            "output_dir": output_dir,
            "completed_at": datetime.utcnow().isoformat(),
        }

        with open(result_file, "w") as f:
            json.dump(final_result, f, indent=2)

        return final_result

    except Exception as e:
        # Update state with error
        self.update_state(
            state=states.FAILURE,
            meta={
                "error": str(e),
                "error_type": type(e).__name__,
            }
        )
        raise


@celery_app.task(bind=True, name="wham.batch_process")
def batch_process_task(
    self,
    video_paths: list,
    output_base_dir: str,
    **kwargs,
) -> Dict[str, Any]:
    """
    Process multiple videos in sequence.

    Args:
        video_paths: List of video file paths
        output_base_dir: Base directory for outputs
        **kwargs: Additional arguments passed to process_video_task

    Returns:
        Dictionary with results for each video
    """
    results = {}
    total = len(video_paths)

    for i, video_path in enumerate(video_paths):
        video_name = Path(video_path).stem
        output_dir = os.path.join(output_base_dir, video_name)

        self.update_state(
            state="PROCESSING",
            meta={
                "current_video": video_name,
                "progress": (i / total) * 100,
                "completed": i,
                "total": total,
            }
        )

        try:
            result = process_video_task.apply(
                args=[video_path, output_dir],
                kwargs=kwargs,
            ).get()
            results[video_name] = {"status": "success", "result": result}
        except Exception as e:
            results[video_name] = {"status": "failed", "error": str(e)}

    return {
        "total_videos": total,
        "successful": sum(1 for r in results.values() if r["status"] == "success"),
        "failed": sum(1 for r in results.values() if r["status"] == "failed"),
        "results": results,
    }


@celery_app.task(name="wham.health_check")
def health_check_task() -> Dict[str, Any]:
    """Health check task to verify worker is operational."""
    import torch

    return {
        "status": "healthy",
        "cuda_available": torch.cuda.is_available(),
        "model_loaded": _wham_model is not None,
        "timestamp": datetime.utcnow().isoformat(),
    }


# Task routing (optional, for multi-queue setups)
celery_app.conf.task_routes = {
    "wham.process_video": {"queue": "gpu"},
    "wham.batch_process": {"queue": "gpu"},
    "wham.health_check": {"queue": "default"},
}
