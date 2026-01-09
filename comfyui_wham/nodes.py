"""
ComfyUI nodes for WHAM (World-grounded Human Motion Estimation).

These nodes enable 3D human pose estimation from video within ComfyUI workflows.
"""

import os
import sys
import json
import tempfile
import requests
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch

# Add parent directory for WHAM imports
WHAM_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(WHAM_ROOT))


# =============================================================================
# Helper Functions
# =============================================================================

def get_wham_checkpoints_dir() -> str:
    """Get WHAM checkpoints directory from environment or default."""
    return os.environ.get(
        "WHAM_CHECKPOINT_DIR",
        str(WHAM_ROOT / "checkpoints")
    )


def get_wham_body_models_dir() -> str:
    """Get SMPL body models directory."""
    return os.environ.get(
        "WHAM_BODY_MODELS_DIR",
        str(WHAM_ROOT / "dataset" / "body_models")
    )


def tensor_to_numpy(tensor):
    """Convert tensor to numpy array."""
    if isinstance(tensor, torch.Tensor):
        return tensor.cpu().numpy()
    return np.array(tensor)


def frames_to_video(frames: List[np.ndarray], fps: float, output_path: str):
    """Convert list of frames to video file."""
    import cv2

    if not frames:
        return None

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for frame in frames:
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8)
        if len(frame.shape) == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
        elif frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame)

    out.release()
    return output_path


# =============================================================================
# WHAM Model Loader Node
# =============================================================================

class WHAMLoader:
    """
    Load WHAM model for inference.

    This node initializes the WHAM model and associated components
    (detector, feature extractor, SLAM).
    """

    def __init__(self):
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    @classmethod
    def INPUT_TYPES(cls) -> Dict:
        checkpoints = ["wham_vit_w_3dpw", "wham_vit_bedlam_w_3dpw"]

        return {
            "required": {
                "checkpoint": (checkpoints, {
                    "default": "wham_vit_bedlam_w_3dpw"
                }),
                "device": (["cuda", "cpu"], {
                    "default": "cuda"
                }),
            },
            "optional": {
                "enable_slam": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Enable DPVO for world coordinates (requires DPVO)"
                }),
            }
        }

    RETURN_TYPES = ("WHAM_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "WHAM/Models"

    def load_model(
        self,
        checkpoint: str,
        device: str,
        enable_slam: bool = True,
    ) -> Tuple[Any]:
        """Load WHAM model with specified checkpoint."""

        try:
            from wham_api import WHAM_API

            # Set environment for checkpoint
            checkpoint_path = Path(get_wham_checkpoints_dir()) / f"{checkpoint}.pth.tar"

            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found: {checkpoint_path}\n"
                    f"Please download checkpoints using fetch_demo_data.sh"
                )

            # Initialize model
            self.model = WHAM_API()
            self.device = device

            model_info = {
                "model": self.model,
                "checkpoint": checkpoint,
                "device": device,
                "slam_enabled": enable_slam and self.model.slam is not None,
            }

            return (model_info,)

        except ImportError as e:
            raise ImportError(
                f"Failed to import WHAM. Ensure WHAM is properly installed: {e}"
            )


# =============================================================================
# WHAM Video Processor Node
# =============================================================================

class WHAMVideoProcessor:
    """
    Process a video file with WHAM to extract 3D human poses.

    Input: Video file path or ComfyUI video tensor
    Output: WHAM results with SMPL poses, shapes, and trajectories
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict:
        return {
            "required": {
                "model": ("WHAM_MODEL",),
                "video_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Path to input video file"
                }),
            },
            "optional": {
                "run_global": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Estimate world-space coordinates"
                }),
                "visualize": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Generate visualization"
                }),
                "output_dir": ("STRING", {
                    "default": "",
                    "tooltip": "Output directory (empty for temp)"
                }),
            }
        }

    RETURN_TYPES = ("WHAM_RESULTS", "DICT", "STRING")
    RETURN_NAMES = ("results", "video_info", "output_path")
    FUNCTION = "process_video"
    CATEGORY = "WHAM/Processing"

    def process_video(
        self,
        model: Dict,
        video_path: str,
        run_global: bool = True,
        visualize: bool = False,
        output_dir: str = "",
    ) -> Tuple[Dict, Dict, str]:
        """Process video and return WHAM results."""
        import cv2

        if not video_path or not os.path.exists(video_path):
            raise ValueError(f"Video file not found: {video_path}")

        # Setup output directory
        if not output_dir:
            output_dir = tempfile.mkdtemp(prefix="wham_")
        os.makedirs(output_dir, exist_ok=True)

        # Get video info
        cap = cv2.VideoCapture(video_path)
        video_info = {
            "path": video_path,
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "num_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
        cap.release()

        # Run WHAM
        wham_model = model["model"]
        results, tracking_results, slam_results = wham_model(
            video_path,
            output_dir=output_dir,
            run_global=run_global and model.get("slam_enabled", False),
            visualize=visualize,
        )

        # Package results
        wham_results = {
            "raw_results": results,
            "tracking_results": tracking_results,
            "slam_results": slam_results,
            "video_info": video_info,
            "output_dir": output_dir,
            "num_persons": len(results),
        }

        return (wham_results, video_info, output_dir)


# =============================================================================
# WHAM Frame-by-Frame Inference Node
# =============================================================================

class WHAMInference:
    """
    Run WHAM inference on a batch of frames.

    This node is for advanced use cases where you want to process
    frames that are already loaded in ComfyUI.

    Note: WHAM works best with full videos for temporal consistency.
    For best results, use WHAMVideoProcessor instead.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict:
        return {
            "required": {
                "model": ("WHAM_MODEL",),
                "images": ("IMAGE",),  # ComfyUI image batch [B, H, W, C]
                "fps": ("FLOAT", {
                    "default": 30.0,
                    "min": 1.0,
                    "max": 120.0,
                    "step": 0.1,
                }),
            },
            "optional": {
                "run_global": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("WHAM_RESULTS",)
    RETURN_NAMES = ("results",)
    FUNCTION = "run_inference"
    CATEGORY = "WHAM/Processing"

    def run_inference(
        self,
        model: Dict,
        images: torch.Tensor,
        fps: float = 30.0,
        run_global: bool = False,
    ) -> Tuple[Dict]:
        """
        Run WHAM on image batch.

        This creates a temporary video from frames and processes it.
        """
        import cv2

        # Convert ComfyUI tensor [B, H, W, C] to frames
        frames = []
        for i in range(images.shape[0]):
            frame = images[i].cpu().numpy()
            frame = (frame * 255).astype(np.uint8)
            frames.append(frame)

        # Create temporary video
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_video_path = tmp.name

        try:
            frames_to_video(frames, fps, tmp_video_path)

            # Process with WHAM
            output_dir = tempfile.mkdtemp(prefix="wham_")
            wham_model = model["model"]

            results, tracking_results, slam_results = wham_model(
                tmp_video_path,
                output_dir=output_dir,
                run_global=run_global and model.get("slam_enabled", False),
                visualize=False,
            )

            wham_results = {
                "raw_results": results,
                "tracking_results": tracking_results,
                "slam_results": slam_results,
                "num_persons": len(results),
                "num_frames": len(frames),
                "fps": fps,
            }

            return (wham_results,)

        finally:
            if os.path.exists(tmp_video_path):
                os.unlink(tmp_video_path)


# =============================================================================
# SMPL Mesh Renderer Node
# =============================================================================

class SMPLMeshRenderer:
    """
    Render SMPL mesh from WHAM results.

    Takes WHAM output and renders 3D meshes overlaid on the original video
    or as standalone visualizations.
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict:
        return {
            "required": {
                "wham_results": ("WHAM_RESULTS",),
                "render_mode": (["overlay", "mesh_only", "skeleton"], {
                    "default": "overlay"
                }),
            },
            "optional": {
                "video_path": ("STRING", {
                    "default": "",
                    "tooltip": "Original video for overlay mode"
                }),
                "person_id": ("INT", {
                    "default": -1,
                    "min": -1,
                    "max": 100,
                    "tooltip": "-1 for all persons"
                }),
                "camera_view": (["front", "side", "top", "original"], {
                    "default": "original"
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("rendered_frames", "output_video_path")
    FUNCTION = "render"
    CATEGORY = "WHAM/Visualization"

    def render(
        self,
        wham_results: Dict,
        render_mode: str = "overlay",
        video_path: str = "",
        person_id: int = -1,
        camera_view: str = "original",
    ) -> Tuple[torch.Tensor, str]:
        """Render SMPL mesh visualization."""

        # Check if visualization module is available
        try:
            from lib.vis.run_vis import run_vis_on_demo
            from configs.config import get_cfg_defaults
        except ImportError:
            raise ImportError(
                "Visualization requires PyTorch3D. "
                "Install with: pip install pytorch3d"
            )

        results = wham_results["raw_results"]
        output_dir = wham_results.get("output_dir", tempfile.mkdtemp())

        # Use original video if provided, else check results
        if not video_path:
            video_path = wham_results.get("video_info", {}).get("path", "")

        if not video_path or not os.path.exists(video_path):
            raise ValueError("Video path required for rendering")

        # Load config and run visualization
        cfg = get_cfg_defaults()
        cfg.merge_from_file(str(WHAM_ROOT / "configs" / "yamls" / "demo.yaml"))

        # Build SMPL model for visualization
        from lib.models import build_body_model
        smpl = build_body_model(cfg.DEVICE, 1)

        # Run visualization
        run_vis_on_demo(
            cfg,
            video_path,
            results,
            output_dir,
            smpl,
            vis_global=wham_results.get("slam_results") is not None,
        )

        # Find output video
        output_video = Path(output_dir) / f"{Path(video_path).stem}_output.mp4"

        # Load rendered frames as tensor
        import cv2
        frames = []
        if output_video.exists():
            cap = cv2.VideoCapture(str(output_video))
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            cap.release()

        if frames:
            # Convert to ComfyUI tensor [B, H, W, C] normalized to 0-1
            frames_tensor = torch.from_numpy(
                np.stack(frames).astype(np.float32) / 255.0
            )
        else:
            # Return empty tensor if rendering failed
            frames_tensor = torch.zeros((1, 64, 64, 3))

        return (frames_tensor, str(output_video))


# =============================================================================
# WHAM Results Exporter Node
# =============================================================================

class WHAMResultsExporter:
    """
    Export WHAM results to various formats.

    Supports JSON, NPZ, FBX (requires additional dependencies).
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict:
        return {
            "required": {
                "wham_results": ("WHAM_RESULTS",),
                "output_format": (["json", "npz", "pkl"], {
                    "default": "json"
                }),
                "output_path": ("STRING", {
                    "default": "wham_output",
                    "tooltip": "Output filename (without extension)"
                }),
            },
            "optional": {
                "include_vertices": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Include mesh vertices (large files)"
                }),
                "person_id": ("INT", {
                    "default": -1,
                    "min": -1,
                    "tooltip": "-1 exports all persons"
                }),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("exported_path",)
    FUNCTION = "export"
    CATEGORY = "WHAM/Export"
    OUTPUT_NODE = True

    def export(
        self,
        wham_results: Dict,
        output_format: str = "json",
        output_path: str = "wham_output",
        include_vertices: bool = False,
        person_id: int = -1,
    ) -> Tuple[str]:
        """Export results to specified format."""
        import joblib

        results = wham_results["raw_results"]

        # Filter by person_id if specified
        if person_id >= 0:
            if person_id in results:
                results = {person_id: results[person_id]}
            else:
                raise ValueError(f"Person ID {person_id} not found in results")

        # Prepare export data
        export_data = {
            "video_info": wham_results.get("video_info", {}),
            "num_persons": len(results),
            "persons": {},
        }

        for pid, pdata in results.items():
            person_export = {
                "frame_ids": tensor_to_numpy(pdata.get("frame_id", [])).tolist(),
                "betas": tensor_to_numpy(pdata["betas"]).tolist(),
            }

            # Add pose data
            for key in ["poses_body", "poses_root_cam", "poses_root_world", "trans_world"]:
                if key in pdata:
                    person_export[key] = tensor_to_numpy(pdata[key]).tolist()

            # Optionally include vertices
            if include_vertices and "verts_cam" in pdata:
                person_export["vertices"] = tensor_to_numpy(pdata["verts_cam"]).tolist()

            export_data["persons"][str(pid)] = person_export

        # Export based on format
        full_path = f"{output_path}.{output_format}"

        if output_format == "json":
            with open(full_path, "w") as f:
                json.dump(export_data, f, indent=2)

        elif output_format == "npz":
            # Convert lists back to arrays for npz
            npz_data = {}
            for pid, pdata in export_data["persons"].items():
                for key, value in pdata.items():
                    npz_data[f"person_{pid}_{key}"] = np.array(value)
            np.savez(full_path, **npz_data)

        elif output_format == "pkl":
            joblib.dump(export_data, full_path)

        return (full_path,)


# =============================================================================
# WHAM Remote API Node (for running WHAM on a separate server)
# =============================================================================

class WHAMRemoteInference:
    """
    Run WHAM inference via remote API.

    Use this when WHAM is running on a separate server
    (e.g., Docker container with GPU).
    """

    @classmethod
    def INPUT_TYPES(cls) -> Dict:
        return {
            "required": {
                "api_url": ("STRING", {
                    "default": "http://localhost:8000",
                    "tooltip": "WHAM API server URL"
                }),
                "video_path": ("STRING", {
                    "default": "",
                    "tooltip": "Path to video file"
                }),
            },
            "optional": {
                "run_global": ("BOOLEAN", {"default": True}),
                "visualize": ("BOOLEAN", {"default": False}),
                "timeout_seconds": ("INT", {
                    "default": 300,
                    "min": 30,
                    "max": 3600,
                }),
            }
        }

    RETURN_TYPES = ("WHAM_RESULTS", "STRING")
    RETURN_NAMES = ("results", "status")
    FUNCTION = "remote_inference"
    CATEGORY = "WHAM/Remote"

    def remote_inference(
        self,
        api_url: str,
        video_path: str,
        run_global: bool = True,
        visualize: bool = False,
        timeout_seconds: int = 300,
    ) -> Tuple[Dict, str]:
        """Submit video to remote WHAM API and wait for results."""

        if not os.path.exists(video_path):
            raise ValueError(f"Video file not found: {video_path}")

        # Upload video and create job
        upload_url = f"{api_url.rstrip('/')}/infer"

        with open(video_path, "rb") as f:
            files = {"video": (Path(video_path).name, f)}
            params = {
                "run_global": run_global,
                "visualize": visualize,
            }

            response = requests.post(
                upload_url,
                files=files,
                params=params,
                timeout=60,
            )

        if response.status_code != 200:
            raise RuntimeError(f"API error: {response.text}")

        job_data = response.json()
        job_id = job_data["job_id"]

        # Poll for completion
        import time
        status_url = f"{api_url.rstrip('/')}/jobs/{job_id}"
        start_time = time.time()

        while time.time() - start_time < timeout_seconds:
            response = requests.get(status_url, timeout=10)
            job_status = response.json()

            if job_status["status"] == "completed":
                return (job_status.get("result", {}), "completed")

            if job_status["status"] == "failed":
                raise RuntimeError(f"Job failed: {job_status.get('error')}")

            time.sleep(2)  # Poll every 2 seconds

        raise TimeoutError(f"Job {job_id} timed out after {timeout_seconds}s")
