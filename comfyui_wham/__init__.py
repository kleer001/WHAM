"""
ComfyUI-WHAM: World-grounded Human Motion Estimation Nodes

This package provides ComfyUI nodes for running WHAM inference
to extract 3D human poses and motion from videos.

Installation:
    1. Clone/copy this folder to ComfyUI/custom_nodes/comfyui_wham/
    2. Install dependencies: pip install -r requirements.txt
    3. Download WHAM checkpoints and body models
    4. Restart ComfyUI

Nodes:
    - WHAMLoader: Load WHAM model
    - WHAMInference: Run inference on video frames
    - WHAMVideoProcessor: Process full video file
    - SMPLMeshRenderer: Render SMPL mesh from poses
    - WHAMResultsExporter: Export results to various formats
"""

from .nodes import (
    WHAMLoader,
    WHAMInference,
    WHAMVideoProcessor,
    SMPLMeshRenderer,
    WHAMResultsExporter,
    WHAMRemoteInference,
)

# Node class mappings for ComfyUI
NODE_CLASS_MAPPINGS = {
    "WHAMLoader": WHAMLoader,
    "WHAMInference": WHAMInference,
    "WHAMVideoProcessor": WHAMVideoProcessor,
    "SMPLMeshRenderer": SMPLMeshRenderer,
    "WHAMResultsExporter": WHAMResultsExporter,
    "WHAMRemoteInference": WHAMRemoteInference,
}

# Display names for the UI
NODE_DISPLAY_NAME_MAPPINGS = {
    "WHAMLoader": "WHAM Model Loader",
    "WHAMInference": "WHAM Inference",
    "WHAMVideoProcessor": "WHAM Video Processor",
    "SMPLMeshRenderer": "SMPL Mesh Renderer",
    "WHAMResultsExporter": "WHAM Results Exporter",
    "WHAMRemoteInference": "WHAM Remote API",
}

__version__ = "1.0.0"
__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
