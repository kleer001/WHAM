# ComfyUI-WHAM

ComfyUI custom nodes for **WHAM** (World-grounded Humans with Accurate 3D Motion) - extract 3D human poses and motion from video.

## Features

- **WHAMLoader** - Load WHAM model with different checkpoints
- **WHAMVideoProcessor** - Process full video files
- **WHAMInference** - Process image batches from ComfyUI
- **SMPLMeshRenderer** - Render 3D SMPL meshes
- **WHAMResultsExporter** - Export to JSON/NPZ/PKL formats
- **WHAMRemoteInference** - Use remote WHAM API server

## Installation

### Option 1: Local Installation (GPU Required)

```bash
# 1. Clone into ComfyUI custom_nodes
cd ComfyUI/custom_nodes
git clone https://github.com/YOUR_REPO/WHAM.git --recursive
cd WHAM

# 2. Install WHAM dependencies
pip install -r requirements.txt
pip install -v -e third-party/ViTPose

# 3. (Optional) Install DPVO for world coordinates
cd third-party/DPVO
pip install .

# 4. Download checkpoints
bash fetch_demo_data.sh

# 5. Create symlink for ComfyUI
cd ..
ln -s $(pwd) ../comfyui_wham
```

### Option 2: Remote API (Recommended)

Run WHAM in Docker and use the remote node:

```bash
# 1. Start WHAM API server
docker-compose up -d api

# 2. Install only the ComfyUI nodes
cd ComfyUI/custom_nodes
mkdir comfyui_wham
cp WHAM/comfyui_wham/* comfyui_wham/
pip install requests

# 3. Use WHAMRemoteInference node with http://localhost:8000
```

## Nodes

### WHAM Model Loader
Loads the WHAM model for inference.

**Inputs:**
- `checkpoint`: Model checkpoint (wham_vit_w_3dpw or wham_vit_bedlam_w_3dpw)
- `device`: cuda or cpu
- `enable_slam`: Enable world coordinate estimation

**Outputs:**
- `model`: WHAM model object

### WHAM Video Processor
Process a video file to extract 3D poses.

**Inputs:**
- `model`: From WHAMLoader
- `video_path`: Path to video file
- `run_global`: Estimate world coordinates
- `visualize`: Generate visualization

**Outputs:**
- `results`: WHAM results dict
- `video_info`: Video metadata
- `output_path`: Output directory

### WHAM Remote Inference
Send video to remote WHAM API.

**Inputs:**
- `api_url`: WHAM server URL (e.g., http://localhost:8000)
- `video_path`: Path to video
- `timeout_seconds`: Max wait time

**Outputs:**
- `results`: WHAM results
- `status`: Job status

## Example Workflows

### Basic Video Processing
```
[Load Video] -> [WHAM Video Processor] -> [SMPL Mesh Renderer] -> [Save Video]
```

### Export Poses
```
[Video] -> [WHAM Video Processor] -> [WHAM Results Exporter] -> [JSON File]
```

### Remote Processing
```
[Video Path] -> [WHAM Remote Inference] -> [Results]
```

## Output Format

WHAM results contain per-person data:
- `betas`: Body shape parameters (10 dims)
- `poses_body`: Body pose per frame (69 dims)
- `poses_root_cam`: Root pose in camera coords
- `poses_root_world`: Root pose in world coords
- `trans_world`: World translation per frame

## Troubleshooting

**"CUDA out of memory"**
- Use smaller videos or lower resolution
- Use remote API mode with dedicated GPU server

**"DPVO not available"**
- World coordinates require DPVO installation
- Use `run_global=False` for camera-space only

**"Checkpoint not found"**
- Run `bash fetch_demo_data.sh` to download models
- Set `WHAM_CHECKPOINT_DIR` environment variable

## License

MIT License - See main WHAM repository for details.
