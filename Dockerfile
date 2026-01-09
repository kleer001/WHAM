# WHAM: World-grounded Humans with Accurate 3D Motion
# Multi-stage Dockerfile for production deployment
#
# Build: docker build -t wham:latest .
# Run:   docker run --gpus all -v $(pwd)/output:/app/output wham:latest

# ==============================================================================
# Stage 1: Base CUDA image with system dependencies
# ==============================================================================
FROM nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    curl \
    unzip \
    build-essential \
    cmake \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# ==============================================================================
# Stage 2: Conda environment with PyTorch
# ==============================================================================
FROM base AS conda-env

# Install Miniconda
ENV CONDA_DIR=/opt/conda
RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda.sh && \
    /bin/bash ~/miniconda.sh -b -p $CONDA_DIR && \
    rm ~/miniconda.sh
ENV PATH=$CONDA_DIR/bin:$PATH

# Create conda environment with Python 3.9
RUN conda create -n wham python=3.9 -y
SHELL ["conda", "run", "-n", "wham", "/bin/bash", "-c"]

# Install PyTorch with CUDA 11.3
RUN conda install pytorch==1.11.0 torchvision==0.12.0 torchaudio==0.11.0 cudatoolkit=11.3 -c pytorch -y

# Install pytorch-scatter for DPVO
RUN conda install pytorch-scatter=2.0.9 -c rusty1s -y

# ==============================================================================
# Stage 3: Install Python dependencies
# ==============================================================================
FROM conda-env AS python-deps

WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

SHELL ["conda", "run", "-n", "wham", "/bin/bash", "-c"]

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install PyTorch3D for visualization (optional but useful)
RUN conda install -c fvcore -c iopath -c conda-forge fvcore iopath -y && \
    pip install --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py39_cu113_pyt1110/download.html || true

# Install API dependencies
RUN pip install --no-cache-dir \
    fastapi>=0.104.0 \
    uvicorn[standard]>=0.24.0 \
    python-multipart>=0.0.6 \
    aiofiles>=23.0.0 \
    pydantic>=2.0.0 \
    redis>=5.0.0 \
    celery>=5.3.0

# ==============================================================================
# Stage 4: Build DPVO (Visual Odometry)
# ==============================================================================
FROM python-deps AS dpvo-builder

WORKDIR /app

# Copy DPVO source
COPY third-party/DPVO /app/third-party/DPVO

SHELL ["conda", "run", "-n", "wham", "/bin/bash", "-c"]

# Install Eigen and build DPVO
RUN cd /app/third-party/DPVO && \
    wget --quiet https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip && \
    unzip -q eigen-3.4.0.zip -d thirdparty && \
    rm eigen-3.4.0.zip && \
    pip install . || echo "DPVO build failed - continuing without global coordinates"

# ==============================================================================
# Stage 5: Build ViTPose
# ==============================================================================
FROM dpvo-builder AS vitpose-builder

COPY third-party/ViTPose /app/third-party/ViTPose

SHELL ["conda", "run", "-n", "wham", "/bin/bash", "-c"]

RUN pip install -v -e /app/third-party/ViTPose

# ==============================================================================
# Stage 6: Final production image
# ==============================================================================
FROM vitpose-builder AS production

WORKDIR /app

# Copy application code
COPY configs/ /app/configs/
COPY lib/ /app/lib/
COPY *.py /app/
COPY api/ /app/api/

# Create necessary directories
RUN mkdir -p /app/output /app/checkpoints /app/dataset/body_models /app/examples

# Set up entrypoint
COPY docker-entrypoint.sh /app/
RUN chmod +x /app/docker-entrypoint.sh

# Environment variables
ENV WHAM_CHECKPOINT_DIR=/app/checkpoints
ENV WHAM_OUTPUT_DIR=/app/output
ENV WHAM_BODY_MODELS_DIR=/app/dataset/body_models

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command: run the API server
SHELL ["conda", "run", "-n", "wham", "/bin/bash", "-c"]
ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["api"]

# ==============================================================================
# Stage 7: Development image with additional tools
# ==============================================================================
FROM production AS development

SHELL ["conda", "run", "-n", "wham", "/bin/bash", "-c"]

RUN pip install --no-cache-dir \
    pytest>=7.0.0 \
    pytest-cov>=4.0.0 \
    pytest-asyncio>=0.21.0 \
    black>=23.0.0 \
    ruff>=0.1.0 \
    mypy>=1.0.0 \
    ipython>=8.0.0

CMD ["bash"]
