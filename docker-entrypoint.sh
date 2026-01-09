#!/bin/bash
set -e

# Activate conda environment
source /opt/conda/etc/profile.d/conda.sh
conda activate wham

# Function to check if checkpoints exist
check_checkpoints() {
    if [ ! -f "$WHAM_CHECKPOINT_DIR/wham_vit_w_3dpw.pth.tar" ] && \
       [ ! -f "$WHAM_CHECKPOINT_DIR/wham_vit_bedlam_w_3dpw.pth.tar" ]; then
        echo "WARNING: No WHAM checkpoints found in $WHAM_CHECKPOINT_DIR"
        echo "Please mount your checkpoints directory or download them first."
        echo "Run: bash fetch_demo_data.sh"
    fi
}

# Function to check body models
check_body_models() {
    if [ ! -f "$WHAM_BODY_MODELS_DIR/smpl/SMPL_NEUTRAL.pkl" ]; then
        echo "WARNING: SMPL body models not found in $WHAM_BODY_MODELS_DIR"
        echo "Please mount your body_models directory or download them first."
        echo "Registration required at https://smpl.is.tue.mpg.de"
    fi
}

case "$1" in
    api)
        echo "Starting WHAM API server..."
        check_checkpoints
        check_body_models
        exec python -m uvicorn api.server:app --host 0.0.0.0 --port 8000 --workers 1
        ;;
    demo)
        shift
        echo "Running WHAM demo..."
        check_checkpoints
        check_body_models
        exec python demo.py "$@"
        ;;
    train)
        shift
        echo "Starting WHAM training..."
        exec python train.py "$@"
        ;;
    evaluate)
        shift
        echo "Running WHAM evaluation..."
        exec python -m lib.eval.evaluate_3dpw "$@"
        ;;
    worker)
        echo "Starting Celery worker..."
        exec celery -A api.tasks worker --loglevel=info
        ;;
    bash)
        exec /bin/bash
        ;;
    *)
        exec "$@"
        ;;
esac
