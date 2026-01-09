# WHAM Makefile
# Common commands for development and deployment

.PHONY: help install install-dev test lint format docker-build docker-up docker-down demo api clean

# Default target
help:
	@echo "WHAM - World-grounded Humans with Accurate 3D Motion"
	@echo ""
	@echo "Usage: make <target>"
	@echo ""
	@echo "Setup:"
	@echo "  install        Install production dependencies"
	@echo "  install-dev    Install development dependencies"
	@echo "  fetch-data     Download checkpoints and body models"
	@echo ""
	@echo "Development:"
	@echo "  test           Run unit tests"
	@echo "  test-cov       Run tests with coverage"
	@echo "  lint           Run linters (ruff, mypy)"
	@echo "  format         Format code with black"
	@echo ""
	@echo "Docker:"
	@echo "  docker-build   Build Docker image"
	@echo "  docker-up      Start all services"
	@echo "  docker-down    Stop all services"
	@echo "  docker-logs    View service logs"
	@echo ""
	@echo "Running:"
	@echo "  api            Start API server locally"
	@echo "  demo           Run demo on example video"
	@echo "  worker         Start Celery worker"
	@echo ""
	@echo "Cleanup:"
	@echo "  clean          Remove build artifacts"
	@echo "  clean-all      Remove all generated files"

# =============================================================================
# Setup
# =============================================================================

install:
	pip install -r requirements.txt
	pip install -v -e third-party/ViTPose

install-dev: install
	pip install pytest pytest-cov pytest-asyncio httpx
	pip install black ruff mypy
	pip install fastapi uvicorn python-multipart aiofiles pydantic redis celery

fetch-data:
	bash fetch_demo_data.sh

# =============================================================================
# Development
# =============================================================================

test:
	WHAM_SKIP_MODEL_LOAD=1 pytest tests/ -v

test-cov:
	WHAM_SKIP_MODEL_LOAD=1 pytest tests/ -v --cov=api --cov-report=html --cov-report=term

lint:
	ruff check . || true
	mypy --ignore-missing-imports api/ || true

format:
	black .

# =============================================================================
# Docker
# =============================================================================

docker-build:
	docker build -t wham:latest --target production .

docker-build-dev:
	docker build -t wham:dev --target development .

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f

docker-shell:
	docker-compose run --rm dev bash

# =============================================================================
# Running
# =============================================================================

api:
	uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload

worker:
	celery -A api.tasks worker --loglevel=info

demo:
	python demo.py --video examples/IMG_9732.mov --visualize

demo-local:
	python demo.py --video examples/IMG_9732.mov --visualize --estimate_local_only

# =============================================================================
# Cleanup
# =============================================================================

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ htmlcov/ .coverage

clean-all: clean
	rm -rf output/
	rm -rf uploads/

# =============================================================================
# ComfyUI
# =============================================================================

comfyui-install:
	@echo "To install ComfyUI nodes:"
	@echo "  1. Copy comfyui_wham/ to ComfyUI/custom_nodes/"
	@echo "  2. pip install -r comfyui_wham/requirements.txt"
	@echo "  3. Restart ComfyUI"

comfyui-link:
	@if [ -d "$(COMFYUI_PATH)/custom_nodes" ]; then \
		ln -sf $(PWD)/comfyui_wham $(COMFYUI_PATH)/custom_nodes/; \
		echo "Linked comfyui_wham to $(COMFYUI_PATH)/custom_nodes/"; \
	else \
		echo "Set COMFYUI_PATH environment variable to your ComfyUI installation"; \
	fi
