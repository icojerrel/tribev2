# TRIBE v2 Worker — GPU-enabled training container
# Provides PyTorch + CUDA environment for brain encoding model experiments

FROM nvidia/cuda:12.4.0-devel-ubuntu22.04

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3.12-dev python3-pip \
    git curl build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.12 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1

# Install uv for fast Python package management
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

WORKDIR /app

# Copy TRIBE v2 core and install deps
COPY core/tribev2/pyproject.toml /app/core/tribev2/pyproject.toml
WORKDIR /app/core/tribev2
RUN uv sync --no-dev 2>/dev/null || pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Copy full source
COPY core/tribev2/ /app/core/tribev2/
COPY skills/ /app/skills/

# Create data directories
RUN mkdir -p /app/data /app/cache /app/results

ENV PYTHONPATH="/app/core/tribev2:$PYTHONPATH"
ENV DATAPATH="/app/data"
ENV SAVEPATH="/app/results"

WORKDIR /app
