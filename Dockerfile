FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    git \
    ca-certificates \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Upgrade pip
RUN python3 -m pip install -U pip

# Copy requirements file
COPY requirements.txt .

# Install PyTorch with CUDA support first
RUN python3 -m pip install torch==2.0.1 torchvision torchaudio==2.0.2 --extra-index-url https://download.pytorch.org/whl/cu118

# Install other requirements
RUN python3 -m pip install -r requirements.txt

# Install Jupyter kernel
RUN python3 -m pip install jupyter ipykernel && \
    python3 -m ipykernel install --prefix=/usr/local --name py310-cu118 --display-name "Python 3.10 (CUDA 11.8)"

# Copy application files
COPY . .

# Expose Jupyter port
EXPOSE 8888

# Default command
CMD ["jupyter", "notebook", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]