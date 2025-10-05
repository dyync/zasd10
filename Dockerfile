FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

# Set CUDA architecture for RTX 4090
ENV TORCH_CUDA_ARCH_LIST="8.9+PTX"
ENV CONDA_ACCEPT_LICENSES=true
ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# --- System dependencies ---
RUN apt-get update && apt-get install -y \
    git wget build-essential cmake \
    libgl1-mesa-glx libxml2-dev zlib1g-dev \
    python3-pip python3-dev nano vim \
    && rm -rf /var/lib/apt/lists/*

# --- Install Miniconda ---
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh && \
    bash miniconda.sh -b -p /opt/conda && rm miniconda.sh

ENV PATH=/opt/conda/bin:$PATH

# --- Clone TRELLIS ---
RUN git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git
WORKDIR /app/TRELLIS

# --- Create environment ---
COPY environment.yml .
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
RUN conda env create -f environment.yml && conda clean -afy

# --- Install additional packages ---
RUN /opt/conda/bin/conda run -n trellis pip install \
    torch==2.0.1+cu118 torchvision==0.19.0+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118

RUN /opt/conda/bin/conda run -n trellis pip install \
    pynvml gradio gradio-litmodel3d imageio imageio-ffmpeg \
    easydict rembg onnxruntime-gpu plyfile trimesh pyvista \
    pymeshfix python-igraph safetensors ninja spconv-cu118 \
    transformers open3d utils3d

# Note: Kaolin might need special handling due to compatibility issues
RUN /opt/conda/bin/conda run -n trellis pip install \
    kaolin==0.15.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.0.1_cu118.html

# --- Set up shell activation ---
RUN echo "source /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc && \
    echo "conda activate trellis" >> ~/.bashrc

SHELL ["/bin/bash", "--login", "-c"]

# --- Optional: expose Gradio port ---
EXPOSE 7860

# --- Default command ---
CMD ["conda", "run", "-n", "trellis", "python", "app.py"]