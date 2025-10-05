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
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r && \
    conda env create -f environment.yml && conda clean -afy

# --- Install additional Python packages ---
RUN /opt/conda/bin/conda run -n trellis pip install \
    torch==2.4.0+cu118 torchvision==0.19.0+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118 && \
    /opt/conda/bin/conda run -n trellis pip install \
    nvidia-ml-py gradio gradio-litmodel3d imageio imageio-ffmpeg \
    easydict rembg onnxruntime-gpu plyfile trimesh pyvista \
    pymeshfix python-igraph safetensors spconv-cu118 \
    transformers open3d utils3d

# --- Install Kaolin ---
RUN /opt/conda/bin/conda run -n trellis pip install \
    kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu118.html

# --- Install nvdiffrast ---
RUN cd /app && \
    git clone https://github.com/NVlabs/nvdiffrast.git && \
    cd nvdiffrast && \
    conda run -n trellis pip install .

# --- Install CUDA development tools and required packages ---
RUN apt-get update && apt-get install -y \
    cuda-toolkit-11-8 \
    ninja-build \
    build-essential \
    libglm-dev \
    && rm -rf /var/lib/apt/lists/*

# --- Set CUDA environment variables ---
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
ENV CUDA_INCLUDE_PATH=${CUDA_HOME}/include
ENV CUDA_LIB_PATH=${CUDA_HOME}/lib64
ENV CPATH=${CUDA_HOME}/include

# --- Reinstall Ninja cleanly ---
RUN apt-get update && \
    apt-get remove -y ninja-build && \
    apt-get autoremove -y && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/* && \
    conda run -n trellis pip uninstall -y ninja && \
    conda run -n trellis pip install --no-cache-dir ninja==1.10.2.3
RUN ninja --version

# --- Install diff-gaussian-rasterization from mip-splatting ---
RUN rm -rf /app/mip-splatting && \
    conda run -n trellis bash -c "\
    cd /app && \
    git clone https://github.com/autonomousvision/mip-splatting.git && \
    cd mip-splatting/submodules/diff-gaussian-rasterization && \
    pip install -e ."

# --- Install xformers ---
RUN conda run -n trellis pip install xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu118

# --- Install flash-attn ---
RUN conda run -n trellis pip uninstall -y flash-attn && \
    conda run -n trellis MAX_JOBS=8 pip install flash-attn==2.3.6 --no-build-isolation

# --- Install DISO ---
RUN cd /app && \
    git clone https://github.com/SarahWeiii/diso.git && \
    cd diso && \
    CUDA_HOME=/usr/local/cuda \
    CUDA_INCLUDE_PATH=/usr/local/cuda/include \
    CUDA_LIB_PATH=/usr/local/cuda/lib64 \
    CPATH=/usr/local/cuda/include \
    conda run -n trellis pip install -v .

# --- Install utils3d ---
RUN conda run -n trellis pip install git+https://github.com/EasternJournalist/utils3d.git#egg=utils3d

# --- Environment variables ---
ENV PYTHONPATH=/app/TRELLIS
ENV DISPLAY=:99

# --- Patch app.py for external access ---
RUN sed -i 's/demo.launch()/demo.launch(server_name="0.0.0.0")/' /app/TRELLIS/app.py
# Uncomment to enable Gradio sharing
# RUN sed -i 's/demo.launch(server_name="0.0.0.0")/demo.launch(server_name="0.0.0.0", share=True)/' /app/TRELLIS/app.py

# --- Shell setup ---
RUN echo "source /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc && \
    echo "conda activate trellis" >> ~/.bashrc
SHELL ["/bin/bash", "--login", "-c"]

# --- Expose Gradio port ---
EXPOSE 7860

# --- Default command ---
CMD ["/bin/bash", "-c", "\
    source /opt/conda/etc/profile.d/conda.sh && \
    conda activate trellis && \
    exec python3 -i app.py \
"]
