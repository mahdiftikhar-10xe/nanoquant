# CUDA-enabled image for NanoQuant.
# Uses a -devel base so nvcc is present to compile the binary GEMM/GEMV kernels.
# CUDA 12.4 matches the torch>=2.6 cu124 wheels (avoids toolkit/runtime mismatch).
ARG CUDA_VERSION=12.4.1
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CUDA_HOME=/usr/local/cuda \
    # Prebuild kernels for common datacenter/consumer arches when no GPU is
    # visible at build time (Ampere, Ada, Hopper). Override with --build-arg.
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"

# System deps: python 3.12 + build toolchain for nvcc host compiler.
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        build-essential \
        g++ \
        git \
        fish \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Make fish the default login shell for root.
RUN chsh -s /usr/bin/fish root

# Make python3.12 the default python/python3, and bootstrap pip for 3.12 via
# ensurepip. NOTE: do not use the apt python3-pip — it's tied to the distro's
# python3.10 and imports distutils, which was removed in 3.12.
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1 \
    && python -m ensurepip --upgrade \
    && python -m pip install --upgrade pip setuptools wheel

WORKDIR /workspace/nanoquant

# Install python deps first (layer cache) using only the project metadata.
COPY pyproject.toml README.md ./
RUN python -m pip install torch --index-url https://download.pytorch.org/whl/cu124

# Copy source and install the package.
COPY src ./src
COPY LICENSE NOTICE ./
RUN python -m pip install .

# lm-eval's `math` extra. Needed by the minerva_math task group, which builds its
# prompt templates via sympy/math_verify at task-load time and hard-errors without
# them. antlr4-python3-runtime is pinned to 4.11 by lm-eval's sympy parser.
RUN python -m pip install \
        sympy \
        math_verify \
        "antlr4-python3-runtime==4.11"

# Compile the CUDA kernels. Only needed for fast decode (--use_quant_kernels)
# and kernel benchmarking; the quantize/eval path is pure PyTorch. Skip with
# --build-arg BUILD_KERNELS=0 for a quantize-only image.
# Requires TORCH_CUDA_ARCH_LIST (set above) since the build host usually has no
# GPU; the compile script reads CUDA_HOME for thrust.
ARG BUILD_KERNELS=0
RUN if [ "$BUILD_KERNELS" = "1" ]; then \
        cd src/nanoquant/kernel && bash compile_kernel.sh; \
    else \
        echo "[INFO] BUILD_KERNELS=0 — skipping CUDA kernel compilation."; \
    fi

CMD ["/usr/bin/fish"]
