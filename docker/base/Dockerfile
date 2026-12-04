ARG CUDA_IMAGE=nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d
ARG PYTHON_VERSION=3.12
ARG VLLM_VERSION=0.33.0
ARG TORCH_BACKEND=cu130
ARG TRL_VERSION=1.19.0
ARG PEFT_VERSION=0.22.0
ARG BITSANDBYTES_VERSION=0.50.2
ARG TENSORBOARD_VERSION=2.21.0
ARG UNSLOTH_VERSION=2026.12.1
ARG JUPYTERLAB_VERSION=4.6.6
ARG IPYKERNEL_VERSION=7.4.0

FROM ${UV_IMAGE} AS uv

# The two images share the layers of this stage, so both use the CUDA devel image that vLLM needs.
FROM ${CUDA_IMAGE} AS base
ARG PYTHON_VERSION
ARG JUPYTERLAB_VERSION

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    curl openssh-server rsync tmux neovim htop nvtop less procps iproute2 lsof jq ncdu tree git bash-completion \
 && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_* \
 && echo 'export LANG=C.UTF-8' > /etc/profile.d/llm-lab-locale.sh

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    UV_PYTHON=${PYTHON_VERSION} \
    UV_PYTHON_DOWNLOADS=manual \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_TOOL_DIR=/opt/uv-tools \
    UV_TOOL_BIN_DIR=/usr/local/bin \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    CUDA_HOME=/usr/local/cuda

# A job installs its locked dependencies with uv when it starts, so the image keeps uv and one Python.
COPY --from=uv /uv /uvx /bin/
RUN uv python install "${PYTHON_VERSION}"

# JupyterLab has its own environment. Its default kernel is removed, so a notebook runs only in a kernel of an image.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv tool install "jupyterlab==${JUPYTERLAB_VERSION}" --with-executables-from jupyter-server \
 && rm -r /opt/uv-tools/jupyterlab/share/jupyter/kernels/python3

COPY --chmod=755 docker/base/entrypoint.sh /usr/local/bin/llm-lab-entrypoint

WORKDIR /workspace
ENTRYPOINT ["llm-lab-entrypoint"]
CMD ["bash"]

FROM base AS vllm
ARG VLLM_VERSION
ARG TORCH_BACKEND
ARG IPYKERNEL_VERSION

# vLLM compiles GPU kernels at runtime with nvcc and g++.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    g++ libc6-dev libnuma-dev numactl \
 && rm -rf /var/lib/apt/lists/*

# The vLLM environment is about 20 GB.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/vllm \
 && uv pip install --python /opt/vllm --torch-backend "${TORCH_BACKEND}" \
    "vllm==${VLLM_VERSION}" "ipykernel==${IPYKERNEL_VERSION}"

RUN /opt/vllm/bin/flashinfer download-kernels

RUN /opt/vllm/bin/python -m ipykernel install --prefix /usr/local --name vllm --display-name vLLM \
    --env VIRTUAL_ENV /opt/vllm

ENV PATH=/opt/vllm/bin:$PATH

FROM base AS trl
ARG TORCH_BACKEND
ARG TRL_VERSION
ARG PEFT_VERSION
ARG BITSANDBYTES_VERSION
ARG TENSORBOARD_VERSION
ARG IPYKERNEL_VERSION

RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/trl \
 && uv pip install --python /opt/trl --torch-backend "${TORCH_BACKEND}" \
    "trl==${TRL_VERSION}" "peft==${PEFT_VERSION}" "bitsandbytes==${BITSANDBYTES_VERSION}" \
    "tensorboard==${TENSORBOARD_VERSION}" "ipykernel==${IPYKERNEL_VERSION}"

RUN /opt/trl/bin/python -m ipykernel install --prefix /usr/local --name trl --display-name TRL \
    --env VIRTUAL_ENV /opt/trl

ENV PATH=/opt/trl/bin:$PATH

FROM base AS unsloth
ARG TORCH_BACKEND
ARG UNSLOTH_VERSION
ARG PEFT_VERSION
ARG BITSANDBYTES_VERSION
ARG TENSORBOARD_VERSION
ARG IPYKERNEL_VERSION

# Unsloth has its own environment, because it sets an upper bound on the TRL and transformers versions.
# Unsloth and unsloth_zoo use the same version, and uv takes TRL, transformers and PyTorch from their bounds.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/unsloth \
 && uv pip install --python /opt/unsloth --torch-backend "${TORCH_BACKEND}" \
    "unsloth==${UNSLOTH_VERSION}" "unsloth_zoo==${UNSLOTH_VERSION}" \
    "peft==${PEFT_VERSION}" "bitsandbytes==${BITSANDBYTES_VERSION}" \
    "tensorboard==${TENSORBOARD_VERSION}" "ipykernel==${IPYKERNEL_VERSION}"

RUN /opt/unsloth/bin/python -m ipykernel install --prefix /usr/local --name unsloth --display-name Unsloth \
    --env VIRTUAL_ENV /opt/unsloth

ENV PATH=/opt/unsloth/bin:$PATH
