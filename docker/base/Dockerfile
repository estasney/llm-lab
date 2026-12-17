ARG CUDA_IMAGE
ARG UV_IMAGE

FROM ${UV_IMAGE} AS uv

# The two images share the layers of this image, so both use the CUDA devel image that vLLM needs.
FROM ${CUDA_IMAGE}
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
