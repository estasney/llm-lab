ARG CUDA_IMAGE
ARG UV_IMAGE

FROM ${UV_IMAGE} AS uv

FROM ${CUDA_IMAGE}
ARG PYTHON_VERSION

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    bash-completion \
    curl \
    git \
    htop \
    iproute2 \
    jq \
    less \
    lsof \
    ncdu \
    neovim \
    nvtop \
    openssh-server \
    procps \
    rsync \
    tmux \
    tree \
 && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_* \
 && echo 'export LANG=C.UTF-8' > /etc/profile.d/llm-lab-locale.sh

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    UV_PYTHON=${PYTHON_VERSION} \
    UV_PYTHON_DOWNLOADS=manual \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_PREFERENCE=only-managed \
    PYTHONUNBUFFERED=1 \
    LANG=C.UTF-8 \
    CUDA_HOME=/usr/local/cuda

# A job installs its locked dependencies with uv when it starts, so the image keeps uv and one Python.
COPY --from=uv /uv /uvx /bin/
RUN uv python install "${PYTHON_VERSION}"

COPY --chmod=755 docker/base/entrypoint.sh /usr/local/bin/llm-lab-entrypoint

WORKDIR /workspace
ENTRYPOINT ["llm-lab-entrypoint"]
CMD ["bash"]
