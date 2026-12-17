FROM base
ARG VLLM_COMMIT
ARG TORCH_BACKEND
ARG IPYKERNEL_VERSION

# vLLM compiles GPU kernels at runtime with nvcc and g++.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    g++ libc6-dev libnuma-dev numactl \
 && rm -rf /var/lib/apt/lists/*

# The vLLM environment is about 20 GB.
# vLLM publishes a wheel index for each commit on main. uv takes vllm from that index before PyPI.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/vllm \
 && uv pip install --python /opt/vllm --torch-backend "${TORCH_BACKEND}" \
    --extra-index-url "https://wheels.vllm.ai/${VLLM_COMMIT}/${TORCH_BACKEND}" \
    vllm "ipykernel==${IPYKERNEL_VERSION}"

# FlashInfer installs the kernels of every architecture. The cache mount keeps a second copy of them out of the layer.
RUN --mount=type=cache,target=/root/.cache/uv \
    /opt/vllm/bin/flashinfer download-kernels

RUN /opt/vllm/bin/python -m ipykernel install --prefix /usr/local --name vllm --display-name vLLM \
    --env VIRTUAL_ENV /opt/vllm

ENV PATH=/opt/vllm/bin:$PATH

COPY --from=router /llm-lab-router /usr/local/bin/llm-lab-router
COPY --chmod=755 docker/vllm/entrypoint.sh /usr/local/bin/llm-lab-vllm-entrypoint

# A new ENTRYPOINT removes the CMD of the base image.
ENTRYPOINT ["llm-lab-vllm-entrypoint"]
CMD ["bash"]
