FROM base
ARG TORCH_BACKEND
ARG UNSLOTH_VERSION
ARG TRL_VERSION
ARG PEFT_VERSION
ARG BITSANDBYTES_VERSION
ARG TENSORBOARD_VERSION
ARG IPYKERNEL_VERSION

RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/unsloth \
 && uv pip install --python /opt/unsloth --torch-backend "${TORCH_BACKEND}" \
    "unsloth==${UNSLOTH_VERSION}" "unsloth_zoo==${UNSLOTH_VERSION}" "trl==${TRL_VERSION}" "peft==${PEFT_VERSION}" "bitsandbytes==${BITSANDBYTES_VERSION}" \
    "tensorboard==${TENSORBOARD_VERSION}" "ipykernel==${IPYKERNEL_VERSION}"

RUN /opt/unsloth/bin/python -m ipykernel install --prefix /usr/local --name unsloth --display-name Unsloth \
    --env VIRTUAL_ENV /opt/unsloth

ENV PATH=/opt/unsloth/bin:$PATH
