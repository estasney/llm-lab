ARG CUDA_IMAGE

# The build runs on the CUDA image, so the binary links to the C library of the image that runs it.
FROM ${CUDA_IMAGE} AS build
ARG RUSTUP_VERSION
ARG RUSTUP_SHA256

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/opt/rustup \
    CARGO_HOME=/opt/cargo \
    PATH=/opt/cargo/bin:$PATH

ADD --checksum=sha256:${RUSTUP_SHA256} --chmod=755 \
    https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init /usr/local/bin/rustup-init
RUN rustup-init -y --no-modify-path --default-toolchain none

WORKDIR /router
COPY router/rust-toolchain.toml .
RUN rustup toolchain install

COPY router/ .
RUN --mount=type=cache,target=/opt/cargo/registry \
    --mount=type=cache,target=/router/target \
    cargo build --release --locked \
 && cp target/release/llm-lab-router /llm-lab-router

FROM scratch
COPY --from=build /llm-lab-router /llm-lab-router
