#!/usr/bin/env bash
set -euo pipefail

# The image holds no FlashInfer kernel wheels. The container downloads them when it starts, because only then
# is the GPU known, so the JIT cache download holds the kernels of that GPU alone. A start that finds the
# wheels downloads nothing.

format_duration() {
    local seconds=$1
    if ((seconds < 60)); then
        printf '%ds' "$seconds"
    else
        printf '%dm %ds' $((seconds / 60)) $((seconds % 60))
    fi
}

# A failed download does not stop the container: FlashInfer gets each missing kernel when vLLM first uses it.
download() {
    local name=$1
    shift
    local started=$SECONDS
    echo "llm-lab: downloading $name"
    if "$@"; then
        echo "llm-lab: downloading $name took $(format_duration $((SECONDS - started)))"
    else
        echo "llm-lab: downloading $name failed after $(format_duration $((SECONDS - started)))." \
            "FlashInfer gets each missing kernel on first use." >&2
    fi
}

# The environment is the only use of the wheels, so uv keeps no second copy of them in its cache.
download "FlashInfer cubin kernels" \
    env UV_NO_CACHE=1 UV_LINK_MODE=hardlink /opt/vllm/bin/flashinfer install-cubin-wheel
download "FlashInfer JIT cache kernels" \
    env UV_NO_CACHE=1 UV_LINK_MODE=hardlink /opt/vllm/bin/flashinfer install-jit-cache-wheel --mode minimal

exec llm-lab-entrypoint "$@"
