#!/usr/bin/env bash
set -euo pipefail

if [ -n "${LLM_LAB_ROUTER_BACKENDS:-}" ]; then
    printf '%s' "$LLM_LAB_ROUTER_BACKENDS" > /etc/llm-lab-router.json
    llm-lab-router /etc/llm-lab-router.json &
fi

exec llm-lab-entrypoint "$@"
