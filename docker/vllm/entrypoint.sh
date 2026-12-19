#!/usr/bin/env bash
set -euo pipefail

"$@" &

exec llm-lab-router
