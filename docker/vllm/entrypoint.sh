#!/usr/bin/env bash
set -euo pipefail

llm-lab-router &

exec "$@"
