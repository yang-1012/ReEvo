#!/usr/bin/env bash

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "${PROJECT_ROOT}"

echo "[1/3] Running main.py..."
"${PYTHON_BIN}" main.py "$@"

echo "[2/3] Plotting optimization results..."
"${PYTHON_BIN}" scripts/plot_hypersonic_results.py

echo "[3/3] Plotting trajectory..."
"${PYTHON_BIN}" scripts/plot_trajectory.py --type compare

echo "All tasks completed."
