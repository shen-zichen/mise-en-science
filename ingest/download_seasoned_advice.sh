#!/usr/bin/env bash
# Download + extract Seasoned Advice (cooking.stackexchange.com).
# Source: community re-upload of the Stack Exchange data dump, snapshot 2025-12-31.
set -euo pipefail

DATA_DIR="${DATA_DIR:-data}"
SNAPSHOT="stackexchange_20251231"
URL="https://archive.org/download/${SNAPSHOT}/${SNAPSHOT}/cooking.stackexchange.com.7z"
OUT_DIR="${DATA_DIR}/raw/seasoned_advice"

mkdir -p "${OUT_DIR}"
if [ ! -f "${OUT_DIR}/cooking.7z" ]; then
  curl -L --fail -o "${OUT_DIR}/cooking.7z" "${URL}"
fi
7zz x -y -o"${OUT_DIR}" "${OUT_DIR}/cooking.7z"
ls -lh "${OUT_DIR}"
