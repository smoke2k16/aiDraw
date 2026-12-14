#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "Сначала запустите ./setup_linux.sh"
  exit 1
fi

.venv/bin/python train.py