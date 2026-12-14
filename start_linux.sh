#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "Сначала запустите ./setup_linux.sh"
  exit 1
fi

if [ ! -f "digit_gru.pt" ]; then
  echo "Модель digit_gru.pt не найдена. Сначала запустите ./train_linux.sh"
  exit 1
fi

if command -v xdg-open >/dev/null 2>&1; then
  (sleep 2 && xdg-open "http://127.0.0.1:5000" >/dev/null 2>&1) &
fi

.venv/bin/python app.py