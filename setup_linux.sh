#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

echo "=========================================="
echo "  AiDraw — Установка (Debian / Linux)"
echo "=========================================="

if ! command -v python3 >/dev/null 2>&1; then
  echo "Ошибка: python3 не найден. Установите: sudo apt install -y python3 python3-venv python3-pip"
  exit 1
fi

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo ""
echo "Готово! Запустите ./train_linux.sh для обучения, затем ./start_linux.sh"