#!/usr/bin/env bash
# Install dependencies and prepare project layout (no data download, no training).
set -euo pipefail

cd "$(dirname "$0")"

echo "==> Creating virtual environment"
python3 -m venv .venv
source .venv/bin/activate

echo "==> Installing Python packages"
pip install --upgrade pip
pip install -r requirements.txt

echo "==> Creating directory layout"
mkdir -p data/raw/roboflow data/raw/kaggle data/merged/{train,valid,test}/{images,labels}
mkdir -p runs/detect results

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo "==> Created .env from .env.example — add your API keys before running --stage data"
else
  echo "==> .env already exists"
fi

echo "==> Running setup check"
python check_setup.py

echo ""
echo "Setup complete. Next steps:"
echo "  1. Edit .env with ROBOFLOW_API_KEY (and optional Kaggle credentials)"
echo "  2. python run_experiment.py --stage data    # when ready to download"
echo "  3. python run_experiment.py --stage train   # when ready to train"
echo "  4. python run_experiment.py --stage eval    # evaluate + log stats"
