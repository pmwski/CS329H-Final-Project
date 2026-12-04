#!/usr/bin/env bash
# makes experiment/.venv-main from requirements.txt + this package. python 3.10-3.12, PY=/path/to/python to pick one
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$(command -v python3.10 || command -v python3 || echo "$HOME/.local/bin/python3.10.exe")}"
"$PY" --version
env="$HERE/.venv-main"
[ -d "$env" ] || "$PY" -m venv "$env"
if [ -d "$env/Scripts" ]; then py="$env/Scripts/python"; else py="$env/bin/python"; fi
"$py" -m pip install --upgrade pip
"$py" -m pip install -r "$(dirname "$HERE")/requirements.txt"
"$py" -m pip install -e "$HERE"
"$py" -c "import torch,transformers; print(torch.__version__,transformers.__version__,'cuda',torch.cuda.is_available())"
