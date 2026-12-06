#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# The two reference runs used different Transformers versions.
case "${1:-qwen25}" in
  qwen25)
    transformers_version=4.56.1
    hub_version=0.36.2
    ;;
  qwen3)
    transformers_version=5.6.2
    hub_version=1.12.0
    ;;
  *) echo "Usage: bash install.sh [qwen25|qwen3]" >&2; exit 2 ;;
esac

# The H200 environment used a newer cuDNN than the default PyTorch wheel pins.
uv pip install --overrides <(echo 'nvidia-cudnn-cu12==9.16.0.29') \
  -c requirements-constraints.txt "transformers==${transformers_version}" "huggingface-hub==${hub_version}" \
  -e . -e ./3rdparty/AReaL ./3rdparty/sglang/python \
  -e ./3rdparty/AReaL/evaluation/latex2sympy \
  'math-verify==0.9.0' 'latex2sympy2_extended==1.11.0' \
  cairosvg scikit-image pysbd polyleven lingua-language-detector
