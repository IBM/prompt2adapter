#!/bin/bash

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

# Serve a base model with an MLX LoRA adapter on the laptop, as an OpenAI compatible API.
#
#   scripts/serve_mlx_adapter.sh RUN [BASE] [PORT]
#   scripts/serve_mlx_adapter.sh runs/civil_comments/demo_local_1 granite-4.2-8b 8080
#
# The adapter is the one p2a-mlx-train wrote for RUN's task and BASE (default granite-4.2-8b), at
# RUN/train/<task>/<BASE>/mlx_lora/adapter; the model is the MLX build that adapter was trained
# against, read from its adapter_config.json. mlx_lm.server listens on 127.0.0.1 only. Thinking is
# off, as in training. A request sends the same prompt the adapter was trained on: the contract's
# prompt text over the input (contract.prompt_text), in one user message, e.g.
#
#   curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
#     -d '{"messages": [{"role": "user", "content": "<the contract prompt>"}], "max_tokens": 8, "temperature": 0}'
#
# scripts/ask_mlx_adapter.py builds that prompt from a contract and a text.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
RUN=${1:?usage: scripts/serve_mlx_adapter.sh RUN [BASE] [PORT]}
BASE=${2:-granite-4.2-8b}
PORT=${3:-8080}
TASK=$("$REPO/env_mlx/bin/python" -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['name'])" "$RUN/contract.yaml")
ADAPTER="$RUN/train/$TASK/$BASE/mlx_lora/adapter"
[ -f "$ADAPTER/adapters.safetensors" ] || { echo "no adapter at $ADAPTER; run p2a-mlx-train prepare and train first" >&2; exit 1; }
MODEL=$("$REPO/env_mlx/bin/python" -c "import json, sys; print(json.load(open(sys.argv[1]))['model'])" "$ADAPTER/adapter_config.json")
echo "serving $MODEL with $ADAPTER on http://127.0.0.1:$PORT/v1"
exec "$REPO/env_mlx/bin/mlx_lm.server" --model "$MODEL" --adapter-path "$ADAPTER" --host 127.0.0.1 --port "$PORT" \
    --temp 0 --max-tokens 8 --chat-template-args '{"enable_thinking": false}'
