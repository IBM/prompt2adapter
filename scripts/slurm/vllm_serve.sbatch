#!/bin/bash

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

# A demo model server: one GPU serving one model with vLLM. Submitted by the demo server
# (prompt2adapter.serve.backend) with the account, partition, QOS and resources from
# configs/cluster.yaml, or run directly by local mode on one machine. By hand:
#     sbatch [your flags] scripts/slurm/vllm_serve.sbatch [model]
# It writes where it listens to $P2A_SERVE_STATE/backend.json, which the demo server reads; the API
# key comes from $P2A_SERVE_STATE/api_key, so only the demo server can call it.
#SBATCH --job-name=p2a_serve_vllm
#SBATCH --output=logs/serve/%x_%j.log
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
E=$REPO/env
STATE=${P2A_SERVE_STATE:-$HOME/.prompt2adapter/serve}
MODEL=${1:-${P2A_SERVE_MODEL:-ibm-granite/granite-4.2-8b}}
# The environment's own linked CUDA tree for flashinfer's kernel compile, as in gpu_job.sbatch.
if [ -x "$E/cuda/bin/nvcc" ]; then
    export CUDA_HOME=$E/cuda
    export PATH=$CUDA_HOME/bin:$PATH
fi
export PATH=$E/bin:$PATH
export LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True
VLLM_API_KEY=$(cat "$STATE/api_key")
export VLLM_API_KEY
# vLLM separates each model family's thinking from its answer (the reply's ``reasoning`` field) with
# that family's parser; the demo page shows the two apart.
case "${MODEL,,}" in
    *granite-4.2*|*granite-4.1*) PARSER=granite_thinking_parser ;;
    *qwen3*) PARSER=qwen3 ;;
    *gemma-4*) PARSER=gemma4 ;;
    *gpt-oss*) PARSER=openai_gptoss ;;
    *) PARSER= ;;
esac
# Gemma 4 checkpoints are multimodal; the demo sends text only, so no image or audio memory is kept.
EXTRA=()
case "${MODEL,,}" in
    *gemma-4*) EXTRA+=(--limit-mm-per-prompt '{"image": 0, "audio": 0}') ;;
esac
# Run without SLURM by the demo's local mode (serve/local.py, the vllm engine), several models share one
# GPU: P2A_SERVE_GPU_SHARE is this one's share of its memory, and P2A_SERVE_HOST keeps it on 127.0.0.1.
if [ -n "${P2A_SERVE_GPU_SHARE:-}" ]; then
    EXTRA+=(--gpu-memory-utilization "$P2A_SERVE_GPU_SHARE")
fi
HOST=${P2A_SERVE_HOST:-0.0.0.0}
PORT=$("$E/bin/python" -c 'import socket; s = socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')
cd "$REPO"
umask 077
cat > "$STATE/backend.json.tmp" <<JSON
{"job_id": "${SLURM_JOB_ID:-local:$$}", "node": "$([ "$HOST" = 127.0.0.1 ] && echo 127.0.0.1 || hostname -f)", "port": $PORT, "model": "$MODEL", "gpu": "$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"}
JSON
mv "$STATE/backend.json.tmp" "$STATE/backend.json"
echo "+ vllm serve $MODEL on $(hostname -f):$PORT"
# A teacher serves no adapters, so LoRA support is off unless P2A_SERVE_LORA=1 (the student sets it).
# Up to 64 requests at a time: vLLM's default of 512 reserves far more memory for CUDA graphs, enough
# to run an 80 GB GPU out of memory with LoRA on, and 64 is more than a round needs.
if [ "${P2A_SERVE_LORA:-0}" = 1 ]; then
    EXTRA+=(--enable-lora --max-lora-rank 64 --max-loras 4)
fi
# The cached snapshot that holds the weights, by its directory: a cache copied without refs/main has no
# "main" for vLLM to resolve offline, so a model name alone fails. The served name stays the model's.
CACHE=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
SNAP=$(ls -td "$CACHE/models--${MODEL//\//--}"/snapshots/*/ 2>/dev/null | while read -r d; do ls "$d"*.safetensors >/dev/null 2>&1 && { echo "$d"; break; }; done)
exec vllm serve "${SNAP:-$MODEL}" --served-model-name "$MODEL" --host "$HOST" --port "$PORT" \
    --max-model-len 32768 --max-num-seqs 64 \
    ${PARSER:+--reasoning-parser "$PARSER"} "${EXTRA[@]}"
