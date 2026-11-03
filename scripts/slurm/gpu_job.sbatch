#!/bin/bash

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

# One GPU running one demo job (a Train or Evaluate script), submitted by the demo server
# (prompt2adapter.serve.cluster) with the account, partition, QOS and resources from
# configs/cluster.yaml. By hand: sbatch [your flags] scripts/slurm/gpu_job.sbatch <command and args>
#SBATCH --job-name=p2a_job
#SBATCH --output=logs/jobs/%x_%j.log
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
E=$REPO/env
# The environment's own linked CUDA tree, for flashinfer's kernel compile (prompt2adapter.stages.envrun).
if [ -x "$E/cuda/bin/nvcc" ]; then
    export CUDA_HOME=$E/cuda
    export PATH=$CUDA_HOME/bin:$PATH
fi
export PATH=$E/bin:$PATH
export LD_LIBRARY_PATH=$E/lib:${LD_LIBRARY_PATH:-}
export HF_HUB_OFFLINE=1
cd "$REPO"
echo "+ $*"
"$@"
