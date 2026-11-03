# Running prompt2adapter

How to run the demo in each of its three modes, what each command does, and how the pieces fit together. The design is in [design.md](design.md). Setup is in the [README](../README.md).

## Where the files go

| what | where |
|---|---|
| runs (every step's files) | `runs/<task>/<run>/` in the checkout, or under `P2A_HOME` |
| logs of model servers and jobs | `logs/` in the checkout |
| server state (access token, API key, job records, saved flows) | `~/.prompt2adapter/serve/` on a cluster, `~/.prompt2adapter/serve/local/` locally; `P2A_SERVE_STATE` overrides it |
| models | the Hugging Face cache (`HF_HUB_CACHE`); jobs run offline, so every model must be downloaded first |
| cluster settings | `configs/cluster.yaml`, copied from `configs/cluster.example.yaml`; `P2A_CLUSTER_CONFIG` names another file |

## On one machine: `scripts/local.sh`

`scripts/local.sh` runs the server and every model on the machine it runs on, with no scheduler. It picks the engine itself: vLLM from `./env` where `nvidia-smi` finds a GPU, else MLX from `./env_mlx`. `P2A_ENGINE=vllm` or `P2A_ENGINE=mlx` chooses explicitly.

| command | does |
|---|---|
| `scripts/local.sh` | start the server (or show it, if it is already running) and open the page |
| `scripts/local.sh log` | follow the server's output |
| `scripts/local.sh restart` | stop, then start |
| `scripts/local.sh stop` | stop the server and every model server and job it started, and wait until their memory is free |
| `scripts/local.sh start --model <id>` | start with another header teacher; anything after `start` goes to `p2a-serve` |

The teachers are started from the page (Generate and annotate). One machine holds every model, so a model starts only when it fits beside those running (`serve/local.py`, `fits`); the page says what to stop otherwise. Train and Evaluate jobs run one at a time, and stop the model servers they need room from. On a remote GPU machine, forward the port printed (`ssh -L <port>:localhost:<port> <machine>`) and open the URL with its token.

**One NVIDIA GPU.** The teachers load one at a time in BF16, each with its own share of the GPU (weights plus a KV cache for one full 32,768 token request). A round of generation loads each teacher about twice, 1 to 2 minutes each, so a round takes some minutes whatever its size. LoRA and aLoRA train; every system is scored.

**Apple silicon.** Every model runs at 4 bits through MLX (`serve/mlx_server.py`, an OpenAI compatible server). Qwen3.8 27B and Gemma 4 31B have no MLX build from their makers; convert them once from their official weights with `env_mlx/bin/python scripts/convert_mlx.py` (it needs their full weights, about 120 GB, downloaded once). Granite uses IBM's own MLX builds. `pipeline/backends.MLX_MODELS` maps each model to its build. LoRA trains with mlx-lm; aLoRA is not offered.

The same flow also runs from the command line on a Mac, without the page: `env_mlx/bin/python scripts/demo_mlx.py --help`.

## On a SLURM cluster: `scripts/demo.sh` and `scripts/connect.sh`

The server runs on a login node (no GPU), and each model and job is a SLURM job on one GPU. The login and GPU nodes must share the file system the checkout and `~/.prompt2adapter` are on, since each job writes its node and port there for the server to read.

Configure once: copy `configs/cluster.example.yaml` to `configs/cluster.yaml` and set the account, partition, QOS and GPU type your cluster needs. `python -m prompt2adapter.serve.cluster` prints the flags every job will ask for. Each job asks for one GPU; the BF16 models need 80 GB or more.

On the login node:

| command | does |
|---|---|
| `scripts/demo.sh` | start the server in a tmux session (it keeps running after you log out), queue the header's teacher, and print the line to run on your laptop |
| `scripts/demo.sh start --no-gpu` | the server only; start teachers from the page |
| `scripts/demo.sh log` | the server's output (Ctrl-b d to leave it running) |
| `scripts/demo.sh restart` | restart the server, keeping the GPU jobs |
| `scripts/demo.sh restart --gpu` | restart the GPU jobs as well |
| `scripts/demo.sh stop` | stop the server and every GPU job it started, and any of this demo's model jobs no record points to |

On the laptop, from a checkout of this repository, run the line `demo.sh` printed:

    scripts/connect.sh you@login-node

It opens one ssh connection, reads the server's port and token, forwards the port and opens the page. Keep it running while you use the page; afterwards `scripts/connect.sh` alone is enough.

## Access

The server listens on 127.0.0.1 only. Every request needs the token in the state directory's `token` (the link the scripts open carries it once; the page keeps it in a cookie), and each model server requires the API key in `api_key`, which only the demo server sends. Both are readable only by their owner. The port is 8000 plus the user's id modulo 1000, or another free port.

## Without the page

The steps are also commands, in the environment `./build_env.sh` or `./build_env_mlx.sh` builds:

| step | command |
|---|---|
| a run's splits from a recorded split | `p2a-splits --run RUN --full data/<task>/full --recorded data/<task>` |
| training rows and stage configs | `p2a-export rows --run RUN`, then `p2a-export configs --run RUN --base granite-4.2-8b` |
| rows to Parquet, then an adapter (CUDA) | `p2a-transform --config RUN/train/<task>/<base>/<kind>/transform.yaml`, then `p2a-train --config .../train.yaml` |
| an adapter (MLX) | `p2a-mlx-train prepare --run RUN --base granite-4.2-8b`, then `p2a-mlx-train train ...` |
| predictions on test | `p2a-predict --run RUN --base <base> [--thinking] [--adapter DIR --name <kind>] [--backend vllm\|mlx\|transformers]` |
| the report | `p2a-report --run RUN` |

On a cluster, a GPU step runs as `sbatch [flags] scripts/slurm/gpu_job.sbatch <command>`.

## The example tasks' data

The recorded splits under `data/<task>/` hold ids and labels, not text. Each split script downloads its public source, rebuilds the split, and with `--full-out` writes the rows with text, which the demo reads:

    python scripts/split_civil_comments.py --out-dir data/civil_comments --full-out data/civil_comments/full
    git clone https://github.com/IBM/mt-rag-benchmark /tmp/mt-rag-benchmark
    python3 -I scripts/split_mtrag_answerability.py --mtrag-dir /tmp/mt-rag-benchmark --sources mtrag-human \
        --recorded data/mtrag_answerability_v2 --full-out data/mtrag_answerability_v2/full

The MTRAG command writes the text of exactly the recorded ids, checked against MTRAG's files (their SHA-256 sums are in the manifest). `p2a-splits` and the Evaluate step's "Use the task's recorded test" check the full rows' ids against the recorded ones. `scripts/export_test_sets.py` writes each recorded test as a file to upload (see `demo/README.md`).
