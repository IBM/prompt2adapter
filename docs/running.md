# Running prompt2adapter

Every command for running the demo, on one machine or on a SLURM cluster, and the same steps without the page. Setup is in the [README](../README.md); the design is in [design.md](design.md).

## Where files go

| what | where | change with |
|---|---|---|
| runs, one directory per run | `runs/<task>/<run>/` | `P2A_HOME` moves runs, logs and configs together |
| model server and job logs | `logs/` | `P2A_HOME` |
| cluster settings | `configs/cluster.yaml` | `P2A_CLUSTER_CONFIG` |
| server state: access token, API key, job records, saved flows | `~/.prompt2adapter/serve/`, or `.../serve/local/` in local mode | `P2A_SERVE_STATE` |
| models | the Hugging Face cache | `HF_HUB_CACHE` |

## On one machine

`scripts/local.sh` runs the server and every model on the machine it is started on, with no scheduler. It uses vLLM from `./env` when `nvidia-smi` finds a GPU, and MLX from `./env_mlx` otherwise. Set `P2A_ENGINE=vllm` or `P2A_ENGINE=mlx` to choose.

| command | does |
|---|---|
| `scripts/local.sh` | start the server, or show it if it is running, and open the page |
| `scripts/local.sh log` | follow the server's output |
| `scripts/local.sh restart` | stop, then start |
| `scripts/local.sh stop` | stop the server and every model and job it started, and wait until their memory is free |
| `scripts/local.sh start --model <id>` | start with another header teacher; arguments after `start` go to `p2a-serve` |

Start the teachers from the page, in Generate and annotate. A model starts only when it fits in memory beside the ones already running; otherwise the page says which to stop. Train and Evaluate jobs run one at a time and stop the model servers they need room from.

**One NVIDIA GPU.** The teachers run in BF16, one at a time, each with its own share of the GPU. Each teacher is loaded about twice per generation round, at 1 to 2 minutes a load, so a round takes several minutes whatever its size. LoRA and aLoRA both train.

**Apple silicon.** Every model runs at 4 bits through MLX (`serve/mlx_server.py`, an OpenAI compatible server). Granite uses IBM's MLX builds; `scripts/convert_mlx.py` makes the Qwen and Gemma builds. Only LoRA trains. The same flow also runs without the page: `env_mlx/bin/python scripts/demo_mlx.py --help`.

## On a SLURM cluster

The server runs on a login node, and each model and job is a SLURM job with one GPU. Each job writes its node and port to the state directory, so the login and GPU nodes must share the file system that holds the checkout and `~/.prompt2adapter`.

Configure once: copy `configs/cluster.example.yaml` to `configs/cluster.yaml` and fill in what your cluster requires. `env/bin/python -m prompt2adapter.serve.cluster` prints the flags each job will use.

On the login node:

| command | does |
|---|---|
| `scripts/demo.sh` | start the server in tmux, which keeps it running after you log out; queue the header's teacher; print the command to connect |
| `scripts/demo.sh start --no-gpu` | start only the server; start teachers from the page |
| `scripts/demo.sh log` | attach to the server's output (Ctrl-b d detaches) |
| `scripts/demo.sh restart` | restart the server, keeping the GPU jobs |
| `scripts/demo.sh restart --gpu` | restart the GPU jobs too |
| `scripts/demo.sh stop` | stop the server and every GPU job it started |

On your laptop, in a checkout of this repository, run the command `demo.sh` printed:

    scripts/connect.sh you@login-node

It first brings your checkout up to date with `main` (fast forward only, and skipped when the checkout is on another branch, has uncommitted changes, or `P2A_NO_PULL=1` is set), so the scripts match the server's. Then it opens one ssh connection, forwards the server's port and opens the page signed in. Keep it running while you use the page. Later, `scripts/connect.sh` alone reconnects.

## Access

The server listens on 127.0.0.1 only, on port 8000 plus your user id modulo 1000 (or another free port). Every request needs the token in the state directory's `token` file; the scripts open the page with it, and the page keeps it in a cookie. Each model server requires the key in `api_key`, which only the demo server sends. Both files are readable only by you.

## Without the page

Each step is also a command, in `./env` or `./env_mlx`:

| step | command |
|---|---|
| copy a recorded split into a run | `p2a-splits --run RUN --full data/<task>/full --recorded data/<task>` |
| write training rows and configs | `p2a-export rows --run RUN`, then `p2a-export configs --run RUN --base granite-4.2-8b` |
| train on CUDA | `p2a-transform --config RUN/train/<task>/<base>/<kind>/transform.yaml`, then `p2a-train --config .../train.yaml` |
| train on MLX | `p2a-mlx-train prepare --run RUN --base granite-4.2-8b`, then `p2a-mlx-train train --run RUN --base granite-4.2-8b` |
| predict on test | `p2a-predict --run RUN --base <base> [--thinking] [--adapter DIR --name <kind>] [--backend vllm\|mlx\|transformers]` |
| write the report | `p2a-report --run RUN` |

On a cluster, run a GPU step as `sbatch <flags> scripts/slurm/gpu_job.sbatch <command>`.

## The example tasks' text

The repository does not ship the datasets' text: `data/<task>/<split>.ids.jsonl` holds ids and labels only. One command downloads the public sources at pinned revisions and rebuilds the rest:

    env/bin/python scripts/prepare_data.py [--tasks civil_comments answerability] [--sample N]

It writes the text the demo reads to `data/<task>/full/`, checking it against the recorded ids, and each recorded test as a file to upload in Evaluate to `demo/test_sets/` (see `demo/README.md`). `--sample N` adds an N row sample of each test. It runs the per task scripts, which can also be run alone: `split_civil_comments.py`, `split_mtrag_answerability.py` and `export_test_sets.py`.

Upload a file from `demo/test_sets/`, not from `data/<task>/`: the recorded splits have no inputs, so their rows are refused.
