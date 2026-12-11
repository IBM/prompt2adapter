# prompt2adapter

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2612.08325-b31b1b.svg)](https://arxiv.org/abs/2612.08325)

A system that turns a task description and a few labeled examples into small adapters on a
student model, and measures each adapter against prompting that same student.

Three open weight teachers of different families write training data and label every row blind.
A person reviews the rows as they arrive and may certify the teachers' labels with a sequential
test. LoRA and aLoRA adapters are trained on the result and scored against the prompted student,
with thinking on and off, on quality and on the output tokens and seconds each decision takes.

Everything runs in a browser page, in one of three places, with no hosted model:

| where | models run with | adapters |
|---|---|---|
| a SLURM cluster, one GPU per model | vLLM, BF16 | LoRA, aLoRA |
| one machine with an NVIDIA GPU | vLLM, BF16 | LoRA, aLoRA |
| one Apple silicon Mac | MLX, 4 bit | LoRA |

## Screencast

A walk through the toxic comments task on an Apple silicon laptop, from describing the task to
comparing the prompted student and the adapter on one comment.

https://github.com/user-attachments/assets/649464c5-2eff-4586-a525-c6dab1f415ed



## Citation

If you use `prompt2adapter` in your work, please cite the [paper](https://arxiv.org/abs/2612.08325)

```bibtex
@misc{tran2026prompt2adapter,
  title         = {prompt2adapter: From a Task Description to a System 1.5 Adapter},
  author        = {Tran, Khoi-Nguyen and Reiss, Frederick and Danilevsky, Marina},
  year          = {2026},
  eprint        = {2612.08325},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.08325}
}
```

and the code

```bibtex
@software{tran2026prompt2adapter_code,
  title   = {prompt2adapter: From a Task Description to a System 1.5 Adapter},
  author  = {Tran, Khoi-Nguyen and Reiss, Frederick and Danilevsky, Marina},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/IBM/prompt2adapter},
  license = {Apache-2.0}
}
```

## The five steps

1. **Describe the task.** A description, an instruction, labels with definitions, and optionally
   a few examples. The header's teacher can test the description on sample rows and suggest
   clearer wording.
2. **Generate and annotate.** Starting from your seeds, the teachers (Granite 4.2 30B, Gemma 4
   31B, Qwen3.8 27B) write rows, and each labels every row blind. You review rows as they arrive,
   in one of three modes, and may certify the teachers' labels.
3. **Train.** LoRA and aLoRA on the student: Granite 4.2 8B by default, or Granite 4.1 8B, Gemma 4
   12B or Qwen3.8 27B. Earlier versions are kept and scored too.
4. **Evaluate.** Choose a test set: upload one, use the task's recorded split, or have a model
   write inputs that you label. Every system is scored with 95% intervals, paired against the
   prompted student with thinking on, and shown with its tokens and seconds per decision.
5. **Compare.** One input, answered side by side by the teachers, the prompted student and each
   adapter.

Two example tasks ship with the demo: toxic comments, on
[Civil Comments](https://huggingface.co/datasets/google/civil_comments), and answerability, on
[MTRAG](https://github.com/IBM/mt-rag-benchmark).

## Datasets are not shipped

This repository does not include the example datasets' text. Each dataset stays under its own
licence (Civil Comments CC0 1.0, MTRAG Apache 2.0) and is downloaded from its maintainers' release,
so you obtain it under that licence. What ships in `data/<task>/*.ids.jsonl` is only the id and
label of each example in our splits, with the pinned source revision and checksums, so the same
splits can be rebuilt exactly. `scripts/prepare_data.py` downloads the sources and rebuilds the
text (see [A first run](#a-first-run) and [data/README.md](data/README.md)). The only dataset text
in the repository is a few quoted examples: four Civil Comments comments in the toxic comments flow,
and one MTRAG conversation rendered in [docs/teacher_prompts.md](docs/teacher_prompts.md).

## Requirements

| | Apple silicon | one NVIDIA GPU | SLURM cluster |
|---|---|---|---|
| tested on | MacBook Pro, M5 Max, 64 GB | one H200 (141 GB), Linux | H200 nodes, one GPU per job |
| minimum | an M series Mac with 64 GB | one GPU with 80 GB, CUDA 13 driver | GPUs with 80 GB; a login node; a file system shared by the login and GPU nodes |
| disk for models | about 55 GB, plus 120 GB while converting two teachers | about 200 GB | about 200 GB, in a cache every node reads |
| software | [uv](https://docs.astral.sh/uv/), git | uv, git | uv, git, tmux on the login node, ssh from your laptop |

uv installs Python 3.12. Download every model before you start: model servers and jobs run
offline.

## Install

```bash
git clone https://github.com/IBM/prompt2adapter.git
cd prompt2adapter
./build_env.sh           # ./env: CUDA, for one NVIDIA GPU or a SLURM cluster (about 10 minutes)
./build_env_mlx.sh       # ./env_mlx: Apple silicon
```

Each script builds an environment with uv, installs this package into it in editable mode, and
checks that the core imports work. `./build_env.sh` installs against
`requirements/requirements-cuda.txt` and, on a Mac, `./build_env_mlx.sh` against
`requirements/requirements-mlx.txt`, the exact versions the demo was run with.

## Models

On CUDA, download the teachers and the default student:

```bash
for m in ibm-granite/granite-4.2-30b google/gemma-4-31B-it Qwen/Qwen3.8-27B ibm-granite/granite-4.2-8b; do
    env/bin/hf download "$m"
done
```

On Apple silicon, download IBM's MLX builds of Granite, and convert the other two teachers once:

```bash
env_mlx/bin/hf download ibm-granite/granite-4.2-30b-q4-mlx
env_mlx/bin/hf download ibm-granite/granite-4.2-8b-q4-mlx
env_mlx/bin/python scripts/convert_mlx.py
```

Qwen3.8 27B and Gemma 4 31B have no official MLX build, so `convert_mlx.py` downloads their
official weights at a pinned revision and converts them to 4 bits. The downloaded weights can be
deleted afterwards.

Optional, on CUDA: gpt-oss 120B and 20B write test sets from a family other than the teachers',
and Granite 4.1 8B, Gemma 4 12B and Qwen3.8 27B can be students. Each is offered once it is
downloaded.

## On one machine

```bash
scripts/local.sh
```

The server and every model run on this machine, with vLLM where there is an NVIDIA GPU and MLX
otherwise. On a Mac the page opens; elsewhere the script prints its address. If the machine is
remote, forward the printed port (`ssh -L <port>:localhost:<port> <machine>`) and open the
address. `scripts/local.sh stop` stops the server and everything it started.

## On a SLURM cluster

On the login node:

```bash
cp configs/cluster.example.yaml configs/cluster.yaml   # set your account, partition, QOS, GPU type
env/bin/python -m prompt2adapter.serve.cluster         # prints the flags each job will use
scripts/demo.sh                                        # starts the server; prints a connect command
```

On your laptop, in a checkout of this repository, run the command `demo.sh` printed:

```bash
scripts/connect.sh you@login-node
```

It forwards the server's port over ssh and opens the page. `scripts/demo.sh stop` stops the
server and every GPU job it started.

## A first run

1. Prepare the example tasks' data (about a minute; use `env_mlx/bin/python` on a Mac):

   ```bash
   env/bin/python scripts/prepare_data.py --sample 100
   ```

   It downloads Civil Comments and one MTRAG file at pinned revisions, rebuilds the text the demo
   reads in `data/<task>/full/`, and writes each recorded test, and a 100 row sample of it, to
   `demo/test_sets/` for uploading in Evaluate, with answerability's 16 seeds in `demo/seed_sets/`. Upload those files, not `data/<task>/*.ids.jsonl`,
   which hold only ids and labels.

2. In **Describe the task**, choose "Toxic comments", then **New run from the task**.
3. In **Generate and annotate**, start the teachers, generate 30 rows with "review only the
   problematic ones", and review the waiting rows.
4. In **Train**, train the LoRA.
5. In **Evaluate**, use the task's recorded test (400 rows), run the prompted student and the
   LoRA, and read the table and plots. On a Mac the prompted student with thinking on takes about
   21 minutes for 400 rows; upload `demo/test_sets/civil_comments_test_sample100.jsonl` instead.
6. In **Compare**, pick a test row and run every system on it.

## Reference models

The release compares adapters only with prompting the student. To add a reference model of your
own, for example a decision model for research comparison, write its predictions to
`runs/<task>/<run>/predictions/test/<student>.<name>.jsonl` in the format `p2a-predict` writes. The
Evaluate table and the report include every prediction file there. Use such a model under its own
licence.

## Documentation

| file | for |
|---|---|
| [docs/running.md](docs/running.md) | every command, local and cluster operation, the command line steps |
| [docs/reproduce.md](docs/reproduce.md) | how to check the paper's numbers: a 10 minute check on a Mac, and the full recipe |
| [docs/design.md](docs/design.md) | the architecture, each step in detail, and the design decisions |
| [docs/teacher_prompts.md](docs/teacher_prompts.md) | every teacher prompt, rendered for answerability |
| [docs/data/](docs/data/) | how each example task's split was built |
| [DATA.md](DATA.md) | every dataset and model, with its source and licence |
| [AGENTS.md](AGENTS.md) | guidance for coding agents working on this repository |

## Development

```bash
uv pip install --python env/bin/python -e '.[cuda,dev]'
env/bin/ruff check src scripts
uv run --no-project --with esprima scripts/check_page.py
```

## Related work

The closest systems turn text about a task straight into an adapter with a hypernetwork, without
training data or training: [Text-to-LoRA](https://arxiv.org/abs/2506.06105) from a task
description, [Doc-to-LoRA](https://pub.sakana.ai/doc-to-lora/) from a document,
[Drag-and-Drop LLMs](https://arxiv.org/abs/2506.16406) from example prompts, and
[Skill-to-LoRA](https://arxiv.org/html/2606.16769v1) from an agent's skill description.
prompt2adapter instead generates and reviews training data, trains on it, and measures every
adapter against prompting the same student.

## License

Apache-2.0. See `LICENSE` and `NOTICE`. Every model the demo serves is Apache 2.0 (gpt-oss also
under OpenAI's usage policy), which permits training on its outputs; an adapter you train carries
its student's licence. `DATA.md` lists each dataset's and model's licence. Contributions are
governed by `CONTRIBUTING.md`.
