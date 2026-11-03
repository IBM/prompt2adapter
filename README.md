# prompt2adapter

prompt2adapter turns a task description and a handful of labeled examples into small adapters on a fixed student model, and measures each one against prompting that same student. Three open weight teachers of different families write the training data and label every row blind; a person reviews the rows as they arrive and may certify the teachers' labels with a sequential test. LoRA and aLoRA adapters are then trained and scored against the prompted student, thinking on and off, in quality and in the output tokens and seconds each decision takes.

The whole flow runs in a browser, in one of three places, with the same page and the same five steps:

| where | engine | adapters |
|---|---|---|
| a SLURM cluster, one GPU per model | vLLM, BF16 | LoRA, aLoRA |
| one machine with one NVIDIA GPU | vLLM, BF16 | LoRA, aLoRA |
| one Apple silicon Mac, with no GPU cluster and no hosted model | MLX, 4 bit | LoRA |

## The five steps

1. **Describe the task**: a description, labels with definitions, an instruction, and optionally a few examples. The header's teacher can check the description with sample rows and suggest clearer wording.
2. **Generate and annotate**: the person's seeds; the three teachers (Granite 4.2 30B, Gemma 4 31B, Qwen3.8 27B) write rows from them and each labels every row blind; the person reviews rows as they arrive, in one of three modes, and may certify the teachers' labels.
3. **Train**: LoRA and aLoRA on the student (Granite 4.2 8B by default; Granite 4.1 8B, Gemma 4 12B and Qwen3.8 27B are offered). Earlier versions are kept and scored.
4. **Evaluate**: a test set the person uploads, takes from the task's recorded split, or has a model write and then labels; the prompted baseline under the person's prompt; every system scored with intervals, paired against the thinking baseline, with tokens and seconds per decision.
5. **Compare**: one instance, answered side by side by the teachers, the prompted student and each adapter.

Two example tasks ship with the demo: answerability ([MTRAG](https://github.com/IBM/mt-rag-benchmark)) and toxic comments ([Civil Comments](https://huggingface.co/datasets/google/civil_comments)). The design is in [docs/design.md](docs/design.md); operation in detail is in [docs/running.md](docs/running.md).

## Requirements

What each mode was tested on, and what it needs.

| | Apple silicon | one NVIDIA GPU | SLURM cluster |
|---|---|---|---|
| tested on | MacBook Pro, M5 Max, 64 GB unified memory, macOS 26 | one NVIDIA H200 (141 GB), Linux | H200 nodes, one GPU per job |
| minimum | an M series Mac with 64 GB | one GPU with 80 GB or more, a CUDA 13 driver | GPU nodes with 80 GB or more per GPU; a login node; a file system shared by the login and GPU nodes |
| disk for models | about 70 GB of MLX builds, and about 120 GB once while converting two teachers | about 300 GB of BF16 weights | the same, in a cache every node reads |
| software | [uv](https://docs.astral.sh/uv/), git | uv, git | uv, git, tmux on the login node; ssh from your laptop |

All three modes use Python 3.12, which uv installs. Each model must be in the Hugging Face cache (`HF_HUB_CACHE`) before it is used, since model servers and jobs run offline.

## Setup

```bash
git clone https://github.ibm.com/kndtran/prompt2adapter-external.git prompt2adapter
cd prompt2adapter
```

### Apple silicon

```bash
./build_env_mlx.sh                          # ./env_mlx: this package with MLX
env_mlx/bin/hf download ibm-granite/granite-4.2-30b-q4-mlx
env_mlx/bin/hf download ibm-granite/granite-4.2-8b-q4-mlx
env_mlx/bin/python scripts/convert_mlx.py   # Qwen3.8 27B and Gemma 4 31B to 4 bit MLX, once
scripts/local.sh                            # starts the server and opens the page
```

`convert_mlx.py` downloads the two teachers' official weights at a pinned revision and converts them, since their makers publish no MLX build; it records the source beside each conversion.

### One NVIDIA GPU

```bash
./build_env.sh                              # ./env: this package with vLLM and the trainers, about 10 minutes
for m in ibm-granite/granite-4.2-30b google/gemma-4-31B-it Qwen/Qwen3.8-27B ibm-granite/granite-4.2-8b; do
    env/bin/hf download "$m"
done
scripts/local.sh                            # starts the server and prints the page's address
```

On a remote machine, forward the port it prints (`ssh -L <port>:localhost:<port> <machine>`) and open the address with its token.

### SLURM cluster

On the login node:

```bash
./build_env.sh
for m in ibm-granite/granite-4.2-30b google/gemma-4-31B-it Qwen/Qwen3.8-27B ibm-granite/granite-4.2-8b; do
    env/bin/hf download "$m"
done
cp configs/cluster.example.yaml configs/cluster.yaml   # set account, partition, QOS, GPU type
env/bin/python -m prompt2adapter.serve.cluster         # shows what each job will ask for
scripts/demo.sh                                        # starts the server in tmux and prints the line below
```

On your laptop, from a checkout of this repository:

```bash
scripts/connect.sh you@login-node
```

It forwards the server's port over ssh and opens the page. `scripts/demo.sh stop` stops the server and every GPU job it started.

### Optional models

gpt-oss 120B and 20B write test sets from a family other than the teachers', and are offered in the Evaluate step when they are in the cache (`demo/serve_models.yaml`). Granite 4.1 8B, Gemma 4 12B and Qwen3.8 27B are offered as students when cached.

## A first run

1. Build the example task's text: `python scripts/split_civil_comments.py --out-dir data/civil_comments --full-out data/civil_comments/full` (it downloads Civil Comments; about 30 seconds).
2. In **Describe the task**, choose "Toxic comments", then **New run from the task**.
3. In **Generate and annotate**, start the teachers, generate 30 rows with "review only the problematic ones", and review what is waiting.
4. In **Train**, train the LoRA.
5. In **Evaluate**, use the task's recorded test (400 rows), run the prompted student and the LoRA, and read the table and plots. On a Mac, the thinking baseline on 400 rows takes about 15 minutes; `python scripts/export_test_sets.py --tasks civil_comments --sample 100` writes a 100 row sample to upload instead.
6. In **Compare**, pick a test row and run every system on it.

For answerability, write its text from an MTRAG checkout first, as described in [docs/data/mtrag_answerability.md](docs/data/mtrag_answerability.md).

## Repository layout

| path | what |
|---|---|
| `src/prompt2adapter/serve/` | the demo server and page |
| `src/prompt2adapter/pipeline/` | contract, splits, export, model backends, prediction, scoring, report |
| `src/prompt2adapter/stages/` | generation, annotation and certification; rows to Parquet; the training loop |
| `configs/` | the teacher prompts (`prompts/teacher.yaml`) and the cluster settings template |
| `demo/` | example flows and the model list |
| `tasks/`, `data/` | the example tasks' contracts and recorded splits (ids and labels only) |
| `scripts/` | start and stop the demo, SLURM job scripts, split builders, MLX conversion |
| `docs/` | design, running, teacher prompts, data cards |

## Reference models

The release compares adapters against prompting the student. A reference model of your own, such as a decision model for research comparison, can be added by writing its predictions to `runs/<task>/<run>/predictions/test/<student>.<name>.jsonl` in the format `p2a-predict` writes; Evaluate's table and the report include every prediction file there. Use such a model under its own licence.

## Licences

The code is Apache 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). The models and datasets have their own licences, listed in [DATA.md](DATA.md). Every model the demo serves is Apache 2.0 (gpt-oss also under OpenAI's usage policy), which permits training on its outputs. An adapter you train is a derivative of its student and carries the student's licence.

## Citation

See [CITATION.cff](CITATION.cff).

## Related work

The closest systems turn text about a task into an adapter with a hypernetwork, with no training data and no training: [Text-to-LoRA](https://arxiv.org/abs/2506.06105) from a task description, [Doc-to-LoRA](https://pub.sakana.ai/doc-to-lora/) from a document, [Drag-and-Drop LLMs](https://arxiv.org/abs/2506.16406) from example prompts, and [Skill-to-LoRA](https://arxiv.org/html/2606.16769v1) from an agent's skill description. prompt2adapter instead generates and reviews training data, trains on it, and measures every adapter against prompting the same student.
