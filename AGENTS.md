# Guide for coding agents

Read this before changing the code, and read the section of `docs/design.md` for the step you are changing.

## Layout

| path | what | imports torch |
|---|---|---|
| `src/prompt2adapter/serve/` | the demo server (`app.py`), its steps (`loop.py`, `seeds.py`, `review.py`, `train.py`, `evaluate.py`, `compare.py`, `testset.py`, `baseline.py`, `wording.py`, `advice.py`), model servers and jobs (`backend.py`, `cluster.py`, `local.py`, `local_loop.py`, `mode.py`, `mlx_server.py`), and the page (`static/`) | never |
| `src/prompt2adapter/pipeline/` | contract, rendering, splits, export, model backends, prediction, scoring, report, MLX training | only inside functions that run in jobs |
| `src/prompt2adapter/stages/generation/`, `stages/annotation/` | write requests, teachers and the vote, filters; annotation tasks and certification | no |
| `src/prompt2adapter/stages/transform.py`, `train.py`, `transformation/`, `training/` | rows to Parquet, and the training loop; run only inside GPU jobs | yes |
| `configs/prompts/teacher.yaml` | every teacher prompt and the sampling settings | |
| `configs/cluster.example.yaml` | the template for every SLURM setting | |
| `demo/` | example flows and the model list | |
| `tasks/`, `data/` | the example tasks' contracts, and their recorded splits as ids and labels (`<split>.ids.jsonl`); the text is never committed | |
| `scripts/` | start and stop the demo, SLURM job scripts, data preparation (`prepare_data.py`), MLX conversion | |

## Setup and checks

- `./build_env.sh` builds `./env` (CUDA). `./build_env_mlx.sh` builds `./env_mlx` (Apple silicon, or MLX on a Linux CPU for checking).
- The server must import in either environment: `env/bin/python -c "import prompt2adapter.serve.app"`.
- Lint with `ruff check src scripts` (the `dev` extra), and check that the page scripts parse: `uv run --no-project --with esprima scripts/check_page.py`.
- To work on the page without a GPU, start the server with `--local` and no teachers: every step renders, and model actions report that the model is not ready.
- There is no test suite yet. When you change a pure function (contract parsing, rendering, `writing.parse_input`, the vote, filters, scoring, `wording.parse_rule`), check it by hand on a small input, and say that you did.

## Rules the code relies on

- **The demo server never imports torch, transformers or vLLM at module level**, because a login node may kill a process that loads torch. Model work runs in jobs or model servers. Read safetensors headers as JSON (`backends.safetensors_keys`), not through a framework.
- **Labeling is greedy and constrained.** Teachers labeling, the prompted student and every adapter use temperature 0, with the label names as the only allowed output unless the model thinks. Writing requests send no temperature, top p or top k, so each model's own `generation_config.json` applies; do not add sampling settings to them.
- **Adapters train on the prompt they are scored on** (`contract.prompt_text` over `render.render`). Do not change one without the other.
- **The writer's target is only intent.** A row's label is the teachers' blind majority or the person's label, never the target.
- **A run's files are its state.** Every step reads and writes `runs/<task>/<run>/`, and all three run modes write the same files. Prefer adding a field to a record over adding a file, and keep old fields readable.
- **Frozen states are enforced.** The seed box and generation freeze when certification starts, and a test set with predictions cannot gain rows. Call `loop.check_open` or `testset.check_open` before writing.
- **Nothing site specific in code.** Accounts, partitions, QOS, GPU types, memory, time limits and node names belong in `configs/cluster.yaml`, read through `serve/cluster.py`. Keep host names, user names, absolute paths and internal service names out of the repository entirely.
- **One vLLM version**, pinned in `pyproject.toml` and `requirements/requirements-cuda.txt`, for every model server and job.

## Conventions

- Every source file starts with the SPDX header (`Copyright IBM Corp. 2026`, `SPDX-License-Identifier: Apache-2.0`); see `CONTRIBUTING.md`.
- Commits are signed off (`git commit -s`); the DCO check refuses a pull request without it.
- Comments and docstrings say what the code does and why, in plain formal English. No dates, job ids, run names or history of how the code came to be; that belongs in commit messages.
- No em or en dashes and no arrows in prose; no hyphenated compound modifiers. Full words in new identifiers.
- Page scripts are plain JavaScript with no build step. Avoid syntax the parser check rejects, such as `??`; use `x == null ? y : x`.
- New API routes go in `serve/app.py` behind `Depends(authorized)`, return JSON, and raise `HTTPException` with a message the page can show.
- Put a function beside the rest of its step's code; add a module only when there is a reason to.

## Where to change things

| to | change |
|---|---|
| add an example task | a contract in `tasks/<task>/contract.yaml`, a flow in `demo/flows/<task>.yaml`, and, for a recorded test, a split script writing `data/<task>/` (ids) and `data/<task>/full/` (text) |
| add or swap a teacher | `stages/generation/teachers.py` (`SHORTLIST`) and `demo/serve_models.yaml`; on MLX, `pipeline/backends.MLX_MODELS` |
| add a student | `pipeline/bases.py` (its aLoRA invocation string and kinds) and `demo/serve_models.yaml` |
| change a teacher prompt | `configs/prompts/teacher.yaml`, then regenerate `docs/teacher_prompts.md` with `scripts/render_teacher_prompts.py` |
| change training settings | `pipeline/export.stage_configs` (CUDA) or `pipeline/mlx_train.py` (MLX) |
| support another cluster | `configs/cluster.yaml` only; if a setting is missing, add it to `serve/cluster.Settings` and the example file |
| change a model server's flags | `scripts/slurm/vllm_serve.sbatch`, which the cluster and the local vLLM engine both run |

## What not to do

- Do not commit model weights, run directories, logs, `configs/cluster.yaml`, the `full/` text of a split, or credentials.
- Do not add a dependency outside `pyproject.toml`'s `dependencies` and extras, or one that is not on public PyPI. The version is in `VERSION` only.
- Do not send task data to a hosted service: every model runs on the user's own hardware. If a judge model is ever added, make it a hosted or self hosted OpenAI compatible endpoint, with its base URL, model and key variable set in config, and off by default.
