# prompt2adapter: design

What the system does, how it is built, the workflow a person follows through the demo, and the decisions behind each step. Operating instructions are in [running.md](running.md); the teacher prompts are in [teacher_prompts.md](teacher_prompts.md); the example tasks' data are described in [data/](data/).

## 1. Goal and scope

A person has a classification decision to make many times (is this question answerable from these documents; is this comment toxic) and a capable model that makes it well when prompted, but slowly: a prompted model that reasons first spends about a thousand output tokens per decision. prompt2adapter turns a task description and a handful of labeled examples into small adapters on that same model, the student, which make the decision in a few tokens, and measures each adapter against prompting the student.

| | prompt2adapter |
|---|---|
| input | a task specification the person writes: a description, an instruction, labels with definitions, an input shape, a headline label, and a few labeled examples |
| output | LoRA and aLoRA adapters on a fixed student, and the measurement of each against prompting that student |
| data | written by three open weight teachers of different families, each labeling every row blind |
| person | writes the seeds, reviews rows as they arrive, may certify the teachers' labels, chooses the test set and the baseline's prompt |
| comparison | against the prompted student itself, thinking on and off, with tokens and seconds per decision |
| where it runs | a SLURM cluster, one machine with an NVIDIA GPU of 80 GB or more, or one Apple silicon laptop, with no hosted model |

## 2. Architecture

### Components

```
 laptop                    login node (no GPU)                         GPU nodes (one GPU per job)
 browser  ── ssh tunnel ── p2a-serve (FastAPI, in tmux)   ── HTTP ──   vLLM: teacher 1, 2, 3
 (scripts/connect.sh)      │ serves the page and its API               vLLM: test writer (optional)
                           │ starts, polls and stops SLURM jobs        vLLM: student with LoRA (Compare)
                           │ sends every model request                 training job, one per adapter kind
                           └ reads and writes runs/<task>/<run>/       prediction job, one per system
```

- **The server** (`serve/app.py`, `p2a-serve`) is bound to 127.0.0.1 behind a per user token. On a cluster it holds no model: it starts every model as a SLURM job, learns each job's node and port from a file the job writes to the shared file system, and sends requests over HTTP with a per user API key. It never imports torch, so it runs on a login node.
- **Model servers** (`scripts/slurm/vllm_serve.sbatch`): one vLLM server per model on one GPU, with the model family's reasoning parser. Each teacher has one job, shared by every request that needs it.
- **Jobs** (`scripts/slurm/gpu_job.sbatch`): training (one job per adapter kind) and prediction on the test set (one job per system).
- **Cluster settings** (`serve/cluster.py`, `configs/cluster.yaml`): the account, partition, QOS, GPU type, memory and time limits every job asks for. With several placements listed, each job goes where `sbatch --test-only` estimates it starts first, and one pending on a GPU limit for a minute moves to the next.
- **The page** (`serve/static/`): one HTML page with plain JavaScript, one view per step, polling the server for job state. Long work runs as server side tasks or jobs, so leaving or reloading the page loses nothing.

### Run modes

| piece | SLURM cluster | one NVIDIA GPU (`--local --engine vllm`) | Apple silicon (`--local --engine mlx`) |
|---|---|---|---|
| teachers | three vLLM jobs, one GPU each, BF16 | the same models in BF16, one loaded at a time, each with its share of the GPU | the same models at 4 bits through MLX, one loaded at a time |
| student | vLLM job | vLLM process | its 4 bit MLX build |
| training | LoRA and aLoRA, one job per kind | LoRA and aLoRA, one local process at a time | LoRA only, through mlx-lm, learning rate 1e-5 |
| evaluation | one job per system | one local process per system | one local process per system |
| scheduling | `serve/cluster.py` | none: models and jobs take turns, and stopping one frees its memory (`serve/local.py`) | the same |

The three share one generation loop, one set of run files and one job record format; runs are named `demo_cluster_<n>` or `demo_local_<n>`, and every row and prediction records its backend. In local mode generation goes by teacher (`serve/local_loop.py`): each teacher writes its share, then each labels every row, five model loads a round with three teachers. Local memory is accounted per model (`local.fits`): weights plus a KV cache that holds one full request.

### The run as the unit of state

A run is a directory, `runs/<task>/<run>/`, and every step reads and writes files in it.

| file | written by | holds |
|---|---|---|
| `contract.yaml` | Describe the task; relabeling with a rule | the task: description, instruction, labels with definitions, input shape, headline label |
| `seeds.jsonl` | the seed box | the person's labeled examples, with each row's source |
| `seed_votes.jsonl` | measuring the teachers | each teacher's vote on each seed, under a hash of its content and the definitions |
| `generated/round_<k>/` | each generation | written rows per teacher, votes per teacher, the joined round |
| `review.json` | generation and the person | one entry per generated row: votes, majority, mode, state, the person's action |
| `filtered.jsonl` | rebuilt after every change | what trains |
| `certify.json` | certification | per stratum, the rows drawn and the person's labels |
| `train/<task>/<base>/<kind>/` | Train | stage configs, data, checkpoints, `progress.jsonl`; earlier versions in `<kind>_versions/v<N>/` |
| `adapters.json` | Train | each finished adapter's path, kind, student and prompt format |
| `test_base.jsonl`, `test_written.jsonl`, `splits/test.jsonl` | Evaluate | the test set, by source, and the rebuilt set every reader uses |
| `baseline_prompt.json` | Evaluate | the prompted baseline's template and its source |
| `predictions/test/<base>.<system>.jsonl` | prediction jobs | per row: prediction, tokens, seconds, stop reason, label probabilities, prompt |
| `evaluate/table_cache.json`, `evaluate/advice.json` | Evaluate | the scored table; the teacher's recommendations with the facts they were given |
| `demo.json`, `timing.jsonl` | the server | the run's student, backend, rounds and their modes; wall time per phase |

### Code layout

| package | role |
|---|---|
| `serve/` | the demo: `app.py` (routes), `loop.py` (seeds, generation, measuring), `local_loop.py`, `seeds.py`, `review.py`, `samples.py`, `wording.py`, `flows.py`, `train.py`, `testset.py`, `baseline.py`, `evaluate.py`, `compare.py`, `advice.py`; model servers and jobs in `backend.py`, `cluster.py`, `local.py`, `mode.py`, `mlx_server.py` |
| `stages/generation/` | write requests and records (`writing.py`), teachers and the vote (`teachers.py`), prompts (`prompts.py`), filters (`filters.py`) |
| `stages/annotation/` | the sequential test (`certify.py`), the annotation tasks (`tasks.py`) |
| `stages/transform.py`, `stages/train.py` | rows to Parquet, and the training loop (`stages/transformation/`, `stages/training/`) |
| `pipeline/` | contract, rendering, splits, export of training rows and configs, model backends (vLLM, MLX, transformers), prediction, scoring, report, MLX training |

## 3. The task contract

Every step reads one contract (`pipeline/contract.py`), so the writers, the labelers, the person, the prompted baseline and the adapters all see the same task.

| field | meaning |
|---|---|
| `description` | the person's statement of the task, shown to the writers |
| `instruction` | the instruction every labeling prompt carries before the input |
| `labels` | names, definitions and optional review keys, in display order |
| `input.render` | `conversation` (documents, turns, a last question) or `fields` (named text fields) |
| `headline_label` | the rare label whose F1 is reported beside accuracy and weighted F1 (unanswerable, toxic) |
| `adapter_output` | `label`: the adapter emits the label alone |

The labeling prompt (`configs/prompts/teacher.yaml`, `label`) is one user message with no system prompt: the instruction, the label definitions, "Answer with exactly one word: ...", then the rendered input. The teachers label with it, and the adapters train and are scored on it, so an adapter is trained on exactly the prompt it is scored with. The prompted baseline uses the person's own template (section 4.4).

Two tasks ship as example flows (`demo/flows/`):

| task | input | labels | headline label | recorded test |
|---|---|---|---|---|
| answerability | a conversation with retrieved documents | answerable, unanswerable | unanswerable | MTRAG human, 520 rows ([data](data/mtrag_answerability.md)) |
| civil_comments | one comment | toxic, civil | toxic | 400 rows of Civil Comments, balanced ([data](data/civil_comments.md)) |

## 4. Workflow

The page has five steps, then "Try the model", a chat with the header's teacher. A header across every step names the header's teacher and its state; that teacher writes samples, seed suggestions, wording suggestions, prompt drafts and recommendations.

### 4.1 Describe the task

The person picks an example flow or a saved one and edits the contract. A saved flow goes to the person's state directory, never the repository.

**Checking the description.** "Generate sample training data" has the header's teacher write 2 to 6 inputs for given target labels, then label each blind. A sample whose blind label differs from its target shows that the description or a definition reads differently from what was meant.

**Wording suggestions.** The header's teacher can propose clearer wording for the description, the instruction or a definition, keeping its meaning, and a rule for a sample it labeled differently from the label asked for. The person accepts, edits or dismisses each; accepted fields are recorded as teacher drafted (`wording` in the flow and the run), since the teachers later label with them.

### 4.2 Generate and annotate

This step makes the training data. Its principle: nothing is hidden from the person. The writers see only the seed box, and every generated row is shown with all three votes.

**The run and the student.** "New run from the task" creates a run from the open flow, with the flow's examples as its first seeds and no test set. The person chooses the student (Granite 4.2 8B by default; Granite 4.1 8B, Gemma 4 12B and Qwen3.8 27B are offered).

**The seed box.** The run's seeds are exactly the rows listed: the flow's examples, an upload or paste (JSONL or CSV in the task's input shape), a row written on the page, or rows the header's teacher writes, which wait until the person keeps them. Each row is checked against the contract; a row with a test row's input is refused. The seeds are also the person's labeled handful: the dev set on which the teachers are measured and, with enough of them, the validation fold.

**Measuring the teachers.** "Teachers against you" shows each teacher's and the majority's accuracy and headline label F1 against the person's labels, each with a 95% bootstrap interval. A vote counts only while it was cast on the row's current content under the current definitions.

**Generation.** The person asks for a number of rows (1 to 300), shared among the three teachers, and a review mode. For each row:

1. **Write.** A teacher writes one new input in the task's JSON schema (constrained by vLLM on the answer). Each request varies: a target label (balanced), 4 seeds drawn at random, a style, a difficulty (easy, or near the other label's boundary), and for a conversation task whether to include retrieved passages. The person's note and rules added to the definitions are carried in the request.
2. **Label, blind.** As soon as a row is written, all three teachers label it, not told the target: greedy and constrained to the label names, or, for a teacher set to think, parsed from the end of its reply. The target is kept only as the writer's intent.
3. **Vote.** The majority of the three is the row's label; a tie has no majority. A row is unanimous when all three agree.
4. **Place.** The row appears once its three votes are in, in the state its mode gives it:

| mode | unanimous, unflagged | split, no majority, or flagged |
|---|---|---|
| review every row | pending, for the person | pending |
| review only the problematic ones | accepted, majority label | pending |
| trust the teachers | accepted, majority label | dropped |

5. **Filter**, when the round ends: no majority; exact duplicate; near duplicate (TF-IDF cosine similarity of at least 0.90 to an earlier kept row); close to a test row or seed (at least 0.80). A row close to a test row never trains.

Writes and labels have separate concurrency on each teacher, so rows are labeled while others are still being written. Rows are saved as their votes arrive, so a server restart loses no labels, and an interrupted round can be finished without writing again.

**Review.** The person filters rows and acts on each: good, a different label, edit the content, remove, or undo. A relabel may carry a rule, appended to that label's definition; the page then offers to have the teachers relabel every row and seed under the new definition.

**What trains** (`filtered.jsonl`): rows the person marked good, relabeled or edited, with the person's label; and rows a mode accepted, with the majority label.

### Certification

Optional, for a person who will not review every row but wants a bound on the error of the teacher labels that train (`stages/annotation/certify.py`). Rows fall into strata: one per label for unanimous rows, a split stratum (not trained on), and rows the person already reviewed. Each unanimous stratum gets a Wald sequential probability ratio test on its label error rate, H0 error at most 10% against H1 error at least 25%, with both error probabilities at most 5%. The person labels 5 random rows of each open stratum at a time; a stratum is accepted, rejected, or past 200 rows called inconclusive and not trained on. The bound is on the labeling process, so the same few dozen labels certify a stratum however many rows it holds. Starting certification freezes the seeds, generation and definitions.

### 4.3 Train

Two adapter kinds on the run's student, each its own job running `stages.transform` then `stages.train` (`serve/train.py`, configs from `pipeline/export.py`):

| kind | settings |
|---|---|
| LoRA | r 16, alpha 32, dropout 0.05, all linear layers; learning rate 5e-5, cosine, 32 rows per step; 5 epochs with early stopping on validation loss, best epoch kept |
| aLoRA | the same, activated from the invocation string at the start of the assistant turn, so the base's cache for the prompt is reused; gradient checkpointing off so it can evaluate each epoch |

On MLX, LoRA trains with mlx-lm at learning rate 1e-5 (at 1e-4 the 4 bit student collapsed to one label).

Each row trains as the labeling prompt with the label alone as the completion. The validation fold is the person's labeled rows when there are at least 20 (capped at 400), otherwise a stratified tenth of the training rows with a floor of 20; the page says which. Training again keeps the replaced adapter as a numbered version, scored beside the latest.

### 4.4 Evaluate

The test set is chosen after training, so the person evaluates what was trained.

**The test set.** An upload or paste, the task's recorded test, or inputs a test writer writes and the person labels without seeing the target or any vote. Writers of another family (gpt-oss 120B and 20B) are offered, because a test written by the training data's own teachers shares its style and flatters the adapters. Test rows similar to a training row or seed are flagged, and every score is reported both on all rows and without them.

**The prompted baseline's prompt.** The person chooses the prompted student's prompt: the flow's own, the one built from the contract, one written or pasted, or one the header's teacher drafts. A template has placeholders filled per instance (`{input}`, and for a conversation `{documents}`, `{conversation}`, `{question}`). Each prediction records its prompt, and a score made under an earlier prompt is marked out of date.

**The systems.** The student prompted with thinking on (the headline baseline), with thinking off, and every adapter and version. LoRA runs through vLLM; aLoRA through transformers, since vLLM does not serve it. Every row records output tokens and seconds.

A reference model of the user's own (for example a decision model, for research comparison) is not part of the release. It can be wired in by writing its predictions to `<run>/predictions/test/<student>.<name>.jsonl` in the same format; the table and report include every prediction file there. Use such a model under its own licence.

**Scores** (`pipeline/score.py`, `pipeline/report.py`): accuracy, weighted F1 and the headline label's F1, F1 for every label, output tokens and seconds per decision, each with a 95% bootstrap interval over conversation groups or rows. Each system is paired against the thinking baseline on the same rows: the difference with its own interval and an exact McNemar p. Two plots show the metric against seconds and against output tokens per decision, on log scales.

**What to try next.** On request, the header's teacher reads the measured facts and writes three to five recommendations, each citing its numbers (`serve/advice.py`). No test row's text is sent.

### 4.5 Compare

One instance, answered side by side by each teacher, the student prompted with thinking on and off, and the student with each LoRA adapter (a student vLLM job with LoRA enabled, adapters loaded at run time). Each answer shows the label, whether it is right, the thinking, tokens and seconds. aLoRA adapters are scored only in Evaluate.

### Sampling settings

| what | sampling | why |
|---|---|---|
| labeling, predicting, Compare's answers | greedy, temperature 0, constrained to the label names unless thinking | a label is a measurement: the same input gets the same label every time |
| writing rows and seeds, samples, wording suggestions, prompt drafts, recommendations, Try the model | nothing set: each model's own `generation_config.json` (temperature 1.0 and top p 0.95 for the three teachers; top k 20 for Qwen3.8 27B, 64 for Gemma 4 31B) | writing, not measurement |
| the seed writer's temperature box | empty by default; a number from 0 to 2 overrides it for that request, and each seed records it | the one place a person chooses |

## 5. Design decisions

| decision | reason |
|---|---|
| Three teachers of three families (Granite 4.2 30B, Gemma 4 31B, Qwen3.8 27B), none thinking, all Apache 2.0 | labels from one model carry its biases; disagreement between families marks rows for a person; the licences permit training on outputs |
| Every teacher labels every row blind; the writer's target is only intent | a writer's own label agrees with its intent by construction |
| Review in three modes, row by row as rows arrive | the person spends attention where the teachers disagree, and sees every row |
| Dev is the person's seeds and the rows they label, never a large labeled set | a user brings a handful of examples; the system must not depend on more |
| Certification by a sequential test per stratum | a bound on label error that holds as generation scales, at a fixed cost in labels |
| The test set after training, chosen by the person; overlap flagged, not refused | the person evaluates what they trained, on rows they trust; reporting with and without overlap keeps the score honest |
| The person chooses the baseline's prompt | the comparison is only fair if the prompted student is prompted as well as the person can |
| Headline: accuracy, weighted F1 and the rare label's F1, against the prompted student with thinking on | the model cards report the first two; the rare label is where tasks are decided; thinking on is the strongest prompted baseline |
| Adapters trained on the prompt they are scored on | the comparison measures the weights, not a prompt mismatch |
| One vLLM version everywhere | results comparable between the cluster and one GPU |
| No site names in code | every cluster setting is in `configs/cluster.yaml` |

## 6. Limits

- **Test written by teachers.** Offered, with a warning; a writer of another family reduces the shared style but does not remove it.
- **aLoRA is not served by vLLM**, so it is scored through transformers, one row at a time; its latency is fair, but its throughput is a lower bound.
- **On Apple silicon**: LoRA only; mlx-lm has no constrained JSON, so a long conversation write is sometimes cut off or malformed, and is kept as written but not used; the 4 bit models differ from the BF16 ones, so the two are reported apart.
- **One GPU**: teachers take turns, so a round costs about five model loads of 1 to 2 minutes whatever its size.
