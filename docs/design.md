# prompt2adapter: design

What the system does, how it is built, what each step of the demo does, and why. Commands are in [running.md](running.md), the teacher prompts in [teacher_prompts.md](teacher_prompts.md), and the example tasks' data in [data/](data/).

## 1. Goal and scope

A person has a classification decision to make many times, such as whether a question is answerable from some documents or whether a comment is toxic. A capable model makes the decision well when prompted, but slowly: when it reasons first, it spends about a thousand output tokens per decision. prompt2adapter turns a task description and a few labeled examples into small adapters on that same model, the student, which decide in a few tokens. It then measures each adapter against prompting the student.

| | prompt2adapter |
|---|---|
| input | a task specification the person writes: a description, an instruction, labels with definitions, an input shape, a headline label, and a few labeled examples |
| output | LoRA and aLoRA adapters on a fixed student, and the measurement of each against prompting that student |
| data | written by three open weight teachers of different families, each labeling every row blind |
| person | writes the seeds, reviews rows as they arrive, may certify the teachers' labels, chooses the test set and the baseline's prompt |
| comparison | against the prompted student itself, thinking on and off, with tokens and seconds per decision |
| where it runs | a SLURM cluster, one machine with an NVIDIA GPU of 80 GB or more, or one Apple silicon Mac; no hosted model in any of them |

## 2. Architecture

### Components

On a SLURM cluster, each model and job gets one GPU:

```mermaid
flowchart LR
    subgraph laptop["Your laptop"]
        browser["Browser: the page"]
    end
    subgraph login["Login node, no GPU"]
        server["p2a-serve<br/>page, API, job control"]
        settings[("configs/cluster.yaml")]
    end
    subgraph gpus["GPU nodes"]
        models["Model servers, vLLM<br/>three teachers, a test writer,<br/>the student with LoRA"]
        jobs["Jobs<br/>Train: one per adapter kind<br/>Evaluate: one per system"]
    end
    subgraph shared["Shared file system"]
        runs[("runs/&lt;task&gt;/&lt;run&gt;/")]
        state[("~/.prompt2adapter/serve/<br/>token, API key, job records")]
    end

    browser -- "ssh tunnel" --> server
    settings --> server
    server -- "sbatch, squeue, scancel" --> gpus
    server -- "HTTP, with API key" --> models
    models -. "node and port" .-> state
    server <--> state
    server <--> runs
    jobs <--> runs
```

On one machine, the same server starts each model and job as a local process instead of a SLURM job: vLLM on an NVIDIA GPU, or `serve/mlx_server.py` on Apple silicon. The page is opened directly, or through an ssh port forward to a remote machine.

How data moves through a run:

```mermaid
flowchart TB
    contract["Task contract<br/>contract.yaml"] --> seeds["Seed box<br/>seeds.jsonl"]
    seeds --> write["Teachers write rows"]
    write --> label["All three teachers label blind"]
    label --> review["Person reviews, by mode<br/>review.json"]
    review --> certify["Certification, optional<br/>certify.json"]
    review --> filtered["What trains<br/>filtered.jsonl"]
    certify --> filtered
    filtered --> adapters["LoRA and aLoRA<br/>train/, adapters.json"]
    test["Test set, chosen after training<br/>splits/test.jsonl"] --> predictions
    adapters --> predictions["Predictions per system<br/>predictions/test/"]
    baseline["Prompted student,<br/>thinking on and off"] --> predictions
    predictions --> scores["Scores, plots, report"]
    seeds -. "measure the teachers" .-> label
```

- **The server** (`serve/app.py`, `p2a-serve`) listens on 127.0.0.1 and requires a per user token. On a cluster it holds no model. It starts every model as a SLURM job, learns each job's node and port from a file the job writes to the shared file system, and sends requests over HTTP with a per user API key. It never imports torch, so it can run on a login node.
- **Model servers** (`scripts/slurm/vllm_serve.sbatch`): one vLLM server per model on one GPU, with the model family's reasoning parser. Each teacher has one job, shared by every request that needs it.
- **Jobs** (`scripts/slurm/gpu_job.sbatch`): training (one job per adapter kind) and prediction on the test set (one job per system).
- **Cluster settings** (`serve/cluster.py`, `configs/cluster.yaml`): the account, partition, QOS, GPU type, memory and time limits every job asks for. If several placements are listed, each job goes to the one where `sbatch --test-only` estimates it will start first, and a job that waits a minute on a GPU limit moves to the next.
- **The page** (`serve/static/`): one HTML page in plain JavaScript, with one view per step, which polls the server for job state. Long work runs on the server or in jobs, so leaving or reloading the page loses nothing.

### Run modes

| piece | SLURM cluster | one NVIDIA GPU (`--local --engine vllm`) | Apple silicon (`--local --engine mlx`) |
|---|---|---|---|
| teachers | three vLLM jobs, one GPU each, BF16 | the same models in BF16, one loaded at a time, each with its share of the GPU | the same models at 4 bits through MLX, one loaded at a time |
| student | vLLM job | vLLM process | its 4 bit MLX build |
| training | LoRA and aLoRA, one job per kind | LoRA and aLoRA, one local process at a time | LoRA only, through mlx-lm, learning rate 1e-5 |
| evaluation | one job per system | one local process per system | one local process per system |
| scheduling | `serve/cluster.py` | none: models and jobs take turns, and stopping one frees its memory (`serve/local.py`) | the same |

All three modes write the same run files and job records. Runs are named `demo_cluster_<n>` or `demo_local_<n>`, and every row and prediction records the backend that made it. In local mode, generation goes one teacher at a time (`serve/local_loop.py`): each teacher writes its share, then each labels every row, which takes five model loads a round. A local model starts only if its weights, plus a KV cache for one full request, fit beside the models already running (`local.fits`).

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

Every step reads the same contract (`pipeline/contract.py`), so the writers, the labelers, the person, the prompted baseline and the adapters all see the same task.

| field | meaning |
|---|---|
| `description` | the person's statement of the task, shown to the writers |
| `instruction` | the instruction every labeling prompt carries before the input |
| `labels` | names, definitions and optional review keys, in display order |
| `input.render` | `conversation` (documents, turns, a last question) or `fields` (named text fields) |
| `headline_label` | the rare label whose F1 is reported beside accuracy and weighted F1 (unanswerable, toxic) |
| `adapter_output` | `label`: the adapter emits the label alone |

The labeling prompt (`configs/prompts/teacher.yaml`, `label`) is one user message with no system prompt: the instruction, the label definitions, "Answer with exactly one word: ...", then the rendered input. The teachers label with it, and the adapters are trained and scored on it, so an adapter sees the same prompt in training and in testing. The prompted baseline uses a template the person chooses (section 4.4).

Two tasks ship as example flows (`demo/flows/`):

| task | input | labels | headline label | recorded test |
|---|---|---|---|---|
| answerability | a conversation with retrieved documents | answerable, unanswerable | unanswerable | MTRAG human, Reference + RAG setting, 354 rows ([data](data/mtrag_answerability.md)) |
| civil_comments | one comment | toxic, civil | toxic | 400 rows of Civil Comments, balanced ([data](data/civil_comments.md)) |

## 4. Workflow

The page has five steps, plus "Try the model", a chat with the header's teacher. The header, shown on every step, names one teacher and its state. That teacher writes the samples, seed suggestions, wording suggestions, prompt drafts and recommendations.

### 4.1 Describe the task

The person picks an example flow or a saved one, and edits the contract. Saved flows go to the person's state directory, never to the repository.

**Checking the description.** "Generate sample training data" has the header's teacher write 2 to 6 inputs for chosen target labels, then label each one blind. When a blind label differs from its target, the description or a definition reads differently from what was meant.

**Wording suggestions.** The header's teacher can propose clearer wording for the description, the instruction or a definition, without changing its meaning. For a sample it labeled differently from the target, it can propose a rule that settles such cases. The person accepts, edits or dismisses each proposal. Accepted text is recorded as teacher drafted (`wording` in the flow and the run), since the teachers later label with it.

### 4.2 Generate and annotate

This step makes the training data, and hides nothing from the person: the writers see only the seed box, and every generated row is shown with all three votes.

**The run and the student.** "New run from the task" creates a run from the open flow, with the flow's examples as its first seeds and no test set. The person also chooses the student here.

**The seed box.** The run's seeds are exactly the rows listed there. A row comes from the flow's examples, an upload or paste (JSONL or CSV in the task's input shape), the page, or the header's teacher, whose rows wait until the person keeps them. Each row is checked against the contract, and a row with the same input as a test row is refused. The seeds are also the person's labeled examples: the teachers are measured on them, and with enough of them they become the validation fold.

**Measuring the teachers.** "Teachers against you" shows the accuracy and headline label F1 of each teacher, and of their majority, against the person's labels, each with a 95% bootstrap interval. A vote counts only if it was cast on the row's current content under the current definitions.

**Generation.** The person asks for 1 to 300 rows, shared among the three teachers, and picks a review mode. For each row:

1. **Write.** A teacher writes one new input in the task's JSON schema, which vLLM enforces. Each request varies the target label (balanced across labels), 4 seeds drawn at random, a style, a difficulty (easy, or near another label's boundary), and, for a conversation task, whether to include retrieved passages. The request also carries the person's note and any rules added to the definitions.
2. **Label, blind.** As soon as a row is written, all three teachers label it without being told the target. The label is greedy and constrained to the label names, or, for a teacher set to think, read from the end of its reply. The target is kept only as a record of the writer's intent.
3. **Vote.** The majority of the three is the row's label; a tie, such as a three way split, has none. A row is unanimous when all three agree.
4. **Place.** The row appears once all three votes are in, in the state its mode gives it:

| mode | unanimous, unflagged | split, no majority, or flagged |
|---|---|---|
| review every row | pending, for the person | pending |
| review only the problematic ones | accepted, majority label | pending |
| trust the teachers | accepted, majority label | dropped |

5. **Filter.** When the round ends, a row is flagged if it has no majority, duplicates an earlier row, is a near duplicate (TF-IDF cosine similarity of 0.90 or more to an earlier kept row), or is close to a test row or seed (0.80 or more). A row close to a test row never trains.

Writes and labels have separate request slots on each teacher, so rows are labeled while others are still being written. Rows are saved as their votes arrive: a server restart loses no labels, and an interrupted round can be finished without writing again.

**Review.** The person filters the rows and acts on each one: mark it good, give a different label, edit it, remove it, or undo. A relabel may carry a rule, which is appended to that label's definition; the page then offers to have the teachers relabel every row and seed under the new definition.

**What trains** (`filtered.jsonl`): rows the person marked good, relabeled or edited, with the person's label, and rows the mode accepted, with the majority label.

### Certification

Certification is optional. It is for a person who will not review every row but wants a bound on the error rate of the teacher labels that train (`stages/annotation/certify.py`).

Rows fall into strata: one per label for unanimous rows, one for split rows (which do not train), and the rows the person already reviewed. Each unanimous stratum gets a Wald sequential probability ratio test on its label error rate: H0, error at most 10%, against H1, error at least 25%, with both error probabilities at most 5%. The person labels 5 random rows from each open stratum at a time. A stratum ends accepted or rejected, or, after 200 rows, inconclusive, and then does not train.

The bound is on the labeling process, so the same few dozen labels certify a stratum however many rows it holds. For that to hold, starting certification freezes the seeds, generation and definitions.

### 4.3 Train

Two adapter kinds train on the run's student. Each is one job that runs `stages.transform` then `stages.train` (`serve/train.py`, with configs from `pipeline/export.py`):

| kind | settings |
|---|---|
| LoRA | r 16, alpha 32, dropout 0.05, all linear layers; learning rate 5e-5, cosine, 32 rows per step; 5 epochs with early stopping on validation loss, best epoch kept |
| aLoRA | the same, but active only from the start of the assistant turn, so the base model's cache for the prompt is reused; gradient checkpointing is off so it can be evaluated each epoch |

On MLX, LoRA trains with mlx-lm at learning rate 1e-5; at 1e-4 the 4 bit student collapsed to predicting one label.

Each row trains as the labeling prompt, with the label alone as the completion. The validation fold is the person's labeled rows when there are at least 20 (at most 400 are used); otherwise it is a stratified tenth of the training rows, at least 20, and the page says which. Training a kind again keeps the previous adapter as a numbered version, which is scored beside the new one.

### 4.4 Evaluate

The test set is chosen after training, so the person evaluates what was trained.

**The test set.** It comes from an upload or paste, the task's recorded test, or inputs a test writer writes and the person labels without seeing the target or any vote. Writers from another family (gpt-oss 120B and 20B) are offered, because a test written by the same teachers as the training data shares its style and flatters the adapters. Test rows similar to a training row or seed are flagged, and every score is reported both with and without them.

**The prompted baseline's prompt.** The person chooses it: the flow's own, the one built from the contract, one written or pasted, or one the header's teacher drafts. A template has placeholders filled for each input: `{input}`, and for a conversation `{documents}`, `{conversation}` and `{question}`. Each prediction records its prompt, and a score made under an earlier prompt is marked out of date.

**The systems.** The student prompted with thinking on (the headline baseline) and with thinking off, and every adapter and version. LoRA runs on vLLM; aLoRA runs on transformers, since vLLM does not serve it. Every prediction records its output tokens and seconds.

No reference model ships with the release. To compare one of your own, such as a decision model for research, write its predictions to `<run>/predictions/test/<student>.<name>.jsonl` in the same format; the table and the report include every prediction file there. Use such a model under its own licence.

**Scores** (`pipeline/score.py`, `pipeline/report.py`). Accuracy, weighted F1, the headline label's F1, F1 for every label, and output tokens and seconds per decision, each with a 95% bootstrap interval over conversation groups or rows. Each system is paired against the thinking baseline on the same rows, with the difference, its interval and an exact McNemar p value. Two plots show the chosen metric against seconds and against output tokens per decision, on log scales.

**What to try next.** On request, the header's teacher reads the measured results and writes three to five recommendations, each citing the numbers it rests on (`serve/advice.py`). No test row's text is sent to it.

### 4.5 Compare

One input, answered side by side by each teacher, the student prompted with thinking on and off, and the student with each LoRA adapter (served by a student vLLM job that loads the adapters on demand). Each answer shows its label, whether that label is right, the thinking, tokens and seconds. aLoRA adapters are scored only in Evaluate.

### Sampling settings

| what | sampling | why |
|---|---|---|
| labeling, predicting, Compare's answers | greedy, temperature 0, constrained to the label names unless thinking | a label is a measurement: the same input gets the same label every time |
| writing rows and seeds, samples, wording suggestions, prompt drafts, recommendations, Try the model | nothing set: each model's own `generation_config.json` (temperature 1.0 and top p 0.95 for the three teachers; top k 20 for Qwen3.8 27B, 64 for Gemma 4 31B) | writing, not measurement |
| the seed writer's temperature box | empty by default, meaning the model's own; a number from 0 to 2 overrides it for that request, and each seed records it | the one sampling setting a person chooses |

## 5. Design decisions

| decision | reason |
|---|---|
| Three teachers of three families (Granite 4.2 30B, Gemma 4 31B, Qwen3.8 27B), none thinking, all Apache 2.0 | labels from one model carry its biases; disagreement between families marks rows for a person; the licences permit training on outputs |
| Every teacher labels every row blind; the writer's target is only intent | a writer's own label would agree with its intent by construction |
| Review in three modes, row by row as rows arrive | the person spends attention where the teachers disagree, and sees every row |
| Dev is the person's seeds and the rows they label, never a large labeled set | a user brings a handful of examples; the system must not depend on more |
| Certification by a sequential test per stratum | a bound on label error that holds as generation scales, at a fixed cost in labels |
| The test set after training, chosen by the person; overlap flagged, not refused | the person evaluates what they trained, on rows they trust; reporting with and without overlap keeps the score honest |
| The person chooses the baseline's prompt | the comparison is only fair if the prompted student is prompted as well as the person can |
| Headline: accuracy, weighted F1 and the rare label's F1, against the prompted student with thinking on | the model cards report the first two; the rare label is where tasks are decided; thinking on is the strongest prompted baseline |
| Adapters trained on the prompt they are scored on | the comparison measures the weights, not a prompt mismatch |
| One vLLM version everywhere | results compare directly between a cluster and one GPU |
| No site names in code | every cluster setting is in `configs/cluster.yaml` |

## 6. Limits

- **A test written by the teachers** is offered, with a warning. A writer from another family reduces the shared style but does not remove it.
- **aLoRA is not served by vLLM**, so it is scored through transformers, one row at a time. Its latency per decision is fair, but its throughput is a lower bound.
- **On Apple silicon**, only LoRA trains. mlx-lm has no constrained JSON, so a long conversation write is sometimes cut off or malformed; it is kept but not used. The 4 bit models differ from the BF16 ones, so their results are reported separately.
- **On one GPU**, the teachers take turns, so a round costs about five model loads of 1 to 2 minutes each, whatever its size.
