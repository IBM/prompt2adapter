# Reproducing the results

How to check the paper's numbers, and what to expect when you do.

Generation is not seeded: each run's teachers write different rows, so two runs never give identical
scores. The paper therefore reports each result as a spread over several runs (mean, standard
deviation and range). A single run of yours should fall within that range;
[What to expect](#what-to-expect) gives it.

| check | where | time once set up | what it confirms |
|---|---|---|---|
| [Quick check](#quick-check-on-a-mac) | a 64 GB Apple silicon Mac | about 10 minutes | civil_comments: a LoRA from 4 examples and 100 teacher-labeled rows, against the prompted student without thinking |
| [Full recipe](#full-recipe) | a SLURM cluster or one 80 GB GPU | about an hour per run | both tasks: 300 rows, LoRA and aLoRA, against the prompted student with and without thinking |

## Before the first run

The times above do not include setup, which takes hours the first time: building the environment,
downloading the models (about 55 GB of MLX builds on a Mac, about 200 GB on CUDA), and on a Mac
converting two teachers. Follow the README's [Install](../README.md#install) and
[Models](../README.md#models) sections, then prepare the data once:

```bash
env_mlx/bin/python scripts/prepare_data.py    # env/bin/python on CUDA
```

## Quick check on a Mac

Start the demo with `scripts/local.sh`, then in the page:

1. **Describe the task**: choose "Toxic comments", then **New run from the task**. The run's seeds
   are the flow's 4 examples.
2. **Generate and annotate**: generate **100** rows with **trust the teachers**. Wait for the round
   to finish (under 5 minutes). Do not review or change any row.
3. **Train**: tick "Train on uncertified teacher labels", then train **LoRA** (under 2 minutes).
4. **Evaluate**: under the test set, **use the task's recorded test split** (400 rows). Run
   **prompted, thinking off** and the **lora adapter** (about a minute each).
5. Read the table: the LoRA's accuracy, toxic F1 and output tokens per decision, and its difference
   from the prompted student.

The same steps in one command, with the server running:

```bash
env_mlx/bin/python scripts/reproduce.py --recipe quick --runs 1
```

It records the run's scores in `results/reproduce/quick_civil_comments.jsonl`.
To summarize the recorded runs, with each system's spread and its weighted F1 beside seconds and
output tokens per decision (the numbers the Evaluate step's tradeoff plot draws):

```bash
python3 scripts/summarize_runs.py results/reproduce/quick_civil_comments.jsonl
```

The prompted student with thinking on is the paper's headline baseline. It is left out of the quick
check because it takes about 21 minutes for 400 rows on a Mac; it is greedy, so its labels are the
same every run. To add it, run **prompted, thinking on** in step 4.

## Full recipe

The paper's main tables. On a cluster, set `configs/cluster.yaml` and start the demo with
`scripts/demo.sh`; on one GPU, use `scripts/local.sh`. Then for each task:

1. **New run from the task**: "Toxic comments" or "Answerability". For answerability, whose flow has no
   examples, upload `demo/seed_sets/answerability_seeds.jsonl` in the seed box: the 16 recorded seeds.
2. Generate **300** rows with **trust the teachers**.
3. Train **LoRA** and **aLoRA** (LoRA only on a Mac).
4. Use the recorded test (400 rows for civil_comments, 354 for answerability), and run both prompted
   systems and every adapter.

```bash
env/bin/python scripts/reproduce.py --recipe full --runs 5 --baseline-once
```

`--baseline-once` scores the prompted student in the first run only and pairs later runs against
it, which is valid because it is greedy and saves most of the time.

## What to expect

The spread measured on 3 and 4 November 2026: five runs of each recipe, done as this guide says,
with the release at version 1.0.0. Mean ± standard deviation over the five runs, and the range of
the five. Each run is a new generation of rows, so the adapters vary from run to run; the prompted
student does not generate rows and is greedy, so it barely varies (it was scored five times on the
same test, and moved by at most 0.3 points). A run of yours outside these ranges is worth a look,
but answerability's adapters vary widely, so check its range before concluding anything.

**Toxic comments, quick check on a Mac** (Apple M5 Max, 64 GB; 100 rows, 70 to 75 trained):

| system | accuracy | toxic F1 | output tokens per decision |
|---|---|---|---:|
| LoRA | 73.6 ± 1.5 (71.2 to 75.0) | 74.6 ± 3.2 (69.8 to 78.6) | 1.6 |
| prompted, thinking off | 72.0 | 66.3 | 1.3 |
| prompted, thinking on (scored once) | 74.8 | 72.6 | 447 |

**Toxic comments, full recipe on a cluster** (one H200 per job; 300 rows, 242 to 247 trained):

| system | accuracy | toxic F1 | output tokens per decision |
|---|---|---|---:|
| aLoRA | 73.7 ± 0.5 (73.0 to 74.2) | 74.1 ± 1.0 (73.0 to 75.7) | 1.5 |
| LoRA | 72.8 ± 1.0 (71.5 to 73.8) | 72.4 ± 1.5 (70.6 to 74.0) | 2.5 |
| prompted, thinking off | 70.3 ± 0.3 | 64.4 ± 0.3 | 2.3 |
| prompted, thinking on | 75.2 ± 0.2 | 73.9 ± 0.3 | 543 |

**Answerability, full recipe on a cluster** (the 16 recorded seeds; 300 rows, 221 to 236 trained; 354
test rows, 47 unanswerable):

| system | accuracy | weighted F1 | unanswerable F1 | output tokens per decision |
|---|---|---|---|---:|
| LoRA | 52.4 ± 9.4 (42.7 to 67.2) | 58.5 ± 9.1 | 33.0 ± 2.2 | 3.6 |
| aLoRA | 50.9 ± 5.4 (44.6 to 57.3) | 57.4 ± 5.6 | 32.5 ± 1.2 | 2.6 |
| prompted, thinking off | 35.3 | 39.2 | 28.7 | 3.8 |
| prompted, thinking on | 79.6 ± 0.1 | 81.6 ± 0.1 | 41.8 ± 0.1 | 1,210 |

On toxic comments the adapters beat the prompted student without thinking and come close to it with
thinking, at a few output tokens per decision. On answerability every adapter beats the student
without thinking (which calls nearly every conversation unanswerable) and every one is well below
it with thinking. The rows the teachers keep are 55% to 62% unanswerable while the test is 13%, and
the adapters learn that balance; the run whose adapter recalls the most answerable rows scores
highest. With 47 unanswerable test rows, unanswerable F1 is the least precise number here.

`scripts/summarize_runs.py` prints the same tables from your own runs' records.

## What these runs do not include

No person reviews the rows: "trust the teachers" keeps every unanimous row and drops the rest. The
page's other modes, certification and the person's labels are part of the system, but they make a
run depend on the person, so the reproducible numbers leave them out.
