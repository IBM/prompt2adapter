# Reproducing the results

How to check the paper's numbers, and what to expect when you do.

Generation is not seeded: each run's teachers write different rows, so two runs never give identical
scores. The paper therefore reports each result as a spread over several runs (mean, standard
deviation and range). A single run of yours should fall within that range.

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

## What these runs do not include

No person reviews the rows: "trust the teachers" keeps every unanimous row and drops the rest. The
page's other modes, certification and the person's labels are part of the system, but they make a
run depend on the person, so the reproducible numbers leave them out.
