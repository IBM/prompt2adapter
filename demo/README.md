# Demo assets

What the demo server reads and offers, besides the configs and data the pipeline uses. Running the demo is described in `docs/running.md`.

| path | what it is | in git |
|---|---|---|
| `flows/<task>.yaml` | the example flows listed in Describe the task: a contract, examples (none for answerability, whose MTRAG rows overlap its test), and optionally a baseline prompt | yes |
| `serve_models.yaml` | the models the demo serves: teachers, test writers and students | yes |
| `test_sets/<task>_test.jsonl`, `.csv` | each task's recorded test split, ready to upload in Evaluate | no: written by `scripts/export_test_sets.py` |
| `test_sets/<task>_test_sample<N>.jsonl`, `.csv` | N rows of a recorded test, drawn per label in proportion, for a quick run on a Mac. It shows the steps, not a result: on 100 rows a 95% interval is about 10 points either side | no: written by `scripts/export_test_sets.py --sample N` |

The demo's state is kept elsewhere: runs in `runs/<task>/`, and saved flows and job records in `~/.prompt2adapter/serve/`.
