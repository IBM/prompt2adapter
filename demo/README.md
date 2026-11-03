# Demo assets

What the demo server (`p2a-serve`, started with `scripts/demo.sh` or `scripts/local.sh`) reads or offers, apart from the pipeline's own configs and data. Running the demo is described in `docs/running.md`.

| path | what it is | in git |
|---|---|---|
| `flows/<task>.yaml` | the example flows Describe the task lists: a contract, examples (none for answerability, whose MTRAG rows overlap its test), and optionally a baseline prompt | yes |
| `serve_models.yaml` | the models the demo serves: the teachers the header offers, the test writers, and the students adapters are trained on | yes |
| `test_sets/<task>_test.jsonl`, `.csv` | each task's recorded test split, ready to upload in Evaluate's test set | no: rebuilt with `python scripts/export_test_sets.py` |
| `test_sets/<task>_test_sample<N>.jsonl`, `.csv` | N rows of a recorded test split, drawn per label in proportion (seed 0), for showing the steps on a laptop, where the prompted student thinking on every row of the full test is slow: `civil_comments_test_sample100` is 50 toxic and 50 civil. It shows the steps, not a result; on 100 rows a 95% interval is about 10 points either side | no: rebuilt with `python scripts/export_test_sets.py --tasks civil_comments --sample 100` |

The demo's state (runs started from the page, saved flows, GPU job records) is not here: runs go to `runs/<task>/demo_*`, and the rest to `~/.prompt2adapter/serve`.
