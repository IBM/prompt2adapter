# Example task data

This directory ships **ids and labels only**, not the datasets' text. Run this once to fetch the
text from the public sources and rebuild the rows the demo reads:

```bash
env/bin/python scripts/prepare_data.py          # env_mlx/bin/python on a Mac
```

| file | in git | holds |
|---|---|---|
| `<task>/<split>.ids.jsonl` | yes | one row per example: its id in the public source, its label and provenance; no text |
| `<task>/manifest.json` | yes | how the split was built: arguments, the source revision and checksums, counts |
| `<task>/full/<split>.jsonl` | no | the same rows with their text, written by `prepare_data.py`; this is what the demo reads |

The splits are `test` (scored in Evaluate), `seed` (the person's starting examples) and `dev`
(the same rows as `seed`). `prepare_data.py` also writes each test as a file to upload in Evaluate,
under `demo/test_sets/`. Upload those, not the `.ids.jsonl` files, which have no inputs.

| task | directory | source | licence | how it was built |
|---|---|---|---|---|
| toxic comments | `civil_comments/` | [google/civil_comments](https://huggingface.co/datasets/google/civil_comments) | CC0 1.0 | [docs/data/civil_comments.md](../docs/data/civil_comments.md) |
| answerability | `mtrag_answerability_v3/` | [IBM/mt-rag-benchmark](https://github.com/IBM/mt-rag-benchmark), human tasks, Reference + RAG setting | Apache 2.0 | [docs/data/mtrag_answerability.md](../docs/data/mtrag_answerability.md) |
