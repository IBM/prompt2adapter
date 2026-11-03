# MTRAG answerability: test and seed split

How the answerability task's split was built. The task: given a conversation with a retrieval
augmented assistant and the passages it retrieved, can the passages answer the user's last question?
The split is in `data/mtrag_answerability_v3/`, built by `scripts/split_mtrag_answerability.py`; the
contract is `tasks/answerability/contract.yaml` and the example flow `demo/flows/answerability.yaml`.

## Source

MTRAG ([IBM/mt-rag-benchmark](https://github.com/IBM/mt-rag-benchmark), Apache 2.0), human tasks, at
commit `53fef6f5`, in the benchmark's **Reference + RAG** setting
(`mtrag-human/generation_tasks/reference+RAG.jsonl`): the 436 tasks with 2 or fewer reference
passages, each posed with retrieval's top 5 passages and its reference passages kept among them. Only
the ANSWERABLE and UNANSWERABLE tasks are used, 381 in all; PARTIAL and CONVERSATIONAL tasks are left
out.

Why this setting: every task, answerable or not, comes with the same kind of 5 retrieved passages, so
the passages themselves do not reveal the label, and an answerable task's answer is always among
them. In MTRAG's other settings an unanswerable task has either no passages (Reference) or passages
retrieved differently from most answerable tasks, a cue a model could learn instead of the task.
MTRAG-UN is not used: its unanswerable tasks have no passages.

## Method

1. Conversations that share a user turn of 25 or more normalized characters are grouped, so a
   conversation and its near copy land on the same side.
2. Seeds are chosen first: 8 answerable and 8 unanswerable, 2 of each per domain, each from a
   different group. A seed's whole group leaves test.
3. Every other group goes to test. 11 answerable rows from the seeds' groups are left out.

Dev is the 16 seeds and nothing else, since a user brings a few labeled examples, not hundreds. No
data outside this one public file is used, so the split can be rebuilt from it exactly.

| split | rows | answerable | unanswerable |
|---|---:|---:|---:|
| test | 354 | 307 | 47 |
| dev (the seeds) | 16 | 8 | 8 |
| left out (the seeds' groups) | 11 | 11 | 0 |

By domain, test has ClapNQ 82 answerable and 14 unanswerable, FiQA 57 and 11, Govt 90 and 10, and
Cloud 78 and 12, in 87 conversations.

## Limits

Unanswerable tasks are rare in MTRAG, as in real use: 55 of the 381 binary tasks, and 13% of test.
With 47 unanswerable test rows, a recall of 70% has a 95% Wilson interval of 56% to 81%, so
unanswerable F1, the task's headline label, is the least precise number reported. The 307 answerable
rows dominate accuracy and weighted F1, so unanswerable F1 is reported beside them. We know of no
public human labeled answerability data with retrieved passages that has more unanswerable tasks.

## Files

| file | what |
|---|---|
| `data/mtrag_answerability_v3/test.ids.jsonl` | 354 rows: ids, labels and provenance (source line, conversation, turn, domain); no text |
| `data/mtrag_answerability_v3/dev.ids.jsonl`, `seed.ids.jsonl` | the 16 seeds, as ids |
| `data/mtrag_answerability_v3/manifest.json` | arguments, MTRAG commit and the file's SHA-256, counts |
| `data/mtrag_answerability_v3/full/` | the same rows with conversations and passages; not in git, written by `prepare_data.py` |

`scripts/prepare_data.py --tasks answerability` downloads the one MTRAG file at the commit above,
checks its SHA-256 against the manifest, rebuilds the split, checks that it gives the recorded ids,
and writes `full/`.
