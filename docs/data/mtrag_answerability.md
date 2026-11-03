# MTRAG answerability: test and seed split

How the answerability task's split was built. The task: given a conversation with a retrieval augmented assistant and the documents it retrieved, can the documents answer the user's last question? The split is in `data/mtrag_answerability_v2/`, and `scripts/split_mtrag_answerability.py` writes its text; the contract is `tasks/answerability/contract.yaml` and the example flow `demo/flows/answerability.yaml`.

## Source

MTRAG ([IBM/mt-rag-benchmark](https://github.com/IBM/mt-rag-benchmark), Apache 2.0), human tasks, at commit `53fef6f5`: every turn of 110 conversations over four corpora (ClapNQ, FiQA, Cloud, Govt). Only the ANSWERABLE and UNANSWERABLE rows are used; PARTIAL, UNDERSPECIFIED and CONVERSATIONAL rows are left out. MTRAG-UN is not used, because its unanswerable rows have no documents, which makes them a different and easier task.

## Method

1. Conversations that share a user turn of 25 or more normalized characters are grouped, so a conversation and its near copy land on the same side. This gives 105 groups.
2. A group can be in test only if no member is in Govt, no member overlaps a set of training conversations that is not distributed here, and every member's last turn is human written.
3. Seeds are chosen first: 8 answerable and 8 unanswerable, each from a different group, with a human last turn and documents. A seed's whole group leaves test.
4. Every other eligible group goes to test. The remaining rows are left out of the split.

Dev is the 16 seeds and nothing else, since a user brings a few labeled examples, not hundreds. Unanswerable rows carry the top 5 passages retrieved in MTRAG's Full RAG setting, so every unanswerable test row has documents that do not answer it.

| split | rows | groups | answerable | unanswerable |
|---|---:|---:|---:|---:|
| test | 520 | 67 | 486 | 34 |
| dev (the seeds) | 16 | 16 | 8 | 8 |
| left out of the split | 228 | 38 | 215 | 13 |

By domain, test has ClapNQ 174 answerable and 13 unanswerable, FiQA 150 and 10, and Cloud 162 and 11; no Govt. With 34 unanswerable rows, a recall of 70% has a 95% Wilson interval of 53% to 83%. The 486 answerable rows dominate accuracy and weighted F1, so unanswerable F1 is reported beside them.

## Files

| file | what |
|---|---|
| `data/mtrag_answerability_v2/test.ids.jsonl` | 520 rows: ids, labels and provenance (source file and line, conversation, turn, domain); no text |
| `data/mtrag_answerability_v2/dev.ids.jsonl`, `seed.ids.jsonl` | the 16 seeds, as ids |
| `data/mtrag_answerability_v2/manifest.json` | arguments, MTRAG commit and file SHA-256 sums, counts |
| `data/mtrag_answerability_v2/full/` | the same rows with conversations and documents; not in git, written by `--full-out` |

`scripts/prepare_data.py --tasks answerability` downloads the two MTRAG human task files at the commit above, checks their SHA-256 against the manifest, and writes `full/`. To use your own MTRAG checkout instead:

    python3 -I scripts/split_mtrag_answerability.py --mtrag-dir <checkout> --sources mtrag-human \
        --recorded data/mtrag_answerability_v2 --full-out data/mtrag_answerability_v2/full

Rebuilding the split itself, without `--recorded`, cannot exclude those training conversations and so gives a larger test. The recorded ids are the reference.
