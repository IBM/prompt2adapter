# MTRAG answerability: test and seed split

The split of MTRAG for the answerability task: given a conversation with a retrieval augmented assistant and the documents it retrieved, can the documents answer the user's last question. It is in `data/mtrag_answerability_v2/` and its text is written by `scripts/split_mtrag_answerability.py`; the contract is `tasks/answerability/contract.yaml` and the demo's example flow `demo/flows/answerability.yaml`.

## Source

MTRAG ([IBM/mt-rag-benchmark](https://github.com/IBM/mt-rag-benchmark), Apache 2.0), the human tasks at commit `53fef6f5`: every turn of 110 conversations over four corpora (ClapNQ, FiQA, Cloud, Govt). Only the two binary labels are used, ANSWERABLE and UNANSWERABLE; PARTIAL, UNDERSPECIFIED and CONVERSATIONAL rows are not in this task. MTRAG-UN is not used: its unanswerable rows have no documents, which makes them a different and easier task.

## Method

1. Conversations that share a user turn of 25 or more normalized characters are grouped, so a conversation and its near copy land on one side. 105 groups.
2. A group can be in test only if no member is in Govt, no member overlaps a set of training conversations that is not distributed here, and every member's last turn is human written.
3. Seeds are chosen first: 8 answerable and 8 unanswerable, each from a different group, with a human last turn and documents. A seed's whole group leaves test.
4. Every other eligible group goes to test. Everything else is held back in `heldout.jsonl`, which the system never reads.

Dev is the 16 seeds and nothing else: a user brings a handful of labeled examples, not hundreds. The unanswerable rows carry the retrieved top 5 passages from MTRAG's Full RAG setting, so every unanswerable test row has documents that do not answer.

| split | rows | groups | answerable | unanswerable |
|---|---:|---:|---:|---:|
| test | 520 | 67 | 486 | 34 |
| dev (the seeds) | 16 | 16 | 8 | 8 |
| held back, never read | 228 | 38 | 215 | 13 |

Test by domain: ClapNQ 174 answerable and 13 unanswerable, FiQA 150 and 10, Cloud 162 and 11; no Govt. With 34 unanswerable rows, a recall of 70% has a 95% Wilson interval of 53 to 83, so unanswerable F1 is reported beside accuracy and weighted F1, which the 486 answerable rows dominate.

## Files

| file | what |
|---|---|
| `data/mtrag_answerability_v2/test.jsonl` | 520 rows: ids, labels and provenance (source file and line, conversation, turn, domain) |
| `data/mtrag_answerability_v2/dev.jsonl`, `seed.jsonl` | the 16 seeds |
| `data/mtrag_answerability_v2/heldout.jsonl` | 228 rows held back; never read by the system |
| `data/mtrag_answerability_v2/manifest.json` | arguments, MTRAG commit and file SHA-256 sums, counts |
| `data/mtrag_answerability_v2/full/` | the same rows with conversation and documents, not in git |

    git clone https://github.com/IBM/mt-rag-benchmark /tmp/mt-rag-benchmark
    python3 -I scripts/split_mtrag_answerability.py --mtrag-dir /tmp/mt-rag-benchmark --sources mtrag-human \
        --recorded data/mtrag_answerability_v2 --full-out data/mtrag_answerability_v2/full

Rebuilding the split itself (without `--recorded`) cannot exclude the training conversations, so it gives a larger test; the recorded ids are the reference.
