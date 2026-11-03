# Civil Comments: test, dev and seed split

The split of Civil Comments for the toxic comment task. It is in `data/civil_comments/` and is rebuilt by `scripts/split_civil_comments.py`; the contract is `tasks/civil_comments/contract.yaml` and the demo's example flow `demo/flows/civil_comments.yaml`.

## Source

Civil Comments, `google/civil_comments` at revision `f2970eb3a55777454c94069077cc8d9b5866312d`, CC0 ("This dataset is released under CC0, as is the underlying comment text"). The comments were posted from 2015 to 2017 under articles on about 50 English language news sites using the Civil Comments plugin; Jigsaw added the toxicity labels for its Unintended Bias in Toxicity Classification challenge.

| split | comments | toxic at 0.5 |
|---|---:|---:|
| train | 1,804,874 | 8.0% |
| test | 97,320 | 8.0% |

Each comment was rated by several crowd raters as very toxic, toxic, hard to say, or not toxic. A comment's `toxicity` is the fraction who chose toxic or very toxic, so the labels are vote shares, and many are close calls: in the test set, 102 of 400 rows have a toxicity between 0.4 and 0.6.

A comment is `toxic` when its toxicity is at least 0.5, the threshold the challenge uses, and `civil` otherwise.

## Method

1. Comments longer than 1,000 characters are left out, so a row fits a prompt and a page.
2. Test is drawn from the dataset's test split, balanced: 200 toxic and 200 civil. At the source's rate, toxic recall would rest on about 32 rows; scores on this test are not the accuracy a model would see on the live distribution.
3. Dev is drawn the same way from train, 200 of each, after dropping train comments whose normalized text equals a test comment's.
4. Seeds are drawn from dev only, 8 of each label, from comments with a clear majority (toxicity at least 0.7, or at most 0.1).

The random seed is 20261026; the output is identical across runs, and the script asserts that no normalized text is in both test and dev and that the seeds are a subset of dev.

| split | comments | toxic | civil |
|---|---:|---:|---:|
| test | 400 | 200 | 200 |
| dev | 400 | 200 | 200 |
| seed (in dev) | 16 | 8 | 8 |

## Files

| file | what |
|---|---|
| `data/civil_comments/{test,dev,seed}.jsonl` | ids (`civil_comments:<split>:<row>`), source row, toxicity, label |
| `data/civil_comments/manifest.json` | arguments, source revision and SHA-256, counts |
| `data/civil_comments/full/` | the same rows with the comment text, not in git, written by `--full-out` |

    python scripts/split_civil_comments.py --out-dir data/civil_comments --full-out data/civil_comments/full

## Content

The toxic rows include insults, profanity and slurs, as the source does. The demo's example flow uses toxic examples that insult without slurs.
