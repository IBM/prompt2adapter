# Civil Comments: test, dev and seed split

How the toxic comments task's split was built. The split is in `data/civil_comments/`, built by `scripts/split_civil_comments.py`; the contract is `tasks/civil_comments/contract.yaml` and the example flow `demo/flows/civil_comments.yaml`.

## Source

Civil Comments, `google/civil_comments` at revision `f2970eb3a55777454c94069077cc8d9b5866312d`, CC0 ("This dataset is released under CC0, as is the underlying comment text"). The comments were posted from 2015 to 2017 under articles on about 50 English language news sites using the Civil Comments plugin; Jigsaw added the toxicity labels for its Unintended Bias in Toxicity Classification challenge.

| split | comments | toxic at 0.5 |
|---|---:|---:|
| train | 1,804,874 | 8.0% |
| test | 97,320 | 8.0% |

Several crowd raters rated each comment as very toxic, toxic, hard to say, or not toxic. A comment's `toxicity` is the fraction who chose toxic or very toxic. The labels are therefore vote shares, and many are close calls: 102 of the 400 test rows have a toxicity between 0.4 and 0.6.

A comment is `toxic` when its toxicity is at least 0.5, the threshold the challenge uses, and `civil` otherwise.

## Method

1. Comments longer than 1,000 characters are left out, so a row fits a prompt and a page.
2. Test is drawn from the dataset's test split, balanced at 200 toxic and 200 civil. At the source's 8% rate, toxic recall would rest on about 32 rows. Scores on this test are therefore not the accuracy a model would see on the source's distribution.
3. Dev is drawn the same way from train, 200 of each, after dropping train comments whose normalized text equals a test comment's.
4. Seeds are drawn from dev only, 8 of each label, from comments with a clear majority (toxicity at least 0.7, or at most 0.1).

The random seed is 20261026, and the output is identical on every run. The script checks that no normalized text is in both test and dev, and that the seeds are a subset of dev.

| split | comments | toxic | civil |
|---|---:|---:|---:|
| test | 400 | 200 | 200 |
| dev | 400 | 200 | 200 |
| seed (in dev) | 16 | 8 | 8 |

## Files

| file | what |
|---|---|
| `data/civil_comments/{test,dev,seed}.ids.jsonl` | ids (`civil_comments:<split>:<row>`), source row, toxicity, label; no text |
| `data/civil_comments/manifest.json` | arguments, source revision and SHA-256, counts |
| `data/civil_comments/full/` | the same rows with the comment text; not in git, written by `--full-out` |

`scripts/prepare_data.py --tasks civil_comments` rebuilds the split, checks that it matches the recorded ids, and writes `full/`.

## Content

The toxic rows include insults, profanity and slurs, as the source does. The demo's example flow uses toxic examples that insult without slurs.
