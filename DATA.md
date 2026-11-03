# Data and models

## Datasets

The datasets' text is not shipped. The recorded splits under `data/` (`*.ids.jsonl`) hold ids, labels and provenance only, and `scripts/prepare_data.py` downloads each source from its maintainers' release and rebuilds the text locally, outside git.

| dataset | source and revision | licence | used for | card |
|---|---|---|---|---|
| Civil Comments | [google/civil_comments](https://huggingface.co/datasets/google/civil_comments) at `f2970eb3a55777454c94069077cc8d9b5866312d` | CC0 1.0 | the toxic comments task | [docs/data/civil_comments.md](docs/data/civil_comments.md) |
| MTRAG, human tasks | [IBM/mt-rag-benchmark](https://github.com/IBM/mt-rag-benchmark) at `53fef6f5917c7e10c436f697e69a955dbc795d81` | Apache 2.0 | the answerability task | [docs/data/mtrag_answerability.md](docs/data/mtrag_answerability.md) |

## Models

Every model the demo serves (`demo/serve_models.yaml`, `src/prompt2adapter/pipeline/bases.py`):

| model | role | licence |
|---|---|---|
| [ibm-granite/granite-4.2-30b](https://huggingface.co/ibm-granite/granite-4.2-30b) | teacher | Apache 2.0 |
| [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | teacher | Apache 2.0 |
| [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | teacher, student | Apache 2.0 |
| [ibm-granite/granite-4.2-8b](https://huggingface.co/ibm-granite/granite-4.2-8b) | student (default) | Apache 2.0 |
| [ibm-granite/granite-4.1-8b](https://huggingface.co/ibm-granite/granite-4.1-8b) | student | Apache 2.0 |
| [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) | student | Apache 2.0 |
| [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b), [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | test writers (optional) | Apache 2.0, with OpenAI's usage policy |

On Apple silicon, Granite runs as IBM's 4 bit MLX builds (`ibm-granite/granite-4.2-30b-q4-mlx`, `ibm-granite/granite-4.2-8b-q4-mlx`), and `scripts/convert_mlx.py` converts Qwen3.8 27B and Gemma 4 31B locally from their official weights.

The teachers' licences permit training on their outputs. An adapter is a derivative of its student and carries the student's licence. This repository distributes no model weights.
