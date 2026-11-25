# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Stage two of the transform: tokenize the folds and write training Parquet.

The trainer reads the ``input_ids``, ``labels`` and ``attention_mask`` columns; ``prompt`` and
``completion`` are written for traceability. A model is loaded only to reuse trl.SFTTrainer's data
collator and tokenization pipeline, so this stage wants a GPU.
"""

import pyarrow as pa
import pyarrow.parquet as pq
import trl
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

from prompt2adapter.stages.transformation.utils import has_completion, mask_columns


def make_tokenizer(model_name_or_path):
    """A left padded tokenizer for the model, with the end of sequence token as padding.

    ``model_name_or_path`` may be a Hugging Face repository id or a local directory.
    """
    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        model_name_or_path, padding_side="left", trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _make_record_table(row, data_collator):
    """Convert a single dataset row into a flat, single example Arrow table."""
    batch = data_collator(row.select(mask_columns(row)).to_pylist())

    input_ids = batch["input_ids"][0].tolist()
    labels = batch["labels"][0].tolist()
    attention_mask = batch["attention_mask"][0].tolist()

    return pa.table(
        {
            "input_ids": pa.array([input_ids], type=pa.list_(pa.int32())),
            "labels": pa.array([labels], type=pa.list_(pa.int32())),
            "attention_mask": pa.array([attention_mask], type=pa.list_(pa.int32())),
            "prompt": pa.array([row["prompt"].to_pylist()[0]]),
            "completion": pa.array([row["completion"].to_pylist()[0]]),
        }
    )


def _write_fold(dummy_trainer, output_file_name):
    """Batch the data inside an SFTTrainer and write it out in Parquet format."""
    data_table = dummy_trainer.train_dataset.data
    data_collator = dummy_trainer.data_collator

    # Some data may have been truncated so much it no longer has anything to complete.
    has_completion_mask = has_completion(data_table)
    filtered = data_table.filter(has_completion_mask)
    num_removed = data_table.num_rows - filtered.num_rows
    if num_removed > 0:
        print(
            f"Removed {num_removed} of {data_table.num_rows} training examples "
            f"because they had no completion after truncation."
        )
        data_table = filtered

    print(f"Writing {data_table.num_rows} examples to {output_file_name}")

    # Batch rows into larger tables before writing. Larger row groups compress better than
    # one row at a time, so this shrinks the file without changing the data.
    # zstd/19 keeps the parquet compact; the data is identical to default snappy.
    writer = None
    buffer = []
    buffer_size = 1000

    def _write(tables):
        nonlocal writer
        combined = pa.concat_tables(tables)
        if writer is None:
            writer = pq.ParquetWriter(
                output_file_name, combined.schema, compression="zstd", compression_level=19
            )
        writer.write_table(combined)

    for idx in range(data_table.num_rows):
        row = data_table.slice(idx, 1)
        buffer.append(_make_record_table(row, data_collator))
        if len(buffer) >= buffer_size:
            _write(buffer)
            buffer = []

    if buffer:
        _write(buffer)
    if writer:
        writer.close()


def write_folds(model_name_or_path, max_length, save_path, folds, tokenizer=None):
    """Tokenize each fold and write it as ``{save_path}/{fold}.parquet``.

    :param model_name_or_path: model whose tokenizer and data pipeline are reused; a Hugging
        Face repository id or a local path
    :param max_length: maximum sequence length, in tokens
    :param save_path: directory to write the Parquet files into
    :param folds: mapping from fold name to Hugging Face Dataset
    :param tokenizer: optional preloaded tokenizer; created from model_name_or_path when omitted
    """
    if tokenizer is None:
        tokenizer = make_tokenizer(model_name_or_path)

    print(f"Loading model '{model_name_or_path}' to obtain the trl data pipeline.")
    # use_cache is set on the config after loading: some model classes (for example Qwen3_5ForCausalLM under
    # transformers 5.17) reject it as a constructor argument.
    model_base = AutoModelForCausalLM.from_pretrained(model_name_or_path, device_map="auto")
    model_base.config.use_cache = False
    # Some configs (for example Llama 3.1 Instruct) list several end tokens; pad with the first of them.
    eos_token_id = model_base.config.eos_token_id
    if isinstance(eos_token_id, (list, tuple)):
        eos_token_id = eos_token_id[0]
    model_base.config.pad_token_id = eos_token_id

    for fold_name, data in folds.items():
        print(f"Processing fold '{fold_name}'")
        dummy_sft_config = trl.SFTConfig(
            max_length=max_length,
            completion_only_loss=True,
            remove_unused_columns=False,
            seed=42,
            bf16=False,  # Prevents crash when GPU not present
            fp16=True,
        )
        dummy_trainer = trl.SFTTrainer(
            model=model_base,
            args=dummy_sft_config,
            train_dataset=data,
            processing_class=tokenizer,
        )
        _write_fold(dummy_trainer, f"{save_path}/{fold_name}.parquet")
