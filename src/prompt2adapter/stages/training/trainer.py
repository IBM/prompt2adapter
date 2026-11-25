# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The training loop: a LoRA or aLoRA adapter (or a full fine tune) on the Parquet the transform wrote.

``resolve_training_arguments`` builds the ``TrainingArguments`` from a config without a GPU or a
model download, so ``stages.train --print-resolved`` can show them. The model is loaded outside the
``Trainer``, so ``TrainingArguments.seed`` does not affect initialization; the global seed is set by
hand first.
"""

import logging
import pprint

from prompt2adapter.stages.training import peft_adapter
import datasets
import torch
import transformers

from prompt2adapter.stages.training.utils import (
    EarlyStoppingCallback,
    SaveModelCallbackEpoch,
    ProgressLogCallback,
    StopOnNanCallback,
)

logger = logging.getLogger(__name__)

REQUIRED_CONFIG_PARAMS = (
    "checkpoint_save_path",
    "model_name",
    "test_data_path",
    "training_data_path",
)

# Config keys forwarded to TrainingArguments as they are. A key absent from both this list
# and the config is left to the library's own default.
OPTIONAL_PASSTHROUGH_CONFIG_PARAMS = [
    "dataloader_num_workers",
    "eval_steps",
    "eval_strategy",
    "fsdp_config",
    "gradient_accumulation_steps",
    "gradient_checkpointing",
    "gradient_checkpointing_kwargs",
    "greater_is_better",
    "logging_nan_inf_filter",
    "logging_steps",
    "logging_strategy",
    "lr_scheduler_kwargs",
    "lr_scheduler_type",
    "max_grad_norm",
    "max_steps",
    "metric_for_best_model",
    "num_train_epochs",
    "packing_strategy",
    "per_device_eval_batch_size",
    "per_device_train_batch_size",
    "save_steps",
    "save_strategy",
    "save_total_limit",
    "seed",
    "torch_compile",
    # warmup_ratio was removed from TrainingArguments in transformers 5.9; a
    # warmup_steps value below 1 is interpreted as a ratio of total steps.
    "warmup_steps",
    "weight_decay",
]

# Defaults applied when the config does not set the key. Absent here means "use the
# library default".
DEFAULT_CONFIG_VALUES = {
    "learning_rate": 5e-5,
    "num_train_epochs": 1,
    "gradient_accumulation_steps": 1,
    "logging_nan_inf_filter": False,  # We want to know about NaNs as soon as possible
    "logging_strategy": "steps",
    "logging_steps": 25,
    "eval_strategy": "epoch",
    "early_stopping_patience": 3,
    "save_total_limit": 3,
    "max_steps": -1,
}


# Two spellings of the same keys are accepted: the current name and a shorter one.
NORMALIZED_ALIASES = {
    "model_name_or_path": "model_name",
    "train_max_length": "max_length",
    "train_seed": "seed",
}

# Reverse direction, so a lookup by the old name finds a normalized config's value.
_OLD_TO_NORMALIZED = {old: new for new, old in NORMALIZED_ALIASES.items()}


def config(cfg: dict, param_name: str):
    """Read a config parameter, falling back to the default table.

    Accepts either spelling (NORMALIZED_ALIASES). A config carrying both spellings of one fact
    raises rather than silently picking one.
    """
    normalized = _OLD_TO_NORMALIZED.get(param_name, param_name)
    legacy = NORMALIZED_ALIASES.get(param_name)

    present = [name for name in {param_name, normalized, legacy} if name and name in cfg]
    if len(present) > 1:
        raise ValueError(
            f"config carries more than one spelling of the same fact: "
            f"{', '.join(sorted(present))}. Keep the normalized name only.")
    if present:
        return cfg[present[0]]
    return DEFAULT_CONFIG_VALUES.get(param_name)


def make_collate_callback(max_len: int | None, pad_token_id: int):
    """Make a right-padding collator for the Transformers training loop.

    Transformers has no built-in collator for data that already carries a label column,
    so this is ours. It right-pads every field to the longest sequence in the batch and
    ignores columns other than input_ids, labels and attention_mask.

    It verifies rather than truncates. The transformation stage already guaranteed every
    row fits within max_length, and truncating again here would apply a second, possibly
    inconsistent, policy. A row that is too long is a signal the Parquet and the training
    config disagree, which is worth an error rather than a silent trim.

    :param max_len: maximum sequence length to verify against; None disables the check
    :param pad_token_id: the model's padding token
    :returns: a callable turning a list of rows into a batch of 2d tensors
    """
    def _callback(batch: list[dict]):
        if max_len is not None:
            for elem in batch:
                length = len(elem["input_ids"])
                if length > max_len:
                    raise ValueError(
                        f"Row length {length} exceeds max_length={max_len}. Truncation "
                        f"is handled by the data transformation stage; regenerate the "
                        f"Parquet with a matching or smaller max_length."
                    )

        batch_max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)

        # Pad with the model's own pad_token_id: some models misbehave when unused cells
        # are zero-filled.
        input_ids = torch.full((bsz, batch_max_len), pad_token_id, dtype=torch.long)
        labels = torch.full((bsz, batch_max_len), -100, dtype=torch.long)
        attention_mask = torch.zeros(bsz, batch_max_len, dtype=torch.long)
        for i, x in enumerate(batch):
            n = len(x["input_ids"])
            input_ids[i, :n] = torch.as_tensor(x["input_ids"])
            labels[i, :n] = torch.as_tensor(x["labels"])
            attention_mask[i, :n] = torch.as_tensor(x["attention_mask"])
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }
    return _callback


def log_sample_structure(train_dataset, tokenizer, sample_idx: int = 1):
    """Log one sample's structure and where its prompt ends and completion begins.

    Reading this in a job log is how a masking mistake gets caught early: if the
    completion side is empty, the collator matched nothing and the run would train on
    nothing.
    """
    # The second row by default, else the only one there is.
    sample = train_dataset[min(sample_idx, len(train_dataset) - 1)]
    logger.info("Sample data structure:")
    logger.info(f"  - Keys: {list(sample.keys())}")
    logger.info(f"{sample}")
    logger.info(f"Sample input_ids length: {len(sample['input_ids'])}")
    logger.info(f"Sample labels length: {len(sample['labels'])}")
    logger.info(f"Sample attention_mask length: {len(sample['attention_mask'])}")
    prompt_ids = [
        t for t, label in zip(sample["input_ids"], sample["labels"], strict=True)
        if label == -100
    ]
    completion_ids = [
        t for t, label in zip(sample["input_ids"], sample["labels"], strict=True)
        if label != -100
    ]
    logger.info(f"=== Prompt tokens ({len(prompt_ids)}) ===")
    logger.info(f"{tokenizer.decode(prompt_ids, skip_special_tokens=False)}")
    logger.info(f"=== Completion tokens ({len(completion_ids)}) ===")
    logger.info(f"{tokenizer.decode(completion_ids, skip_special_tokens=False)}")


def resolve_training_arguments(cfg: dict) -> dict:
    """Build the dict handed to TrainingArguments.

    Split out of ``train_adapter`` so it can be inspected without a GPU or a model
    download, which is what ``--print-resolved`` and the frozen fixtures use. The
    original built this inline; the values are identical.
    """
    resolved = {
        "output_dir": config(cfg, "checkpoint_save_path"),
        "learning_rate": float(config(cfg, "learning_rate")),
        "bf16": True,  # Note that this does not affect PEFT parameters
        "report_to": [],
    }
    if cfg.get("use_fsdp", False):
        # Setting the FSDP config and launching under accelerate is not enough on its
        # own; the training arguments have to ask for sharding too.
        resolved["fsdp"] = "full_shard auto_wrap"
    for param_name in OPTIONAL_PASSTHROUGH_CONFIG_PARAMS:
        # The allowlist is keyed by the TrainingArguments name, which is what the library
        # expects, so a normalized config spelling has to be looked for under its own name
        # and then passed through under the library's. Without this, renaming `seed` to
        # `train_seed` silently drops the seed: the key is not in cfg under the old name, so
        # the parameter never reaches TrainingArguments and every run becomes unseeded.
        alias = _OLD_TO_NORMALIZED.get(param_name)
        if param_name in DEFAULT_CONFIG_VALUES or param_name in cfg or (
                alias and alias in cfg):
            resolved[param_name] = config(cfg, param_name)
    return resolved


def load_datasets(training_data_path: str, test_data_path: str):
    """Load the tokenized Parquet the transformation stage wrote."""
    dataset = datasets.load_dataset(
        "parquet",
        data_files={"train": training_data_path, "test": test_data_path},
    )
    return dataset["train"], dataset["test"]


def train_adapter(cfg: dict, resume_from: str | None = None) -> None:
    """Train a LoRA adapter, an aLoRA adapter, or the whole model.

    ``lora_config`` being null or absent means a full fine tune rather than an adapter.
    """
    model_name = config(cfg, "model_name")
    training_data_path = config(cfg, "training_data_path")
    test_data_path = config(cfg, "test_data_path")
    lora_config = config(cfg, "lora_config")
    max_length: int | None = config(cfg, "train_max_length")

    early_stop_enabled = config(cfg, "early_stopping_enabled")
    early_stop_patience = config(cfg, "early_stopping_patience")

    if cfg.get("use_fsdp", False) and not cfg.get("fsdp_config"):
        raise ValueError(
            "use_fsdp is True but fsdp_config is not set. Without fsdp_config the run "
            "uses DDP with a full model replica on each GPU instead of sharding. Set "
            "fsdp_config in the config file."
        )

    # The model is loaded outside the Trainer loop, so TrainingArguments' own `seed` has
    # no effect on initialization. Set the global seed here, before the model loads.
    seed: int | None = config(cfg, "seed")
    if seed:
        transformers.set_seed(seed)

    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    tokenizer = transformers.PreTrainedTokenizerFast.from_pretrained(
        model_name, trust_remote_code=True
    )
    if model.config.pad_token_id is None:
        # Some older Granite releases ship without a pad token set. Configs that list several end tokens
        # (for example Llama 3.1 Instruct) pad with the first of them.
        eos_token_id = model.config.eos_token_id
        if isinstance(eos_token_id, (list, tuple)):
            eos_token_id = eos_token_id[0]
        model.config.pad_token_id = eos_token_id

    logger.info("Model:\n%s", model)

    train_model = peft_adapter.wrap(model, cfg, lora_config, model_name)

    logger.info(f"Loading training data from {training_data_path}")
    train_dataset, test_dataset = load_datasets(training_data_path, test_data_path)
    logger.info(
        f"Train batches: {len(train_dataset)}, Test batches: {len(test_dataset)}"
    )

    if len(train_dataset) == 0:
        raise ValueError(f"No training examples found in {training_data_path}")
    log_sample_structure(train_dataset, tokenizer)

    callback_lst = [
        # Save the model every epoch. The tokenizer is saved only for a full fine tune;
        # an adapter's base model already has one.
        SaveModelCallbackEpoch(tokenizer=tokenizer if lora_config is None else None),
        # Trainer's default loss handling will happily corrupt the model on a nan loss.
        StopOnNanCallback(),
        # progress.jsonl, one line per logging step, for the demo's Train page.
        ProgressLogCallback(),
    ]
    early_stopping = None
    if early_stop_enabled:
        early_stopping = EarlyStoppingCallback(patience=early_stop_patience)
        callback_lst.append(early_stopping)

    training_args_dict = resolve_training_arguments(cfg)
    logger.info("Training configuration dict:\n" + pprint.pformat(training_args_dict))

    training_args = transformers.TrainingArguments(**training_args_dict)
    logger.info("Training configuration object:\n" + pprint.pformat(vars(training_args)))

    trainer = transformers.Trainer(
        model=train_model,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=make_collate_callback(max_length, model.config.pad_token_id),
        args=training_args,
        callbacks=callback_lst,
    )
    if early_stopping is not None:
        # The callback needs a handle on the Trainer it belongs to.
        early_stopping.trainer = trainer

    # A stopped run continues from one of its checkpoints, which restores the adapter, the optimizer,
    # the learning rate schedule, each process's random state and the step count.
    logger.info("Starting training%s...", f" from {resume_from}" if resume_from else "")
    trainer.train(resume_from_checkpoint=resume_from)
    logger.info("Training complete.")
