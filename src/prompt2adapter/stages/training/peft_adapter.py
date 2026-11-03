# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Attach a PEFT adapter to a base model: LoRA, or aLoRA when the config names invocation tokens.

``wrap`` returns the base model untouched when no ``lora_config`` is given (a full fine tune). Not
named ``peft.py``, since a module of that name would shadow the library it imports.
"""

import logging

import peft
import transformers

logger = logging.getLogger(__name__)


def build_lora_config(lora_config: dict, model_name: str) -> peft.LoraConfig:
    """Build the PEFT config, tokenizing an aLoRA invocation string (``alora_invocation_tokens``)."""
    lora_config = dict(lora_config)
    invocation = lora_config.get("alora_invocation_tokens")
    if isinstance(invocation, str):
        tokenizer = transformers.PreTrainedTokenizerFast.from_pretrained(model_name)
        lora_config["alora_invocation_tokens"] = tokenizer.encode(
            invocation, add_special_tokens=False
        )
    return peft.LoraConfig(**lora_config)


def wrap(model, cfg: dict, lora_config: dict | None, model_name: str):
    """Return the model to train: PEFT wrapped when ``lora_config`` is given, else the model itself.

    A config with no ``lora_config``, or a null one, means a full fine tune. That is a supported
    path rather than a missing value, so this returns the base model unchanged rather than raising.
    """
    if lora_config is None:
        logger.info("lora_config is null: fine-tuning the entire model.")
        return model

    peft_config = build_lora_config(lora_config, model_name)
    logger.info(f"Using PEFT configuration:\n{peft_config.to_dict()}")

    train_model = peft.get_peft_model(model, peft_config)
    train_model.print_trainable_parameters()

    # With gradient checkpointing on a PEFT model, the frozen base breaks the autograd graph inside
    # checkpointed segments: reentrant checkpoint's check_backward_validity finds no input with
    # requires_grad and raises "element 0 of tensors does not require grad and does not have a
    # grad_fn". enable_input_require_grads keeps the input embedding output requiring grad, which
    # preserves the graph. Standard PEFT workaround, and a no-op when gradient checkpointing is off.
    if cfg.get("gradient_checkpointing", False):
        train_model.enable_input_require_grads()
    return train_model
