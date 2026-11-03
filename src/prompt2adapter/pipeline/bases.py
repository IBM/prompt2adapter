# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The students adapters train on, and what each needs that the stages do not know.

``alora_invocation``: the string aLoRA activates on, the start of the assistant turn in that model's
chat template. Granite 4.1 has its own role markers; Granite 4.2, Qwen3.8 and Gemma 4 are ChatML-like.

``kinds``: the adapter kinds that train on it.

``template_kwargs``: what the chat template is given, so a student whose template thinks by default
answers without thinking.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Base:
    name: str
    model: str
    alora_invocation: str
    kinds: tuple
    model_path: str | None = None
    template_kwargs: dict | None = None

    @property
    def load_path(self):
        return self.model_path or self.model


BASES = {
    "granite-4.2-8b": Base("granite-4.2-8b", "ibm-granite/granite-4.2-8b", "<|im_start|>assistant\n",
                           ("lora", "alora"), template_kwargs={"enable_thinking": False}),
    "granite-4.1-8b": Base("granite-4.1-8b", "ibm-granite/granite-4.1-8b",
                           "<|start_of_role|>assistant<|end_of_role|>", ("lora", "alora")),
    "qwen3.8-27b": Base("qwen3.8-27b", "Qwen/Qwen3.8-27B", "<|im_start|>assistant\n", ("lora", "alora"),
                        template_kwargs={"enable_thinking": False}),
    "gemma-4-12b": Base("gemma-4-12b", "google/gemma-4-12B-it", "<|turn>model\n", ("lora", "alora")),
}
