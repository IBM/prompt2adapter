# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The training callbacks: early stopping, per epoch checkpoints, a progress log for the demo's Train
page, and halting on a NaN loss."""

import os
import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from transformers import TrainerCallback

# How an FSDP model's weights are gathered for saving: the full, unsharded state dict, on the CPU
# of rank 0 only, so no rank holds a second full copy on its GPU.
_FULL_STATE_DICT_ON_RANK0 = StateDictOptions(full_state_dict=True, cpu_offload=True)


def _cast_state_dict_for_save(model, state_dict, save_dtype=None):
    """Cast a gathered FSDP state dict back to the precision the model was loaded in.

    When mixed precision is enabled, FSDP deliberately holds master weights in fp32
    even for a model loaded in bf16: ``Accelerator.prepare_model`` upcasts every
    trainable flat param to mirror DeepSpeed ZeRO-3 to prevent underflow when updating
    model weights. **That upcast is not a bug** -- at the learning rates used here, a
    bf16 master copy would round every optimizer step to zero. The alternative would be
    to keep a low-precision optimizer state and use lossy counting (aka stochastic 
    rounding) for weight updates. Such an alternative would require a FSDP capable 
    implementation of lossy counting.

    By default, these 32-bit weights leak into checkpoints: a gathered 
    ``FULL_STATE_DICT`` is fp32, so full-SFT checkpoints land on disk at twice the 
    necessary size and disagree with the ``dtype`` that ``config.json`` advertises. 
    This function undoes the upcast for the copy on its way to ``save_pretrained``, 
    leaving the live fp32 parameters and the optimizer state untouched.

    LoRA/aLoRA runs are deliberately left alone, because Peft uses 32-bit weights by
    default, and our current training configurations do not change this behavior. 
    ``PeftModel.save_pretrained`` keeps only the adapter tensors, and those tensors are
    supposed to be in 32-bit precision.

    Call this *after* the rank guard: the ``FULL_STATE_DICT`` gather is a collective, but
    this cast is local CPU work that only rank 0 has tensors for.
    """

    if state_dict is None:
        # Not FSDP, so nothing was gathered and nothing was upcast; ``save_pretrained``
        # will read the live parameters, which are still in their original dtype.
        return None

    if getattr(model, "peft_config", None) is not None:
        # LoRA/aLoRA: keep the optimizer's precision (see docstring).
        return state_dict

    dtype = save_dtype or getattr(model.config, "dtype", None)
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype, None)
    if not isinstance(dtype, torch.dtype) or dtype == torch.float32:
        return state_dict

    # ``named_buffers`` reports FSDP-prefixed names while the gathered state dict keys
    # have had the prefix stripped, so normalize before comparing. Buffers are skipped
    # because some are legitimately fp32 -- rounding a RoPE ``inv_freq`` table to bf16
    # would be a quiet correctness bug.
    buffer_names = {
        name.replace("_fsdp_wrapped_module.", "") for name, _ in model.named_buffers()
    }

    # Cast in place, dropping each fp32 tensor as we go, so peak host memory stays near
    # one copy of the model rather than two.
    for key in list(state_dict):
        tensor = state_dict[key]
        if key in buffer_names or tensor.dtype != torch.float32:
            continue
        state_dict[key] = tensor.to(dtype)
        del tensor

    return state_dict


class EarlyStoppingCallback(TrainerCallback):
    def __init__(self, patience=3, min_delta=0.0, metric_name="eval_loss",
                 save_dtype=None):
        """
        min_delta: minimum improvement required to be considered an improvement.
        metric_name: metric to monitor; default is 'eval_loss'.
        save_dtype: precision to write checkpoints in, overriding the model's own
            ``config.dtype``. Only applies to full SFT; see
            ``_cast_state_dict_for_save``.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.metric_name = metric_name
        self.save_dtype = save_dtype
        self.best = float("inf")
        self.counter = 0

    def on_train_begin(self, args, state, control, **kwargs):
        """Carry the best metric over a resume, from the evaluations the checkpoint recorded.

        The trainer restores ``state.log_history`` from a checkpoint it resumes, but this callback
        is built fresh, so it started from infinity and took the resumed run's first evaluation for
        a new best, overwriting a better ``best_model`` from before the stop: a granite-4.2-8b
        hallucination_detection run lost its 0.28 best to a 0.44 one that way.
        """
        seen = [entry[self.metric_name] for entry in state.log_history if self.metric_name in entry]
        if seen:
            self.best = min(seen)

    def _save_best(self, args, model, val):
        """Write the just-evaluated model to ``output_dir/best_model``.

        Every rank has to reach the FULL_STATE_DICT gather (it is a collective), but
        only rank 0 may write the files. ``eval_loss`` is identical on every rank, so
        all ranks agree on whether this method gets called.
        """

        state_dict = None
        if isinstance(model, FSDP):
            state_dict = get_model_state_dict(model, options=_FULL_STATE_DICT_ON_RANK0)

        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return

        save_path = os.path.join(args.output_dir, "best_model")
        os.makedirs(save_path, exist_ok=True)
        state_dict = _cast_state_dict_for_save(model, state_dict, self.save_dtype)
        model.save_pretrained(save_path, state_dict=state_dict)
        print(f"[Eval] New best {self.metric_name}={val:.4f} saved to {save_path}")

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        # metrics is provided by Trainer and corresponds to the model used for this eval
        if metrics is None:
            return control

        if self.metric_name not in metrics:
            # Metric not present - nothing to do
            return control

        val = float(metrics[self.metric_name])

        # Consider improvement only if drop > min_delta
        improved = (self.best - val) > self.min_delta

        if improved:
            self.best = val
            self.counter = 0

            # save the model that was evaluated
            model = kwargs.get("model")
            if model is not None:
                self._save_best(args, model, val)
            else:
                print("[Eval] Model not available in kwargs to save checkpoint.")
        else:
            self.counter += 1
            print(f"[Eval] No improvement ({self.counter}/{self.patience}), current {self.metric_name}={val:.4f}, best={self.best:.4f}")

        if self.counter >= self.patience:
            control.should_training_stop = True
            print(f"Early stopping triggered after {self.patience} evaluations without improvement.")

        return control


class SaveModelCallbackEpoch(TrainerCallback):
    def __init__(self, tokenizer=None, save_dtype=None):
        """
        save_dtype: precision to write checkpoints in, overriding the model's own
            ``config.dtype``. Only applies to full SFT; see
            ``_cast_state_dict_for_save``.
        """
        self.tokenizer = tokenizer
        self.save_dtype = save_dtype

    def on_epoch_end(self, args, state, control, **kwargs):

        model = kwargs["model"]
        distributed = dist.is_available() and dist.is_initialized()
        is_main_rank = not distributed or dist.get_rank() == 0

        # state.epoch is computed as a fraction of the steps in the epoch, so with
        # gradient accumulation it can land just short of the integer epoch number.
        epoch = round(state.epoch)

        state_dict = None
        if isinstance(model, FSDP):
            state_dict = get_model_state_dict(model, options=_FULL_STATE_DICT_ON_RANK0)

        # Past this point there are no collectives, so only rank 0 needs to continue.
        if not is_main_rank:
            return control

        save_path = os.path.join(args.output_dir, f"checkpoint-epoch-{epoch}")
        state_dict = _cast_state_dict_for_save(model, state_dict, self.save_dtype)
        model.save_pretrained(save_path, state_dict=state_dict)
        if self.tokenizer:
            self.tokenizer.save_pretrained(save_path)
            print(f"Model and tokenizer saved at the end of epoch {epoch} "
                  f"to {save_path}")
        else:
            print(f"Model saved at the end of epoch {epoch} to {save_path}")
        return control


class ProgressLogCallback(TrainerCallback):
    """Append one JSON line per logging step to ``<output_dir>/progress.jsonl``, so a
    run's progress can be read while it trains. ``trainer_state.json`` is written only at a checkpoint,
    once per epoch here, which is too coarse for a page that shows a run as it goes. Each line has the
    step, the total steps, the epoch, the epochs, the seconds since training began, and whatever the
    trainer logged (loss, eval_loss, learning_rate, grad_norm). Only the main process writes. It
    changes nothing about training."""

    def __init__(self):
        self.path = None
        self.started = None

    def _write(self, args, state, event, logs=None):
        import json
        import time

        if not state.is_world_process_zero:
            return
        if self.path is None:
            os.makedirs(args.output_dir, exist_ok=True)
            self.path = os.path.join(args.output_dir, "progress.jsonl")
        record = {"event": event, "time": time.time(), "elapsed": time.time() - (self.started or time.time()),
                  "step": state.global_step, "max_steps": state.max_steps, "epoch": state.epoch,
                  "num_train_epochs": args.num_train_epochs}
        record.update({k: v for k, v in (logs or {}).items() if isinstance(v, (int, float))})
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def on_train_begin(self, args, state, control, **kwargs):
        import time

        self.started = time.time()
        if state.is_world_process_zero:
            path = os.path.join(args.output_dir, "progress.jsonl")
            if os.path.exists(path) and not state.global_step:
                os.remove(path)
        self._write(args, state, "begin")

    def on_log(self, args, state, control, logs=None, **kwargs):
        self._write(args, state, "log", logs)

    def on_train_end(self, args, state, control, **kwargs):
        self._write(args, state, "end")


class StopOnNanCallback(TrainerCallback):
    """By default, when ``transformers.Trainer`` encouters a loss of ``NaN``, it shrugs
    and moves on. Don't do that, please."""
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            loss = logs.get("loss")
            if loss is not None and torch.isnan(torch.tensor(loss)):
                print("NaN loss detected. Halting training.")
                control.should_training_stop = True
