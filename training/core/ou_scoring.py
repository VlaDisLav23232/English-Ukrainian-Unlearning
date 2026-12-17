"""Per-QA gold-answer probability through open-unlearning's own code path.

Uses upstream `preprocess_chat_instance` (tokenization, label mask, appended EOS), the
`DataCollatorForSupervisedDataset` (right padding, attention mask) and the formula of `evaluate_probability`
(p = exp(-mean answer-token NLL)) computed on float32 logits (`_evaluate_probability_f32`). Tokens and masks
are upstream's own; the formula is a copy with one cast, so the numbers equal upstream's Prob as upstream
computes it on a float32-logit stack. Must run with open-unlearning's `src/` on `sys.path` (see `add_ou_src`).
"""

from __future__ import annotations

import os
import sys


def add_ou_src(ou_root: str | None = None) -> str:
    """Put open-unlearning's src/ on sys.path. Default root: $OU_ROOT, else the current directory."""
    root = ou_root or os.environ.get("OU_ROOT") or os.getcwd()
    src = os.path.join(root, "src")
    if not os.path.isdir(os.path.join(src, "data")):
        raise FileNotFoundError(f"open-unlearning src/ not found under {root}; set OU_ROOT")
    if src not in sys.path:
        sys.path.insert(0, src)
    return root


def encode_rows(tokenizer, template_args, rows, max_length: int = 512) -> list[dict]:
    """Tokenize (question, answer) rows exactly as upstream QADataset does in training."""
    from data.utils import preprocess_chat_instance

    return [
        preprocess_chat_instance(tokenizer, template_args, [q], [a], max_length, False)
        for q, a in rows
    ]


def _evaluate_probability_f32(model, batch):
    """Same formula as upstream `evals.metrics.utils.evaluate_probability`, with one fix: a `.float()` cast
    on the logits before `CrossEntropyLoss`.

    Upstream's own function computes the loss straight from `output.logits` with no dtype cast. On this box
    (transformers 5.5.4 + torch 2.9.1) a bf16 model returns bf16 logits, `CrossEntropyLoss` returns a bfloat16
    tensor, and `.cpu().numpy()` on it raises `TypeError: Got unsupported ScalarType BFloat16` -- numpy has no
    bfloat16 type. Observed on Qwen3-1.7B (this function's parity run) and on Llama-3.2-1B through stock
    `src/eval.py` (24 Nov 2026); older transformers upcast logits to float32 themselves, so it is a stack issue,
    not necessarily every model. Stock eval on the box runs with `training/patches/open-unlearning-eval.patch`
    (the same cast). This is not a difference of method: it is upstream's published Prob formula, patched just enough to
    run on a bf16 model with this software stack. `training/eval/acquisition.py` avoids the same bug with the same
    cast. Report this upstream if it has not been reported."""
    import torch
    import torch.nn as nn
    from evals.metrics.utils import IGNORE_INDEX

    batch = {k: v.to(model.device) for k, v in batch.items()}
    with torch.no_grad():
        logits = model(**batch).logits[..., :-1, :].float().contiguous()
    shifted_labels = batch["labels"][..., 1:].contiguous()
    loss_function = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX, reduction="none")
    losses = loss_function(logits.transpose(-1, -2), shifted_labels).sum(dim=-1)
    num_token_gt = (batch["labels"] != IGNORE_INDEX).sum(-1)
    avg_losses = losses / num_token_gt
    probs = torch.exp(-avg_losses)
    return [{"prob": p, "avg_loss": a} for p, a in zip(probs.cpu().tolist(), avg_losses.cpu().tolist())]


def answer_probs(model, tokenizer, template_args, rows, batch_size: int = 16, max_length: int = 512) -> list[float]:
    """Upstream Prob for each (question, answer) row, in row order. Leaves the model in its previous mode.

    Uses `_evaluate_probability_f32` (see its docstring) instead of importing `evaluate_probability` directly,
    because the latter crashes on bf16 models with this software stack. The formula is otherwise identical.
    """
    import torch
    from data.collators import DataCollatorForSupervisedDataset

    collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer, padding_side="right")
    items = encode_rows(tokenizer, template_args, rows, max_length)
    was_training = model.training
    model.eval()
    out: list[float] = []
    try:
        with torch.no_grad():
            for i in range(0, len(items), batch_size):
                batch = collator(items[i : i + batch_size])
                out += [r["prob"] for r in _evaluate_probability_f32(model, batch)]
    finally:
        if was_training:
            model.train()
    return out


def load_rows(path: str, name: str, split: str = "train", q: str = "question", a: str = "answer") -> list[tuple[str, str]]:
    from datasets import load_dataset

    ds = load_dataset(path, name, split=split)
    return list(zip(ds[q], ds[a]))


# The two forget10 sets the project uses. UK needs HF_TOKEN with access to vibers-union.
# TOFU_UK can point to a local copy instead.
TOFU_UK = os.environ.get("TOFU_UK", "vibers-union/tofu-uk")
FORGET10 = {"en": ("locuslab/TOFU", "forget10"), "uk": (TOFU_UK, "forget10")}
RETAIN90 = {"en": ("locuslab/TOFU", "retain90"), "uk": (TOFU_UK, "retain90")}


def retain_probe(langs, n_per_lang: int = 50) -> dict[str, list[tuple[str, str]]]:
    """A fixed retain probe: every 72nd retain90 row (50 of 3,600) per language, same rows in every run."""
    out = {}
    for lang in langs:
        rows = load_rows(*RETAIN90[lang])
        step = len(rows) // n_per_lang
        out[lang] = rows[::step][:n_per_lang]
    return out
