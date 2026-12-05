# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Score any Hugging Face causal LM on the same minimal pairs, the same way as brain.evalmp.

S1 is graded against the BabyLM organisers' Strict GPT-2 baseline. Its published
numbers (BLiMP 74.88, supplement 63.32) come from the official pipeline; to compare
like with like, this scores the baseline with exactly our rule: each sentence after
one leading start token (the model's BOS, else its EOS), summed log probability,
grammatical > ungrammatical counts as right, macro-average over tasks.

  python -m brain.evalhf --model BabyLM-community/babylm-baseline-100m-gpt2 --evals EVALS --out base.json

Needs `transformers` (not required by the rest of mv2-brain).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .evalmp import fetch_evals, load_pairs, score_pairs


class HFCausal:
    """Make a transformers causal LM look like a Brain to brain.evalmp.sequence_logprobs."""

    def __init__(self, hf_model, ctx: int):
        self.m = hf_model
        self.config = SimpleNamespace(ctx=ctx)

    def eval(self):
        self.m.eval()
        return self

    def __call__(self, x):
        return self.m(input_ids=x).logits, None


def context_length(hf_config) -> int:
    for k in ("n_positions", "max_position_embeddings", "n_ctx"):
        v = getattr(hf_config, k, None)
        if isinstance(v, int) and v > 1:
            return v - 1  # room for the start token
    return 1023


def run(model_id: str, evals_dir: Path, revision: str = "main", device: str = "cpu", limit: int = 0) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    hf = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=torch.float32).to(device)
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    if start is None:
        raise SystemExit("the model's tokenizer has neither a BOS nor an EOS token")
    model = HFCausal(hf, context_length(hf.config))

    def encode(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    per_task = {}
    for p in fetch_evals(Path(evals_dir)):
        pairs = load_pairs(p)
        if limit:
            pairs = pairs[:limit]
        if pairs:
            per_task[f"{p.parent.name}/{p.stem}"] = round(score_pairs(model, encode, pairs, start, device), 4)
    blimp = [v for k, v in per_task.items() if k.startswith("blimp_fast/")]
    supp = [v for k, v in per_task.items() if k.startswith("supplement_fast/")]
    n_params = sum(p.numel() for p in hf.parameters())
    return {"model": model_id, "revision": revision, "params": n_params, "start_token": start,
            "rule": "same as brain.evalmp: start token + sentence, summed log-prob, good > bad",
            "blimp_macro": round(sum(blimp) / len(blimp), 4) if blimp else None,
            "supplement_macro": round(sum(supp) / len(supp), 4) if supp else None,
            "n_tasks": len(per_task), "limit_per_task": limit, "per_task": per_task}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face model id or local folder")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--evals", required=True, help="folder to cache the eval files in")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=0, help="pairs per task; 0 = all")
    a = ap.parse_args(argv)
    res = run(a.model, Path(a.evals), a.revision, a.device, a.limit)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("model", "blimp_macro", "supplement_macro", "n_tasks", "params")}),
          flush=True)
    return res


if __name__ == "__main__":
    main()
