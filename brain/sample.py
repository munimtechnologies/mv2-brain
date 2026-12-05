# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Let the brain talk: continue a few prompts from a checkpoint.

  python -m brain.sample --ckpt RUN/best.pt --tokenizer DATA/tokenizer.json --out RUN/samples.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROMPTS = [
    "do you want to play with the ball ?",
    "Once upon a time there was a little",
    "I think the best thing about today was",
    "Why is the sky blue?",
    "A: how are you doing today?\nB:",
]


def main(argv=None) -> list:
    import torch
    from tokenizers import Tokenizer
    from .model import load_brain
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-new", type=int, default=60)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--prompt", action="append", default=None)
    a = ap.parse_args(argv)
    model, _cfg, blob = load_brain(a.ckpt, device=a.device)
    tok = Tokenizer.from_file(a.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    g = torch.Generator(device=a.device).manual_seed(a.seed)
    rows = []
    for p in a.prompt or PROMPTS:
        ids = [eot] + tok.encode(p).ids
        x = torch.tensor([ids], dtype=torch.long, device=a.device)
        y = model.generate(x, a.max_new, temperature=a.temperature, top_k=40, stop_id=eot, generator=g)
        new = [t for t in y[0, len(ids):].tolist() if t != eot]
        rows.append({"prompt": p, "continuation": tok.decode(new)})
    rec = {"ckpt": a.ckpt, "step": blob.get("step"), "tokens": blob.get("tokens"), "samples": rows}
    if a.out:
        Path(a.out).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec, indent=1))
    return rows


if __name__ == "__main__":
    main()
