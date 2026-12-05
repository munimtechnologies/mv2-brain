# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Export a trained brain as a Hugging Face LlamaForCausalLM folder.

From there llama.cpp's convert_hf_to_gguf.py makes a GGUF that Ollama can serve, so
the new brain can face own_gate exactly like the Qwen-based one. A looped brain
(n_loop > 1) is unrolled: loop k of layer i becomes layer k * n_layer + i.

  python -m brain.export_hf --ckpt RUN/best.pt --tokenizer DATA/tokenizer.json --out EXPORT
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def hf_config(cfg) -> dict:
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": cfg.d_model,
        "intermediate_size": cfg.hidden(),
        "num_hidden_layers": cfg.n_layer * cfg.n_loop,
        "num_attention_heads": cfg.n_head,
        "num_key_value_heads": cfg.n_head,
        "head_dim": cfg.head_dim(),
        "hidden_act": "silu",
        "max_position_embeddings": cfg.ctx,
        "rms_norm_eps": cfg.norm_eps,
        "rope_theta": cfg.rope_theta,
        "vocab_size": cfg.vocab_size,
        "tie_word_embeddings": bool(cfg.tie_embeddings),
        "attention_bias": False,
        "mlp_bias": False,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 1,
        "torch_dtype": "float32",
    }


def hf_state_dict(model) -> dict:
    """Map Brain parameter names to LlamaForCausalLM names (unrolling loops)."""
    cfg = model.config
    sd = model.state_dict()
    out = {"model.embed_tokens.weight": sd["embed_tokens.weight"],
           "model.norm.weight": sd["norm.weight"],
           "lm_head.weight": sd["lm_head.weight"]}
    for k in range(cfg.n_loop):
        for i in range(cfg.n_layer):
            j = k * cfg.n_layer + i
            prefix = f"layers.{i}."
            for name, tensor in sd.items():
                if name.startswith(prefix):
                    out[f"model.layers.{j}.{name[len(prefix):]}"] = tensor
    return {k: v.detach().clone().contiguous() for k, v in out.items()}


def export(ckpt: Path, tokenizer: Path, out: Path) -> dict:
    import torch
    from .model import load_brain
    model, cfg, blob = load_brain(str(ckpt))
    out.mkdir(parents=True, exist_ok=True)
    conf = hf_config(cfg)
    (out / "config.json").write_text(json.dumps(conf, indent=1), encoding="utf-8")
    torch.save(hf_state_dict(model), out / "pytorch_model.bin")
    if tokenizer and Path(tokenizer).exists():
        shutil.copyfile(tokenizer, out / "tokenizer.json")
        (out / "tokenizer_config.json").write_text(json.dumps({
            "tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<|endoftext|>",
            "eos_token": "<|endoftext|>", "pad_token": "<|pad|>", "model_max_length": cfg.ctx,
            "add_bos_token": False}, indent=1), encoding="utf-8")
    (out / "mv2_brain.json").write_text(json.dumps({"source_ckpt": str(ckpt), "step": blob.get("step"),
                                                    "tokens": blob.get("tokens"), "brain_config": cfg.to_dict()},
                                                   indent=1), encoding="utf-8")
    return conf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    conf = export(Path(a.ckpt), Path(a.tokenizer) if a.tokenizer else None, Path(a.out))
    print(json.dumps({"exported": a.out, "layers": conf["num_hidden_layers"], "hidden": conf["hidden_size"]}))


if __name__ == "__main__":
    main()
