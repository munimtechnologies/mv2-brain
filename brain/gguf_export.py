# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Write a trained brain straight to GGUF (llama architecture) plus an Ollama Modelfile.

Why not llama.cpp's convert_hf_to_gguf.py: it recognises a BPE tokenizer by hashing
how it encodes a test string, and refuses tokenizers it has never seen, which every
from-scratch tokenizer is. This writer needs only the `gguf` package (pip install
gguf) and states the tokenizer plainly: byte-level BPE ("gpt2" model) with the GPT-2
pre-tokenizer ("gpt-2"), which is exactly what brain/prep.py trains.

Layout facts it relies on (checked by test_gguf_export.py):
- llama.cpp's llama architecture rotates adjacent pairs (x0,x1),(x2,x3)...; the brain,
  like Hugging Face Llama, rotates halves (x_i, x_{i+d/2}). Permuting the rows of the
  q and k projections per head (the same permutation convert_hf_to_gguf applies)
  makes the two identical.
- A looped brain is unrolled (loop k of layer i becomes block k * n_layer + i).
- The token list is padded with unused tokens up to the model's vocab_size.

  python -m brain.gguf_export --ckpt RUN/best.pt --tokenizer DATA/tokenizer.json --out mv2-brain.gguf
  python -m brain.gguf_export ... --check        # compare logits with llama-cpp-python, if installed
  ollama create mv2-brain-v0 -f Modelfile         # Modelfile is written next to the .gguf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

TOKEN_NORMAL, TOKEN_CONTROL, TOKEN_UNUSED = 1, 3, 5
MODELFILE = '''FROM ./{gguf}
TEMPLATE """{{{{- if .System }}}}<|system|>{{{{ .System }}}}{{{{ end }}}}
{{{{- range .Messages }}}}
{{{{- if eq .Role "user" }}}}<|user|>{{{{ .Content }}}}
{{{{- else if eq .Role "assistant" }}}}<|mv2|>{{{{ .Content }}}}<|endoftext|>
{{{{- end }}}}
{{{{- end }}}}<|mv2|>"""
PARAMETER stop <|endoftext|>
PARAMETER stop <|result|>
PARAMETER stop <|user|>
PARAMETER num_ctx {ctx}
PARAMETER temperature 0.7
'''


def permute_qk(w, n_head: int):
    """Rotate-half row order -> adjacent-pair row order, per head (convert_hf_to_gguf's permute)."""
    out_dim = w.shape[0]
    return (w.reshape(n_head, 2, out_dim // n_head // 2, *w.shape[1:])
            .swapaxes(1, 2)
            .reshape(w.shape))


def gguf_tensors(model) -> dict:
    """GGUF tensor name -> float32 torch tensor, in llama.cpp's llama naming."""
    cfg = model.config
    sd = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
    out = {"token_embd.weight": sd["embed_tokens.weight"],
           "output_norm.weight": sd["norm.weight"],
           "output.weight": sd["lm_head.weight"]}
    names = {"input_layernorm.weight": "attn_norm.weight",
             "self_attn.q_proj.weight": "attn_q.weight",
             "self_attn.k_proj.weight": "attn_k.weight",
             "self_attn.v_proj.weight": "attn_v.weight",
             "self_attn.o_proj.weight": "attn_output.weight",
             "post_attention_layernorm.weight": "ffn_norm.weight",
             "mlp.gate_proj.weight": "ffn_gate.weight",
             "mlp.up_proj.weight": "ffn_up.weight",
             "mlp.down_proj.weight": "ffn_down.weight"}
    for k in range(cfg.n_loop):
        for i in range(cfg.n_layer):
            j = k * cfg.n_layer + i
            for src, dst in names.items():
                t = sd[f"layers.{i}.{src}"]
                if src in ("self_attn.q_proj.weight", "self_attn.k_proj.weight"):
                    t = permute_qk(t, cfg.n_head)
                out[f"blk.{j}.{dst}"] = t.contiguous()
    return out


def vocab_from_tokenizer(path: Path, vocab_size: int) -> tuple[list[str], list[int], list[str]]:
    """Tokens (by id), token types and merges from a Hugging Face tokenizer.json (byte-level BPE)."""
    tj = json.loads(Path(path).read_text(encoding="utf-8"))
    model = tj["model"]
    if model.get("type") != "BPE":
        raise SystemExit(f"expected a BPE tokenizer, got {model.get('type')}")
    by_id: dict[int, str] = {i: t for t, i in model["vocab"].items()}
    special = set()
    for a in tj.get("added_tokens", []):
        by_id[a["id"]] = a["content"]
        if a.get("special"):
            special.add(a["id"])
    n = max(by_id) + 1
    if n > vocab_size:
        raise SystemExit(f"tokenizer has {n} entries but the model only {vocab_size}")
    tokens, types = [], []
    for i in range(vocab_size):
        if i in by_id:
            tokens.append(by_id[i])
            types.append(TOKEN_CONTROL if i in special else TOKEN_NORMAL)
        else:
            tokens.append(f"[PAD{i}]")
            types.append(TOKEN_UNUSED)
    merges = [m if isinstance(m, str) else " ".join(m) for m in model.get("merges", [])]
    return tokens, types, merges


def export(ckpt: Path, tokenizer: Path, out: Path, dtype: str = "f32", name: str = "mv2-brain") -> dict:
    import gguf
    import numpy as np
    from .model import load_brain
    model, cfg, blob = load_brain(str(ckpt))
    tokens, types, merges = vocab_from_tokenizer(tokenizer, cfg.vocab_size)
    tok_ids = {t: i for i, t in enumerate(tokens)}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out), "llama")
    w.add_name(name)
    w.add_context_length(cfg.ctx)
    w.add_embedding_length(cfg.d_model)
    w.add_block_count(cfg.n_layer * cfg.n_loop)
    w.add_feed_forward_length(cfg.hidden())
    w.add_head_count(cfg.n_head)
    w.add_head_count_kv(cfg.n_head)
    w.add_rope_dimension_count(cfg.head_dim())
    w.add_rope_freq_base(float(cfg.rope_theta))
    w.add_layer_norm_rms_eps(float(cfg.norm_eps))
    w.add_file_type(1 if dtype == "f16" else 0)  # LlamaFileType: 0 = ALL_F32, 1 = MOSTLY_F16
    w.add_tokenizer_model("gpt2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_bos_token_id(tok_ids["<|endoftext|>"])
    w.add_eos_token_id(tok_ids["<|endoftext|>"])
    w.add_pad_token_id(tok_ids.get("<|pad|>", 1))
    # Present in current gguf-py; skipped (not fatal) on older versions that lack them.
    for method, value in (("add_tokenizer_pre", "gpt-2"), ("add_vocab_size", cfg.vocab_size),
                          ("add_add_bos_token", False), ("add_add_eos_token", False)):
        fn = getattr(w, method, None)
        if fn is not None:
            fn(value)
    n_bytes = 0
    for tname, t in gguf_tensors(model).items():
        arr = t.numpy()
        if dtype == "f16" and arr.ndim == 2:
            arr = arr.astype(np.float16)
        else:
            arr = arr.astype(np.float32)
        n_bytes += arr.nbytes
        w.add_tensor(tname, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    (out.parent / "Modelfile").write_text(MODELFILE.format(gguf=out.name, ctx=cfg.ctx), encoding="utf-8")
    return {"gguf": str(out), "blocks": cfg.n_layer * cfg.n_loop, "vocab": cfg.vocab_size, "dtype": dtype,
            "tensor_bytes": n_bytes, "step": blob.get("step"), "tokens_seen": blob.get("tokens")}


def check(gguf_path: Path, ckpt: Path, tokenizer: Path,
          text: str = "<|user|>Where did you put the red ball?<|mv2|>I think it is under the bed.") -> dict:
    """Run the same tokens through llama.cpp (llama-cpp-python) and the PyTorch brain."""
    import numpy as np
    import torch
    from llama_cpp import Llama
    from tokenizers import Tokenizer
    from .model import load_brain
    model, cfg, _ = load_brain(str(ckpt))
    ids = Tokenizer.from_file(str(tokenizer)).encode(text, add_special_tokens=False).ids
    llm = Llama(model_path=str(gguf_path), n_ctx=min(cfg.ctx, 512), logits_all=True, verbose=False,
                n_threads=2, n_gpu_layers=0)
    cpp_ids = llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)
    llm.reset()
    llm.eval(ids)
    cpp = np.array(llm.scores[:len(ids)], dtype=np.float32)
    with torch.no_grad():
        ref = model(torch.tensor([ids]))[0][0].float().numpy()
    diff = np.abs(cpp - ref)
    return {"tokens": len(ids), "tokenizer_matches": list(cpp_ids) == list(ids),
            "max_abs_logit_diff": float(diff.max()), "mean_abs_logit_diff": float(diff.mean()),
            "argmax_agree": float((cpp.argmax(-1) == ref.argmax(-1)).mean()),
            "logit_scale": float(np.abs(ref).mean())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True, help="path of the .gguf to write (Modelfile goes next to it)")
    ap.add_argument("--dtype", choices=("f32", "f16"), default="f32")
    ap.add_argument("--name", default="mv2-brain")
    ap.add_argument("--check", action="store_true", help="compare logits with llama-cpp-python afterwards")
    a = ap.parse_args(argv)
    res = export(Path(a.ckpt), Path(a.tokenizer), Path(a.out), a.dtype, a.name)
    if a.check:
        res["check"] = check(Path(a.out), Path(a.ckpt), Path(a.tokenizer))
    print(json.dumps(res, indent=1), flush=True)
    return res


if __name__ == "__main__":
    main()
