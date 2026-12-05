# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""The brain itself: a small decoder-only transformer, built from scratch.

Design choices (see README.md for the reasons):
- Llama-compatible layout (RMSNorm, rotary positions in the rotate-half convention,
  SwiGLU MLP, no biases, tied embeddings) and Hugging Face parameter names, so a
  trained brain exports to LlamaForCausalLM -> GGUF -> Ollama and can face own_gate
  like any other model.
- Optional recurrent depth: the stack of `n_layer` distinct blocks is applied
  `n_loop` times with shared weights (no input injection), so a looped brain
  unrolls into an ordinary n_layer * n_loop Llama model at export.
- Optional activation checkpointing (`model.grad_ckpt = True`, a training setting,
  not part of the saved config): recomputes each block in the backward pass so the
  100M brain trains in the ~4 GB the Blade's card has free beside MV2's live brain.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BrainConfig:
    vocab_size: int = 16384
    d_model: int = 768
    n_layer: int = 12
    n_head: int = 12
    n_loop: int = 1
    ffn_hidden: int = 0  # 0 = automatic: 8/3 * d_model rounded up to a multiple of 64
    ctx: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True
    init_std: float = 0.02

    def hidden(self) -> int:
        if self.ffn_hidden:
            return int(self.ffn_hidden)
        h = int(8 * self.d_model / 3)
        return 64 * ((h + 63) // 64)

    def head_dim(self) -> int:
        return self.d_model // self.n_head

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "BrainConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in dict(data).items() if k in names})

    def validate(self) -> None:
        if self.d_model % self.n_head:
            raise ValueError("d_model must be divisible by n_head")
        if self.head_dim() % 2:
            raise ValueError("head_dim must be even for rotary positions")
        if self.n_layer < 1 or self.n_loop < 1:
            raise ValueError("n_layer and n_loop must be >= 1")


def expected_params(c: BrainConfig) -> int:
    """Closed-form parameter count (unique tensors), used by tests and planning."""
    d, h, v = c.d_model, c.hidden(), c.vocab_size
    per_layer = 4 * d * d + 3 * d * h + 2 * d
    total = v * d + c.n_layer * per_layer + d
    if not c.tie_embeddings:
        total += v * d
    return total


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * xf.to(x.dtype)


def rope_tables(seq_len: int, head_dim: int, theta: float, device, dtype):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, c: BrainConfig):
        super().__init__()
        d = c.d_model
        self.n_head = c.n_head
        self.hd = c.head_dim()
        self.dropout = c.dropout
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin):
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.n_head, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_head, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_head, self.hd).transpose(1, 2)
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        return self.o_proj(y)


class MLP(nn.Module):
    def __init__(self, c: BrainConfig):
        super().__init__()
        d, h = c.d_model, c.hidden()
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c: BrainConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(c.d_model, c.norm_eps)
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c.d_model, c.norm_eps)
        self.mlp = MLP(c)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Brain(nn.Module):
    def __init__(self, c: BrainConfig):
        super().__init__()
        c.validate()
        self.config = c
        self.grad_ckpt = False
        self.embed_tokens = nn.Embedding(c.vocab_size, c.d_model)
        self.layers = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.norm = RMSNorm(c.d_model, c.norm_eps)
        self.lm_head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        if c.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.apply(self._init_weights)
        depth = 2 * c.n_layer * c.n_loop
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=c.init_std / math.sqrt(depth))
        self._rope_cache: dict = {}

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=self.config.init_std)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # parameters() de-duplicates tied weights

    def _rope(self, t: int, device, dtype):
        key = (t, str(device), dtype)
        hit = self._rope_cache.get(key)
        if hit is None:
            hit = rope_tables(t, self.config.head_dim(), self.config.rope_theta, device, dtype)
            self._rope_cache = {key: hit}
        return hit

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        b, t = idx.shape
        if t > self.config.ctx:
            raise ValueError(f"sequence length {t} exceeds ctx {self.config.ctx}")
        x = self.embed_tokens(idx)
        cos, sin = self._rope(t, x.device, torch.float32)
        ckpt = self.grad_ckpt and self.training and torch.is_grad_enabled()
        for _ in range(self.config.n_loop):
            for layer in self.layers:
                if ckpt:
                    from torch.utils.checkpoint import checkpoint
                    x = checkpoint(layer, x, cos, sin, use_reentrant=False)
                else:
                    x = layer(x, cos, sin)
        x = self.norm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1),
                                   ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8,
                 top_k: int | None = 40, stop_id: int | None = None, generator=None) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            cond = idx[:, -self.config.ctx:]
            logits, _ = self(cond)
            logits = logits[:, -1, :].float() / max(temperature, 1e-6)
            if top_k:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
            if stop_id is not None and bool((nxt == stop_id).all()):
                break
        return idx


def load_brain(path: str, device: str = "cpu", prefer: str = "model"):
    """Load a Brain from a checkpoint written by brain.train (last.pt / best.pt / ckpt-*.pt)."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    cfg = BrainConfig.from_dict(blob["config"])
    model = Brain(cfg)
    model.load_state_dict(blob[prefer] if prefer in blob else blob["model"])
    model.to(device)
    model.eval()
    return model, cfg, blob
