# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Muon for the brain's hidden matrices, AdamW for everything else, in one optimizer.

Muon (Keller Jordan, 2024; "Muon is Scalable for LLM Training", Liu et al. 2025,
arXiv 2502.16982) keeps a momentum of each weight matrix's gradient and replaces the
update by the nearest semi-orthogonal matrix, found with a few Newton-Schulz steps.
We use Moonshot's scaling: the orthogonalised update is multiplied by
0.2 * sqrt(max(rows, cols)), which gives it about the same RMS as a typical AdamW
update, so the same learning rate, schedule and decoupled weight decay serve both.

Which tensors get Muon: every 2-D weight inside the transformer blocks (q, k, v, o,
gate, up, down). The token embedding (tied to the output head), the norms and any
other tensor get AdamW. One torch Optimizer holds both kinds of group, so the trainer's
learning-rate loop, GradScaler, state_dict and resume work unchanged.
"""
from __future__ import annotations

import math

import torch

# Quintic Newton-Schulz coefficients from Keller Jordan's Muon (maximise the slope at 0).
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximately U V^T for g = U S V^T (singular values land near 1, roughly 0.7 to 1.2).

    Always computed in float32 (the Dell's Pascal card has no fast half precision).
    """
    if g.dim() != 2:
        raise ValueError("newton_schulz needs a 2-D tensor")
    a, b, c = NS_COEFFS
    x = g.float()
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.t()
    x = x / (x.norm() + eps)
    for _ in range(steps):
        m = x @ x.t()
        x = a * x + (b * m + c * (m @ m)) @ x
    if tall:
        x = x.t()
    return x


def muon_scale(shape) -> float:
    """Moonshot's RMS match: 0.2 * sqrt(max(rows, cols))."""
    return 0.2 * math.sqrt(max(int(shape[0]), int(shape[1])))


class MuonAdamW(torch.optim.Optimizer):
    """Groups with use_muon=True get Muon; the rest get AdamW (torch's formulas)."""

    def __init__(self, params, lr: float = 1e-3, weight_decay: float = 0.0, momentum: float = 0.95,
                 nesterov: bool = True, ns_steps: int = 5, betas=(0.9, 0.95), eps: float = 1e-8):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
                        ns_steps=ns_steps, betas=tuple(betas), eps=eps, use_muon=False)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                st = self.state[p]
                if group["use_muon"]:
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(grad)
                    buf = st["momentum_buffer"]
                    buf.mul_(group["momentum"]).add_(grad)
                    upd = grad.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf
                    o = newton_schulz(upd, group["ns_steps"])
                    if wd:
                        p.mul_(1 - lr * wd)
                    p.add_(o.to(p.dtype), alpha=-lr * muon_scale(p.shape))
                else:
                    beta1, beta2 = group["betas"]
                    if "exp_avg" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    st["step"] += 1
                    t = st["step"]
                    st["exp_avg"].lerp_(grad, 1 - beta1)
                    st["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    bc1 = 1 - beta1 ** t
                    bc2 = 1 - beta2 ** t
                    denom = (st["exp_avg_sq"].sqrt() / math.sqrt(bc2)).add_(group["eps"])
                    if wd:
                        p.mul_(1 - lr * wd)
                    p.addcdiv_(st["exp_avg"], denom, value=-lr / bc1)
        return loss


def split_params(model):
    """(muon, adamw_decay, adamw_no_decay) lists; tied weights appear once."""
    muon, decay, no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() == 2 and name.startswith("layers."):
            muon.append(p)
        elif p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    return muon, decay, no_decay


def build_optimizer(model, lr: float, weight_decay: float, betas=(0.9, 0.95), momentum: float = 0.95,
                    ns_steps: int = 5) -> MuonAdamW:
    muon, decay, no_decay = split_params(model)
    groups = [
        {"params": muon, "use_muon": True, "weight_decay": weight_decay},
        {"params": decay, "use_muon": False, "weight_decay": weight_decay},
        {"params": no_decay, "use_muon": False, "weight_decay": 0.0},
    ]
    groups = [g for g in groups if g["params"]]
    return MuonAdamW(groups, lr=lr, momentum=momentum, ns_steps=ns_steps, betas=betas)
