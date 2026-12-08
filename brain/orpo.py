# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Preference stage (PS1): learn from the replies MV2 chose AND the ones he rejected.

Stage 2 (brain.train on brain.dialog data) only ever sees his chosen replies. J1
(brain.prefeval) asks whether that alone puts his judgment in the weights. This stage
adds the missing half with an ORPO-style loss (Hong et al. 2024, arXiv 2403.07691):
for each pair, one pass over the chosen reply and one over the rejected reply after
the same context, then

    loss = NLL(chosen, mean per token) + lam * -log sigmoid(odds(chosen) - odds(rejected))
    odds(reply) = log(p / (1 - p)),  p = exp(mean log probability per token of the reply)

No reference model is needed, so it fits beside the live brain on the Blade card.

Splits (by his conversation, nothing leaks into J1):
  val   = stage 2's held-out 2% (brain.dialog.is_val); never touched, J1 scores it;
  sel   = another 2% of the rest (is_val of "sel:" + digest); picks best.pt;
  train = everything else.

PRIVATE INPUT: his records, the weights trained on them and anything they generate stay
on his machine. Logs and summary.json hold counts, losses and scores only.

  python -m brain.orpo --config configs/ps1-100m.json --data STAGE1_DATA --out RUN \
      --records OWN_DATA --init-from RUN2/best.pt --sft-data STAGE2_DATA

STAGE1_DATA only supplies tokenizer.json; --sft-data (optional) is the stage-2 set, whose
held-out turns give the masked NLL that shows whether style survives. The sharing flags
(--min-free-gb, --wait-hours, --max-hours, --yield-file, --yield-free-gb), resume
(last.pt) and --evals-dir behave exactly as in brain.train.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from . import dialog, prefeval

DEFAULTS = {
    "micro_pairs": 1, "accum": 32, "lr": 3e-5, "min_lr_ratio": 0.1, "warmup_steps": 30,
    "weight_decay": 0.01, "grad_clip": 1.0, "beta2": 0.95, "lam": 1.0, "epochs": 2.0,
    "max_steps": 0, "eval_every": 100, "sel_pairs": 400, "sft_val_batches": 40,
    "log_every": 5, "ckpt_minutes": 10.0, "max_hours": 0.0, "min_free_gb": 0.0,
    "wait_hours": 0.0, "yield_file": "", "yield_free_gb": 0.0, "seed": 1337, "device": "auto",
    "dtype": "auto", "threads": 0, "grad_ckpt": 0, "val_frac": 0.02, "sel_frac": 0.02,
    "evals_dir": "", "init_from": "",
}


def pair_digest(p: dict) -> str:
    """The conversation digest of a pair's chosen conversation (what dialog.build splits on)."""
    return dialog.conversation_digest(list(p["context"]) + [("mv2", p["chosen"])])


def split_of(in_val: bool, digest: str, sel_frac: float) -> str:
    if in_val:
        return "val"
    return "sel" if dialog.is_val("sel:" + digest, sel_frac) else "train"


def build_examples(pairs, tok, ids_of: dict, sel_frac: float):
    """Encode pairs into {"train": [...], "sel": [...]} lists of (context_ids, chosen_ids,
    rejected_ids); the stage-2 held-out pairs ("val") are counted and left out entirely."""
    ex = {"train": [], "sel": []}
    counts = {"val_left_out": 0, "unencodable": 0}
    for p in pairs:
        part = split_of(p["in_val"], pair_digest(p), sel_frac)
        if part == "val":
            counts["val_left_out"] += 1
            continue
        try:
            ex[part].append(prefeval.encode_pair(p["context"], p["chosen"], p["rejected"], tok, ids_of))
        except ValueError:
            counts["unencodable"] += 1
    counts["train"], counts["sel"] = len(ex["train"]), len(ex["sel"])
    return ex, counts


class Stream:
    """Deterministic shuffled passes over n items: index(j) is the j-th item drawn, so a
    resumed run continues exactly where it stopped."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self._epoch, self._perm = n, seed, -1, []

    def index(self, j: int) -> int:
        e, pos = divmod(j, self.n)
        if e != self._epoch:
            perm = list(range(self.n))
            random.Random(self.seed * 1000003 + e).shuffle(perm)
            self._epoch, self._perm = e, perm
        return self._perm[pos]


def fit(context, reply, ctx: int):
    """(tokens, n_context): the reply kept whole (cut to ctx - 1), context cut from the left,
    so that tokens[:-1] fits the model."""
    r = list(reply)[: ctx - 1]
    c = list(context)[-(ctx + 1 - len(r)):]
    return c + r, len(c)


def pack(seqs):
    """seqs: list of (tokens, n_context) -> (inp, tgt, mask) tensors of shape (B, W);
    mask is 1.0 where the target is a reply token."""
    import torch
    width = max(len(s) for s, _ in seqs) - 1
    inp = torch.zeros(len(seqs), width, dtype=torch.long)
    tgt = torch.zeros(len(seqs), width, dtype=torch.long)
    mask = torch.zeros(len(seqs), width)
    for row, (s, nc) in enumerate(seqs):
        n = len(s) - 1
        t = torch.tensor(s, dtype=torch.long)
        inp[row, :n] = t[:-1]
        tgt[row, :n] = t[1:]
        mask[row, nc - 1:n] = 1.0
    return inp, tgt, mask


def seq_logps(logits, tgt, mask):
    """(sum of log p over the reply tokens, number of reply tokens) per row."""
    import torch.nn.functional as F
    b, w, v = logits.shape
    nll = F.cross_entropy(logits.float().reshape(-1, v), tgt.reshape(-1), reduction="none").view(b, w)
    return -(nll * mask).sum(dim=1), mask.sum(dim=1).clamp(min=1.0)


def log_odds(mean_lp):
    """log(p / (1 - p)) for p = exp(mean_lp); mean_lp is kept just below 0 so it stays finite."""
    import torch
    m = mean_lp.clamp(max=-1e-4)
    return m - torch.log1p(-torch.exp(m))


def orpo_terms(sum_c, n_c, sum_r, n_r, lam: float):
    """The preference loss for a batch of pairs. Returns (loss, parts) where parts holds
    detached floats: nll, odds_loss, accuracy (share of pairs with chosen odds higher)."""
    import torch.nn.functional as F
    mc, mr = sum_c / n_c, sum_r / n_r
    margin = log_odds(mc) - log_odds(mr)
    odds_loss = -F.logsigmoid(margin)
    nll = -mc
    loss = (nll + lam * odds_loss).mean()
    parts = {"nll": float(nll.mean().detach()), "odds_loss": float(odds_loss.mean().detach()),
             "acc": float((margin > 0).float().mean().detach())}
    return loss, parts


def accuracy_from_lps(lps):
    """(accuracy, mean margin) from interleaved (chosen, rejected) reply log probabilities,
    the same rule as J1's primary measure: higher mean log probability per token wins."""
    flags, margins = [], []
    for i in range(0, len(lps) - 1, 2):
        (sc, nc), (sr, nr) = lps[i], lps[i + 1]
        mc, mr = sc / max(1, nc), sr / max(1, nr)
        flags.append(1 if mc > mr else 0)
        margins.append(mc - mr)
    n = len(flags)
    return (sum(flags) / n if n else float("nan")), (sum(margins) / n if n else float("nan"))


def sel_eval(model, sel, device: str, batch_size: int = 4):
    items = []
    for c, ch, rj in sel:
        items += [(c, ch), (c, rj)]
    lps = prefeval.reply_logprobs(model, items, device=device, batch_size=batch_size)
    model.train()
    return accuracy_from_lps(lps)


def parse(argv=None):
    from .model import BrainConfig
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="a folder with the stage-1 tokenizer.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", nargs="+", required=True, help="his preference records; private")
    ap.add_argument("--sft-data", default="", help="the stage-2 set (val.bin/val.mask) for the style check")
    ap.add_argument("--fresh", action="store_true")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), dest=k, type=type(v), default=None)
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    opts = dict(DEFAULTS)
    opts.update(cfg.get("train", {}))
    for k in DEFAULTS:
        if getattr(a, k) is not None:
            opts[k] = getattr(a, k)
    return a, BrainConfig.from_dict(cfg["model"]), opts


def main(argv=None) -> dict:
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from . import train as T
    from .model import Brain

    a, cfg, o = parse(argv)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(a.data).expanduser()
    device = T.pick_device(o["device"])
    if o["threads"]:
        torch.set_num_threads(int(o["threads"]))
    logf = open(out / "log.jsonl", "a", encoding="utf-8")

    def log(rec: dict) -> None:
        rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **rec}
        line = json.dumps(rec)
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    def finish(status: str, extra: dict) -> dict:
        summ = {"status": status, **extra}
        (out / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
        log({"summary": summ})
        logf.close()
        return summ

    if device == "cuda" and o["min_free_gb"] > 0:
        ok, free_gb = T.wait_for_gpu(o["min_free_gb"], o["wait_hours"])
        if not ok:
            return finish("no_gpu_room", {"free_gb": round(free_gb, 2), "need_gb": o["min_free_gb"]})

    tok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    ids_of = {t: tok.token_to_id(t) for t in [dialog.EOT, *dialog.ROLE_TOKENS.values()]}
    if any(v is None for v in ids_of.values()):
        raise SystemExit("tokenizer lacks the reserved turn tokens; use the stage-1 tokenizer from brain.prep")
    pairs, pcounts = prefeval.collect_pairs(a.records, val_frac=o["val_frac"], split="all")
    ex, ecounts = build_examples(pairs, tok, ids_of, o["sel_frac"])
    train_ex = ex["train"]
    sel = ex["sel"][: int(o["sel_pairs"])]
    pairs_per_step = int(o["micro_pairs"]) * int(o["accum"])
    if len(train_ex) < pairs_per_step or not sel:
        raise SystemExit(f"too few pairs: {len(train_ex)} train, {len(ex['sel'])} selection")
    total_steps = int(o["max_steps"]) or max(1, int(float(o["epochs"]) * len(train_ex)) // pairs_per_step)
    stream = Stream(len(train_ex), int(o["seed"]))
    ctx = cfg.ctx

    sft = None
    if a.sft_data:
        sd = Path(a.sft_data).expanduser()
        sval = np.memmap(sd / "val.bin", dtype=np.uint16, mode="r")
        sft = (sval, T.load_mask(sd / "val.mask", len(sval)))

    torch.manual_seed(int(o["seed"]))
    model = Brain(cfg).to(device)
    model.grad_ckpt = bool(int(o["grad_ckpt"]))
    dtype = T.pick_dtype(o["dtype"], device)
    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(dtype)

    def amp():
        if amp_dtype is None:
            return torch.autocast(device_type="cpu", enabled=False)
        return torch.autocast(device_type=device, dtype=amp_dtype)

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(dtype == "float16"))
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=(dtype == "float16"))
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": o["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
    try:
        opt = torch.optim.AdamW(groups, lr=o["lr"], betas=(0.9, o["beta2"]), eps=1e-8, fused=(device == "cuda"))
    except (TypeError, RuntimeError):
        opt = torch.optim.AdamW(groups, lr=o["lr"], betas=(0.9, o["beta2"]), eps=1e-8)

    step, best_key, start_eval = 0, None, None
    last_path = out / "last.pt"
    if last_path.exists() and not a.fresh:
        blob = torch.load(last_path, map_location="cpu", weights_only=False)
        if blob["config"] != cfg.to_dict():
            raise SystemExit("last.pt was trained with a different model config; use --fresh or a new --out")
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"])
        if blob.get("scaler"):
            scaler.load_state_dict(blob["scaler"])
        step, best_key, start_eval = blob["step"], blob.get("best_key"), blob.get("start_eval")
        log({"resumed": True, "step": step})
    elif o["init_from"]:
        src = torch.load(Path(o["init_from"]).expanduser(), map_location="cpu", weights_only=False)
        if src["config"] != cfg.to_dict():
            raise SystemExit("--init-from checkpoint has a different model config")
        model.load_state_dict(src["model"])
        log({"init_from": str(o["init_from"]), "init_step": src.get("step")})

    n_params = model.num_params()
    log({"start": True, "params": n_params, "device": device, "dtype": dtype, "total_steps": total_steps,
         "pairs_per_step": pairs_per_step, "lam": o["lam"], "lr": o["lr"], "pair_counts": pcounts,
         "example_counts": ecounts, "config": cfg.to_dict(),
         "gpu": torch.cuda.get_device_name() if device == "cuda" else ""})

    def state(kind: str = "full") -> dict:
        blob = {"model": model.state_dict(), "config": cfg.to_dict(), "step": step, "tokens": 0,
                "pairs": step * pairs_per_step, "best_key": best_key, "opts": o, "start_eval": start_eval}
        if kind == "full":
            blob.update({"opt": opt.state_dict(),
                         "scaler": scaler.state_dict() if scaler.is_enabled() else None})
        return blob

    def do_eval(at_step: int) -> dict:
        acc, margin = sel_eval(model, sel, device)
        rec = {"step": at_step, "sel_acc": round(acc, 4), "sel_margin": round(margin, 4), "sel_pairs": len(sel)}
        if sft is not None:
            v = T.evaluate(model, sft[0], ctx, 2, int(o["sft_val_batches"]), device, amp, sft[1])
            rec["sft_val_loss"] = round(v, 4)
        log(rec)
        return rec

    session_start = last_ckpt = time.time()
    window_t = time.time()
    status = "done"
    yield_info = {}
    model.train()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if step == 0 and start_eval is None:
        start_eval = do_eval(0)
    while step < total_steps:
        if o["yield_file"] and Path(o["yield_file"]).exists():
            status = "yielded"
            break
        if o["max_hours"] and time.time() - session_start > o["max_hours"] * 3600:
            status = "paused"
            break
        if device == "cuda" and o["yield_free_gb"] and step % max(1, int(o["log_every"])) == 0:
            free_gb = torch.cuda.mem_get_info()[0] / 1e9
            if free_gb < o["yield_free_gb"]:
                torch.cuda.empty_cache()
                free_gb = torch.cuda.mem_get_info()[0] / 1e9
            if free_gb < o["yield_free_gb"]:
                status = "yielded_vram"
                yield_info = {"free_gb_at_yield": round(free_gb, 2)}
                break
        lr = T.lr_at(step, total_steps, o)
        for grp in opt.param_groups:
            grp["lr"] = lr
        agg = {"loss": 0.0, "nll": 0.0, "odds_loss": 0.0, "acc": 0.0}
        base = step * pairs_per_step
        for k in range(int(o["accum"])):
            batch = [train_ex[stream.index(base + k * int(o["micro_pairs"]) + t)]
                     for t in range(int(o["micro_pairs"]))]
            seqs = [fit(c, ch, ctx) for c, ch, _ in batch] + [fit(c, rj, ctx) for c, _, rj in batch]
            inp, tgt, mask = pack(seqs)
            inp, tgt, mask = inp.to(device), tgt.to(device), mask.to(device)
            with amp():
                logits, _ = model(inp)
            s, n = seq_logps(logits, tgt, mask)
            m = len(batch)
            loss, parts = orpo_terms(s[:m], n[:m], s[m:], n[m:], float(o["lam"]))
            scaler.scale(loss / int(o["accum"])).backward()
            agg["loss"] += float(loss.detach()) / int(o["accum"])
            for key in ("nll", "odds_loss", "acc"):
                agg[key] += parts[key] / int(o["accum"])
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"]))
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % int(o["log_every"]) == 0 or step == 1:
            rec = {"step": step, "pairs": step * pairs_per_step, "lr": lr, "gnorm": round(gnorm, 3),
                   "sec_per_step": round((time.time() - window_t) / (1 if step == 1 else int(o["log_every"])), 2),
                   **{k: round(v, 4) for k, v in agg.items()}}
            if device == "cuda":
                rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            log(rec)
            window_t = time.time()
        if (o["eval_every"] and step % int(o["eval_every"]) == 0) or step == total_steps:
            rec = do_eval(step)
            key = [rec["sel_acc"], rec["sel_margin"]]
            if best_key is None or key > list(best_key):
                best_key = key
                save_blob = state("weights")
                T.save(out / "best.pt", save_blob)
        if time.time() - last_ckpt > o["ckpt_minutes"] * 60:
            T.save(last_path, state())
            last_ckpt = time.time()

    T.save(last_path, state())
    extra = {"step": step, "total_steps": total_steps, "pairs_seen": step * pairs_per_step, "params": n_params,
             "train_pairs": len(train_ex), "sel_pairs": len(sel), "lam": o["lam"], "device": device,
             "dtype": dtype, "session_hours": round((time.time() - session_start) / 3600, 3),
             "sel_acc_at_start": start_eval["sel_acc"] if start_eval else None,
             "best_sel_acc": best_key[0] if best_key else None, **yield_info}
    if start_eval and "sft_val_loss" in start_eval:
        extra["sft_val_loss_at_start"] = start_eval["sft_val_loss"]
    if device == "cuda":
        extra["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    if status == "done":
        if not (out / "best.pt").exists():
            T.save(out / "best.pt", state("weights"))
        if o["evals_dir"]:
            from .evalmp import run_minimal_pairs
            res = run_minimal_pairs(out / "best.pt", data_dir / "tokenizer.json", Path(o["evals_dir"]),
                                    device=device)
            (out / "minimal_pairs.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            extra["blimp_fast"] = res["blimp_macro"]
            extra["supplement_fast"] = res["supplement_macro"]
    return finish(status, extra)


if __name__ == "__main__":
    main()
