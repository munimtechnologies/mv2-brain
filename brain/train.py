# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Train MV2's brain from scratch. Polite on a shared GPU, resumable, honest logs.

  python -m brain.train --config configs/base-100m.json --data DATA --out RUN

DATA holds train.bin / val.bin (uint16 tokens) and tokenizer.json from brain.prep
(stage 1) or brain.dialog (stage 2). When DATA also has train.mask / val.mask
(uint8, one byte per token, from brain.dialog), only tokens whose mask is 1 are
trained on and scored: MV2's own turns, not the other speaker's.
RUN gets log.jsonl, last.pt (resume point: model + optimizer + data RNG), best.pt
(best validation weights), optional milestone weights ckpt-<N>M.pt and summary.json.

Sharing the card (the Blade's RTX 3070 also runs MV2's live brain and the nightly
own_cycle): --min-free-gb waits for room before touching the GPU (up to
--wait-hours), --max-hours stops cleanly after a session, --yield-file stops at the
next step whenever that file exists, and --yield-free-gb stops when the card's free
memory falls below that many GB (someone else needs it). Every stop writes last.pt
first, and running the same command again continues where it stopped.
Memory this process's own allocator holds but is not using never counts against it:
the room check hands that cache back first (v0.1.3; before that a second run in the
same process waited on its own cache, and a growing cache could look like a neighbour).
--grad-ckpt 1 trades about 30% speed for much less activation memory.
--init-from CKPT starts a fresh run from another run's weights (stage 2 on stage 1).
--epochs N sets the budget as N passes over DATA when --max-tokens is not given.
--eval-at-start 1 scores the starting weights on the validation windows before step 1.
--optimizer muon (v0.1.8) uses Muon for the blocks' weight matrices and AdamW for the
rest (brain/muon.py); the default stays adamw. A run cannot resume with the other one.
--train-subset-tokens N (v0.1.8) trains on only about N tokens of train.bin, taken as
evenly spaced chunks of --subset-chunk tokens across the whole file (the file is in
source order, so a prefix would be one source), to study repeated data. Validation
is unchanged.
--replay-data DIR --replay-every K (v0.1.15) keeps stage-1 reading alive during a later
stage: every K-th optimizer step (steps K-1, 2K-1, ... counting from 0) reads unmasked
windows of DIR/train.bin (the stage-1 data, same tokenizer) instead of DATA, so that one
step in K is plain text. Unless --max-steps is given, the step budget grows by K/(K-1),
so DATA still gets its full budget. Validation and best.pt stay on DATA's own windows.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from .model import Brain, BrainConfig

DEFAULTS = {
    "batch_size": 8, "block": 0, "accum": 1, "lr": 6e-4, "min_lr_ratio": 0.1,
    "warmup_steps": 200, "weight_decay": 0.1, "grad_clip": 1.0, "beta2": 0.95,
    "max_tokens": 0, "max_steps": 0, "eval_every": 500, "eval_batches": 20,
    "log_every": 20, "ckpt_minutes": 30.0, "max_hours": 0.0, "min_free_gb": 0.0,
    "wait_hours": 0.0, "yield_file": "", "seed": 1337, "device": "auto",
    "dtype": "auto", "milestones_m": "", "evals_dir": "", "threads": 0,
    "grad_ckpt": 0, "yield_free_gb": 0.0, "init_from": "", "epochs": 0.0,
    "eval_at_start": 0, "optimizer": "adamw", "muon_momentum": 0.95,
    "train_subset_tokens": 0, "subset_chunk": 65536,
    "replay_data": "", "replay_every": 0,
}
OPTIMIZERS = ("adamw", "muon")


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="JSON with 'model' (BrainConfig) and optional 'train' sections")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fresh", action="store_true", help="ignore an existing last.pt")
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


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def pick_dtype(name: str, device: str) -> str:
    if name != "auto":
        return name
    if device != "cuda":
        return "float32"
    major, _ = torch.cuda.get_device_capability()
    if major >= 8:
        return "bfloat16"
    if major == 7:
        return "float16"
    return "float32"  # Pascal (GTX 1050): no fast half precision


def lr_at(step: int, total: int, o: dict) -> float:
    if step < o["warmup_steps"]:
        return o["lr"] * (step + 1) / max(1, o["warmup_steps"])
    if total <= o["warmup_steps"]:
        return o["lr"]
    p = min(1.0, (step - o["warmup_steps"]) / max(1, total - o["warmup_steps"]))
    floor = o["lr"] * o["min_lr_ratio"]
    return floor + 0.5 * (o["lr"] - floor) * (1 + math.cos(math.pi * p))


def subset_tokens(data, n_tokens: int, chunk: int = 65536):
    """About n_tokens of `data` as evenly spaced chunks (in memory); all of it if n_tokens covers it."""
    n_tokens = int(n_tokens)
    if n_tokens <= 0 or n_tokens >= len(data):
        return data
    chunk = max(1, min(int(chunk), n_tokens))
    n_chunks = max(1, n_tokens // chunk)
    stride = len(data) // n_chunks
    return np.concatenate([np.asarray(data[i * stride:i * stride + chunk]) for i in range(n_chunks)])


def is_replay_step(step: int, every: int) -> bool:
    """With --replay-every K, steps K-1, 2K-1, ... (counting from 0) read the replay data."""
    return every >= 2 and step % every == every - 1


def replay_budget(total_steps: int, every: int) -> int:
    """Steps needed so that DATA still gets `total_steps` steps when one in `every` is replay."""
    if every < 2:
        return total_steps
    return total_steps * every // (every - 1)


def make_batch(data: np.ndarray, starts, block: int, mask: np.ndarray | None = None):
    """CPU tensors x, y for windows starting at `starts`; y is -100 where the target's mask is 0."""
    x = np.stack([data[s:s + block] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1:s + 1 + block] for s in starts]).astype(np.int64)
    if mask is not None:
        m = np.stack([mask[s + 1:s + 1 + block] for s in starts])
        y = np.where(m > 0, y, -100)
    return torch.from_numpy(x), torch.from_numpy(y)


def to_device(x, y, device: str):
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def sample_batch(data, mask, block, bsz, hi, gen, device, tries: int = 20):
    """Random windows; with a mask, redraw (up to `tries`) until some target is trainable."""
    for _ in range(tries):
        starts = torch.randint(0, hi, (bsz,), generator=gen).tolist()
        x, y = make_batch(data, starts, block, mask)
        if mask is None or bool((y != -100).any()):
            break
    return to_device(x, y, device)


@torch.no_grad()
def evaluate(model, val: np.ndarray, block: int, bsz: int, n_batches: int, device: str, amp,
             mask: np.ndarray | None = None) -> float:
    """Mean loss per scored token over fixed windows (the same windows every time)."""
    model.eval()
    g = torch.Generator().manual_seed(1234)
    hi = len(val) - block - 1
    total, count = 0.0, 0
    for _ in range(n_batches):
        starts = torch.randint(0, hi, (bsz,), generator=g).tolist()
        x, y = to_device(*make_batch(val, starts, block, mask), device)
        n = int((y != -100).sum())
        if n == 0:
            continue
        with amp():
            _, loss = model(x, y)
        total += float(loss) * n
        count += n
    model.train()
    return total / count if count else float("nan")


def save(path: Path, blob: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, path)


def gpu_room_gb(free_bytes: float, reserved_bytes: float = 0, allocated_bytes: float = 0) -> float:
    """GB this process could use: the card's free memory plus its own unused allocator cache."""
    return (free_bytes + max(0, reserved_bytes - allocated_bytes)) / 1e9


def probe_gpu_gb() -> float:
    """Room on the card as this process should see it.

    torch keeps freed GPU memory in its own cache, and the driver reports that cache as
    used. So first drop dead objects and hand the cache back, then count whatever cache
    is still held but unused as room too.
    """
    gc.collect()
    torch.cuda.empty_cache()
    free, _total = torch.cuda.mem_get_info()
    return gpu_room_gb(free, torch.cuda.memory_reserved(), torch.cuda.memory_allocated())


def wait_for_gpu(min_free_gb: float, wait_hours: float, probe=None, sleep=time.sleep) -> tuple[bool, float]:
    probe = probe or probe_gpu_gb
    deadline = time.time() + wait_hours * 3600
    while True:
        free_gb = probe()
        if free_gb >= min_free_gb:
            return True, free_gb
        if time.time() >= deadline:
            return False, free_gb
        print(json.dumps({"waiting_for_gpu": True, "free_gb": round(free_gb, 2), "need_gb": min_free_gb}),
              flush=True)
        sleep(60)


def load_mask(path: Path, n: int):
    if not path.exists():
        return None
    m = np.memmap(path, dtype=np.uint8, mode="r")
    if len(m) != n:
        raise SystemExit(f"{path.name} has {len(m)} entries but the token file has {n}")
    return m


def make_optimizer(model, o: dict):
    name = str(o["optimizer"]).lower()
    if name not in OPTIMIZERS:
        raise SystemExit(f"--optimizer must be one of {OPTIMIZERS}, not {o['optimizer']!r}")
    if name == "muon":
        from .muon import build_optimizer
        return build_optimizer(model, lr=o["lr"], weight_decay=o["weight_decay"], betas=(0.9, o["beta2"]),
                               momentum=float(o["muon_momentum"]))
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": o["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
    device_is_cuda = next(model.parameters()).is_cuda
    try:
        return torch.optim.AdamW(groups, lr=o["lr"], betas=(0.9, o["beta2"]), eps=1e-8, fused=device_is_cuda)
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(groups, lr=o["lr"], betas=(0.9, o["beta2"]), eps=1e-8)


def load_replay(o: dict, block: int, vocab_size: int):
    """(memmap of the replay data's train.bin, K) or (None, 0) when replay is off."""
    every = int(o["replay_every"])
    if not every:
        return None, 0
    if every < 2 or not o["replay_data"]:
        raise SystemExit("--replay-every must be at least 2 and needs --replay-data")
    path = Path(o["replay_data"]).expanduser() / "train.bin"
    if not path.exists():
        raise SystemExit(f"no replay data at {path}")
    replay = np.memmap(path, dtype=np.uint16, mode="r")
    if len(replay) <= block + 1:
        raise SystemExit("replay data too small for this block size")
    top = int(replay[: min(len(replay), 20_000_000)].max())
    if top >= vocab_size:
        raise SystemExit(f"replay data has token id {top} but the model's vocab_size is {vocab_size}")
    return replay, every


def main(argv=None) -> dict:
    a, cfg, o = parse(argv)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(a.data).expanduser()
    device = pick_device(o["device"])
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
        ok, free_gb = wait_for_gpu(o["min_free_gb"], o["wait_hours"])
        if not ok:
            return finish("no_gpu_room", {"free_gb": round(free_gb, 2), "need_gb": o["min_free_gb"]})

    train = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    train_mask = load_mask(data_dir / "train.mask", len(train))
    val_mask = load_mask(data_dir / "val.mask", len(val))
    if int(o["train_subset_tokens"]):
        train = subset_tokens(train, int(o["train_subset_tokens"]), int(o["subset_chunk"]))
        if train_mask is not None:
            train_mask = subset_tokens(train_mask, int(o["train_subset_tokens"]), int(o["subset_chunk"]))
    block = int(o["block"] or cfg.ctx)
    if block > cfg.ctx:
        raise SystemExit("block cannot exceed the model's ctx")
    if len(val) <= block + 1 or len(train) <= block + 1:
        raise SystemExit("data too small for this block size")
    top = max(int(train[: min(len(train), 20_000_000)].max()), int(val.max()))
    if top >= cfg.vocab_size:
        raise SystemExit(f"data has token id {top} but the model's vocab_size is {cfg.vocab_size}")
    replay, replay_every = load_replay(o, block, cfg.vocab_size)
    tokens_per_step = o["batch_size"] * block * o["accum"]
    # Budget: --max-steps, else --max-tokens, else --epochs passes over the data, else one pass.
    budget = int(o["max_tokens"]) or (int(float(o["epochs"]) * len(train)) if o["epochs"] else len(train))
    total_steps = int(o["max_steps"]) or replay_budget(max(1, budget // tokens_per_step), replay_every)

    torch.manual_seed(o["seed"])
    model = Brain(cfg).to(device)
    model.grad_ckpt = bool(int(o["grad_ckpt"]))
    dtype = pick_dtype(o["dtype"], device)
    amp_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(dtype)

    def amp():
        if amp_dtype is None:
            return torch.autocast(device_type="cpu", enabled=False)
        return torch.autocast(device_type=device, dtype=amp_dtype)

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(dtype == "float16"))
    except (AttributeError, TypeError):  # torch < 2.3
        scaler = torch.cuda.amp.GradScaler(enabled=(dtype == "float16"))
    opt = make_optimizer(model, o)

    gen = torch.Generator().manual_seed(o["seed"])
    step, tokens, best = 0, 0, float("inf")
    start_val = None  # validation loss of the starting weights (--eval-at-start), kept across sessions
    last_path = out / "last.pt"
    if last_path.exists() and not a.fresh:
        blob = torch.load(last_path, map_location="cpu", weights_only=False)
        if blob["config"] != cfg.to_dict():
            raise SystemExit("last.pt was trained with a different model config; use --fresh or a new --out")
        was = str((blob.get("opts") or {}).get("optimizer", "adamw")).lower()
        if was != str(o["optimizer"]).lower():
            raise SystemExit(f"last.pt was trained with {was}, not {o['optimizer']}; use --fresh or a new --out")
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"])
        if blob.get("scaler"):
            scaler.load_state_dict(blob["scaler"])
        gen.set_state(blob["gen"])
        step, tokens, best = blob["step"], blob["tokens"], blob.get("best", float("inf"))
        start_val = blob.get("val_at_start")
        log({"resumed": True, "step": step, "tokens": tokens})
    elif o["init_from"]:
        src = torch.load(Path(o["init_from"]).expanduser(), map_location="cpu", weights_only=False)
        if src["config"] != cfg.to_dict():
            raise SystemExit("--init-from checkpoint has a different model config")
        model.load_state_dict(src["model"])
        log({"init_from": str(o["init_from"]), "init_step": src.get("step"), "init_tokens": src.get("tokens")})

    milestones = sorted(int(float(m) * 1e6) for m in str(o["milestones_m"]).split(",") if m.strip())
    n_params = model.num_params()
    start_rec = {"start": True, "params": n_params, "device": device, "dtype": dtype, "block": block,
                 "tokens_per_step": tokens_per_step, "total_steps": total_steps, "config": cfg.to_dict(),
                 "grad_ckpt": model.grad_ckpt, "masked": train_mask is not None,
                 "optimizer": str(o["optimizer"]).lower(),
                 "train_tokens_available": int(len(train)),
                 "gpu": torch.cuda.get_device_name() if device == "cuda" else ""}
    if replay is not None:
        start_rec.update({"replay_every": replay_every, "replay_tokens_available": int(len(replay))})
    log(start_rec)

    def state(kind: str = "full") -> dict:
        blob = {"model": model.state_dict(), "config": cfg.to_dict(), "step": step, "tokens": tokens,
                "best": best, "opts": o, "val_at_start": start_val}
        if kind == "full":
            blob.update({"opt": opt.state_dict(), "gen": gen.get_state(),
                         "scaler": scaler.state_dict() if scaler.is_enabled() else None})
        return blob

    session_start = last_ckpt = time.time()
    window_t, window_tok = time.time(), 0
    hi = len(train) - block - 1
    rhi = len(replay) - block - 1 if replay is not None else 0
    status = "done"
    yield_info = {}
    model.train()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if int(o["eval_at_start"]) and step == 0:
        # Where the starting weights stand (stage 2: the stage-1 brain on his turns, before any step).
        v0 = evaluate(model, val, block, o["batch_size"], o["eval_batches"], device, amp, val_mask)
        start_val = round(v0, 4)
        log({"step": 0, "tokens": 0, "val_loss": start_val, "at_start": True})
    while step < total_steps:
        if o["yield_file"] and Path(o["yield_file"]).exists():
            status = "yielded"
            break
        if o["max_hours"] and time.time() - session_start > o["max_hours"] * 3600:
            status = "paused"
            break
        if device == "cuda" and o["yield_free_gb"] and step % max(1, o["log_every"]) == 0:
            free_gb = torch.cuda.mem_get_info()[0] / 1e9
            if free_gb < o["yield_free_gb"]:
                # Our own allocator's cache may be what filled the card: hand it back and look again.
                torch.cuda.empty_cache()
                free_gb = torch.cuda.mem_get_info()[0] / 1e9
            if free_gb < o["yield_free_gb"]:
                status = "yielded_vram"
                yield_info = {"free_gb_at_yield": round(free_gb, 2)}
                break
        lr = lr_at(step, total_steps, o)
        for grp in opt.param_groups:
            grp["lr"] = lr
        replaying = replay is not None and is_replay_step(step, replay_every)
        loss_sum = 0.0
        for _ in range(o["accum"]):
            if replaying:
                x, y = sample_batch(replay, None, block, o["batch_size"], rhi, gen, device)
            else:
                x, y = sample_batch(train, train_mask, block, o["batch_size"], hi, gen, device)
            with amp():
                _, loss = model(x, y)
            loss_sum += float(loss.detach())
            scaler.scale(loss / o["accum"]).backward()
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"]))
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        prev_tokens = tokens
        step += 1
        tokens += tokens_per_step
        window_tok += tokens_per_step
        if step % o["log_every"] == 0 or step == 1:
            dt = max(1e-9, time.time() - window_t)
            rec = {"step": step, "tokens": tokens, "loss": round(loss_sum / o["accum"], 4), "lr": lr,
                   "gnorm": round(gnorm, 3), "tok_per_s": round(window_tok / dt)}
            if replay is not None:
                rec["replay"] = replaying
            if device == "cuda":
                rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            log(rec)
            window_t, window_tok = time.time(), 0
        if (o["eval_every"] and step % o["eval_every"] == 0) or step == total_steps:
            v = evaluate(model, val, block, o["batch_size"], o["eval_batches"], device, amp, val_mask)
            log({"step": step, "tokens": tokens, "val_loss": round(v, 4)})
            if v < best:
                best = v
                save(out / "best.pt", state("weights"))
        for m in milestones:
            if prev_tokens < m <= tokens:
                save(out / f"ckpt-{m // 1_000_000}M.pt", state("weights"))
        if time.time() - last_ckpt > o["ckpt_minutes"] * 60:
            save(last_path, state())
            last_ckpt = time.time()

    save(last_path, state())
    extra = {"step": step, "total_steps": total_steps, "tokens": tokens, "params": n_params,
             "best_val_loss": None if best == float("inf") else round(best, 4), "device": device,
             "dtype": dtype, "optimizer": str(o["optimizer"]).lower(), "train_tokens_available": int(len(train)),
             "session_hours": round((time.time() - session_start) / 3600, 3), **yield_info}
    if replay is not None:
        extra["replay_every"] = replay_every
        extra["replay_steps"] = step // replay_every
    if start_val is not None:
        extra["val_loss_at_start"] = start_val
    if device == "cuda":
        extra["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    if status == "done":
        if not (out / "best.pt").exists():
            save(out / "best.pt", state("weights"))
        if o["evals_dir"]:
            from .evalmp import run_minimal_pairs
            tok_path = data_dir / "tokenizer.json"
            res = run_minimal_pairs(out / "best.pt", tok_path, Path(o["evals_dir"]), device=device)
            (out / "minimal_pairs.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
            extra["blimp_fast"] = res["blimp_macro"]
            extra["supplement_fast"] = res["supplement_macro"]
    return finish(status, extra)


if __name__ == "__main__":
    main()
