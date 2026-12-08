# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Chosen-versus-rejected eval (J1): does the brain prefer the reply MV2 chose?

His own-cycle preference records hold a conversation, the reply he chose and, for
most of them, a reply he rejected. For each such pair this asks a brain checkpoint
for the log probability of each reply (its text and the <|endoftext|> that ends
his turn) after the same context, in the stage-2 turn protocol (brain/dialog.py).
A pair is right when the chosen reply gets the higher mean log probability per
token (primary) or the higher total (secondary). Chance is 50%.

Held-out only by default: a pair is used when its chosen conversation falls in
stage 2's validation split (the same digest and rule as `brain.dialog build`, so
stage 2 never trained on it). Two honesty checks come with every score:
  - length baselines: how often the shorter (or longer) reply is the chosen one,
    so a brain that only learned "short is good" is visible;
  - a "novel" subset: pairs whose chosen reply text never appears as a chosen reply
    in a training-split conversation (a repeated stock answer can be memorised).
Accuracy is also given per origin label (feedback_sat, claude_edit, ...).

PRIVATE INPUT: run it only on his own machine. The output holds counts, scores and
short origin labels only, never any text.

  python -m brain.prefeval OWN_DATA --tokenizer DATA1/tokenizer.json \
      --ckpt s1=RUN1/best.pt --ckpt s2=RUN2/best.pt --out reports/j1-prefeval.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from . import dialog


def text_digest(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()


def pair_from_record(rec):
    """(context, chosen_text, rejected_text, origin, digest) or (None, reason).

    context is the normalized conversation before the reply; digest is the
    `conversation_digest` of the chosen conversation, the key stage 2 splits on.
    """
    if not isinstance(rec, dict) or not isinstance(rec.get("messages"), list) or rec.get("chosen") is None:
        return None, "not-preference"
    rej = rec.get("rejected")
    if not isinstance(rej, str) or not rej.strip():
        return None, "no-rejected"
    msgs_c, shape = dialog.normalize(rec)
    if msgs_c is None:
        return None, shape
    if shape != "preference":
        return None, "not-preference"
    msgs_r, why = dialog.normalize(dict(rec, chosen=rej))
    if msgs_r is None:
        return None, "bad-rejected"
    k = 0
    while k < min(len(msgs_c), len(msgs_r)) and msgs_c[k] == msgs_r[k]:
        k += 1
    tail_c, tail_r = msgs_c[k:], msgs_r[k:]
    if not tail_c or not tail_r:
        return None, "same-reply"
    if len(tail_c) != 1 or len(tail_r) != 1 or tail_c[0][0] != "mv2" or tail_r[0][0] != "mv2":
        return None, "reply-not-one-turn"
    if not tail_c[0][1] or not tail_r[0][1]:
        return None, "empty-reply"
    origin = rec.get("origin")
    origin = origin if isinstance(origin, str) and dialog._LABEL_OK.match(origin) else "<other>"
    return (msgs_c[:k], tail_c[0][1], tail_r[0][1], origin, dialog.conversation_digest(msgs_c)), "ok"


def encode_pair(context, chosen: str, rejected: str, tok, ids_of: dict):
    """(context_ids, chosen_ids, rejected_ids): context starts with <|endoftext|> and ends
    with the <|mv2|> that opens his turn; each reply is its text plus <|endoftext|>."""
    eot, mv2 = ids_of[dialog.EOT], ids_of["<|mv2|>"]
    out = []
    for reply in (chosen, rejected):
        ids, mask = dialog.encode_conversation(list(context) + [("mv2", reply)], tok, ids_of)
        j = len(ids) - 1 - ids[::-1].index(mv2)  # the last <|mv2|> opens the reply
        if not all(mask[j + 1:]):
            raise ValueError("reply tokens are not all trained tokens")
        out.append(([eot] + ids[:j + 1], ids[j + 1:]))
    if out[0][0] != out[1][0]:
        raise ValueError("chosen and rejected contexts differ")
    return out[0][0], out[0][1], out[1][1]


def collect_pairs(paths, val_frac: float = 0.02, split: str = "val"):
    """Read his records once. Returns (pairs, counts): pairs are dicts with the context,
    both replies, origin and a `novel` flag; counts says what was skipped and why."""
    counts = {"records": 0, "skipped": {}, "duplicate_pairs": 0}
    train_chosen = set()
    seen_conv = {}
    pairs, seen_pairs = [], set()
    for _key, rec, err in dialog.iter_records(paths):
        counts["records"] += 1
        if err:
            counts["skipped"][err] = counts["skipped"].get(err, 0) + 1
            continue
        if isinstance(rec, dict) and isinstance(rec.get("messages"), list) and rec.get("chosen") is not None:
            msgs, shape = dialog.normalize(rec)
            if msgs is not None and shape == "preference":
                d = dialog.conversation_digest(msgs)
                is_val = seen_conv.setdefault(d, dialog.is_val(d, val_frac))
                if not is_val:
                    train_chosen.add(text_digest(msgs[-1][1]))
        got, why = pair_from_record(rec)
        if got is None:
            counts["skipped"][why] = counts["skipped"].get(why, 0) + 1
            continue
        context, chosen, rejected, origin, digest = got
        in_val = dialog.is_val(digest, val_frac)
        if split == "val" and not in_val:
            counts["skipped"]["train-split"] = counts["skipped"].get("train-split", 0) + 1
            continue
        key = (digest, text_digest(rejected))
        if key in seen_pairs:
            counts["duplicate_pairs"] += 1
            continue
        seen_pairs.add(key)
        pairs.append({"context": context, "chosen": chosen, "rejected": rejected, "origin": origin,
                      "in_val": in_val, "chosen_digest": text_digest(chosen),
                      "rejected_digest": text_digest(rejected)})
    for p in pairs:
        p["novel"] = p["chosen_digest"] not in train_chosen
        p["rejected_seen_as_chosen"] = p["rejected_digest"] in train_chosen
    counts["pairs"] = len(pairs)
    counts["train_chosen_replies"] = len(train_chosen)
    return pairs, counts


def reply_logprobs(model, items, device: str = "cpu", batch_size: int = 16):
    """For each (context_ids, reply_ids): (sum of log p over the reply tokens, n tokens).

    A sequence longer than the model's context keeps its reply whole (cut to ctx - 1
    tokens if it is longer itself) and drops context from the left."""
    import torch
    import torch.nn.functional as F
    ctx = model.config.ctx
    seqs = []
    for c, r in items:
        r = list(r)[: ctx - 1]
        c = list(c)[-(ctx + 1 - len(r)):]
        seqs.append((c + r, len(c)))
    out = [None] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    model.eval()
    with torch.no_grad():
        for b in range(0, len(order), batch_size):
            idx = order[b:b + batch_size]
            width = max(len(seqs[i][0]) for i in idx)
            x = torch.zeros(len(idx), width, dtype=torch.long)
            m = torch.zeros(len(idx), width - 1)
            for row, i in enumerate(idx):
                s, nc = seqs[i]
                x[row, :len(s)] = torch.tensor(s, dtype=torch.long)
                m[row, nc - 1:len(s) - 1] = 1.0  # targets s[nc:] are the reply tokens
            x = x.to(device)
            logits, _ = model(x[:, :-1])
            lp = F.log_softmax(logits.float(), dim=-1).gather(-1, x[:, 1:].unsqueeze(-1)).squeeze(-1).cpu()
            sums = (lp * m).sum(dim=1).tolist()
            ns = m.sum(dim=1).tolist()
            for row, i in enumerate(idx):
                out[i] = (sums[row], int(ns[row]))
    return out


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(mid - half, 4), round(mid + half, 4)]


def sign_test_p(b: int, c: int) -> float:
    """Two-sided exact binomial p-value for b successes against c (ties left out)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def summarize(flags, subset=None) -> dict:
    """flags: list of 1/0 per pair (or None for pairs left out)."""
    idx = [i for i in range(len(flags)) if flags[i] is not None and (subset is None or subset[i])]
    k = sum(flags[i] for i in idx)
    n = len(idx)
    return {"n": n, "right": k, "acc": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def score(pairs, encoded, lps) -> dict:
    """Scores for one checkpoint from its reply log probabilities (2 per pair)."""
    mean_flags, sum_flags, margins = [], [], []
    for i, _p in enumerate(pairs):
        (sc, nc), (sr, nr) = lps[2 * i], lps[2 * i + 1]
        mc, mr = sc / max(1, nc), sr / max(1, nr)
        mean_flags.append(1 if mc > mr else 0)
        sum_flags.append(1 if sc > sr else 0)
        margins.append(mc - mr)
    novel = [p["novel"] for p in pairs]
    res = {"mean_per_token": summarize(mean_flags), "total": summarize(sum_flags),
           "novel_mean_per_token": summarize(mean_flags, novel),
           "mean_margin_nats": round(sum(margins) / len(margins), 4) if margins else None,
           "by_origin": {}}
    for o in sorted({p["origin"] for p in pairs}):
        res["by_origin"][o] = summarize(mean_flags, [p["origin"] == o for p in pairs])
    res["_flags"] = mean_flags
    return res


def length_baselines(pairs, encoded) -> dict:
    shorter, longer = [], []
    for _ctx, c, r in encoded:
        if len(c) == len(r):
            shorter.append(None)
            longer.append(None)
        else:
            shorter.append(1 if len(c) < len(r) else 0)
            longer.append(1 if len(c) > len(r) else 0)
    return {"shorter_wins": summarize(shorter), "longer_wins": summarize(longer),
            "equal_length": sum(1 for s in shorter if s is None)}


def run(paths, tokenizer: Path, ckpts: dict, device: str = "cpu", val_frac: float = 0.02,
        split: str = "val", limit: int = 0, batch_size: int = 16) -> dict:
    from tokenizers import Tokenizer
    from .model import load_brain
    started = time.time()
    tok = Tokenizer.from_file(str(tokenizer))
    ids_of = {t: tok.token_to_id(t) for t in [dialog.EOT, *dialog.ROLE_TOKENS.values()]}
    if any(v is None for v in ids_of.values()):
        raise SystemExit("tokenizer lacks the reserved turn tokens; use the stage-1 tokenizer from brain.prep")
    pairs, counts = collect_pairs(paths, val_frac=val_frac, split=split)
    if limit:
        pairs = pairs[:limit]
    encoded = [encode_pair(p["context"], p["chosen"], p["rejected"], tok, ids_of) for p in pairs]
    items = []
    for ctx, c, r in encoded:
        items += [(ctx, c), (ctx, r)]
    res = {"eval": "J1 chosen-vs-rejected (brain.prefeval)", "split": split, "val_frac": val_frac,
           "counts": counts, "pairs_scored": len(pairs),
           "novel_pairs": sum(1 for p in pairs if p["novel"]),
           "rejected_seen_as_chosen_in_train": sum(1 for p in pairs if p["rejected_seen_as_chosen"]),
           "origins": {o: sum(1 for p in pairs if p["origin"] == o) for o in sorted({p["origin"] for p in pairs})},
           "reply_tokens": {"chosen_mean": round(sum(len(e[1]) for e in encoded) / max(1, len(encoded)), 1),
                            "rejected_mean": round(sum(len(e[2]) for e in encoded) / max(1, len(encoded)), 1)},
           "baselines": length_baselines(pairs, encoded), "models": {}, "paired": {}}
    flags = {}
    for name, path in ckpts.items():
        model, _cfg, blob = load_brain(str(path), device=device)
        lps = reply_logprobs(model, items, device=device, batch_size=batch_size)
        s = score(pairs, encoded, lps)
        flags[name] = s.pop("_flags")
        s.update({"ckpt": str(path), "step": blob.get("step"), "tokens": blob.get("tokens")})
        res["models"][name] = s
        del model
    names = list(ckpts)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = flags[names[i]], flags[names[j]]
            only_a = sum(1 for x, y in zip(a, b) if x and not y)
            only_b = sum(1 for x, y in zip(a, b) if y and not x)
            res["paired"][f"{names[j]}-vs-{names[i]}"] = {
                "acc_diff": round((sum(b) - sum(a)) / max(1, len(a)), 4),
                f"only_{names[j]}_right": only_b, f"only_{names[i]}_right": only_a,
                "sign_test_p": round(sign_test_p(only_b, only_a), 6)}
    res["seconds"] = round(time.time() - started, 1)
    res["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return res


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="his preference records (JSONL files or folders); private")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="NAME=PATH, repeatable")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--split", choices=("val", "all"), default="val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args(argv)
    ckpts = {}
    for spec in a.ckpt:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--ckpt wants NAME=PATH, got {spec!r}")
        ckpts[name] = Path(path).expanduser()
    res = run(a.paths, Path(a.tokenizer).expanduser(), ckpts, a.device, a.val_frac, a.split, a.limit, a.batch_size)
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(json.dumps({"pairs": res["pairs_scored"], "novel": res["novel_pairs"],
                      "models": {k: v["mean_per_token"] for k, v in res["models"].items()},
                      "baselines": {k: v for k, v in res["baselines"].items() if k != "equal_length"},
                      "paired": res["paired"]}), flush=True)
    return res


if __name__ == "__main__":
    main()
