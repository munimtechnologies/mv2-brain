# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Stage 2 data: MV2's own conversations -> masked token files for brain.train.

His conversations are private. Run this only on his own machines; its outputs
(token files, masks, manifest with counts and hashes, never text) stay there too.

Turn protocol (all ids are reserved in the stage-1 tokenizer, see brain/prep.py):

  <|system|>...  <|memory|>recalled facts...  <|user|>question...
  <|mv2|>answer...<|endoftext|>
  <|mv2|><|lookup|>what to look up<|result|>what came back<|mv2|>answer...<|endoftext|>

Only what MV2 himself produces is trained on (mask 1): the text of his turns, the
<|endoftext|> that ends a turn, the <|lookup|> token where he decides to look
something up, the query, and the <|result|> token that ends the query. Everything
given to him (system, memory, user, result text, and the <|mv2|> that the runtime
puts before each of his turns) has mask 0. A runtime therefore stops generating at
<|endoftext|> (turn done) or <|result|> (run the look-up, append the result and
<|mv2|>, continue).

Input: JSONL files (or folders of them, or .json files holding a list), one
conversation per record, in any of these shapes (the name in brackets is the shape):
  {"messages": [...], "chosen": "..." | {...} | [...], "rejected": ...}   [preference]
      the context plus the reply he preferred (his own-cycle best turns); the
      rejected reply is kept out of stage 2 (it is for a later preference stage)
  {"messages": [{"role": "user"|"assistant"|"mv2"|"system"|"memory"|"lookup"|"result"|"tool", "content": "..."}]}
                                                                              [messages]
  {"conversations": [{"from": "human"|"gpt"|..., "value": "..."}]}           [sharegpt]
  {"prompt": "..." | [...], "response"|"completion"|"answer"|"chosen": "..."} [prompt-response]
  {"instruction": "...", "input": "...", "output": "..."}                    [alpaca]
  {"prompt": "...", "expected": ..., "system": "..."}                         [practice]
      a practice problem with its expected answer; left out of a build unless
      --shapes names it, because a bare answer is not how he talks

  python -m brain.dialog inspect FILES...      # shapes, keys, types and counts only, no text
  python -m brain.dialog build FILES... --tokenizer DATA1/tokenizer.json --out DATA2 [--shapes ...]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time
import zlib
from array import array
from pathlib import Path

ROLE_TOKENS = {"system": "<|system|>", "user": "<|user|>", "mv2": "<|mv2|>", "memory": "<|memory|>",
               "lookup": "<|lookup|>", "result": "<|result|>"}
ROLE_ALIASES = {
    "system": "system", "developer": "system",
    "user": "user", "human": "user", "person": "user", "sheehan": "user", "prompt": "user",
    "assistant": "mv2", "gpt": "mv2", "model": "mv2", "bot": "mv2", "mv2": "mv2", "chatgpt": "mv2",
    "memory": "memory", "recall": "memory", "context": "memory",
    "lookup": "lookup", "search": "lookup", "query": "lookup",
    "result": "result", "tool": "result", "function": "result", "observation": "result", "ipython": "result",
}
EOT = "<|endoftext|>"
TRAINED_ROLES = ("mv2", "lookup")
ALL_SHAPES = ("preference", "messages", "sharegpt", "prompt-response", "alpaca", "practice")
DEFAULT_SHAPES = ("preference", "messages", "sharegpt", "prompt-response", "alpaca")
ANSWER_KEYS = ("response", "completion", "answer", "chosen")
_LABEL_OK = re.compile(r"^[A-Za-z0-9_.:/+-]{1,40}$")


def sanitize(text: str) -> str:
    """Keep role markers out of message text so no message can forge a turn."""
    return text.replace("<|", "< |").replace("|>", "| >")


def _content(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, list):  # OpenAI-style content parts
        parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in v]
        return "\n".join(p for p in parts if p)
    return "" if v is None else str(v)


def _as_messages(v, default_role: str) -> list:
    """A reply or prompt given as a string, one message dict, or a list of message dicts."""
    if isinstance(v, dict) and ("content" in v or "value" in v):
        return [(v.get("role") or v.get("from") or default_role, v.get("content", v.get("value")))]
    if isinstance(v, list) and v and all(isinstance(m, dict) and ("content" in m or "value" in m) for m in v):
        return [(m.get("role") or m.get("from") or default_role, m.get("content", m.get("value"))) for m in v]
    return [(default_role, v)]


def _shape_and_messages(rec: dict):
    if isinstance(rec.get("messages"), list):
        msgs = [(m.get("role"), m.get("content")) for m in rec["messages"] if isinstance(m, dict)]
        if rec.get("chosen") is not None:
            reply = _as_messages(rec["chosen"], "assistant")
            if len(reply) > len(msgs) and reply[:len(msgs)] == msgs:
                return "preference", reply  # "chosen" already repeats the context
            return "preference", msgs + reply
        return "messages", msgs
    if isinstance(rec.get("conversations"), list):
        return "sharegpt", [(m.get("from") or m.get("role"), m.get("value", m.get("content")))
                            for m in rec["conversations"] if isinstance(m, dict)]
    if "prompt" in rec and any(k in rec for k in ANSWER_KEYS):
        ans = next(rec[k] for k in ANSWER_KEYS if k in rec)
        return "prompt-response", _as_messages(rec["prompt"], "user") + _as_messages(ans, "assistant")
    if "instruction" in rec and "output" in rec:
        q = _content(rec["instruction"])
        if _content(rec.get("input")):
            q = q + "\n\n" + _content(rec["input"])
        return "alpaca", [("user", q), ("mv2", rec["output"])]
    if "prompt" in rec and "expected" in rec:
        exp = rec["expected"]
        if not isinstance(exp, str):
            exp = json.dumps(exp, ensure_ascii=False) if isinstance(exp, (list, dict)) else str(exp)
        head = [("system", rec["system"])] if isinstance(rec.get("system"), str) and rec["system"].strip() else []
        return "practice", head + _as_messages(rec["prompt"], "user") + [("mv2", exp)]
    return None, None


def normalize(rec) -> tuple[list[tuple[str, str]] | None, str]:
    """Return ([(role, text), ...], shape) or (None, reason) for one record."""
    if isinstance(rec, list):
        rec = {"messages": rec}
    if not isinstance(rec, dict):
        return None, "not-an-object"
    shape, msgs = _shape_and_messages(rec)
    if msgs is None:
        return None, "unknown-shape"
    out = []
    for role, text in msgs:
        r = ROLE_ALIASES.get(str(role).strip().lower()) if role is not None else None
        if r is None:
            return None, f"unknown-role:{str(role)[:20]}"
        t = _content(text).strip()
        if t or r in ("mv2", "lookup"):
            out.append((r, t))
    if not any(r == "mv2" and t for r, t in out):
        return None, "no-mv2-turn"
    return out, shape


def conversation_digest(msgs) -> str:
    h = hashlib.sha1()
    for r, t in msgs:
        h.update(r.encode("utf-8") + b"\x00" + t.encode("utf-8") + b"\x01")
    return h.hexdigest()


def iter_records(paths):
    """Yield (source_key, record_or_None, error) from JSONL / JSON files and folders."""
    files = []
    for p in paths:
        p = Path(p).expanduser()
        if p.is_dir():
            files += sorted(x for x in p.rglob("*") if x.suffix in (".jsonl", ".json") and x.is_file())
        else:
            files.append(p)
    for f in files:
        if f.suffix == ".json":
            try:
                data = json.loads(f.read_text(encoding="utf-8", errors="replace"))
            except ValueError:
                yield f"{f.name}:0", None, "bad-json"
                continue
            items = data if isinstance(data, list) else [data]
            for i, rec in enumerate(items):
                yield f"{f.name}:{i}", rec, ""
            continue
        with open(f, encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield f"{f.name}:{i}", json.loads(line), ""
                except ValueError:
                    yield f"{f.name}:{i}", None, "bad-json"


def encode_conversation(msgs, tok, ids_of: dict) -> tuple[list[int], list[int]]:
    """Token ids and per-token train mask for one normalized conversation (see module doc)."""
    eot = ids_of[EOT]
    ids: list[int] = []
    mask: list[int] = []

    def put(tokens, m):
        ids.extend(tokens)
        mask.extend([m] * len(tokens))

    prev = None
    for i, (role, text) in enumerate(msgs):
        nxt = msgs[i + 1][0] if i + 1 < len(msgs) else None
        role_mask = 1 if role == "lookup" or (role == "result" and prev == "lookup") else 0
        if role == "lookup" and prev not in ("mv2",):
            put([ids_of["<|mv2|>"]], 0)  # a look-up always happens inside one of his turns
        put([ids_of[ROLE_TOKENS[role]]], role_mask)
        if text:
            put(tok.encode(sanitize(text), add_special_tokens=False).ids, 1 if role in TRAINED_ROLES else 0)
        if role == "mv2" and nxt != "lookup":
            put([eot], 1)  # he decides when his turn is over
        elif role == "lookup" and nxt != "result":
            put([ids_of["<|result|>"]], 1)  # he ends the query even if no result was logged
        prev = role
    if not ids or ids[-1] != eot:
        put([eot], 0)
    return ids, mask


def is_val(key: str, val_frac: float) -> bool:
    return (zlib.crc32(key.encode("utf-8")) & 0xFFFFFFFF) % 100000 < int(round(val_frac * 100000))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _type_name(v) -> str:
    if isinstance(v, list):
        if v and all(isinstance(m, dict) for m in v):
            return "list-of-objects"
        return "list"
    return {str: "str", dict: "object", bool: "bool", int: "number", float: "number"}.get(type(v), type(v).__name__)


def _quantiles(xs) -> dict:
    if not xs:
        return {}
    xs = sorted(xs)
    pick = lambda q: xs[min(len(xs) - 1, int(q * len(xs)))]  # noqa: E731
    return {"n": len(xs), "p10": pick(0.1), "p50": pick(0.5), "p90": pick(0.9), "max": xs[-1]}


def inspect(paths) -> dict:
    """Counts only: shapes, keys, value types, roles, lengths and skip reasons. Never any text.

    The one exception to "counts only" is the value of an "origin"/"source"/"family"
    field, and only when it is a short label (letters, digits and _ . : / + -, at most
    40 characters); anything else is counted as "<other>".
    """
    shapes, keys, roles, skips = (collections.Counter() for _ in range(4))
    types = collections.defaultdict(collections.Counter)
    labels = collections.defaultdict(collections.Counter)
    reply_chars = collections.defaultdict(list)
    turns = []
    seen = set()
    dupes = collections.Counter()
    n = 0
    for _key, rec, err in iter_records(paths):
        n += 1
        if err:
            skips[err] += 1
            continue
        if isinstance(rec, dict):
            keys.update(k[:40] for k in rec.keys())
            for k in ("chosen", "rejected", "expected", "prompt", "response", "messages", "check"):
                if k in rec:
                    types[k][_type_name(rec[k])] += 1
            for k in ("origin", "source", "family"):
                if k in rec:
                    v = rec[k]
                    labels[k][v if isinstance(v, str) and _LABEL_OK.match(v) else "<other>"] += 1
            for field in ("messages", "conversations"):
                if isinstance(rec.get(field), list):
                    for m in rec[field]:
                        if isinstance(m, dict):
                            roles[str(m.get("role", m.get("from")))[:20]] += 1
        msgs, why = normalize(rec)
        if msgs is None:
            skips[why] += 1
            continue
        shapes[why] += 1
        turns.append(len(msgs))
        reply_chars[why].append(sum(len(t) for r, t in msgs if r == "mv2"))
        d = conversation_digest(msgs)
        if d in seen:
            dupes[why] += 1
        seen.add(d)
    for k in labels:
        if len(labels[k]) > 50:  # too many distinct values to be labels: keep counts only
            labels[k] = collections.Counter({"<distinct values>": len(labels[k])})
    return {"records": n, "usable": sum(shapes.values()), "shapes": dict(shapes),
            "unique_conversations": len(seen), "duplicates": dict(dupes),
            "top_level_keys": dict(keys.most_common(30)), "value_types": {k: dict(v) for k, v in types.items()},
            "labels": {k: dict(v.most_common(50)) for k, v in labels.items()},
            "raw_roles": dict(roles.most_common(30)),
            "mv2_reply_chars": {k: _quantiles(v) for k, v in reply_chars.items()},
            "skipped": dict(skips), "mean_turns": round(sum(turns) / len(turns), 2) if turns else 0}


def build(paths, tokenizer: Path, out: Path, val_frac: float = 0.02, version: str = "mv2-dialog-v1",
          shapes=DEFAULT_SHAPES, dedupe: bool = True) -> dict:
    from tokenizers import Tokenizer
    shapes = tuple(shapes)
    bad = [s for s in shapes if s not in ALL_SHAPES]
    if bad:
        raise SystemExit(f"unknown shapes {bad}; choose from {', '.join(ALL_SHAPES)}")
    tok = Tokenizer.from_file(str(tokenizer))
    ids_of = {t: tok.token_to_id(t) for t in [EOT, *ROLE_TOKENS.values()]}
    missing = [t for t, i in ids_of.items() if i is None]
    if missing:
        raise SystemExit(f"tokenizer lacks reserved tokens {missing}; use the stage-1 tokenizer from brain.prep")
    if tok.get_vocab_size() > 65535:
        raise SystemExit("vocab too large for uint16 token files")
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    stats = {s: {"conversations": 0, "tokens": 0, "trained_tokens": 0} for s in ("train", "val")}
    skipped = collections.Counter()
    roles = collections.Counter()
    used_shapes = collections.Counter()
    seen = set()
    handles = {}
    for s in ("train", "val"):
        handles[s] = (open(out / f"{s}.bin.part", "wb"), open(out / f"{s}.mask.part", "wb"))
    try:
        for key, rec, err in iter_records(paths):
            if err:
                skipped[err] += 1
                continue
            msgs, why = normalize(rec)
            if msgs is None:
                skipped[why] += 1
                continue
            if why not in shapes:
                skipped[f"shape-not-selected:{why}"] += 1
                continue
            digest = conversation_digest(msgs)
            if dedupe:
                if digest in seen:
                    skipped["duplicate"] += 1
                    continue
                seen.add(digest)
            ids, mask = encode_conversation(msgs, tok, ids_of)
            roles.update(r for r, _ in msgs)
            used_shapes[why] += 1
            # Split by content, so a repeated conversation can never sit in both splits.
            s = "val" if is_val(digest, val_frac) else "train"
            a_ids, a_mask = array("H", ids), array("B", mask)
            if sys.byteorder != "little":
                a_ids.byteswap()
            a_ids.tofile(handles[s][0])
            a_mask.tofile(handles[s][1])
            st = stats[s]
            st["conversations"] += 1
            st["tokens"] += len(ids)
            st["trained_tokens"] += sum(mask)
    finally:
        for fb, fm in handles.values():
            fb.close()
            fm.close()
    for s in ("train", "val"):
        os.replace(out / f"{s}.bin.part", out / f"{s}.bin")
        os.replace(out / f"{s}.mask.part", out / f"{s}.mask")
        stats[s]["sha256_bin"] = sha256_file(out / f"{s}.bin")
        stats[s]["sha256_mask"] = sha256_file(out / f"{s}.mask")
    (out / "tokenizer.json").write_bytes(Path(tokenizer).read_bytes())
    manifest = {"version": version, "kind": "stage-2 dialogue (private: never publish this folder)",
                "tokenizer_sha256": sha256_file(out / "tokenizer.json"), "val_frac": val_frac,
                "split_rule": "crc32(sha1 of the normalized conversation) % 100000 < val_frac*100000 -> val",
                "shapes_selected": list(shapes), "shapes_used": dict(used_shapes), "dedupe": dedupe,
                "splits": stats, "roles": dict(roles), "skipped": dict(skipped),
                "token_dtype": "uint16 little-endian; mask uint8 (1 = trained)",
                "seconds": round(time.time() - started, 1),
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("inspect", help="shapes, keys, types and counts only (no text)")
    pi.add_argument("paths", nargs="+")
    pb = sub.add_parser("build", help="write train/val .bin + .mask and manifest.json")
    pb.add_argument("paths", nargs="+")
    pb.add_argument("--tokenizer", required=True)
    pb.add_argument("--out", required=True)
    pb.add_argument("--val-frac", type=float, default=0.02)
    pb.add_argument("--version", default="mv2-dialog-v1")
    pb.add_argument("--shapes", default=",".join(DEFAULT_SHAPES),
                    help=f"comma list of shapes to use (any of {', '.join(ALL_SHAPES)}; 'all' for every one)")
    pb.add_argument("--keep-duplicates", action="store_true", help="do not drop repeated conversations")
    a = ap.parse_args(argv)
    if a.cmd == "inspect":
        res = inspect(a.paths)
    else:
        shapes = ALL_SHAPES if a.shapes == "all" else tuple(s.strip() for s in a.shapes.split(",") if s.strip())
        res = build(a.paths, Path(a.tokenizer).expanduser(), Path(a.out).expanduser(), a.val_frac, a.version,
                    shapes=shapes, dedupe=not a.keep_duplicates)
        res = {"splits": {s: {k: v for k, v in d.items() if not k.startswith("sha")}
                          for s, d in res["splits"].items()}, "shapes_used": res["shapes_used"],
               "skipped": res["skipped"], "roles": res["roles"]}
    print(json.dumps(res, indent=1), flush=True)
    return res


if __name__ == "__main__":
    main()
