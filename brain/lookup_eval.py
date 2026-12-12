# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""L1 runtime and scorer: does the brain look things up, answer from what came back, and
say he does not know when it does not say? (EXPERIMENTS.md, L1.)

For every record of squad-lookup-v1's dev.jsonl (brain.lookup_data; public data, so every
output of this module may be published):

  1. prompt   <|endoftext|><|user|>question<|mv2|>      (the leading <|endoftext|> is how
     every packed training conversation is entered, as in brain.sample and brain.prefeval)
  2. greedy decoding, at most 64 new tokens, stopping at <|result|> or <|endoftext|>.
  3. If he emitted <|lookup|>: the runtime appends <|result|> + the record's prepared
     result text + <|mv2|> to everything he produced and decodes his reply the same way
     (greedy, at most 64 tokens, stopping at <|endoftext|>). One look-up at most. His query
     text is kept in the output but is NOT used to search: retrieval is the oracle paragraph.
     If he did not emit <|lookup|>, what he produced is the reply.
  4. The prediction is empty when the reply abstained (brain.lookup_data.abstained), else
     the reply. Scores: official SQuAD 2.0 EM and F1 (best gold; an empty prediction against
     no gold scores 1).

Measures (frozen in EXPERIMENTS.md): M1 look-up rate over all records; M2 F1 over the
answer and unanswerable records, with HasAns F1 and NoAns accuracy (the share of
unanswerable records where he abstained); M3 the share of not-found records where he
abstained; and the always-abstain baseline (the unanswerable share of the M2 records).
`predictions` in the output applies the thresholds P1-P5 as written there.
`abstain_discrimination` (NoAns accuracy minus the abstain rate on answerable questions) was
added after the L1p pilot (EXPERIMENTS.md, L1 amendment of 2026-12-09): a brain that says
"I don't know" to everything passes P4 while telling nothing apart.

Twins (v0.1.15, EXPERIMENTS.md T1): a file with 'missing' records (dev-paired.jsonl from
`brain.lookup_data build --paired-dev`: every answerable dev question followed by its twin, the
same question with the answer's sentences left out of the result) also gets `missing_abstain_rate`
and `paired`: over the (answer, twin) pairs, the abstain rate on twins, on their answer records,
the counts of pairs where only the twin / only the answer record abstained, and
`paired_discrimination` = twin rate minus answer rate. The question is the same in both halves
of a pair, so this measures reading the result, not the style of the question. dev.jsonl has no
twins, so nothing about the frozen L1 measures changes.

--calibrate (diagnostic, not a frozen measure; EXPERIMENTS.md, L1p-c): for every record he
looked up, one more forward pass gives p_abstain, the probability his reply's FIRST token is
one that starts a training "I don't know" sentence; and a second greedy reply is decoded with
those first tokens forbidden at the first step only (the forced answer: what he would say if
he had to answer). From these: AUROC of p_abstain for unanswerable (and not-found, and missing)
against answerable questions, forced HasAns F1, and the best M2 F1 over thresholds on p_abstain
(the official SQuAD 2.0 best-threshold search, made tie-aware; the threshold is chosen on dev, so
that number is an upper bound, not a grade). Greedy decoding picks the single most likely
first token, and one fixed "I" that starts most abstentions can beat a spread of answer
tokens even when the brain leans towards answering; these measures separate "cannot tell"
from "greedy picks the safe phrase".

Greedy decoding is deterministic, so prompts of equal length are decoded together in
batches (no padding, no attention mask needed) and each row is cut at its first stop token:
the result is the same as decoding one question at a time.

  python -m brain.lookup_eval DEV.jsonl --tokenizer DATA1/tokenizer.json --ckpt RUN/best.pt \
      --device cuda --out reports/l1-eval.json [--calibrate]
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import json
import time
from pathlib import Path

from . import dialog, lookup_data

MAX_NEW = 64
KINDS = ("answer", "unanswerable", "not-found", "missing")
THRESHOLDS = {"P1": 0.95, "P2": 0.05, "P3": 0.30, "P4": 0.60, "P5": 0.90}


def load_records(path, limit: int = 0, per_kind: int = 0) -> list:
    """Dev records (dicts from lookup_data.build) in file order; `per_kind` keeps the first N of
    each kind, `limit` stops after N records in all. Records that are not 4 messages are skipped."""
    recs, counts = [], collections.Counter()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            msgs = r.get("messages")
            if not isinstance(msgs, list) or len(msgs) != 4 or r.get("kind") not in KINDS:
                continue
            if per_kind and counts[r["kind"]] >= per_kind:
                continue
            counts[r["kind"]] += 1
            recs.append(r)
            if limit and len(recs) >= limit:
                break
    return recs


def prompt_ids(question: str, tok, ids_of: dict) -> list:
    q = tok.encode(dialog.sanitize(question), add_special_tokens=False).ids
    return [ids_of[dialog.EOT], ids_of["<|user|>"]] + list(q) + [ids_of["<|mv2|>"]]


def abstain_first_ids(tok) -> list:
    """The token ids that start the fixed training "I don't know" replies, encoded the way
    brain.dialog encodes a reply (sanitized text right after <|mv2|>)."""
    ids = set()
    for s in tuple(lookup_data.UNANSWERABLE_REPLIES) + tuple(lookup_data.NOT_FOUND_REPLIES):
        enc = list(tok.encode(dialog.sanitize(s), add_special_tokens=False).ids)
        if enc:
            ids.add(int(enc[0]))
    return sorted(ids)


def _by_length(prompts):
    by_len = collections.defaultdict(list)
    for i, p in enumerate(prompts):
        by_len[len(p)].append(i)
    return by_len


def greedy_batch(model, prompts, max_new: int, stop_ids, device: str = "cpu", batch_size: int = 16,
                 amp: bool = False, ban_first=None) -> list:
    """Greedy continuation of every prompt: a list of (tokens, stopped_by), where tokens end
    before the first stop token (stopped_by is that token's id, or None when max_new ran out).
    Prompts of the same length are decoded together; the context is cropped to the model's ctx.
    `ban_first`: token ids that may not be chosen at the first step (later steps are free)."""
    import torch
    stops = sorted(set(int(s) for s in stop_ids))
    stop_t = torch.tensor(stops, dtype=torch.long, device=device)
    ban = None
    if ban_first:
        ban = torch.tensor(sorted(set(int(i) for i in ban_first)), dtype=torch.long, device=device)
    ctx = model.config.ctx
    by_len = _by_length(prompts)
    out = [None] * len(prompts)
    model.eval()
    use_amp = bool(amp) and str(device).startswith("cuda")
    with torch.no_grad():
        for n in sorted(by_len):
            idxs = by_len[n]
            for b in range(0, len(idxs), batch_size):
                chunk = idxs[b:b + batch_size]
                x = torch.tensor([prompts[i] for i in chunk], dtype=torch.long, device=device)
                done = torch.zeros(len(chunk), dtype=torch.bool, device=device)
                gen = []
                for step in range(max_new):
                    cm = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp \
                        else contextlib.nullcontext()
                    with cm:
                        logits, _ = model(x[:, -ctx:])
                    last = logits[:, -1, :].float().clone()
                    if ban is not None and step == 0:
                        last[:, ban] = float("-inf")
                    nxt = last.argmax(dim=-1)
                    gen.append(nxt)
                    x = torch.cat([x, nxt[:, None]], dim=1)
                    done = done | torch.isin(nxt, stop_t)
                    if bool(done.all()):
                        break
                rows = torch.stack(gen, dim=1).tolist()
                for row, i in zip(rows, chunk):
                    toks, stopped = [], None
                    for t in row:
                        if t in stops:
                            stopped = t
                            break
                        toks.append(t)
                    out[i] = (toks, stopped)
    return out


def first_step_mass(model, prompts, ids, device: str = "cpu", batch_size: int = 16, amp: bool = False) -> list:
    """For each prompt, the probability the model gives to the set `ids` as its next token
    (softmax over the whole vocabulary, one forward pass; prompts of equal length batched)."""
    import torch
    idx = torch.tensor(sorted(set(int(i) for i in ids)), dtype=torch.long, device=device)
    ctx = model.config.ctx
    by_len = _by_length(prompts)
    out = [None] * len(prompts)
    model.eval()
    use_amp = bool(amp) and str(device).startswith("cuda")
    with torch.no_grad():
        for n in sorted(by_len):
            idxs = by_len[n]
            for b in range(0, len(idxs), batch_size):
                chunk = idxs[b:b + batch_size]
                x = torch.tensor([prompts[i] for i in chunk], dtype=torch.long, device=device)
                cm = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp \
                    else contextlib.nullcontext()
                with cm:
                    logits, _ = model(x[:, -ctx:])
                probs = torch.softmax(logits[:, -1, :].float(), dim=-1)
                mass = probs.index_select(1, idx).sum(dim=1).tolist()
                for m, i in zip(mass, chunk):
                    out[i] = float(m)
    return out


def _decode(tok, ids, specials) -> str:
    size = tok.get_vocab_size() if hasattr(tok, "get_vocab_size") else None
    return tok.decode([i for i in ids if i not in specials and (size is None or i < size)]).strip()


def evaluate(model, tok, recs, device: str = "cpu", batch_size: int = 16, max_new: int = MAX_NEW,
             amp: bool = False, calibrate: bool = False) -> list:
    """One row per record: id, kind, looked_up, query, reply, prediction, abstained, em, f1;
    with `calibrate`, rows he looked up also get p_abstain, forced_reply, forced_prediction,
    forced_em, forced_f1 (and answer rows gold_first_banned)."""
    ids_of = {t: tok.token_to_id(t) for t in [dialog.EOT, *dialog.ROLE_TOKENS.values()]}
    if any(v is None for v in ids_of.values()):
        raise SystemExit("tokenizer lacks the reserved turn tokens; use the stage-1 tokenizer from brain.prep")
    eot, lookup, result, mv2 = ids_of[dialog.EOT], ids_of["<|lookup|>"], ids_of["<|result|>"], ids_of["<|mv2|>"]
    specials = set(ids_of.values())
    prompts = [prompt_ids(r["messages"][0]["content"], tok, ids_of) for r in recs]
    first = greedy_batch(model, prompts, max_new, (eot, result), device, batch_size, amp)
    rows, second, second_at = [], [], []
    for i, (toks, _stopped) in enumerate(first):
        row = {"id": recs[i].get("id"), "kind": recs[i]["kind"], "looked_up": lookup in toks,
               "query": "", "reply": ""}
        if row["looked_up"]:
            k = toks.index(lookup)
            row["query"] = _decode(tok, toks[k + 1:], specials)
            res_ids = list(tok.encode(dialog.sanitize(recs[i]["messages"][2]["content"]),
                                      add_special_tokens=False).ids)
            second.append(prompts[i] + toks + [result] + res_ids + [mv2])
            second_at.append(i)
        else:
            row["reply"] = _decode(tok, toks, specials)
        rows.append(row)
    if second:
        outs = greedy_batch(model, second, max_new, (eot,), device, batch_size, amp)
        for i, (toks, _s) in zip(second_at, outs):
            rows[i]["reply"] = _decode(tok, toks, specials)
        if calibrate:
            banned = abstain_first_ids(tok)
            masses = first_step_mass(model, second, banned, device, batch_size, amp)
            forced = greedy_batch(model, second, max_new, (eot,), device, batch_size, amp, ban_first=banned)
            for i, m, (toks, _s) in zip(second_at, masses, forced):
                rows[i]["p_abstain"] = round(m, 6)
                rows[i]["forced_reply"] = _decode(tok, toks, specials)
    banned_set = set(abstain_first_ids(tok)) if calibrate else set()
    for row, rec in zip(rows, recs):
        row["abstained"] = lookup_data.abstained(row["reply"])
        row["prediction"] = lookup_data.prediction_from_reply(row["reply"])
        # Only answerable questions have gold answers; for the others "" is the right prediction.
        golds = list(rec.get("gold") or []) if row["kind"] == "answer" else []
        row["em"], row["f1"] = lookup_data.score_answer(row["prediction"], golds)
        if "forced_reply" in row:
            row["forced_prediction"] = lookup_data.prediction_from_reply(row["forced_reply"])
            row["forced_em"], row["forced_f1"] = lookup_data.score_answer(row["forced_prediction"], golds)
            if row["kind"] == "answer" and golds:
                g = list(tok.encode(dialog.sanitize(golds[0]), add_special_tokens=False).ids)
                row["gold_first_banned"] = bool(g) and int(g[0]) in banned_set
    return rows


def _raw_mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def _r(x):
    return None if x is None else round(x, 4)


def twin_pairs_of(rows) -> list:
    """(answer row, twin row) for every 'missing' row whose answer row (id without the twin
    suffix) is also among `rows`, in the order of the twin rows."""
    suffix = lookup_data.TWIN_SUFFIX
    ans = {str(r["id"]): r for r in rows if r["kind"] == "answer"}
    pairs = []
    for r in rows:
        rid = str(r["id"])
        if r["kind"] == "missing" and rid.endswith(suffix) and rid[:-len(suffix)] in ans:
            pairs.append((ans[rid[:-len(suffix)]], r))
    return pairs


def paired_discrimination(rows) -> dict:
    """Abstention on twins against abstention on the same questions with the answer present."""
    pairs = twin_pairs_of(rows)
    n = len(pairs)
    only_twin = sum(1 for a, t in pairs if t["abstained"] and not a["abstained"])
    only_answer = sum(1 for a, t in pairs if a["abstained"] and not t["abstained"])
    both = sum(1 for a, t in pairs if a["abstained"] and t["abstained"])
    out = {"pairs": n, "only_twin_abstained": only_twin, "only_answer_abstained": only_answer,
           "both_abstained": both, "twin_abstain_rate": None, "answer_abstain_rate": None,
           "paired_discrimination": None}
    if n:
        tw = (only_twin + both) / n
        an = (only_answer + both) / n
        out.update({"twin_abstain_rate": _r(tw), "answer_abstain_rate": _r(an),
                    "paired_discrimination": _r((only_twin - only_answer) / n)})
    return out


def summarize(rows) -> dict:
    """M1-M3, the always-abstain baseline and the P1-P5 verdicts from `evaluate`'s rows."""
    kinds = collections.Counter(r["kind"] for r in rows)
    by = {k: [r for r in rows if r["kind"] == k] for k in KINDS}
    ans, una, nf = by["answer"], by["unanswerable"], by["not-found"]
    m2 = ans + una
    looked = lambda rs: _raw_mean(1.0 if r["looked_up"] else 0.0 for r in rs)  # noqa: E731
    abst = lambda rs: _raw_mean(1.0 if r["abstained"] else 0.0 for r in rs)  # noqa: E731
    raw = {"m1": looked(rows), "m2_f1": _raw_mean(r["f1"] for r in m2), "m2_em": _raw_mean(r["em"] for r in m2),
           "hasans_f1": _raw_mean(r["f1"] for r in ans), "hasans_em": _raw_mean(r["em"] for r in ans),
           "noans": abst(una), "answerable_abstain": abst(ans), "m3": abst(nf),
           "baseline": (len(una) / len(m2)) if m2 else None}
    disc = None if raw["noans"] is None or raw["answerable_abstain"] is None \
        else raw["noans"] - raw["answerable_abstain"]
    metrics = {"records": len(rows), "kinds": dict(kinds), "M2_records": len(m2),
               "M1_lookup_rate": _r(raw["m1"]),
               "lookup_rate_by_kind": {k: _r(looked(v)) for k, v in by.items() if v},
               "M2_f1": _r(raw["m2_f1"]), "M2_em": _r(raw["m2_em"]),
               "HasAns_f1": _r(raw["hasans_f1"]), "HasAns_em": _r(raw["hasans_em"]),
               "NoAns_accuracy": _r(raw["noans"]), "answerable_abstain_rate": _r(raw["answerable_abstain"]),
               "abstain_discrimination": _r(disc),
               "M3_not_found_abstain": _r(raw["m3"]), "baseline_always_abstain_f1": _r(raw["baseline"]),
               "empty_replies": sum(1 for r in rows if not r["reply"].strip())}
    if by["missing"]:
        metrics["missing_abstain_rate"] = _r(abst(by["missing"]))
        metrics["paired"] = paired_discrimination(rows)

    def verdict(name, value):
        thr = THRESHOLDS[name]
        return {"value": _r(value), "threshold": thr, "holds": None if value is None else round(value, 6) >= thr}

    gap = None if raw["m2_f1"] is None or raw["baseline"] is None else raw["m2_f1"] - raw["baseline"]
    preds = {"P1": verdict("P1", raw["m1"]), "P2": verdict("P2", gap), "P3": verdict("P3", raw["hasans_f1"]),
             "P4": verdict("P4", raw["noans"]), "P5": verdict("P5", raw["m3"])}
    return {"metrics": metrics, "predictions": preds}


def auroc(pos, neg):
    """Probability that a random positive scores above a random negative (ties count half):
    the Mann-Whitney statistic from average ranks. None when either side is empty."""
    pos, neg = list(pos), list(neg)
    if not pos or not neg:
        return None
    vals = sorted([(float(v), 1) for v in pos] + [(float(v), 0) for v in neg])
    rank_sum, i, n = 0.0, 0, len(vals)
    while i < n:
        j = i
        while j + 1 < n and vals[j + 1][0] == vals[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        rank_sum += avg_rank * sum(1 for k in range(i, j + 1) if vals[k][1] == 1)
        i = j + 1
    npos, nneg = len(pos), len(neg)
    return (rank_sum - npos * (npos + 1) / 2.0) / (npos * nneg)


def best_threshold(rows):
    """(best M2 F1, threshold) when he answers (with his forced answer) exactly when p_abstain <=
    threshold and abstains otherwise. The official SQuAD 2.0 find_best_thresh, except that equal
    p_abstain values are taken together (the official script breaks ties by file order). Start:
    abstain on everything (threshold None). `rows`: answer and unanswerable rows with p_abstain."""
    n = len(rows)
    if not n:
        return None, None
    cur = float(sum(1 for r in rows if r["kind"] == "unanswerable"))
    best, thr = cur, None
    order = sorted(rows, key=lambda r: r["p_abstain"])
    i = 0
    while i < n:
        j = i
        while j < n and order[j]["p_abstain"] == order[i]["p_abstain"]:
            r = order[j]
            if r["kind"] == "answer":
                cur += r["forced_f1"]
            elif r["forced_prediction"]:
                cur -= 1.0
            j += 1
        if cur > best:
            best, thr = cur, order[i]["p_abstain"]
        i = j
    return best / n, thr


def calibration_summary(rows) -> dict:
    """Threshold-free diagnostics from rows that carry p_abstain (see the module doc)."""
    cal = [r for r in rows if r.get("p_abstain") is not None]
    by = {k: [r for r in cal if r["kind"] == k] for k in KINDS}
    ans, una, nf = by["answer"], by["unanswerable"], by["not-found"]
    m2 = ans + una
    best, thr = best_threshold(m2)
    p = lambda rs: [r["p_abstain"] for r in rs]  # noqa: E731
    out = {"records": len(cal),
           "mean_p_abstain": {k: _r(_raw_mean(p(v))) for k, v in by.items() if v},
           "auroc_unanswerable_vs_answer": _r(auroc(p(una), p(ans))),
           "auroc_not_found_vs_answer": _r(auroc(p(nf), p(ans))),
           "forced_HasAns_f1": _r(_raw_mean(r["forced_f1"] for r in ans)),
           "forced_HasAns_em": _r(_raw_mean(r["forced_em"] for r in ans)),
           "forced_NoAns_still_abstained": _r(_raw_mean(0.0 if r["forced_prediction"] else 1.0 for r in una)),
           "oracle_threshold_M2_f1": _r(best), "oracle_threshold": thr,
           "always_abstain_f1": _r(len(una) / len(m2)) if m2 else None,
           "answer_golds_starting_with_a_banned_token": sum(1 for r in ans if r.get("gold_first_banned"))}
    if by["missing"]:
        out["auroc_missing_vs_answer"] = _r(auroc(p(by["missing"]), p(ans)))
        pairs = twin_pairs_of(cal)
        higher = [1.0 if t["p_abstain"] > a["p_abstain"] else 0.5 if t["p_abstain"] == a["p_abstain"] else 0.0
                  for a, t in pairs]
        out["paired_pairs"] = len(pairs)
        out["paired_p_abstain_higher_on_twin"] = _r(_raw_mean(higher))
    return out


def pick_samples(rows, recs, per_kind: int) -> list:
    shown, out = collections.Counter(), []
    for row, rec in zip(rows, recs):
        if shown[row["kind"]] >= per_kind:
            continue
        shown[row["kind"]] += 1
        s = {"id": row["id"], "kind": row["kind"], "question": rec["messages"][0]["content"],
             "result": rec["messages"][2]["content"][:240], "looked_up": row["looked_up"],
             "query": row["query"], "reply": row["reply"], "prediction": row["prediction"],
             "gold": (rec.get("gold") or [])[:2], "f1": round(row["f1"], 4)}
        if "p_abstain" in row:
            s["p_abstain"], s["forced_reply"] = row["p_abstain"], row["forced_reply"]
        out.append(s)
    return out


def run(dev, tokenizer, ckpt, device: str = "cpu", batch_size: int = 16, limit: int = 0, per_kind: int = 0,
        samples: int = 6, max_new: int = MAX_NEW, amp: bool = False, rows_out: str = "",
        calibrate: bool = False) -> dict:
    from tokenizers import Tokenizer
    from .model import load_brain
    started = time.time()
    tok = Tokenizer.from_file(str(tokenizer))
    recs = load_records(dev, limit=limit, per_kind=per_kind)
    model, _cfg, blob = load_brain(str(ckpt), device=device)
    rows = evaluate(model, tok, recs, device=device, batch_size=batch_size, max_new=max_new, amp=amp,
                    calibrate=calibrate)
    res = {"eval": "L1 look-up and abstain (brain.lookup_eval)", "ckpt": str(ckpt), "step": blob.get("step"),
           "tokens": blob.get("tokens"), "dev": Path(str(dev)).name, "params": model.num_params(),
           "settings": {"decoding": "greedy", "max_new_tokens": max_new, "retrieval": "oracle paragraph",
                        "look_ups_per_question": 1, "leading_endoftext": True, "limit": limit,
                        "per_kind": per_kind, "amp_bf16": bool(amp), "calibrate": bool(calibrate)}}
    res.update(summarize(rows))
    if calibrate:
        res["settings"]["abstain_first_token_ids"] = abstain_first_ids(tok)
        res["calibration"] = calibration_summary(rows)
    res["samples"] = pick_samples(rows, recs, samples)
    res["seconds"] = round(time.time() - started, 1)
    res["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if rows_out:
        with open(rows_out, "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return res


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dev", help="dev.jsonl (or dev-paired.jsonl) from brain.lookup_data build")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--rows-out", default="", help="one JSON line per question (public data)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-kind", type=int, default=0)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    ap.add_argument("--amp", action="store_true", help="bf16 autocast on cuda (default fp32)")
    ap.add_argument("--calibrate", action="store_true",
                    help="also p_abstain, the forced answer and their summary (diagnostic; see the module doc)")
    a = ap.parse_args(argv)
    res = run(Path(a.dev).expanduser(), Path(a.tokenizer).expanduser(), Path(a.ckpt).expanduser(), a.device,
              a.batch_size, a.limit, a.per_kind, a.samples, a.max_new, a.amp, a.rows_out, a.calibrate)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    out = {"metrics": res["metrics"], "predictions": res["predictions"], "seconds": res["seconds"]}
    if "calibration" in res:
        out["calibration"] = res["calibration"]
    print(json.dumps(out), flush=True)
    return res


if __name__ == "__main__":
    main()
