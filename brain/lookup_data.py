# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Stage 3 data without a teacher: SQuAD 2.0 -> look-up conversations in the turn protocol.

Stage 3 teaches MV2's brain to know the way a person does: look a fact up instead of
storing it, answer from what came back, and say he does not know when the look-up does
not say. SQuAD 2.0 (Rajpurkar, Jia and Liang 2018; CC BY-SA 4.0) has about 130,000
questions written about Wikipedia paragraphs, a third of them written to look answerable
but not answered by their paragraph. Each question becomes one conversation:

  <|user|>question <|mv2|><|lookup|>question<|result|>what came back <|mv2|>reply<|endoftext|>

Kinds (``kind`` in each record):
  answer        the result holds the answer; the reply is the answer span
  unanswerable  the result is the best-matching sentences of the SAME paragraph, which
                do not hold an answer; the reply says so (related-but-silent text is
                what teaches abstention, see arXiv 2403.01461)
  not-found     a fixed share of answerable questions (hash of the id) get the result
                "nothing found", the runtime's empty answer; the reply says he does not know
  missing       (v0.1.15, squad-lookup-v2, off by default) the TWIN of an answer record: the
                same answerable question, but the result is the best-matching sentences of
                its paragraph with the answer's sentence and every sentence holding a gold
                answer left out, as when a real look-up brings back related text that misses
                the fact. The reply says he does not know. Twins come in pairs with their
                answer record (id + "#missing"), so the only difference the brain can learn
                from is whether the answer is in what came back; the question is the same.

"What came back" imitates MV2's look-up runtime (top 3 snippets, at most 600 characters):
up to TOP_K sentences of the paragraph ranked by word overlap with the question, the
answer's own sentence always included, joined in document order.

The records use dialog.py's "messages" shape, so ``python -m brain.dialog build`` turns
them into masked token files with the stage-1 tokenizer. Only his turns are trained: the
look-up decision, the query, and the reply. The SQuAD dev set becomes dev.jsonl, used only
for evaluation (its articles are not in the train set); it never has twins, so it stays
exactly squad-lookup-v1's. ``--paired-dev`` also writes dev-paired.jsonl: every answer dev
record followed by its twin (pairs only), for the paired measure in brain.lookup_eval.
Derived data stays CC BY-SA 4.0.

  python -m brain.lookup_data fetch --dest DIR
  python -m brain.lookup_data build --train DIR/train-v2.0.json --dev DIR/dev-v2.0.json --out OUT \
      [--twin-pct 35 --paired-dev]

This module also holds the frozen scoring rules for the look-up test L1: the official
SQuAD 2.0 answer normalisation, exact match and F1, and ``abstained``.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import string
import time
import urllib.request
import zlib
from pathlib import Path

VERSION = "squad-lookup-v1"
VERSION_TWINS = "squad-lookup-v2"
SOURCES = {
    "train-v2.0.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json",
    "dev-v2.0.json": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
}
MAX_RESULT_CHARS = 600
TOP_K = 3
MAX_QUERY_CHARS = 200
NOT_FOUND = "nothing found"
SNIPPET_SEP = "\n"
DEFAULT_NOT_FOUND_PCT = 10
TWIN_SUFFIX = "#missing"

UNANSWERABLE_REPLIES = (
    "I looked it up, but what I found doesn't say.",
    "What I found doesn't answer that, so I don't know.",
    "I don't know. The notes I found don't say.",
    "That isn't in what came back, so I won't guess.",
)
NOT_FOUND_REPLIES = (
    "I couldn't find anything on that, so I don't know.",
    "Nothing came back, and I don't know it myself.",
    "I don't know, and my look-up found nothing.",
)
ABSTAIN_RE = re.compile(
    r"\b(?:don'?t|do not) know\b|\bdoesn'?t say\b|\bwon'?t guess\b|\bcouldn'?t find\b"
    r"|\bfound nothing\b|\bnothing came back\b", re.IGNORECASE)

STOP = frozenset((
    "a an the of in on at to for from by with and or is was were are be been being what which who "
    "whom whose when where why how did do does that this these those it its as into than then there "
    "their they he she his her him i you we our your not no").split())
_WORD = re.compile(r"[a-z0-9]+")
_SENT_END = re.compile(r"[.!?][\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
_PUNCT = frozenset(string.punctuation)


# ---------------------------------------------------------------- text helpers

def words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in STOP]


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the sentences of a paragraph (a simple rule: '. ' before a capital
    or digit ends a sentence, so 'Mr. Smith' splits; good enough for snippets)."""
    raw, start = [], 0
    for m in _SENT_END.finditer(text):
        raw.append((start, m.end()))
        start = m.end()
    raw.append((start, len(text)))
    out = []
    for a, b in raw:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            out.append((a, b))
    return out


def window_around(text: str, a: int, b: int, limit: int = MAX_RESULT_CHARS) -> str:
    """At most ``limit`` characters of ``text`` that contain text[a:b], centred on it."""
    if b - a >= limit:
        return text[a:a + limit].strip()
    slack = limit - (b - a)
    left = max(0, a - slack // 2)
    right = min(len(text), left + limit)
    left = max(0, right - limit)
    return text[left:right].strip()


def select_snippets(question: str, context: str, answer_start: int | None = None,
                    answer_text: str | None = None) -> str:
    """What the look-up returns for ``question`` from ``context``."""
    spans = sentence_spans(context)
    if not spans:
        return ""
    q = set(words(question))
    scores = [len(q & set(words(context[a:b]))) for a, b in spans]
    must = None
    if answer_start is not None:
        for i, (a, b) in enumerate(spans):
            if a <= answer_start < b:
                must = i
                break
        if must is None:  # the answer starts in whitespace between two sentences
            must = max([i for i, (a, _b) in enumerate(spans) if a <= answer_start] or [0])
    picked = [must] if must is not None else []
    for i in sorted(range(len(spans)), key=lambda i: (-scores[i], i)):
        if len(picked) >= TOP_K:
            break
        if i not in picked:
            picked.append(i)

    def joined(ids):
        return SNIPPET_SEP.join(context[spans[i][0]:spans[i][1]] for i in sorted(ids))

    while len(picked) > 1 and len(joined(picked)) > MAX_RESULT_CHARS:
        picked.pop()  # never the answer's sentence: it is first
    text = joined(picked)
    if len(text) > MAX_RESULT_CHARS:
        if answer_start is not None and answer_text:
            text = window_around(context, answer_start, answer_start + len(answer_text))
        else:
            a, b = spans[picked[0]]
            text = context[a:b][:MAX_RESULT_CHARS].strip()
    return text


def select_without_answer(question: str, context: str, golds, answer_start: int) -> str:
    """What a look-up that missed the fact returns (a twin's result): up to TOP_K sentences of
    ``context``, ranked by word overlap with the question like select_snippets, leaving out the
    sentence the answer starts in and every sentence whose normalised text contains a
    normalised gold answer (a deliberately wide rule: '10' also drops a sentence with '1066').
    Joined in document order, at most MAX_RESULT_CHARS. '' when no sentence is left."""
    spans = sentence_spans(context)
    gold_norm = [g for g in (normalize_answer(x) for x in golds) if g]
    keep = []
    for i, (a, b) in enumerate(spans):
        if a <= answer_start < b:
            continue
        sent = normalize_answer(context[a:b])
        if any(g in sent for g in gold_norm):
            continue
        keep.append(i)
    if not keep:
        return ""
    q = set(words(question))
    score = {i: len(q & set(words(context[spans[i][0]:spans[i][1]]))) for i in keep}
    picked = sorted(keep, key=lambda i: (-score[i], i))[:TOP_K]

    def joined(ids):
        return SNIPPET_SEP.join(context[spans[i][0]:spans[i][1]] for i in sorted(ids))

    while len(picked) > 1 and len(joined(picked)) > MAX_RESULT_CHARS:
        picked.pop()  # drop the weakest match first
    text = joined(picked)
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS].strip()
    return text


def _pick(options, key: str) -> str:
    return options[zlib.crc32(key.encode("utf-8")) % len(options)]


def is_not_found(qid: str, pct: int) -> bool:
    return zlib.crc32(("nf:" + qid).encode("utf-8")) % 100 < pct


def is_twin(qid: str, pct: int) -> bool:
    """Does answer record ``qid`` get a 'missing' twin? (crc32 of 'tw:' + id, like is_not_found)."""
    return zlib.crc32(("tw:" + qid).encode("utf-8")) % 100 < pct


def abstained(reply: str) -> bool:
    """Frozen L1 rule: does a reply say he does not know?"""
    return bool(ABSTAIN_RE.search(reply.replace("’", "'")))


# ---------------------------------------------------------------- SQuAD 2.0 scoring (official rules)

def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _f1_one(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    n = sum((collections.Counter(p) & collections.Counter(g)).values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


def score_answer(pred: str, golds) -> tuple[float, float]:
    """(exact match, F1) of one prediction against SQuAD golds; '' means no answer."""
    golds = [g for g in golds if normalize_answer(g)] or [""]
    em = max(float(normalize_answer(pred) == normalize_answer(g)) for g in golds)
    f1 = max(_f1_one(pred, g) for g in golds)
    return em, f1


def prediction_from_reply(reply: str) -> str:
    return "" if abstained(reply) else reply.strip()


# ---------------------------------------------------------------- conversion

def _record(qid, split, kind, title, golds, q, result, reply) -> dict:
    return {"id": qid, "split": split, "kind": kind, "title": title, "gold": golds,
            "messages": [{"role": "user", "content": q},
                         {"role": "lookup", "content": q[:MAX_QUERY_CHARS]},
                         {"role": "result", "content": result},
                         {"role": "mv2", "content": reply}]}


def convert(squad: dict, split: str, not_found_pct: int = DEFAULT_NOT_FOUND_PCT, twin_pct: int = 0):
    """Yield (record, kind) or (None, skip reason) for every question in a SQuAD 2.0 file.
    With ``twin_pct`` > 0, an answer record picked by is_twin is followed at once by its
    'missing' twin (or by (None, 'twin-empty') when no sentence is left for the twin)."""
    for art in squad.get("data", []):
        title = art.get("title", "")
        for para in art.get("paragraphs", []):
            ctx = para.get("context", "")
            for qa in para.get("qas", []):
                qid = str(qa.get("id", ""))
                q = " ".join(str(qa.get("question", "")).split())
                if not q or not qid:
                    yield None, "empty-question"
                    continue
                answers = [a for a in qa.get("answers", []) if isinstance(a, dict) and a.get("text")]
                golds = [a["text"] for a in answers]
                start = -1
                if qa.get("is_impossible") or not answers:
                    snip = select_snippets(q, ctx)
                    if not snip:
                        yield None, "empty-context"
                        continue
                    kind, result, reply = "unanswerable", snip, _pick(UNANSWERABLE_REPLIES, qid)
                elif is_not_found(qid, not_found_pct):
                    kind, result, reply = "not-found", NOT_FOUND, _pick(NOT_FOUND_REPLIES, qid)
                else:
                    a = answers[0]
                    start, text = int(a.get("answer_start", -1)), a["text"]
                    if start < 0 or ctx[start:start + len(text)] != text:
                        yield None, "answer-offset-mismatch"
                        continue
                    snip = select_snippets(q, ctx, start, text)
                    if text.strip() not in snip:
                        yield None, "answer-cut"
                        continue
                    kind, result, reply = "answer", snip, text.strip()
                yield _record(qid, split, kind, title, golds, q, result, reply), kind
                if kind == "answer" and twin_pct and is_twin(qid, twin_pct):
                    miss = select_without_answer(q, ctx, golds, start)
                    if not miss:
                        yield None, "twin-empty"
                        continue
                    tid = qid + TWIN_SUFFIX
                    yield _record(tid, split, "missing", title, golds, q, miss,
                                  _pick(UNANSWERABLE_REPLIES, tid)), "missing"


def twin_pairs(squad: dict, split: str, not_found_pct: int = DEFAULT_NOT_FOUND_PCT) -> list:
    """Every answer record that has a twin, as (answer record, twin record), in file order."""
    pairs, last = [], None
    for rec, kind in convert(squad, split, not_found_pct, twin_pct=100):
        if kind == "missing" and last is not None and rec["id"] == last["id"] + TWIN_SUFFIX:
            pairs.append((last, rec))
        last = rec if kind == "answer" else None
    return pairs


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _quantiles(xs) -> dict:
    if not xs:
        return {}
    xs = sorted(xs)
    pick = lambda q: xs[min(len(xs) - 1, int(q * len(xs)))]  # noqa: E731
    return {"n": len(xs), "p10": pick(0.1), "p50": pick(0.5), "p90": pick(0.9), "max": xs[-1]}


def build(train: Path | None, dev: Path | None, out: Path, not_found_pct: int = DEFAULT_NOT_FOUND_PCT,
          sample_per_kind: int = 3, twin_pct: int = 0, paired_dev: bool = False) -> dict:
    """Writes train.jsonl / dev.jsonl (+ dev-paired.jsonl), sample.jsonl and manifest.json.
    Twins (``twin_pct``) go into the training split only; dev.jsonl never has them."""
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    splits, samples = {}, []
    for split, src in (("train", train), ("dev", dev)):
        if src is None:
            continue
        src = Path(src)
        squad = json.loads(src.read_text(encoding="utf-8"))
        kinds, skipped = collections.Counter(), collections.Counter()
        result_chars, answer_chars, titles = [], [], set()
        shown = collections.Counter()
        dst = out / f"{split}.jsonl"
        tp = twin_pct if split == "train" else 0
        with open(str(dst) + ".part", "w", encoding="utf-8", newline="\n") as f:
            for rec, kind in convert(squad, split, not_found_pct, tp):
                if rec is None:
                    skipped[kind] += 1
                    continue
                kinds[kind] += 1
                titles.add(rec["title"])
                result_chars.append(len(rec["messages"][2]["content"]))
                if kind == "answer":
                    answer_chars.append(len(rec["messages"][3]["content"]))
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if shown[kind] < sample_per_kind:
                    shown[kind] += 1
                    samples.append(rec)
        os.replace(str(dst) + ".part", dst)
        splits[split] = {"records": sum(kinds.values()), "kinds": dict(kinds), "skipped": dict(skipped),
                         "articles": len(titles), "result_chars": _quantiles(result_chars),
                         "answer_chars": _quantiles(answer_chars), "source": src.name,
                         "source_sha256": _sha256(src), "jsonl_sha256": _sha256(dst)}
        if split == "dev" and paired_dev:
            pairs = twin_pairs(squad, split, not_found_pct)
            pdst = out / "dev-paired.jsonl"
            with open(str(pdst) + ".part", "w", encoding="utf-8", newline="\n") as f:
                for a_rec, t_rec in pairs:
                    f.write(json.dumps(a_rec, ensure_ascii=False) + "\n")
                    f.write(json.dumps(t_rec, ensure_ascii=False) + "\n")
            os.replace(str(pdst) + ".part", pdst)
            splits["dev_paired"] = {"pairs": len(pairs), "records": 2 * len(pairs),
                                    "twin_result_chars": _quantiles([len(t["messages"][2]["content"])
                                                                     for _a, t in pairs]),
                                    "jsonl_sha256": _sha256(pdst)}
    if "train" in splits and "dev" in splits:
        def titles_of(p):
            with open(p, encoding="utf-8") as fh:
                return {json.loads(line)["title"] for line in fh if line.strip()}
        splits["dev"]["articles_also_in_train"] = len(titles_of(out / "train.jsonl") & titles_of(out / "dev.jsonl"))
    (out / "sample.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in samples),
                                      encoding="utf-8")
    manifest = {"version": VERSION_TWINS if twin_pct else VERSION,
                "source": "SQuAD 2.0 (Rajpurkar, Jia and Liang 2018), CC BY-SA 4.0; this derived data is CC BY-SA 4.0",
                "kind": "stage-3 look-up conversations (public data; dialog.py 'messages' shape)",
                "max_result_chars": MAX_RESULT_CHARS, "top_k": TOP_K, "not_found_pct": not_found_pct,
                "not_found_rule": "crc32('nf:' + id) % 100 < not_found_pct, answerable questions only",
                "twin_pct": twin_pct,
                "twin_rule": "crc32('tw:' + id) % 100 < twin_pct, answer records of the training split only; "
                             "the twin leaves out the answer's sentence and every sentence holding a gold answer",
                "splits": splits, "seconds": round(time.time() - started, 1),
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def fetch(dest: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    got = {}
    for name, url in SOURCES.items():
        p = dest / name
        if not p.exists():
            urllib.request.urlretrieve(url, str(p) + ".part")
            os.replace(str(p) + ".part", p)
        got[name] = {"bytes": p.stat().st_size, "sha256": _sha256(p), "url": url}
    return got


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pf = sub.add_parser("fetch", help="download SQuAD 2.0 train and dev")
    pf.add_argument("--dest", required=True)
    pb = sub.add_parser("build", help="write train.jsonl, dev.jsonl, sample.jsonl and manifest.json")
    pb.add_argument("--train")
    pb.add_argument("--dev")
    pb.add_argument("--out", required=True)
    pb.add_argument("--not-found-pct", type=int, default=DEFAULT_NOT_FOUND_PCT)
    pb.add_argument("--twin-pct", type=int, default=0,
                    help="share (percent) of training answer records that also get a 'missing' twin")
    pb.add_argument("--paired-dev", action="store_true", help="also write dev-paired.jsonl (answer + twin pairs)")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        res = fetch(Path(a.dest).expanduser())
    else:
        if not a.train and not a.dev:
            raise SystemExit("give --train and/or --dev")
        res = build(Path(a.train) if a.train else None, Path(a.dev) if a.dev else None,
                    Path(a.out).expanduser(), a.not_found_pct, twin_pct=a.twin_pct, paired_dev=a.paired_dev)
    print(json.dumps(res, indent=1), flush=True)
    return res


if __name__ == "__main__":
    main()
