# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Build the brain's pretraining set on a CPU machine (Inspiron / Tango).

Default corpus: the detoxified BabyLM 2026 Strict set (100M words of mostly spoken,
child-directed and conversational English: CHILDES, BNC spoken, Switchboard,
OpenSubtitles, Simple Wikipedia, Gutenberg children's books; MIT licence), i.e.
roughly what a person hears and reads by their early teens, not the internet.

Steps: download (skipped when files are present) -> clean -> split into train/val by
deterministic 200-line blocks -> train a byte-level BPE tokenizer on train ->
encode both splits to flat uint16 token files with <|endoftext|> between blocks ->
manifest.json with counts and sha256 of every input and output.

Usage:
  python -m brain.prep --out ~/mv2-brain/data/babylm26-strict-v1
  python -m brain.prep --out /tmp/smoke --sources switchboard --max-lines-per-source 20000 --vocab 2048

Only needs the `tokenizers` package (numpy is not required here).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import unicodedata
import urllib.request
import zlib
from array import array
from pathlib import Path

HF_BASE = "https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict/resolve/main/"
SOURCES = {
    "bnc_spoken": ("bnc_spoken.train.txt", 39534314),
    "childes": ("childes.train.txt", 152297628),
    "gutenberg": ("gutenberg.train.txt", 141116557),
    "open_subtitles": ("open_subtitles.train.txt", 121187495),
    "simple_wiki": ("simple_wiki.train.txt", 87947184),
    "switchboard": ("switchboard.train.txt", 1219017),
}
# Reserved now so later stages (his own conversations, memory and look-up) need no new vocabulary.
SPECIALS = ["<|endoftext|>", "<|pad|>", "<|system|>", "<|user|>", "<|mv2|>",
            "<|memory|>", "<|lookup|>", "<|result|>"]
EOT = "<|endoftext|>"
BLOCK_LINES = 200
VAL_FRAC = 0.005
USER_AGENT = "mv2-brain/0.1 (+https://github.com/munimtechnologies/mv2-brain)"


def log(msg: str) -> None:
    print(f"[prep {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download(url: str, dest: Path, expected_bytes: int | None = None, tries: int = 5) -> None:
    if dest.exists() and (expected_bytes is None or dest.stat().st_size == expected_bytes):
        log(f"have {dest.name} ({dest.stat().st_size} bytes)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last = None
    for attempt in range(1, tries + 1):
        try:
            log(f"downloading {url} (try {attempt})")
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            size = part.stat().st_size
            if expected_bytes is not None and size != expected_bytes:
                raise IOError(f"{dest.name}: got {size} bytes, expected {expected_bytes}")
            os.replace(part, dest)
            return
        except Exception as e:  # network hiccups: retry with backoff
            last = e
            log(f"download failed: {e}")
            time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"could not download {url}: {last}")


def clean_line(s: str) -> str:
    """Unicode NFC, tabs and runs of whitespace collapsed to one space, trimmed."""
    s = unicodedata.normalize("NFC", s)
    return " ".join(s.split())


def is_val(source: str, block_index: int, val_frac: float = VAL_FRAC) -> bool:
    h = zlib.crc32(f"{source}:{block_index}".encode("utf-8")) & 0xFFFFFFFF
    return (h % 100000) < int(round(val_frac * 100000))


def iter_blocks(path: Path, source: str, split: str, block_lines: int = BLOCK_LINES,
                val_frac: float = VAL_FRAC, max_lines: int = 0):
    """Yield (text, n_words) for each block of `block_lines` non-empty cleaned lines in `split`."""
    if split not in ("train", "val"):
        raise ValueError(split)
    buf: list[str] = []
    block = 0
    seen = 0

    def flush():
        text = "\n".join(buf)
        return text, sum(len(x.split()) for x in buf)

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = clean_line(raw)
            if not line:
                continue
            buf.append(line)
            seen += 1
            if len(buf) >= block_lines:
                if is_val(source, block, val_frac) == (split == "val"):
                    yield flush()
                buf = []
                block += 1
            if max_lines and seen >= max_lines:
                break
    if buf and is_val(source, block, val_frac) == (split == "val"):
        yield flush()


def train_tokenizer(texts, vocab_size: int, out_path: Path):
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    for i, name in enumerate(SPECIALS):
        if tok.token_to_id(name) != i:
            raise RuntimeError(f"special token {name} did not get id {i}")
    tok.save(str(out_path))
    return tok


def encode_split(tok, block_iter, out_bin: Path, batch: int = 512) -> dict:
    eot = tok.token_to_id(EOT)
    if tok.get_vocab_size() > 65535:
        raise ValueError("vocab too large for uint16 token files")
    n_tokens = n_words = n_blocks = 0
    pending: list[str] = []
    tmp = out_bin.with_suffix(".bin.part")
    with open(tmp, "wb") as f:
        def write(texts):
            nonlocal n_tokens
            buf = array("H")
            for enc in tok.encode_batch(texts):
                buf.extend(enc.ids)
                buf.append(eot)
            if sys.byteorder != "little":
                buf.byteswap()
            buf.tofile(f)
            n_tokens += len(buf)

        for text, words in block_iter:
            pending.append(text)
            n_words += words
            n_blocks += 1
            if len(pending) >= batch:
                write(pending)
                pending = []
        if pending:
            write(pending)
    os.replace(tmp, out_bin)
    return {"blocks": n_blocks, "words": n_words, "tokens": n_tokens,
            "bin": out_bin.name, "bytes": out_bin.stat().st_size, "sha256": sha256_file(out_bin)}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder (tokenizer.json, train.bin, val.bin, manifest.json)")
    ap.add_argument("--raw", default="", help="folder for the raw corpus files (default: <out>/raw)")
    ap.add_argument("--sources", default="all", help="comma list of " + ",".join(SOURCES) + " or 'all'")
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--max-lines-per-source", type=int, default=0, help="for smoke tests; 0 = all")
    ap.add_argument("--block-lines", type=int, default=BLOCK_LINES,
                    help=f"lines per split block (default {BLOCK_LINES}; the v1 dataset uses the default)")
    ap.add_argument("--val-frac", type=float, default=VAL_FRAC,
                    help=f"share of blocks held out for validation (default {VAL_FRAC})")
    ap.add_argument("--no-download", action="store_true", help="use files already in --raw")
    ap.add_argument("--base-url", default=HF_BASE)
    ap.add_argument("--version", default="babylm26-strict-v1")
    a = ap.parse_args(argv)
    if a.block_lines < 1 or not (0.0 < a.val_frac < 0.5):
        raise SystemExit("--block-lines must be >= 1 and --val-frac between 0 and 0.5")

    out = Path(a.out).expanduser()
    raw = Path(a.raw).expanduser() if a.raw else out / "raw"
    out.mkdir(parents=True, exist_ok=True)
    names = list(SOURCES) if a.sources == "all" else [s.strip() for s in a.sources.split(",") if s.strip()]
    for n in names:
        if n not in SOURCES:
            raise SystemExit(f"unknown source {n}")
    started = time.time()

    files = {}
    for n in names:
        fname, size = SOURCES[n]
        path = raw / fname
        if not a.no_download:
            download(a.base_url + fname, path, size)
        if not path.exists():
            raise SystemExit(f"missing {path}")
        files[n] = {"file": fname, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
    log(f"inputs ready: {', '.join(names)}")

    def stream(split):
        for n in names:
            yield from iter_blocks(raw / SOURCES[n][0], n, split, block_lines=a.block_lines,
                                   val_frac=a.val_frac, max_lines=a.max_lines_per_source)

    tok_path = out / "tokenizer.json"
    log(f"training byte-level BPE tokenizer, vocab {a.vocab}")
    tok = train_tokenizer((text for text, _ in stream("train")), a.vocab, tok_path)
    log(f"tokenizer has {tok.get_vocab_size()} entries")

    splits = {}
    per_source = {}
    for split in ("train", "val"):
        log(f"encoding {split}")
        splits[split] = encode_split(tok, stream(split), out / f"{split}.bin")
        log(f"{split}: {splits[split]['tokens']} tokens, {splits[split]['words']} words")
        if splits[split]["tokens"] == 0:
            raise SystemExit(f"the {split} split is empty: the corpus is too small for --block-lines "
                             f"{a.block_lines} and --val-frac {a.val_frac}")
    for n in names:
        w = sum(words for _, words in iter_blocks(raw / SOURCES[n][0], n, "train", block_lines=a.block_lines,
                                                  val_frac=a.val_frac, max_lines=a.max_lines_per_source))
        per_source[n] = {"train_words": w}

    manifest = {
        "version": a.version,
        "dataset": "BabyLM-community/BabyLM-2026-Strict (detoxified, MIT licence)",
        "base_url": a.base_url,
        "inputs": files,
        "max_lines_per_source": a.max_lines_per_source,
        "block_lines": a.block_lines,
        "val_frac": a.val_frac,
        "split_rule": "crc32('<source>:<block index>') % 100000 < val_frac*100000 -> val",
        "tokenizer": {"file": "tokenizer.json", "vocab_size": tok.get_vocab_size(),
                      "specials": SPECIALS, "sha256": sha256_file(tok_path), "kind": "byte-level BPE"},
        "token_dtype": "uint16 little-endian; <|endoftext|> (id 0) after every block",
        "splits": splits,
        "per_source": per_source,
        "seconds": round(time.time() - started, 1),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({"prep": "done", "out": str(out), "train_tokens": splits["train"]["tokens"],
                      "val_tokens": splits["val"]["tokens"], "train_words": splits["train"]["words"],
                      "vocab": tok.get_vocab_size(), "seconds": manifest["seconds"]}), flush=True)
    return manifest


if __name__ == "__main__":
    main()
