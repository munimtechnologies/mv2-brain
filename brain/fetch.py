# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Pull a finished dataset from the machine that built it (Inspiron) and verify it.

The trainers on the Blade and the Dell call this while they wait for data, so a
dataset reaches them as soon as it is built, without anyone copying it by hand:

  python -m brain.fetch --dest /root/mv2-brain/data/babylm26-strict-v1

It asks the builder (ssh alias `inspiron` by default) for its done-file
(`~/mv2-brain/prep.done`). Only when that says `exit 0` does it copy manifest.json,
tokenizer.json, train.bin and val.bin into a staging folder, check every sha256
against the manifest, and then move them into place, manifest last, so a half-copied
folder never looks finished. It never deletes anything on the builder.

Exit codes: 0 = data verified in --dest (already there or just fetched),
10 = builder not finished (or unreachable), 11 = copied but a checksum failed.
Under WSL it falls back to Windows' ssh.exe/scp.exe when Linux ssh has no route.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

FILES = ("manifest.json", "tokenizer.json", "train.bin", "val.bin")
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def verify(folder: Path) -> tuple[bool, str]:
    """True when all four files are there and train/val/tokenizer match the manifest."""
    folder = Path(folder)
    for f in FILES:
        if not (folder / f).is_file():
            return False, f"missing {f}"
    try:
        m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        want = {"train.bin": m["splits"]["train"]["sha256"], "val.bin": m["splits"]["val"]["sha256"]}
        tok_sha = (m.get("tokenizer") or {}).get("sha256")
        if tok_sha:
            want["tokenizer.json"] = tok_sha
    except (ValueError, KeyError, TypeError) as e:
        return False, f"bad manifest: {e}"
    for f, sha in want.items():
        if sha256_file(folder / f) != sha:
            return False, f"sha256 mismatch: {f}"
    return True, "verified"


def routes(which=shutil.which) -> list[tuple[str, str, bool]]:
    """(ssh, scp, needs_windows_paths) in the order to try."""
    out = [("ssh", "scp", False)]
    if which("ssh.exe") and which("scp.exe") and which("wslpath"):
        out.append(("ssh.exe", "scp.exe", True))
    return out


def fetch(dest: Path, host: str = "inspiron", remote_dir: str = "mv2-brain/data/babylm26-strict-v1",
          done_file: str = "mv2-brain/prep.done", run=subprocess.run, which=shutil.which,
          log=print) -> int:
    dest = Path(dest).expanduser()
    ok, why = verify(dest)
    if ok:
        log(f"fetch: {dest} already verified")
        return 0
    for ssh, scp, winpaths in routes(which):
        try:
            r = run([ssh, *SSH_OPTS, host, f"cat {done_file}"], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as e:
            log(f"fetch: {ssh} failed: {e}")
            continue
        if r.returncode == 255:  # no route / no key with this ssh: try the next one
            log(f"fetch: {ssh} cannot reach {host}")
            continue
        status = (r.stdout or "").strip()
        if not status.startswith("exit 0"):
            log(f"fetch: builder not finished ({status[:80] or 'no done-file yet'})")
            return 10
        stage = dest.parent / (dest.name + ".fetch-part")
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            target = str(stage / f)
            if winpaths:
                target = run(["wslpath", "-w", target], capture_output=True, text=True).stdout.strip()
            c = run([scp, "-q", *SSH_OPTS, f"{host}:{remote_dir}/{f}", target], capture_output=True, text=True,
                    timeout=3 * 3600)
            if c.returncode != 0:
                log(f"fetch: copying {f} failed: {(c.stderr or '').strip()[:200]}")
                shutil.rmtree(stage, ignore_errors=True)
                return 10
        ok, why = verify(stage)
        if not ok:
            log(f"fetch: copied files did not verify ({why})")
            shutil.rmtree(stage, ignore_errors=True)
            return 11
        dest.mkdir(parents=True, exist_ok=True)
        if (dest / "manifest.json").exists():
            os.remove(dest / "manifest.json")  # so the folder never looks finished mid-move
        for f in [x for x in FILES if x != "manifest.json"] + ["manifest.json"]:
            os.replace(stage / f, dest / f)
        shutil.rmtree(stage, ignore_errors=True)
        ok, why = verify(dest)
        log(f"fetch: {dest} {why} (via {ssh})")
        return 0 if ok else 11
    return 10


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", required=True, help="local data folder to fill")
    ap.add_argument("--host", default="inspiron", help="ssh alias of the machine that built the data")
    ap.add_argument("--remote-dir", default="mv2-brain/data/babylm26-strict-v1", help="data folder on the builder")
    ap.add_argument("--done", default="mv2-brain/prep.done", help="the builder's done-file")
    a = ap.parse_args(argv)
    return fetch(Path(a.dest), a.host, a.remote_dir, a.done)


if __name__ == "__main__":
    sys.exit(main())
