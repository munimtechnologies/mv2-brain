# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from brain import fetch


def make_dataset(folder: Path, corrupt: bool = False):
    folder.mkdir(parents=True, exist_ok=True)
    blobs = {"train.bin": b"\x01\x00" * 500, "val.bin": b"\x02\x00" * 50, "tokenizer.json": b'{"v": 1}'}
    for name, data in blobs.items():
        (folder / name).write_bytes(data)
    sha = {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}
    if corrupt:
        sha["train.bin"] = "0" * 64
    man = {"splits": {"train": {"sha256": sha["train.bin"]}, "val": {"sha256": sha["val.bin"]}},
           "tokenizer": {"sha256": sha["tokenizer.json"]}}
    (folder / "manifest.json").write_text(json.dumps(man), encoding="utf-8")


class FakeRemote:
    """Plays ssh/scp/wslpath against a local folder that stands in for the builder's home."""

    def __init__(self, home: Path, reachable=("ssh",)):
        self.home = home
        self.reachable = reachable
        self.calls = []

    def __call__(self, cmd, capture_output=True, text=True, timeout=None):
        self.calls.append(cmd[0])
        prog = cmd[0]
        if prog == "wslpath":
            return SimpleNamespace(returncode=0, stdout=cmd[-1] + "\n", stderr="")
        ssh_name = prog.replace("scp", "ssh")
        if ssh_name not in self.reachable:
            return SimpleNamespace(returncode=255, stdout="", stderr="no route")
        if prog.startswith("ssh"):
            done = self.home / cmd[-1].split(" ", 1)[1]
            return SimpleNamespace(returncode=0 if done.exists() else 1,
                                   stdout=done.read_text() if done.exists() else "", stderr="")
        src = self.home / cmd[-2].split(":", 1)[1]
        if not src.exists():
            return SimpleNamespace(returncode=1, stdout="", stderr="no such file")
        shutil.copyfile(src, cmd[-1])
        return SimpleNamespace(returncode=0, stdout="", stderr="")


def no_windows(name):
    return None


def with_windows(name):
    return "/usr/bin/" + name


class FetchTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        self.home = self.root / "inspiron-home"
        self.remote_data = self.home / "mv2-brain" / "data" / "babylm26-strict-v1"
        self.dest = self.root / "local" / "data" / "babylm26-strict-v1"
        self.log = []

    def tearDown(self):
        self._tmp.cleanup()

    def run_fetch(self, remote, which=no_windows):
        return fetch.fetch(self.dest, run=remote, which=which, log=self.log.append)

    def test_not_finished(self):
        make_dataset(self.remote_data)
        self.assertEqual(self.run_fetch(FakeRemote(self.home)), 10)  # no done-file yet
        (self.home / "mv2-brain" / "prep.done").write_text("exit 1 2026-12-05T20:00:00Z\n")
        self.assertEqual(self.run_fetch(FakeRemote(self.home)), 10)
        self.assertFalse(self.dest.exists())

    def test_fetch_and_verify(self):
        make_dataset(self.remote_data)
        (self.home / "mv2-brain" / "prep.done").write_text("exit 0 2026-12-05T20:00:00Z\n")
        remote = FakeRemote(self.home)
        self.assertEqual(self.run_fetch(remote), 0)
        self.assertEqual(fetch.verify(self.dest), (True, "verified"))
        self.assertFalse((self.dest.parent / (self.dest.name + ".fetch-part")).exists())
        # Second call: already there, nothing copied.
        remote2 = FakeRemote(self.home)
        self.assertEqual(self.run_fetch(remote2), 0)
        self.assertEqual(remote2.calls, [])
        # The builder's copy is untouched.
        self.assertEqual(fetch.verify(self.remote_data), (True, "verified"))

    def test_checksum_failure_leaves_nothing(self):
        make_dataset(self.remote_data, corrupt=True)
        (self.home / "mv2-brain" / "prep.done").write_text("exit 0\n")
        self.assertEqual(self.run_fetch(FakeRemote(self.home)), 11)
        self.assertFalse((self.dest / "manifest.json").exists())
        self.assertFalse((self.dest.parent / (self.dest.name + ".fetch-part")).exists())

    def test_windows_ssh_fallback(self):
        make_dataset(self.remote_data)
        (self.home / "mv2-brain" / "prep.done").write_text("exit 0\n")
        remote = FakeRemote(self.home, reachable=("ssh.exe",))
        self.assertEqual(self.run_fetch(remote, which=with_windows), 0)
        self.assertIn("ssh.exe", remote.calls)
        self.assertIn("wslpath", remote.calls)
        # Without the Windows tools there is no route at all.
        shutil.rmtree(self.dest)
        self.assertEqual(self.run_fetch(FakeRemote(self.home, reachable=("ssh.exe",))), 10)

    def test_verify_reports_missing(self):
        self.assertEqual(fetch.verify(self.dest)[0], False)
        make_dataset(self.dest)
        (self.dest / "val.bin").write_bytes(b"changed")
        self.assertEqual(fetch.verify(self.dest), (False, "sha256 mismatch: val.bin"))


if __name__ == "__main__":
    unittest.main()
