# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""brain.train --replay-data / --replay-every (v0.1.15): one step in K reads stage-1 text."""
import importlib.util
import json
import tempfile
import unittest
from array import array
from pathlib import Path

HAVE = all(importlib.util.find_spec(m) is not None for m in ("torch", "numpy"))


def write_data(folder: Path, n_train: int = 20000, n_val: int = 3000) -> None:
    def stream(n, offset):
        out = array("H")
        i = offset
        while len(out) < n:
            out.extend([3 + (i + k) % 11 for k in range(6)])
            out.append(0)
            i += 1
        return out[:n]
    folder.mkdir(parents=True, exist_ok=True)
    for name, n, off in (("train", n_train, 0), ("val", n_val, 5)):
        with open(folder / f"{name}.bin", "wb") as f:
            stream(n, off).tofile(f)


def tiny_config(folder: Path) -> Path:
    cfg = {"model": {"vocab_size": 64, "d_model": 32, "n_layer": 1, "n_head": 2, "n_loop": 1, "ctx": 32},
           "train": {"batch_size": 8, "block": 32, "lr": 0.01, "warmup_steps": 5, "eval_every": 20,
                     "eval_batches": 4, "log_every": 10, "ckpt_minutes": 100, "device": "cpu", "threads": 2}}
    p = folder / "tiny.json"
    p.write_text(json.dumps(cfg))
    return p


@unittest.skipUnless(HAVE, "torch and numpy needed")
class ReplayTests(unittest.TestCase):
    def test_schedule_and_budget(self):
        from brain.train import is_replay_step, replay_budget
        self.assertEqual([s for s in range(12) if is_replay_step(s, 4)], [3, 7, 11])
        self.assertEqual([s for s in range(5) if is_replay_step(s, 2)], [1, 3])
        self.assertFalse(any(is_replay_step(s, 0) for s in range(10)))
        self.assertFalse(any(is_replay_step(s, 1) for s in range(10)))
        self.assertEqual(replay_budget(40, 4), 53)   # 53 steps: 13 replay + 40 on DATA
        self.assertEqual(replay_budget(40, 3), 60)   # 20 replay + 40
        self.assertEqual(replay_budget(41, 4), 54)   # 13 replay + 41
        self.assertEqual(replay_budget(40, 0), 40)
        self.assertEqual(replay_budget(1, 3), 1)
        for base in (1, 7, 40, 41, 1000):
            for k in (2, 3, 4, 7):
                total = replay_budget(base, k)
                self.assertGreaterEqual(total - total // k, base, (base, k))

    def test_trains_with_replay(self):
        from brain import train
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            d = Path(d)
            data, rep = d / "data", d / "stage1"
            write_data(data, n_train=5120)
            write_data(rep)
            cfg = tiny_config(d)
            run = d / "run"
            # 2 passes over 5,120 tokens at 8 x 32 per step = 40 DATA steps; one step in 4 is replay.
            s = train.main(["--config", str(cfg), "--data", str(data), "--out", str(run), "--epochs", "2",
                            "--eval-every", "0", "--replay-data", str(rep), "--replay-every", "4"])
            self.assertEqual(s["status"], "done")
            self.assertEqual((s["total_steps"], s["step"]), (53, 53))
            self.assertEqual((s["replay_every"], s["replay_steps"]), (4, 13))
            self.assertTrue((run / "best.pt").exists())
            logs = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
            start = next(r for r in logs if r.get("start"))
            self.assertEqual((start["replay_every"], start["replay_tokens_available"]), (4, 20000))
            flags = {r["step"]: r["replay"] for r in logs if "loss" in r and "replay" in r}
            # logged after steps 1, 10, 20, ...: step n was index n-1, a replay step when (n-1) % 4 == 3
            self.assertEqual(flags, {1: False, 10: False, 20: True, 30: False, 40: True, 50: False})

            # --max-steps wins over the grown budget.
            s2 = train.main(["--config", str(cfg), "--data", str(data), "--out", str(d / "run2"), "--max-steps", "12",
                             "--eval-every", "0", "--replay-data", str(rep), "--replay-every", "3"])
            self.assertEqual((s2["total_steps"], s2["replay_steps"]), (12, 4))

            # Without replay nothing changes in the summary.
            s3 = train.main(["--config", str(cfg), "--data", str(data), "--out", str(d / "run3"), "--max-steps", "4",
                             "--eval-every", "0"])
            self.assertNotIn("replay_steps", s3)

    def test_bad_replay_settings_are_refused(self):
        from brain import train
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            d = Path(d)
            data, rep, bad = d / "data", d / "stage1", d / "bad"
            write_data(data, n_train=5120)
            write_data(rep)
            bad.mkdir()
            with open(bad / "train.bin", "wb") as f:
                array("H", [100] * 2000).tofile(f)  # token 100 >= vocab 64
            cfg = tiny_config(d)
            cases = [["--replay-every", "1", "--replay-data", str(rep)],
                     ["--replay-every", "3"],
                     ["--replay-every", "3", "--replay-data", str(d / "nowhere")],
                     ["--replay-every", "3", "--replay-data", str(bad)]]
            for i, extra in enumerate(cases):
                with self.assertRaises(SystemExit, msg=str(extra)):
                    train.main(["--config", str(cfg), "--data", str(data), "--out", str(d / f"r{i}"),
                                "--max-steps", "2"] + extra)


if __name__ == "__main__":
    unittest.main()
