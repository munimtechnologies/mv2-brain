# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
import importlib.util
import json
import tempfile
import unittest
from array import array
from pathlib import Path

HAVE = all(importlib.util.find_spec(m) is not None for m in ("torch", "numpy"))


def write_data(folder: Path, n_train: int = 20000, n_val: int = 3000) -> None:
    # A learnable stream: short "sentences" of a repeating pattern, ended by token 0.
    def stream(n, offset):
        out = array("H")
        i = offset
        while len(out) < n:
            out.extend([3 + (i + k) % 11 for k in range(6)])
            out.append(0)
            i += 1
        return out[:n]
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
class TrainTests(unittest.TestCase):
    def test_trains_resumes_and_yields(self):
        from brain import train
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            d = Path(d)
            write_data(d)
            cfg = tiny_config(d)
            run = d / "run"
            s1 = train.main(["--config", str(cfg), "--data", str(d), "--out", str(run), "--max-steps", "40"])
            self.assertEqual(s1["status"], "done")
            self.assertEqual(s1["step"], 40)
            self.assertTrue((run / "best.pt").exists() and (run / "last.pt").exists())
            logs = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
            vals = [r["val_loss"] for r in logs if "val_loss" in r]
            self.assertEqual(len(vals), 2)
            self.assertLess(vals[-1], 3.5)  # under ln(64) = 4.16: it learned something

            # A longer budget continues from step 40 instead of starting again.
            s2 = train.main(["--config", str(cfg), "--data", str(d), "--out", str(run), "--max-steps", "60"])
            self.assertEqual(s2["step"], 60)
            logs = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
            self.assertTrue(any(r.get("resumed") and r.get("step") == 40 for r in logs))

            # A yield file stops cleanly before any step and keeps the resume point.
            flag = d / "yield.flag"
            flag.write_text("own_cycle needs the card")
            s3 = train.main(["--config", str(cfg), "--data", str(d), "--out", str(run), "--max-steps", "100",
                             "--yield-file", str(flag)])
            self.assertEqual(s3["status"], "yielded")
            self.assertEqual(s3["step"], 60)

            # Milestones and a fresh start.
            run2 = d / "run2"
            s4 = train.main(["--config", str(cfg), "--data", str(d), "--out", str(run2), "--max-steps", "12",
                             "--milestones-m", "0.002", "--eval-every", "0"])
            self.assertEqual(s4["status"], "done")
            self.assertTrue((run2 / "ckpt-0M.pt").exists())

            from brain.model import load_brain
            model, cfgd, blob = load_brain(str(run / "best.pt"))
            self.assertEqual(cfgd.vocab_size, 64)
            self.assertIn(blob["step"], (20, 40, 60))

    def test_masked_init_and_checkpointing(self):
        import numpy as np
        from brain import train
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            d = Path(d)
            write_data(d)
            cfg = tiny_config(d)
            base = d / "base"
            train.main(["--config", str(cfg), "--data", str(d), "--out", str(base), "--max-steps", "20"])

            # Stage-2 style data: the same tokens, but only every third target is trained on.
            for name, n in (("train", 20000), ("val", 3000)):
                (np.arange(n) % 3 == 0).astype(np.uint8).tofile(d / f"{name}.mask")
            x, y = train.make_batch(np.memmap(d / "train.bin", dtype=np.uint16, mode="r"), [0, 6], 32,
                                    np.memmap(d / "train.mask", dtype=np.uint8, mode="r"))
            self.assertEqual(tuple(x.shape), (2, 32))
            self.assertEqual(int((y != -100).sum()),
                             sum(1 for s in (0, 6) for k in range(s + 1, s + 33) if k % 3 == 0))

            run = d / "stage2"
            s = train.main(["--config", str(cfg), "--data", str(d), "--out", str(run), "--max-steps", "20",
                            "--init-from", str(base / "best.pt"), "--grad-ckpt", "1"])
            self.assertEqual(s["status"], "done")
            self.assertTrue(s["best_val_loss"] is not None and s["best_val_loss"] == s["best_val_loss"])  # not NaN
            logs = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
            self.assertTrue(any("init_from" in r for r in logs))
            start = next(r for r in logs if r.get("start"))
            self.assertTrue(start["masked"] and start["grad_ckpt"])

            # A mask of the wrong length is refused (separate folder: never rewrite a mapped file).
            bad = d / "bad-data"
            bad.mkdir()
            write_data(bad)
            np.zeros(5, dtype=np.uint8).tofile(bad / "val.mask")
            with self.assertRaises(SystemExit):
                train.main(["--config", str(cfg), "--data", str(bad), "--out", str(d / "bad"), "--max-steps", "2"])

    def test_checkpointing_gives_the_same_gradients(self):
        import torch
        from brain.model import Brain, BrainConfig
        torch.manual_seed(0)
        m = Brain(BrainConfig(vocab_size=50, d_model=32, n_layer=2, n_head=2, n_loop=2, ctx=16))
        x = torch.randint(0, 50, (2, 16))
        y = torch.randint(0, 50, (2, 16))
        grads = []
        for ck in (False, True):
            m.zero_grad(set_to_none=True)
            m.grad_ckpt = ck
            m.train()
            _, loss = m(x, y)
            loss.backward()
            grads.append(torch.cat([p.grad.flatten() for p in m.parameters()]))
        self.assertTrue(torch.allclose(grads[0], grads[1], atol=1e-6))

    def test_lr_schedule(self):
        from brain.train import DEFAULTS, lr_at
        o = dict(DEFAULTS, lr=1.0, warmup_steps=10, min_lr_ratio=0.1)
        self.assertAlmostEqual(lr_at(0, 100, o), 0.1)
        self.assertAlmostEqual(lr_at(9, 100, o), 1.0)
        self.assertAlmostEqual(lr_at(10, 100, o), 1.0)
        self.assertAlmostEqual(lr_at(100, 100, o), 0.1)
        self.assertTrue(0.1 < lr_at(55, 100, o) < 1.0)


if __name__ == "__main__":
    unittest.main()
