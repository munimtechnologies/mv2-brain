# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Tests for brain.muon, the E2 options in brain.train and the E2 grade in brain.experiment."""
import copy
import importlib.util
import json
import tempfile
import unittest
from array import array
from pathlib import Path

HAVE = all(importlib.util.find_spec(m) is not None for m in ("torch", "numpy"))
ROOT = Path(__file__).resolve().parent


def write_data(folder: Path, n_train: int = 20000, n_val: int = 3000) -> None:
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


class GradeE2Tests(unittest.TestCase):
    """Plain Python: runs everywhere."""

    def arms(self, b_speed=4500):
        return {"A_adamw_fresh": {"status": "done", "best_val_loss": 3.60, "blimp_fast": 0.667,
                                  "median_tok_per_s": 5000},
                "B_muon_fresh": {"status": "done", "best_val_loss": 3.55, "blimp_fast": 0.665,
                                 "median_tok_per_s": b_speed},
                "C_adamw_rep": {"status": "done", "best_val_loss": 3.80},
                "D_muon_rep": {"status": "done", "best_val_loss": 3.70}}

    def test_grade_and_decision(self):
        from brain.experiment import grade_e2
        g = grade_e2(self.arms())
        self.assertTrue(g["graded"])
        self.assertAlmostEqual(g["muon_gain_fresh"], 0.05)
        self.assertAlmostEqual(g["muon_gain_repeated"], 0.10)
        self.assertTrue(g["P1_muon_beats_adamw_fresh_by_0.03"])
        self.assertTrue(g["P2_muon_gain_larger_on_repeated_data"])
        self.assertTrue(g["P3_muon_blimp_not_below_adamw_by_more_than_0.01"])
        self.assertTrue(g["P4_repetition_costs_adamw_at_least_0.05"])
        self.assertAlmostEqual(g["muon_time_per_token_ratio"], 1.111)
        self.assertEqual(g["decision_optimizer_for_next_full_run"], "muon")

        slow = grade_e2(self.arms(b_speed=3000))  # 1.667x the time per token: too slow
        self.assertEqual(slow["decision_optimizer_for_next_full_run"], "adamw")

    def test_ungraded_when_an_arm_is_missing_or_unfinished(self):
        from brain.experiment import grade_e2
        arms = self.arms()
        arms["D_muon_rep"]["status"] = "paused"
        self.assertFalse(grade_e2(arms)["graded"])
        arms = self.arms()
        del arms["C_adamw_rep"]
        self.assertFalse(grade_e2(arms)["graded"])

    def test_median_speed_skips_step_one_and_junk(self):
        from brain.experiment import median_tok_per_s
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            lines = [{"step": 1, "tok_per_s": 9}, {"step": 50, "tok_per_s": 100},
                     {"step": 100, "tok_per_s": 300}, {"step": 100, "val_loss": 3.0},
                     {"step": 150, "tok_per_s": 200}]
            text = "\n".join(json.dumps(x) for x in lines) + "\nnot json\n"
            (Path(d) / "log.jsonl").write_text(text, encoding="utf-8")
            self.assertEqual(median_tok_per_s(Path(d)), 200)
            self.assertIsNone(median_tok_per_s(Path(d) / "nothing-here"))

    def test_e2_configs_exist_and_differ_from_e1_only_in_optimizer_and_data(self):
        from brain.experiment import EXPERIMENTS
        e1a = json.loads((ROOT / "configs" / "e1-flat6.json").read_text(encoding="utf-8"))
        for arm, rel in EXPERIMENTS["e2"]["arms"].items():
            cfg = json.loads((ROOT / rel).read_text(encoding="utf-8"))
            self.assertEqual(cfg["model"], e1a["model"], arm)
            t = dict(cfg["train"])
            for k in ("optimizer", "muon_momentum", "train_subset_tokens", "subset_chunk"):
                t.pop(k, None)
            self.assertEqual(t, e1a["train"], arm)
            self.assertEqual(cfg["train"]["optimizer"], "muon" if "muon" in arm else "adamw")
            self.assertEqual(bool(cfg["train"]["train_subset_tokens"]), arm.endswith("_rep"))


@unittest.skipUnless(HAVE, "torch and numpy needed")
class MuonTests(unittest.TestCase):
    def test_newton_schulz_is_near_orthogonal(self):
        import torch
        from brain.muon import newton_schulz
        torch.manual_seed(0)
        for shape in ((64, 32), (32, 64)):
            g = torch.randn(*shape)
            o = newton_schulz(g)
            self.assertEqual(tuple(o.shape), shape)
            s = torch.linalg.svdvals(o)
            self.assertGreater(float(s.min()), 0.5)
            self.assertLess(float(s.max()), 1.5)
            u, _, vh = torch.linalg.svd(g, full_matrices=False)
            target = u @ vh
            self.assertLess(float((o - target).norm() / target.norm()), 0.4)
        with self.assertRaises(ValueError):
            newton_schulz(torch.ones(3))

    def test_adamw_groups_match_torch_adamw(self):
        import torch
        from brain.muon import MuonAdamW
        torch.manual_seed(1)
        w0, b0 = torch.randn(5, 3), torch.randn(3)
        pa = [torch.nn.Parameter(w0.clone()), torch.nn.Parameter(b0.clone())]
        pb = [torch.nn.Parameter(w0.clone()), torch.nn.Parameter(b0.clone())]
        ref = torch.optim.AdamW([{"params": [pa[0]], "weight_decay": 0.1}, {"params": [pa[1]], "weight_decay": 0.0}],
                                lr=0.01, betas=(0.9, 0.95), eps=1e-8)
        ours = MuonAdamW([{"params": [pb[0]], "use_muon": False, "weight_decay": 0.1},
                          {"params": [pb[1]], "use_muon": False, "weight_decay": 0.0}],
                         lr=0.01, betas=(0.9, 0.95), eps=1e-8)
        for _ in range(3):
            gw, gb = torch.randn(5, 3), torch.randn(3)
            for ps in (pa, pb):
                ps[0].grad = gw.clone()
                ps[1].grad = gb.clone()
            ref.step()
            ours.step()
        for x, y in zip(pa, pb):
            self.assertTrue(torch.allclose(x, y, atol=1e-6))

    def test_muon_step_is_scaled_orthogonalised_nesterov_momentum(self):
        import torch
        from brain.muon import MuonAdamW, muon_scale, newton_schulz
        torch.manual_seed(2)
        self.assertAlmostEqual(muon_scale((16, 8)), 0.8)
        for wd in (0.0, 0.5):
            p = torch.nn.Parameter(torch.randn(16, 8) * 0.02)
            before = p.detach().clone()
            g = torch.randn(16, 8)
            p.grad = g.clone()
            opt = MuonAdamW([{"params": [p], "use_muon": True, "weight_decay": wd}], lr=0.01, momentum=0.95)
            opt.step()
            expected = before * (1 - 0.01 * wd) - 0.01 * 0.8 * newton_schulz(g.add(g, alpha=0.95))
            self.assertTrue(torch.allclose(p.detach(), expected, atol=1e-6))

    def test_split_puts_block_matrices_on_muon_and_the_rest_on_adamw(self):
        from brain.model import Brain, BrainConfig
        from brain.muon import split_params
        m = Brain(BrainConfig(vocab_size=50, d_model=32, n_layer=2, n_head=2, ctx=16))
        muon, decay, no_decay = split_params(m)
        self.assertEqual(len(muon), 2 * 7)  # q, k, v, o, gate, up, down per block
        self.assertEqual(len(decay), 1)  # the tied embedding / output head
        self.assertIs(decay[0], m.embed_tokens.weight)
        self.assertEqual(len(no_decay), 2 * 2 + 1)  # two norms per block and the final norm
        ids = [id(p) for p in muon + decay + no_decay]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(sum(p.numel() for p in muon + decay + no_decay), m.num_params())

    def test_state_dict_round_trip_continues_identically(self):
        import torch
        from brain.model import Brain, BrainConfig
        from brain.muon import build_optimizer

        def make():
            torch.manual_seed(3)
            return Brain(BrainConfig(vocab_size=50, d_model=32, n_layer=1, n_head=2, ctx=16))

        gen = torch.Generator().manual_seed(4)
        x = torch.randint(0, 50, (2, 16), generator=gen)
        y = torch.randint(0, 50, (2, 16), generator=gen)

        def train_step(m, o):
            o.zero_grad(set_to_none=True)
            _, loss = m(x, y)
            loss.backward()
            o.step()

        m1 = make()
        o1 = build_optimizer(m1, lr=0.01, weight_decay=0.1)
        train_step(m1, o1)
        train_step(m1, o1)
        m2 = make()
        m2.load_state_dict(copy.deepcopy(m1.state_dict()))
        o2 = build_optimizer(m2, lr=0.01, weight_decay=0.1)
        o2.load_state_dict(copy.deepcopy(o1.state_dict()))
        train_step(m1, o1)
        train_step(m2, o2)
        for a, b in zip(m1.parameters(), m2.parameters()):
            self.assertTrue(torch.allclose(a, b, atol=1e-6))

    def test_subset_tokens_takes_evenly_spaced_chunks(self):
        import numpy as np
        from brain.train import subset_tokens
        data = np.arange(1000, dtype=np.uint16)
        got = subset_tokens(data, 300, 100)
        want = np.concatenate([np.arange(0, 100), np.arange(333, 433), np.arange(666, 766)]).astype(np.uint16)
        self.assertTrue(np.array_equal(got, want))
        self.assertEqual(got.dtype, np.uint16)
        self.assertIs(subset_tokens(data, 0), data)
        self.assertIs(subset_tokens(data, 5000), data)

    def test_e2_train_keys_are_known_options(self):
        from brain.experiment import EXPERIMENTS
        from brain.train import DEFAULTS, OPTIMIZERS
        for rel in EXPERIMENTS["e2"]["arms"].values():
            cfg = json.loads((ROOT / rel).read_text(encoding="utf-8"))
            self.assertTrue(set(cfg["train"]) <= set(DEFAULTS), rel)
            self.assertIn(cfg["train"]["optimizer"], OPTIMIZERS)

    def test_train_with_muon_and_a_subset(self):
        from brain import train
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            d = Path(d)
            write_data(d)
            cfg = tiny_config(d)
            run = d / "muon"
            s = train.main(["--config", str(cfg), "--data", str(d), "--out", str(run), "--max-steps", "40",
                            "--optimizer", "muon", "--eval-at-start", "1"])
            self.assertEqual(s["status"], "done")
            self.assertEqual(s["optimizer"], "muon")
            self.assertLess(s["best_val_loss"], s["val_loss_at_start"] - 0.2)
            logs = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
            self.assertEqual(next(r for r in logs if r.get("start"))["optimizer"], "muon")

            # It resumes with Muon, and refuses to resume with the other optimizer.
            s2 = train.main(["--config", str(cfg), "--data", str(d), "--out", str(run), "--max-steps", "50",
                             "--optimizer", "muon"])
            self.assertEqual(s2["step"], 50)
            with self.assertRaises(SystemExit):
                train.main(["--config", str(cfg), "--data", str(d), "--out", str(run), "--max-steps", "60",
                            "--optimizer", "adamw"])

            run2 = d / "subset"
            s3 = train.main(["--config", str(cfg), "--data", str(d), "--out", str(run2), "--max-steps", "5",
                             "--train-subset-tokens", "4000", "--subset-chunk", "1000", "--eval-every", "0"])
            self.assertEqual(s3["status"], "done")
            self.assertEqual(s3["train_tokens_available"], 4000)

            with self.assertRaises(SystemExit):
                train.main(["--config", str(cfg), "--data", str(d), "--out", str(d / "bad"), "--max-steps", "2",
                            "--optimizer", "sgd"])


if __name__ == "__main__":
    unittest.main()
