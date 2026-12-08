# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from brain import dialog, orpo, prefeval

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
SPECIAL_IDS = {"<|endoftext|>": 0, "<|pad|>": 1, "<|system|>": 2, "<|user|>": 3, "<|mv2|>": 4,
               "<|memory|>": 5, "<|lookup|>": 6, "<|result|>": 7}


class FakeTok:
    class _Enc:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text, add_special_tokens=False):
        return self._Enc([100 + (ord(c) % 50) for c in text])


def rec(q, chosen, rejected, origin="feedback_sat"):
    return {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": q}],
            "chosen": chosen, "rejected": rejected, "origin": origin}


def manual_log_odds(mean_lp):
    p = math.exp(mean_lp)
    return math.log(p / (1 - p))


class PlainTests(unittest.TestCase):
    def test_fit(self):
        self.assertEqual(orpo.fit([1, 2, 3], [4, 5], 8), ([1, 2, 3, 4, 5], 3))
        # Long context: keep the reply and the last ctx + 1 - len(reply) context tokens.
        toks, nc = orpo.fit(list(range(20)), [90, 91, 92], 8)
        self.assertEqual((toks, nc), ([14, 15, 16, 17, 18, 19, 90, 91, 92], 6))
        # A reply longer than ctx - 1 is cut, keeping two context tokens.
        toks, nc = orpo.fit(list(range(20)), list(range(100, 120)), 8)
        self.assertEqual((toks, nc), ([18, 19] + list(range(100, 107)), 2))
        self.assertEqual(len(toks) - 1, 8)

    def test_stream_covers_each_item_once_per_pass_and_is_repeatable(self):
        a, b = orpo.Stream(7, 3), orpo.Stream(7, 3)
        first = [a.index(j) for j in range(14)]
        self.assertEqual(sorted(first[:7]), list(range(7)))
        self.assertEqual(sorted(first[7:]), list(range(7)))
        self.assertEqual(first[10], b.index(10))  # jumping straight in (a resumed run)
        self.assertEqual(first, [b.index(j) for j in range(14)])

    def test_split_of(self):
        counts = {"val": 0, "sel": 0, "train": 0}
        for i in range(3000):
            d = hashlib.sha1(str(i).encode()).hexdigest()
            in_val = dialog.is_val(d, 0.1)
            part = orpo.split_of(in_val, d, 0.1)
            counts[part] += 1
            if in_val:
                self.assertEqual(part, "val")
            elif dialog.is_val("sel:" + d, 0.1):
                self.assertEqual(part, "sel")
            else:
                self.assertEqual(part, "train")
        self.assertTrue(all(v > 50 for v in counts.values()), counts)
        self.assertGreater(counts["train"], counts["sel"])

    def test_accuracy_from_lps(self):
        acc, margin = orpo.accuracy_from_lps([(-2.0, 2), (-6.0, 3), (-9.0, 3), (-4.0, 1)])
        self.assertEqual(acc, 1.0)
        self.assertAlmostEqual(margin, 1.0)
        acc, margin = orpo.accuracy_from_lps([(-5.0, 1), (-1.0, 1)])
        self.assertEqual(acc, 0.0)
        self.assertAlmostEqual(margin, -4.0)
        self.assertTrue(math.isnan(orpo.accuracy_from_lps([])[0]))

    def test_pair_digest_and_examples(self):
        recs = [rec(f"question {i}", "ok" if i % 3 == 0 else f"reply number {i}", f"worse {i}") for i in range(60)]
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            src = Path(d) / "own.jsonl"
            src.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
            pairs, _ = prefeval.collect_pairs([src], val_frac=0.5, split="all")
            self.assertEqual(len(pairs), 60)
            for p in pairs:
                self.assertEqual(dialog.is_val(orpo.pair_digest(p), 0.5), p["in_val"])
            ex, counts = orpo.build_examples(pairs, FakeTok(), SPECIAL_IDS, 0.5)
            n_val = sum(1 for p in pairs if p["in_val"])
            self.assertEqual(counts["val_left_out"], n_val)
            self.assertEqual(counts["unencodable"], 0)
            self.assertEqual(len(ex["train"]) + len(ex["sel"]) + n_val, 60)
            self.assertEqual((counts["train"], counts["sel"]), (len(ex["train"]), len(ex["sel"])))
            for ctx_ids, ch, rj in ex["train"] + ex["sel"]:
                self.assertEqual(ctx_ids[0], 0)
                self.assertEqual(ctx_ids[-1], 4)
                self.assertEqual((ch[-1], rj[-1]), (0, 0))


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class LossTests(unittest.TestCase):
    def test_log_odds_matches_manual(self):
        import torch
        got = orpo.log_odds(torch.tensor([-0.5, -2.0, -6.0]))
        for g, m in zip(got.tolist(), [-0.5, -2.0, -6.0]):
            self.assertAlmostEqual(g, manual_log_odds(m), places=4)

    def test_terms_value(self):
        import torch
        lam = 0.5
        loss, parts = orpo.orpo_terms(torch.tensor([-4.0]), torch.tensor([2.0]),
                                      torch.tensor([-3.0]), torch.tensor([1.0]), lam)
        margin = manual_log_odds(-2.0) - manual_log_odds(-3.0)
        odds_loss = math.log(1 + math.exp(-margin))
        self.assertGreater(margin, 0)
        self.assertAlmostEqual(float(loss), 2.0 + lam * odds_loss, places=4)
        self.assertAlmostEqual(parts["nll"], 2.0, places=5)
        self.assertAlmostEqual(parts["odds_loss"], odds_loss, places=4)
        self.assertEqual(parts["acc"], 1.0)

    def test_equal_replies_give_log2(self):
        import torch
        _loss, parts = orpo.orpo_terms(torch.tensor([-4.0]), torch.tensor([2.0]),
                                       torch.tensor([-4.0]), torch.tensor([2.0]), 1.0)
        self.assertAlmostEqual(parts["odds_loss"], math.log(2), places=5)
        self.assertEqual(parts["acc"], 0.0)

    def test_gradient_pushes_chosen_up_and_rejected_down(self):
        import torch
        sc = torch.tensor([-4.0], requires_grad=True)
        sr = torch.tensor([-3.0], requires_grad=True)
        loss, _ = orpo.orpo_terms(sc, torch.tensor([2.0]), sr, torch.tensor([1.0]), 1.0)
        loss.backward()
        self.assertLess(float(sc.grad), 0.0)   # more likely chosen lowers the loss
        self.assertGreater(float(sr.grad), 0.0)  # less likely rejected lowers it too

    def test_pack_and_seq_logps_match_prefeval(self):
        import torch
        from brain.model import Brain, BrainConfig
        torch.manual_seed(3)
        m = Brain(BrainConfig(vocab_size=30, d_model=16, n_layer=1, n_head=2, ctx=8)).eval()
        items = [([0, 5, 6], [7, 8, 0]), ([0], [9, 0]), (list(range(10)), [11, 12, 0])]
        inp, tgt, mask = orpo.pack([orpo.fit(c, r, 8) for c, r in items])
        self.assertEqual(tuple(inp.shape), (3, 8))
        with torch.no_grad():
            logits, _ = m(inp)
        s, n = orpo.seq_logps(logits, tgt, mask)
        want = prefeval.reply_logprobs(m, items, batch_size=2)
        for row, (lp_sum, count) in enumerate(want):
            self.assertEqual(int(n[row]), count)
            self.assertAlmostEqual(float(s[row]), lp_sum, places=4)

    def test_parse_defaults_and_overrides(self):
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            cfgp = Path(d) / "c.json"
            cfgp.write_text(json.dumps({"model": {"vocab_size": 40, "d_model": 16, "n_layer": 1, "n_head": 2,
                                                  "ctx": 32}, "train": {"lr": 0.001, "accum": 4}}),
                            encoding="utf-8")
            a, cfg, o = orpo.parse(["--config", str(cfgp), "--data", "x", "--out", "y",
                                    "--records", "r1", "r2", "--lam", "0.5"])
            self.assertEqual(a.records, ["r1", "r2"])
            self.assertEqual((o["lam"], o["lr"], o["accum"], o["micro_pairs"]), (0.5, 0.001, 4, 1))
            self.assertEqual(cfg.ctx, 32)


@unittest.skipUnless(HAVE_TORCH and HAVE_TOKENIZERS, "torch and tokenizers needed")
class RunTests(unittest.TestCase):
    def test_tiny_run_resumes_and_reports_no_text(self):
        from brain import prep
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            d = Path(d)
            tok = prep.train_tokenizer(iter(["how are you today", "fine thanks and you", "not so good"] * 50),
                                       300, d / "tokenizer.json")
            recs = [rec(f"how are you today number {i}", f"fine thanks {i}", f"not so good {i}") for i in range(80)]
            src = d / "own.jsonl"
            src.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
            cfgp = d / "c.json"
            cfgp.write_text(json.dumps({"model": {"vocab_size": tok.get_vocab_size() + 8, "d_model": 16,
                                                  "n_layer": 1, "n_head": 2, "ctx": 64}}), encoding="utf-8")
            run = d / "run"
            args = ["--config", str(cfgp), "--data", str(d), "--out", str(run), "--records", str(src),
                    "--device", "cpu", "--micro-pairs", "2", "--accum", "2", "--eval-every", "2",
                    "--log-every", "1", "--warmup-steps", "1", "--sel-pairs", "10",
                    "--val-frac", "0.2", "--sel-frac", "0.3"]
            summ = orpo.main(args + ["--max-steps", "4"])
            self.assertEqual(summ["status"], "done")
            self.assertEqual((summ["step"], summ["pairs_seen"]), (4, 16))
            self.assertTrue((run / "best.pt").exists())
            self.assertTrue((run / "last.pt").exists())
            self.assertGreaterEqual(summ["sel_acc_at_start"], 0.0)
            self.assertLessEqual(summ["sel_acc_at_start"], 1.0)
            summ = orpo.main(args + ["--max-steps", "6"])
            self.assertEqual((summ["status"], summ["step"]), ("done", 6))
            text = (run / "log.jsonl").read_text(encoding="utf-8") + (run / "summary.json").read_text(encoding="utf-8")
            self.assertIn('"resumed": true', text)
            self.assertNotIn("fine thanks", text)
            self.assertNotIn("not so good", text)


if __name__ == "__main__":
    unittest.main()
