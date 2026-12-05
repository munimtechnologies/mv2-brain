# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from brain import evalmp

HAVE_TORCH = importlib.util.find_spec("torch") is not None


class ListTests(unittest.TestCase):
    def test_task_lists(self):
        self.assertEqual(len(evalmp.BLIMP), 67)
        self.assertEqual(len(set(evalmp.BLIMP)), 67)
        self.assertEqual(len(evalmp.SUPPLEMENT), 5)

    def test_load_pairs(self):
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            p = Path(d) / "t.jsonl"
            p.write_text(json.dumps({"sentence_good": "a b", "sentence_bad": "b a", "UID": "x"}) + "\n\n"
                         + json.dumps({"sentence_good": "c", "other": 1}) + "\n", encoding="utf-8")
            self.assertEqual(evalmp.load_pairs(p), [("a b", "b a")])


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class ScoreTests(unittest.TestCase):
    def test_logprobs_match_manual_sum(self):
        import torch
        from brain.model import Brain, BrainConfig
        torch.manual_seed(1)
        m = Brain(BrainConfig(vocab_size=30, d_model=16, n_layer=1, n_head=2, ctx=16)).eval()
        seqs = [[0, 5, 6, 7], [0, 9], [0, 1, 2, 3, 4, 5, 6]]
        got = evalmp.sequence_logprobs(m, seqs, batch_size=2)
        for s, g in zip(seqs, got):
            with torch.no_grad():
                logits, _ = m(torch.tensor([s[:-1]]))
            lp = torch.log_softmax(logits[0].float(), -1)
            want = sum(float(lp[t - 1, s[t]]) for t in range(1, len(s)))
            self.assertAlmostEqual(g, want, places=4)

    def test_score_pairs(self):
        import torch
        from brain.model import Brain, BrainConfig
        torch.manual_seed(2)
        m = Brain(BrainConfig(vocab_size=30, d_model=16, n_layer=1, n_head=2, ctx=16))
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
        seq = torch.tensor([[0, 3, 4, 5, 6, 7, 8] * 2])
        for _ in range(60):  # teach it that 3 4 5 6 is the right order
            _, loss = m(seq[:, :-1], seq[:, 1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
        enc = {"good": [3, 4, 5, 6], "bad": [6, 5, 4, 3]}
        acc = evalmp.score_pairs(m, lambda t: enc[t], [("good", "bad")] * 3, bos_id=0)
        self.assertEqual(acc, 1.0)


if __name__ == "__main__":
    unittest.main()
