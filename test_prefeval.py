# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from brain import dialog, prefeval

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
SPECIAL_IDS = {"<|endoftext|>": 0, "<|pad|>": 1, "<|system|>": 2, "<|user|>": 3, "<|mv2|>": 4,
               "<|memory|>": 5, "<|lookup|>": 6, "<|result|>": 7}


class FakeTok:
    """One id per character (offset past the specials), as in test_dialog."""
    class _Enc:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text, add_special_tokens=False):
        return self._Enc([100 + (ord(c) % 50) for c in text])


def rec(q, chosen, rejected, origin="feedback_sat"):
    return {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": q}],
            "chosen": chosen, "rejected": rejected, "origin": origin}


class PairTests(unittest.TestCase):
    def test_pair_from_record(self):
        got, why = prefeval.pair_from_record(rec("q", "good", "bad"))
        self.assertEqual(why, "ok")
        context, chosen, rejected, origin, digest = got
        self.assertEqual(context, [("system", "s"), ("user", "q")])
        self.assertEqual((chosen, rejected, origin), ("good", "bad", "feedback_sat"))
        msgs, _ = dialog.normalize(rec("q", "good", "bad"))
        self.assertEqual(digest, dialog.conversation_digest(msgs))

    def test_pair_rejects(self):
        self.assertEqual(prefeval.pair_from_record(rec("q", "good", None))[1], "no-rejected")
        self.assertEqual(prefeval.pair_from_record(rec("q", "good", "  "))[1], "no-rejected")
        self.assertEqual(prefeval.pair_from_record(rec("q", "same", " same "))[1], "same-reply")
        self.assertEqual(prefeval.pair_from_record({"prompt": "p", "expected": 3})[1], "not-preference")
        self.assertEqual(prefeval.pair_from_record("text")[1], "not-preference")
        got, _ = prefeval.pair_from_record(rec("q", "a", "b", origin="has spaces in it"))
        self.assertEqual(got[3], "<other>")

    def test_encode_pair(self):
        ctx = [("user", "ab")]
        c_ids, ch, rj = prefeval.encode_pair(ctx, "cd", "e", FakeTok(), SPECIAL_IDS)
        # <|endoftext|> <|user|> a b <|mv2|> | c d <|endoftext|> | e <|endoftext|>
        self.assertEqual(c_ids, [0, 3, 147, 148, 4])
        self.assertEqual(ch, [149, 100, 0])
        self.assertEqual(rj, [101, 0])
        # An earlier turn of his stays in the context; only the last reply is scored.
        c_ids, ch, _ = prefeval.encode_pair([("user", "a"), ("mv2", "b"), ("user", "c")], "d", "e",
                                            FakeTok(), SPECIAL_IDS)
        self.assertEqual(c_ids, [0, 3, 147, 4, 148, 0, 3, 149, 4])
        self.assertEqual(ch, [100, 0])


class CollectTests(unittest.TestCase):
    def test_split_novel_and_duplicates(self):
        recs = []
        for i in range(60):
            chosen = "ok" if i % 3 == 0 else f"reply number {i}"
            recs.append(rec(f"question {i}", chosen, f"worse {i}", origin="judge" if i % 2 else "claude_edit"))
        recs.append(rec("no rejected here", "fine", None))
        recs.append({"prompt": "p", "expected": 1, "check": "exact", "system": "s"})
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            src = Path(d) / "own.jsonl"
            src.write_text("\n".join(json.dumps(r) for r in recs + [recs[0]]), encoding="utf-8")
            # What the build would do, computed independently of prefeval.
            val, train_chosen = set(), set()
            for r in recs[:61]:
                msgs, _ = dialog.normalize(r)
                dg = dialog.conversation_digest(msgs)
                if dialog.is_val(dg, 0.5):
                    val.add(dg)
                else:
                    train_chosen.add(r["chosen"])
            pairs, counts = prefeval.collect_pairs([src], val_frac=0.5, split="val")
            want_val = [r for r in recs[:60] if dialog.conversation_digest(dialog.normalize(r)[0]) in val]
            self.assertEqual(len(pairs), len(want_val))
            self.assertEqual(counts["records"], 63)
            self.assertEqual(counts["skipped"]["no-rejected"], 1)
            self.assertEqual(counts["skipped"]["not-preference"], 1)
            dup_in_val = 1 if recs[0] in want_val else 0
            self.assertEqual(counts["duplicate_pairs"], dup_in_val)
            self.assertEqual(counts["skipped"].get("train-split", 0), 60 - len(want_val) + (1 - dup_in_val))
            for p in pairs:
                self.assertTrue(p["in_val"])
                self.assertEqual(p["novel"], p["chosen"] not in train_chosen)
            # split="all" keeps every distinct pair and drops the exact repeat.
            pairs, counts = prefeval.collect_pairs([src], val_frac=0.5, split="all")
            self.assertEqual(len(pairs), 60)
            self.assertEqual(counts["duplicate_pairs"], 1)


class StatTests(unittest.TestCase):
    def test_wilson_and_sign(self):
        self.assertIsNone(prefeval.wilson(0, 0))
        lo, hi = prefeval.wilson(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=3)
        self.assertAlmostEqual(hi, 0.7634, places=3)
        self.assertEqual(prefeval.sign_test_p(0, 0), 1.0)
        self.assertAlmostEqual(prefeval.sign_test_p(5, 0), 0.0625)
        self.assertAlmostEqual(prefeval.sign_test_p(0, 5), 0.0625)
        self.assertEqual(prefeval.sign_test_p(3, 3), 1.0)

    def test_score_and_baselines(self):
        pairs = [{"novel": True, "origin": "a"}, {"novel": False, "origin": "a"},
                 {"novel": True, "origin": "b"}, {"novel": True, "origin": "b"}]
        # (sum, n) for chosen then rejected, per pair.
        lps = [(-2.0, 2), (-6.0, 3),    # mean -1 vs -2: right; total right
               (-9.0, 3), (-4.0, 1),    # mean -3 vs -4: right; total wrong
               (-5.0, 1), (-1.0, 1),    # wrong both ways
               (-1.0, 1), (-3.0, 2)]    # mean -1 vs -1.5: right; total right
        s = prefeval.score(pairs, None, lps)
        self.assertEqual(s["_flags"], [1, 1, 0, 1])
        self.assertEqual((s["mean_per_token"]["n"], s["mean_per_token"]["right"]), (4, 3))
        self.assertEqual(s["mean_per_token"]["acc"], 0.75)
        self.assertEqual(s["total"]["right"], 2)
        self.assertEqual((s["novel_mean_per_token"]["n"], s["novel_mean_per_token"]["right"]), (3, 2))
        self.assertEqual(s["by_origin"]["a"]["acc"], 1.0)
        self.assertEqual(s["by_origin"]["b"]["acc"], 0.5)
        self.assertAlmostEqual(s["mean_margin_nats"], (1.0 + 1.0 - 4.0 + 0.5) / 4, places=4)
        enc = [([0], [1, 2], [1, 2, 3]), ([0], [1, 2, 3], [1]), ([0], [1], [2])]
        b = prefeval.length_baselines([{}, {}, {}], enc)
        self.assertEqual((b["shorter_wins"]["n"], b["shorter_wins"]["right"]), (2, 1))
        self.assertEqual(b["longer_wins"]["right"], 1)
        self.assertEqual(b["equal_length"], 1)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class LogprobTests(unittest.TestCase):
    def test_reply_logprobs_match_manual_sum(self):
        import torch
        from brain.model import Brain, BrainConfig
        torch.manual_seed(3)
        m = Brain(BrainConfig(vocab_size=30, d_model=16, n_layer=1, n_head=2, ctx=8)).eval()
        items = [([0, 5, 6], [7, 8, 0]), ([0], [9, 0]), ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [11, 12, 0])]
        got = prefeval.reply_logprobs(m, items, batch_size=2)
        for (c, r), (lp_sum, n) in zip(items, got):
            s = (c + r)[-(8 + 1):]  # the long one keeps its reply and the last context tokens
            nc = len(s) - len(r)
            with torch.no_grad():
                logits, _ = m(torch.tensor([s[:-1]]))
            lp = torch.log_softmax(logits[0].float(), -1)
            want = sum(float(lp[t - 1, s[t]]) for t in range(nc, len(s)))
            self.assertEqual(n, len(r))
            self.assertAlmostEqual(lp_sum, want, places=4)


@unittest.skipUnless(HAVE_TORCH and HAVE_TOKENIZERS, "torch and tokenizers needed")
class RunTests(unittest.TestCase):
    def test_run_reports_no_text(self):
        import torch
        from brain import prep
        from brain.model import Brain, BrainConfig
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            d = Path(d)
            tok = prep.train_tokenizer(iter(["how are you today", "fine thanks and you"] * 50), 300,
                                       d / "tokenizer.json")
            secret = "a very private sentence"
            recs = [rec(f"{secret} {i}", f"fine thanks {i}", f"{secret} no {i}") for i in range(12)]
            src = d / "own.jsonl"
            src.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
            torch.manual_seed(4)
            cfg = BrainConfig(vocab_size=tok.get_vocab_size() + 8, d_model=16, n_layer=1, n_head=2, ctx=64)
            m = Brain(cfg)
            ck = d / "best.pt"
            torch.save({"config": cfg.to_dict(), "model": m.state_dict(), "step": 7, "tokens": 70}, ck)
            res = prefeval.run([src], d / "tokenizer.json", {"s1": ck, "s2": ck}, split="all", batch_size=5)
            self.assertEqual(res["pairs_scored"], 12)
            self.assertEqual(res["models"]["s1"]["mean_per_token"], res["models"]["s2"]["mean_per_token"])
            self.assertEqual(res["models"]["s1"]["step"], 7)
            paired = res["paired"]["s2-vs-s1"]
            self.assertEqual((paired["acc_diff"], paired["sign_test_p"]), (0.0, 1.0))
            text = json.dumps(res)
            self.assertNotIn("private", text)
            self.assertNotIn("fine thanks", text)
            self.assertNotIn("_flags", text)


if __name__ == "__main__":
    unittest.main()
