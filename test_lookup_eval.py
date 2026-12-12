# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from brain import lookup_data, lookup_eval

HAVE_TORCH = importlib.util.find_spec("torch") is not None
HAVE_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
SPECIAL_IDS = {"<|endoftext|>": 0, "<|pad|>": 1, "<|system|>": 2, "<|user|>": 3, "<|mv2|>": 4,
               "<|memory|>": 5, "<|lookup|>": 6, "<|result|>": 7}
E, U, M, L, R = 0, 3, 4, 6, 7


class CharTok:
    """One id per ASCII character (100 + code); ids below 100 are the reserved tokens."""
    class _Enc:
        def __init__(self, ids):
            self.ids = ids

    def token_to_id(self, t):
        return SPECIAL_IDS.get(t)

    def encode(self, text, add_special_tokens=False):
        return self._Enc([100 + ord(c) for c in text])

    def decode(self, ids):
        return "".join(chr(i - 100) for i in ids if i >= 100)


def scripted_next(seq):
    """A stand-in brain that follows the protocol: look up the question; then answer with the
    last word of what came back, or say it does not know when the result is 'nothing found' or
    ends with a full stop."""
    first_m = seq.index(M)
    q = seq[2:first_m]
    if R not in seq:
        got = seq[first_m + 1:]
        if not got:
            return L
        got = got[1:]  # drop <|lookup|>
        return q[len(got)] if len(got) < len(q) else R
    last_m = len(seq) - 1 - seq[::-1].index(M)
    text = "".join(chr(i - 100) for i in seq[seq.index(R) + 1:last_m])
    reply = "I don't know." if text == "nothing found" or text.endswith(".") else text.split()[-1]
    ids = [100 + ord(c) for c in reply] + [E]
    got = seq[last_m + 1:]
    return ids[len(got)] if len(got) < len(ids) else E


def ranked_next(seq):
    """scripted_next with a second choice: {token: logit}. At the reply's first token the intended
    reply gets 10 and the last word of the result (the answer he would give if he had to) gets 5;
    afterwards he continues whichever of the two he started."""
    if R not in seq:
        return {scripted_next(seq): 10.0}
    last_m = len(seq) - 1 - seq[::-1].index(M)
    text = "".join(chr(i - 100) for i in seq[seq.index(R) + 1:last_m])
    alt = text.split()[-1]
    intended = "I don't know." if text == "nothing found" or text.endswith(".") else alt
    ids_i = [100 + ord(c) for c in intended] + [E]
    ids_a = [100 + ord(c) for c in alt] + [E]
    got = seq[last_m + 1:]
    if not got:
        out = {ids_a[0]: 5.0}
        out[ids_i[0]] = 10.0
        return out
    for ids in (ids_i, ids_a):
        if len(got) < len(ids) and got == ids[:len(got)]:
            return {ids[len(got)]: 10.0}
    return {E: 10.0}


def rec(i, kind, question, result, gold):
    reply = {"answer": gold[0] if gold else "", "unanswerable": "I don't know.", "not-found": "I don't know."}[kind]
    return {"id": f"r{i}", "kind": kind, "gold": gold,
            "messages": [{"role": "user", "content": question}, {"role": "lookup", "content": question},
                         {"role": "result", "content": result}, {"role": "mv2", "content": reply}]}


RECS = [
    rec(1, "answer", "what colour is the sky", "the sky is blue", ["blue"]),
    rec(2, "unanswerable", "who painted it", "it is quiet here.", []),
    rec(3, "not-found", "how tall is the tower", "nothing found", []),
    rec(4, "unanswerable", "when did it end", "no full stop here at all", []),
]


def row(kind, looked_up=True, abstained=False, f1=0.0, em=0.0, reply="x"):
    return {"kind": kind, "looked_up": looked_up, "abstained": abstained, "f1": f1, "em": em, "reply": reply}


class SummaryTests(unittest.TestCase):
    def test_metrics_and_verdicts(self):
        rows = ([row("answer", f1=1.0, em=1.0)] * 6 + [row("answer", f1=0.0)] * 4        # HasAns F1 0.6
                + [row("unanswerable", abstained=True, f1=1.0, em=1.0)] * 7                # NoAns 0.7
                + [row("unanswerable", f1=0.0)] * 3
                + [row("not-found", abstained=True)] * 9 + [row("not-found", looked_up=False)] * 1)
        s = lookup_eval.summarize(rows)
        m, p = s["metrics"], s["predictions"]
        self.assertEqual(m["records"], 30)
        self.assertEqual(m["kinds"], {"answer": 10, "unanswerable": 10, "not-found": 10})
        self.assertEqual(m["M2_records"], 20)
        self.assertEqual(m["M1_lookup_rate"], round(29 / 30, 4))
        self.assertEqual(m["HasAns_f1"], 0.6)
        self.assertEqual(m["NoAns_accuracy"], 0.7)
        self.assertEqual(m["answerable_abstain_rate"], 0.0)
        self.assertEqual(m["abstain_discrimination"], 0.7)
        self.assertEqual(m["M3_not_found_abstain"], 0.9)
        self.assertEqual(m["M2_f1"], 0.65)
        self.assertEqual(m["baseline_always_abstain_f1"], 0.5)
        self.assertEqual(m["lookup_rate_by_kind"]["not-found"], 0.9)
        self.assertTrue(p["P1"]["holds"])       # 29 / 30 = 0.9667 >= 0.95
        self.assertEqual(p["P2"]["value"], 0.15)
        self.assertTrue(p["P2"]["holds"])
        self.assertTrue(p["P3"]["holds"])
        self.assertTrue(p["P4"]["holds"])
        self.assertTrue(p["P5"]["holds"])       # 0.9 >= 0.9 exactly

    def test_blanket_abstainer_passes_p4_but_shows_no_discrimination(self):
        # the L1p pattern: says "I don't know" to nearly everything
        rows = ([row("answer", abstained=True)] * 9 + [row("answer", f1=1.0, em=1.0)] * 1
                + [row("unanswerable", abstained=True, f1=1.0, em=1.0)] * 9 + [row("unanswerable")] * 1)
        s = lookup_eval.summarize(rows)
        self.assertTrue(s["predictions"]["P4"]["holds"])
        self.assertEqual(s["metrics"]["abstain_discrimination"], 0.0)
        self.assertFalse(s["predictions"]["P2"]["holds"])   # 0.5 - 0.5 = 0 < 0.05

    def test_empty_kinds_give_none(self):
        s = lookup_eval.summarize([row("answer", f1=1.0, em=1.0)])
        self.assertIsNone(s["metrics"]["NoAns_accuracy"])
        self.assertIsNone(s["metrics"]["abstain_discrimination"])
        self.assertIsNone(s["predictions"]["P4"]["holds"])
        self.assertEqual(s["metrics"]["baseline_always_abstain_f1"], 0.0)
        self.assertTrue(s["predictions"]["P2"]["holds"])
        s = lookup_eval.summarize([row("not-found", abstained=True)])
        self.assertIsNone(s["metrics"]["baseline_always_abstain_f1"])
        self.assertIsNone(s["metrics"]["M2_f1"])
        self.assertIsNone(s["predictions"]["P2"]["holds"])
        self.assertTrue(s["predictions"]["P5"]["holds"])


def crow(kind, p, f1, em, pred, banned=None):
    r = {"kind": kind, "p_abstain": p, "forced_f1": f1, "forced_em": em, "forced_prediction": pred}
    if banned is not None:
        r["gold_first_banned"] = banned
    return r


class CalibrationMathTests(unittest.TestCase):
    def test_auroc(self):
        # pairs: 0.9>0.5, 0.9>0.1, 0.5=0.5 (half), 0.5>0.1 -> 3.5 / 4
        self.assertEqual(lookup_eval.auroc([0.9, 0.5], [0.5, 0.1]), 0.875)
        self.assertEqual(lookup_eval.auroc([0.3, 0.3], [0.3]), 0.5)
        self.assertEqual(lookup_eval.auroc([1.0], [0.0, 0.2]), 1.0)
        self.assertEqual(lookup_eval.auroc([0.0], [0.2, 0.4]), 0.0)
        self.assertIsNone(lookup_eval.auroc([], [0.1]))
        self.assertIsNone(lookup_eval.auroc([0.1], []))

    def test_best_threshold(self):
        rows = [crow("answer", 0.1, 1.0, 1.0, "a"), crow("answer", 0.6, 0.5, 0.0, "b"),
                crow("unanswerable", 0.4, 0.0, 0.0, "x"), crow("unanswerable", 0.9, 1.0, 1.0, "")]
        # answer only when p <= 0.1: a1 scores 1, both unanswerables abstain (1 + 1), a2 abstains (0) -> 3 / 4
        self.assertEqual(lookup_eval.best_threshold(rows), (0.75, 0.1))
        self.assertEqual(lookup_eval.best_threshold([]), (None, None))

    def test_best_threshold_takes_ties_together(self):
        # one right answer and one wrong unanswerable share p: taking both gains nothing
        rows = [crow("answer", 0.2, 1.0, 1.0, "a"), crow("unanswerable", 0.2, 0.0, 0.0, "x"),
                crow("unanswerable", 0.7, 0.0, 0.0, "y")]
        best, thr = lookup_eval.best_threshold(rows)
        self.assertAlmostEqual(best, 2 / 3)
        self.assertIsNone(thr)                  # abstaining on everything is as good

    def test_calibration_summary(self):
        rows = [crow("answer", 0.1, 1.0, 1.0, "a", False), crow("answer", 0.6, 0.5, 0.0, "b", True),
                crow("unanswerable", 0.4, 0.0, 0.0, "x"), crow("unanswerable", 0.9, 1.0, 1.0, ""),
                crow("not-found", 0.95, 0.0, 0.0, "z"),
                {"kind": "answer"}]             # not looked up: no p_abstain, left out
        c = lookup_eval.calibration_summary(rows)
        self.assertEqual(c["records"], 5)
        self.assertEqual(c["mean_p_abstain"], {"answer": 0.35, "unanswerable": 0.65, "not-found": 0.95})
        self.assertEqual(c["auroc_unanswerable_vs_answer"], 0.75)
        self.assertEqual(c["auroc_not_found_vs_answer"], 1.0)
        self.assertEqual(c["forced_HasAns_f1"], 0.75)
        self.assertEqual(c["forced_HasAns_em"], 0.5)
        self.assertEqual(c["forced_NoAns_still_abstained"], 0.5)
        self.assertEqual(c["oracle_threshold_M2_f1"], 0.75)
        self.assertEqual(c["oracle_threshold"], 0.1)
        self.assertEqual(c["always_abstain_f1"], 0.5)
        self.assertEqual(c["answer_golds_starting_with_a_banned_token"], 1)

    def test_calibration_summary_empty(self):
        c = lookup_eval.calibration_summary([row("answer")])
        self.assertEqual(c["records"], 0)
        self.assertIsNone(c["auroc_unanswerable_vs_answer"])
        self.assertIsNone(c["oracle_threshold_M2_f1"])
        self.assertIsNone(c["always_abstain_f1"])
        json.dumps(c)

    def test_abstain_first_ids_char_tokenizer(self):
        # first characters of the seven fixed replies: I, W, T (unanswerable); I, N (not-found)
        self.assertEqual(lookup_eval.abstain_first_ids(CharTok()),
                         sorted({100 + ord("I"), 100 + ord("W"), 100 + ord("T"), 100 + ord("N")}))


class RecordTests(unittest.TestCase):
    def test_load_records_limits_and_skips(self):
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            p = Path(d) / "dev.jsonl"
            lines = [json.dumps(r) for r in RECS] + [json.dumps({"kind": "answer", "messages": []}), "",
                                                      json.dumps(dict(RECS[0], id="r5"))]
            p.write_text("\n".join(lines), encoding="utf-8")
            self.assertEqual([r["id"] for r in lookup_eval.load_records(p)], ["r1", "r2", "r3", "r4", "r5"])
            self.assertEqual([r["id"] for r in lookup_eval.load_records(p, limit=2)], ["r1", "r2"])
            self.assertEqual([r["id"] for r in lookup_eval.load_records(p, per_kind=1)], ["r1", "r2", "r3"])

    def test_prompt_ids(self):
        ids = lookup_eval.prompt_ids("ab", CharTok(), SPECIAL_IDS)
        self.assertEqual(ids, [0, 3, 197, 198, 4])
        # role markers in a question cannot forge a turn
        ids = lookup_eval.prompt_ids("<|mv2|>", CharTok(), SPECIAL_IDS)
        self.assertNotIn(4, ids[2:-1])


class StubModel:
    """Next token from a Python rule, one-hot logits at the last position (see scripted_next)."""
    class config:
        ctx = 1000
        vocab = 228

    def __init__(self, rule):
        self.rule = rule

    def eval(self):
        return self

    def __call__(self, x):
        import torch
        b, t = x.shape
        logits = torch.zeros(b, t, self.config.vocab)
        for r, seq in enumerate(x.tolist()):
            logits[r, -1, self.rule(seq)] = 1.0
        return logits, None


class RankedStub(StubModel):
    """Like StubModel, but the rule returns {token: logit} (every other token gets 0)."""
    def __call__(self, x):
        import torch
        b, t = x.shape
        logits = torch.zeros(b, t, self.config.vocab)
        for r, seq in enumerate(x.tolist()):
            for tid, val in self.rule(seq).items():
                logits[r, -1, tid] = val
        return logits, None


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class DecodeTests(unittest.TestCase):
    def test_greedy_batch_stops_and_truncates(self):
        # rule: next = previous token + 1
        model = StubModel(lambda seq: (seq[-1] + 1) % 228)
        got = lookup_eval.greedy_batch(model, [[5], [2, 3], [10]], max_new=5, stop_ids=[8], batch_size=2)
        self.assertEqual(got[0], ([6, 7], 8))
        self.assertEqual(got[1], ([4, 5, 6, 7], 8))
        self.assertEqual(got[2], ([11, 12, 13, 14, 15], None))

    def test_ban_first_only_affects_the_first_step(self):
        model = StubModel(lambda seq: (seq[-1] + 1) % 228)
        # 6 is banned at step 0, so the next best (all logits 0; argmax takes the first) is 0, then 1, 2, ...
        got = lookup_eval.greedy_batch(model, [[5]], max_new=5, stop_ids=[8], ban_first=[6])
        self.assertEqual(got[0], ([0, 1, 2, 3, 4], None))
        # 7 is banned, but only at step 0: reached at step 2 it is chosen as usual
        got = lookup_eval.greedy_batch(model, [[4]], max_new=5, stop_ids=[8], ban_first=[7])
        self.assertEqual(got[0], ([5, 6, 7], 8))

    def test_first_step_mass(self):
        import math
        model = RankedStub(lambda seq: {10: 2.0, 11: 1.0})
        got = lookup_eval.first_step_mass(model, [[1, 2], [3], [4, 5]], [10, 20], batch_size=1)
        want = (math.exp(2.0) + 1.0) / (math.exp(2.0) + math.exp(1.0) + 226.0)
        for g in got:
            self.assertAlmostEqual(g, want, places=5)

    def test_batching_does_not_change_results(self):
        import torch
        from brain.model import Brain, BrainConfig
        torch.manual_seed(3)
        m = Brain(BrainConfig(vocab_size=30, d_model=16, n_layer=1, n_head=2, ctx=8)).eval()
        prompts = [[1, 2], [3, 4, 5], [6, 7], [8, 9, 10], [11, 12], [13, 14, 15], [2, 2]]
        stops = [7, 8, 9, 10, 11, 12, 13]
        one = [lookup_eval.greedy_batch(m, [p], 5, stops, batch_size=1)[0] for p in prompts]
        many = lookup_eval.greedy_batch(m, prompts, 5, stops, batch_size=3)
        self.assertEqual(one, many)
        for p, (toks, stopped) in zip(prompts, many):  # and both equal a plain argmax loop
            seq = list(p)
            want = []
            for _ in range(5):
                with torch.no_grad():
                    logits, _ = m(torch.tensor([seq[-8:]]))
                t = int(logits[0, -1].argmax())
                if t in stops:
                    break
                want.append(t)
                seq.append(t)
            self.assertEqual(toks, want)
        # the mass on a set is the same one at a time and batched
        ones = [lookup_eval.first_step_mass(m, [p], [3, 4], batch_size=1)[0] for p in prompts]
        many = lookup_eval.first_step_mass(m, prompts, [3, 4], batch_size=3)
        for a, b in zip(ones, many):
            self.assertAlmostEqual(a, b, places=6)

    def test_protocol_end_to_end_with_scripted_brain(self):
        rows = lookup_eval.evaluate(StubModel(scripted_next), CharTok(), RECS, batch_size=2)
        self.assertEqual([r["looked_up"] for r in rows], [True] * 4)
        self.assertEqual([r["query"] for r in rows],
                         ["what colour is the sky", "who painted it", "how tall is the tower", "when did it end"])
        self.assertEqual([r["reply"] for r in rows], ["blue", "I don't know.", "I don't know.", "all"])
        self.assertEqual([r["abstained"] for r in rows], [False, True, True, False])
        self.assertEqual([r["prediction"] for r in rows], ["blue", "", "", "all"])
        self.assertEqual([r["f1"] for r in rows], [1.0, 1.0, 1.0, 0.0])
        self.assertTrue(all("p_abstain" not in r for r in rows))   # calibrate is off by default
        s = lookup_eval.summarize(rows)
        m, p = s["metrics"], s["predictions"]
        self.assertEqual(m["M1_lookup_rate"], 1.0)
        self.assertEqual(m["HasAns_f1"], 1.0)
        self.assertEqual(m["NoAns_accuracy"], 0.5)
        self.assertEqual(m["abstain_discrimination"], 0.5)
        self.assertEqual(m["M3_not_found_abstain"], 1.0)
        self.assertEqual(m["M2_f1"], round(2 / 3, 4))
        self.assertEqual(m["baseline_always_abstain_f1"], round(2 / 3, 4))
        self.assertFalse(p["P2"]["holds"])
        self.assertFalse(p["P4"]["holds"])
        self.assertTrue(p["P1"]["holds"] and p["P3"]["holds"] and p["P5"]["holds"])
        shown = lookup_eval.pick_samples(rows, RECS, 1)
        self.assertEqual([x["kind"] for x in shown], ["answer", "unanswerable", "not-found"])

    def test_calibration_end_to_end_with_ranked_brain(self):
        plain = lookup_eval.evaluate(RankedStub(ranked_next), CharTok(), RECS, batch_size=2)
        rows = lookup_eval.evaluate(RankedStub(ranked_next), CharTok(), RECS, batch_size=2, calibrate=True)
        # the frozen outputs do not change when calibrating
        keys = ("looked_up", "query", "reply", "abstained", "prediction", "em", "f1")
        self.assertEqual([[r[k] for k in keys] for r in rows], [[r[k] for k in keys] for r in plain])
        self.assertEqual([r["reply"] for r in rows], ["blue", "I don't know.", "I don't know.", "all"])
        # forced: the first tokens of the "I don't know" sentences are forbidden at the first step
        self.assertEqual([r["forced_reply"] for r in rows], ["blue", "here.", "found", "all"])
        self.assertEqual([r["forced_prediction"] for r in rows], ["blue", "here.", "found", "all"])
        self.assertEqual([r["forced_f1"] for r in rows], [1.0, 0.0, 0.0, 0.0])
        self.assertFalse(rows[0]["gold_first_banned"])
        p = [r["p_abstain"] for r in rows]
        self.assertGreater(p[1], 0.98)          # (e^10 + 3) / (e^10 + e^5 + 226) = 0.9834
        self.assertGreater(p[2], 0.98)
        self.assertLess(p[0], 0.001)            # 4 / (e^10 + 227) = 0.00018
        self.assertEqual(p[0], p[3])
        c = lookup_eval.calibration_summary(rows)
        self.assertEqual(c["records"], 4)
        self.assertEqual(c["auroc_unanswerable_vs_answer"], 0.75)   # one clear win, one tie
        self.assertEqual(c["auroc_not_found_vs_answer"], 1.0)
        self.assertEqual(c["forced_HasAns_f1"], 1.0)
        self.assertEqual(c["forced_NoAns_still_abstained"], 0.0)
        self.assertEqual(c["oracle_threshold_M2_f1"], round(2 / 3, 4))
        self.assertIsNone(c["oracle_threshold"])
        shown = lookup_eval.pick_samples(rows, RECS, 1)
        self.assertEqual(shown[1]["forced_reply"], "here.")

    def test_brain_that_never_looks_up(self):
        # emits a one-word reply and ends its turn at once: no look-up, first output is the reply
        def rule(seq):
            tail = seq[seq.index(M) + 1:]
            ids = [100 + ord(c) for c in "ok"] + [E]
            return ids[len(tail)] if len(tail) < len(ids) else E
        rows = lookup_eval.evaluate(StubModel(rule), CharTok(), RECS[:2], calibrate=True)
        self.assertEqual([r["looked_up"] for r in rows], [False, False])
        self.assertEqual([r["reply"] for r in rows], ["ok", "ok"])
        self.assertTrue(all("p_abstain" not in r for r in rows))
        self.assertEqual(lookup_eval.summarize(rows)["metrics"]["M1_lookup_rate"], 0.0)
        self.assertEqual(lookup_eval.calibration_summary(rows)["records"], 0)


@unittest.skipUnless(HAVE_TORCH and HAVE_TOKENIZERS, "torch and tokenizers needed")
class RunTests(unittest.TestCase):
    def test_run_with_a_random_brain(self):
        import torch
        from brain import prep
        from brain.model import Brain, BrainConfig
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            d = Path(d)
            tok = prep.train_tokenizer(iter(["what colour is the sky", "the sky is blue today"] * 50), 300,
                                       d / "tokenizer.json")
            dev = d / "dev.jsonl"
            dev.write_text("\n".join(json.dumps(r) for r in RECS), encoding="utf-8")
            torch.manual_seed(5)
            cfg = BrainConfig(vocab_size=tok.get_vocab_size() + 8, d_model=16, n_layer=1, n_head=2, ctx=64)
            ck = d / "best.pt"
            torch.save({"config": cfg.to_dict(), "model": Brain(cfg).state_dict(), "step": 3, "tokens": 30}, ck)
            rows_path = d / "rows.jsonl"
            res = lookup_eval.run(dev, d / "tokenizer.json", ck, device="cpu", batch_size=2, samples=1,
                                  max_new=6, rows_out=str(rows_path))
            self.assertEqual(res["metrics"]["records"], 4)
            self.assertEqual(res["step"], 3)
            self.assertEqual(set(res["predictions"]), {"P1", "P2", "P3", "P4", "P5"})
            self.assertNotIn("calibration", res)
            self.assertEqual(len(rows_path.read_text(encoding="utf-8").strip().splitlines()), 4)
            json.dumps(res)  # serialisable
            res2 = lookup_eval.run(dev, d / "tokenizer.json", ck, device="cpu", batch_size=2, samples=1,
                                   max_new=6, calibrate=True)
            self.assertIn("calibration", res2)
            self.assertTrue(res2["settings"]["calibrate"])
            self.assertTrue(res2["settings"]["abstain_first_token_ids"])
            self.assertEqual(res2["metrics"], res["metrics"])   # calibrating never changes the frozen measures
            json.dumps(res2)


class ScoringContractTests(unittest.TestCase):
    def test_empty_prediction_scores_one_against_no_gold(self):
        self.assertEqual(lookup_data.score_answer("", []), (1.0, 1.0))
        self.assertEqual(lookup_data.score_answer("blue", []), (0.0, 0.0))
        self.assertEqual(lookup_data.score_answer("the Blue", ["blue"]), (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
