# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Twins (v0.1.15): the same answerable question with the answer left out of what came back."""
import json
import tempfile
import unittest
from pathlib import Path

from brain import dialog, lookup_data as ld, lookup_eval

CTX = ("The Normans were a people in Normandy. They gave their name to Normandy, a region in France. "
       "Rollo led the Norse settlers in the 10th century. The duchy was founded in 911.")
S0 = "The Normans were a people in Normandy."
S1 = "They gave their name to Normandy, a region in France."
S2 = "Rollo led the Norse settlers in the 10th century."
S3 = "The duchy was founded in 911."


def fake_squad(title="Normans"):
    qas = [{"id": "q1", "question": "In what year was the duchy founded?", "is_impossible": False,
            "answers": [{"text": "911", "answer_start": CTX.index("911")}]},
           {"id": "q2", "question": "Who founded the duchy of Brittany?", "is_impossible": True, "answers": []},
           {"id": "q3", "question": "Who led the Norse settlers?", "is_impossible": False,
            "answers": [{"text": "Rollo", "answer_start": CTX.index("Rollo")}]}]
    return {"version": "v2.0", "data": [{"title": title, "paragraphs": [{"context": CTX, "qas": qas}]}]}


class TwinDataTests(unittest.TestCase):
    def test_twin_leaves_the_answer_out(self):
        sep = ld.SNIPPET_SEP
        self.assertEqual(ld.select_without_answer("In what year was the duchy founded?", CTX, ["911"],
                                                  CTX.index("911")), sep.join([S0, S1, S2]))
        self.assertEqual(ld.select_without_answer("Who led the Norse settlers?", CTX, ["Rollo"],
                                                  CTX.index("Rollo")), sep.join([S0, S1, S3]))
        # every sentence that holds a gold answer goes, not only the one the answer starts in
        ctx = "Rollo came. Rollo stayed in 911. The end came."
        self.assertEqual(ld.select_without_answer("Who came?", ctx, ["Rollo"], 0), "The end came.")
        # nothing left
        self.assertEqual(ld.select_without_answer("Who was here?", "Rollo was here.", ["Rollo"], 0), "")
        # the best-matching sentences are kept first when more than TOP_K are left
        ctx = "Alpha one. Beta two. Gamma three. Delta four. Answer is 42."
        got = ld.select_without_answer("delta gamma beta?", ctx, ["42"], ctx.index("42"))
        self.assertEqual(got, sep.join(["Beta two.", "Gamma three.", "Delta four."]))
        self.assertLessEqual(len(ld.select_without_answer("q", "word " * 400, ["zzz"], 0)), 0)

    def test_convert_with_twins(self):
        out = list(ld.convert(fake_squad(), "train", 0, twin_pct=100))
        self.assertEqual([k for _r, k in out], ["answer", "missing", "unanswerable", "answer", "missing"])
        a1, t1 = out[0][0], out[1][0]
        self.assertEqual(t1["id"], "q1" + ld.TWIN_SUFFIX)
        self.assertEqual(t1["messages"][0], a1["messages"][0])
        self.assertEqual(t1["messages"][1], a1["messages"][1])
        self.assertNotIn("911", t1["messages"][2]["content"])
        self.assertIn(t1["messages"][3]["content"], ld.UNANSWERABLE_REPLIES)
        self.assertTrue(ld.abstained(t1["messages"][3]["content"]))
        self.assertEqual(t1["gold"], ["911"])
        msgs, shape = dialog.normalize(t1)
        self.assertEqual((shape, [r for r, _t in msgs]), ("messages", ["user", "lookup", "result", "mv2"]))
        # off by default: exactly the v1 records
        plain = [r for r, _k in ld.convert(fake_squad(), "train", 0)]
        self.assertEqual(plain, [out[0][0], out[2][0], out[3][0]])
        # a one-sentence paragraph has no twin
        sq = {"data": [{"title": "T", "paragraphs": [{"context": "Rollo was here.", "qas": [
            {"id": "x", "question": "Who was here?", "answers": [{"text": "Rollo", "answer_start": 0}]}]}]}]}
        self.assertEqual([k for _r, k in ld.convert(sq, "train", 0, twin_pct=100)], ["answer", "twin-empty"])
        rate = sum(ld.is_twin(f"id{i}", 35) for i in range(20000)) / 20000
        self.assertTrue(0.32 < rate < 0.38, rate)

    def test_pairs_and_build(self):
        pairs = ld.twin_pairs(fake_squad(), "dev", 0)
        self.assertEqual([(a["id"], t["id"]) for a, t in pairs], [("q1", "q1#missing"), ("q3", "q3#missing")])
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            d = Path(d)
            (d / "train.json").write_text(json.dumps(fake_squad()), encoding="utf-8")
            (d / "dev.json").write_text(json.dumps(fake_squad(title="Other")), encoding="utf-8")
            man = ld.build(d / "train.json", d / "dev.json", d / "out", not_found_pct=0, twin_pct=100, paired_dev=True)
            self.assertEqual(man["version"], ld.VERSION_TWINS)
            self.assertEqual(man["splits"]["train"]["kinds"], {"answer": 2, "missing": 2, "unanswerable": 1})
            self.assertEqual(man["splits"]["dev"]["kinds"], {"answer": 2, "unanswerable": 1})  # dev has no twins
            self.assertEqual((man["splits"]["dev_paired"]["pairs"], man["splits"]["dev_paired"]["records"]), (2, 4))
            lines = [json.loads(x) for x in (d / "out" / "dev-paired.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["id"] for r in lines], ["q1", "q1#missing", "q3", "q3#missing"])
            self.assertEqual(len(lookup_eval.load_records(d / "out" / "dev-paired.jsonl")), 4)
            # v1 build is unchanged: same dev file either way
            man1 = ld.build(d / "train.json", d / "dev.json", d / "out1", not_found_pct=0)
            self.assertEqual(man1["version"], ld.VERSION)
            self.assertEqual(man1["splits"]["dev"]["jsonl_sha256"], man["splits"]["dev"]["jsonl_sha256"])
            self.assertNotIn("dev_paired", man1["splits"])
            res = ld.main(["build", "--train", str(d / "train.json"), "--out", str(d / "out2"), "--twin-pct", "100",
                           "--not-found-pct", "0"])
            self.assertEqual(res["splits"]["train"]["records"], 5)


def row(rid, kind, abstained, p=None, f1=0.0):
    r = {"id": rid, "kind": kind, "looked_up": True, "query": "q", "reply": "x", "abstained": abstained,
         "prediction": "" if abstained else "x", "em": 0.0, "f1": f1}
    if p is not None:
        r.update({"p_abstain": p, "forced_reply": "x", "forced_prediction": "x", "forced_em": 0.0, "forced_f1": f1})
    return r


class PairedMeasureTests(unittest.TestCase):
    def test_paired_discrimination(self):
        rows = [row("a1", "answer", False, f1=1.0), row("a2", "answer", True), row("a3", "answer", False, f1=0.5),
                row("a1#missing", "missing", True), row("a2#missing", "missing", True),
                row("a3#missing", "missing", False), row("zz#missing", "missing", True)]
        s = lookup_eval.summarize(rows)["metrics"]
        self.assertEqual(s["missing_abstain_rate"], 0.75)
        self.assertEqual(s["paired"], {"pairs": 3, "only_twin_abstained": 1, "only_answer_abstained": 0,
                                       "both_abstained": 1, "twin_abstain_rate": 0.6667,
                                       "answer_abstain_rate": 0.3333, "paired_discrimination": 0.3333})
        self.assertEqual(s["kinds"], {"answer": 3, "missing": 4})
        self.assertEqual(s["M2_records"], 3)
        # no twins: no paired keys, so a dev.jsonl summary is exactly what it was
        plain = lookup_eval.summarize(rows[:3])["metrics"]
        self.assertNotIn("paired", plain)
        self.assertNotIn("missing_abstain_rate", plain)
        empty = lookup_eval.paired_discrimination([row("a1", "answer", False)])
        self.assertEqual((empty["pairs"], empty["paired_discrimination"]), (0, None))

    def test_paired_calibration(self):
        rows = [row("a1", "answer", False, 0.2, 1.0), row("a2", "answer", True, 0.6, 0.0),
                row("a3", "answer", False, 0.4, 0.5),
                row("a1#missing", "missing", True, 0.9), row("a2#missing", "missing", True, 0.5),
                row("a3#missing", "missing", False, 0.4)]
        c = lookup_eval.calibration_summary(rows)
        # Mann-Whitney: 0.9 beats 3, 0.5 beats 2, 0.4 beats 1 and ties 1 -> 6.5 / 9
        self.assertEqual(c["auroc_missing_vs_answer"], 0.7222)
        # pairs: 0.9 > 0.2 (1), 0.5 < 0.6 (0), 0.4 = 0.4 (0.5) -> 0.5
        self.assertEqual((c["paired_pairs"], c["paired_p_abstain_higher_on_twin"]), (3, 0.5))
        self.assertEqual(c["mean_p_abstain"]["missing"], 0.6)
        self.assertNotIn("auroc_missing_vs_answer", lookup_eval.calibration_summary(rows[:3]))


if __name__ == "__main__":
    unittest.main()
