# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from brain import dialog, lookup_data as ld

CTX = ("The Normans were a people in Normandy. They gave their name to Normandy, a region in France. "
       "Rollo led the Norse settlers in the 10th century. The duchy was founded in 911.")
SPECIAL_IDS = {"<|endoftext|>": 0, "<|pad|>": 1, "<|system|>": 2, "<|user|>": 3, "<|mv2|>": 4,
               "<|memory|>": 5, "<|lookup|>": 6, "<|result|>": 7}


class FakeTok:
    """One id per character (offset past the specials), enough to check masks."""
    class _Enc:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text, add_special_tokens=False):
        return self._Enc([100 + (ord(c) % 50) for c in text])


def fake_squad(extra=(), title="Normans"):
    qas = [{"id": "q1", "question": "In what year was the duchy founded?", "is_impossible": False,
            "answers": [{"text": "911", "answer_start": CTX.index("911")}]},
           {"id": "q2", "question": "Who founded the duchy of Brittany?", "is_impossible": True, "answers": [],
            "plausible_answers": [{"text": "Rollo", "answer_start": CTX.index("Rollo")}]},
           {"id": "q3", "question": "Who  led the Norse settlers?", "is_impossible": False,
            "answers": [{"text": "Rollo", "answer_start": CTX.index("Rollo")}]}]
    return {"version": "v2.0", "data": [{"title": title, "paragraphs": [{"context": CTX, "qas": qas + list(extra)}]}]}


class TextTests(unittest.TestCase):
    def test_sentence_spans(self):
        spans = ld.sentence_spans(CTX)
        self.assertEqual(len(spans), 4)
        self.assertEqual(CTX[spans[0][0]:spans[0][1]], "The Normans were a people in Normandy.")
        self.assertEqual(CTX[spans[3][0]:spans[3][1]], "The duchy was founded in 911.")
        self.assertEqual(ld.sentence_spans("   "), [])

    def test_snippets_hold_the_answer_in_document_order(self):
        start = CTX.index("Rollo")
        snip = ld.select_snippets("Who led the Norse settlers?", CTX, start, "Rollo")
        self.assertIn("Rollo", snip)
        self.assertEqual(snip.split(ld.SNIPPET_SEP), [
            "The Normans were a people in Normandy.",
            "They gave their name to Normandy, a region in France.",
            "Rollo led the Norse settlers in the 10th century."])
        # No answer: the best-matching sentence comes first in the ranking and is kept.
        snip = ld.select_snippets("Who founded the duchy of Brittany?", CTX)
        self.assertIn("The duchy was founded in 911.", snip)
        self.assertEqual(snip.count(ld.SNIPPET_SEP), 2)

    def test_long_paragraph_is_cut_to_the_limit(self):
        sents = []
        for i in range(30):
            s = f"Sentence number {i} talks about topic {i} " + "and it goes on " * 15
            sents.append(s.strip() + ".")
        ctx = " ".join(sents)
        start = ctx.index("topic 20")
        snip = ld.select_snippets("What does sentence number 20 talk about?", ctx, start, "topic 20")
        self.assertLessEqual(len(snip), ld.MAX_RESULT_CHARS)
        self.assertIn("topic 20", snip)
        self.assertEqual(snip.count(ld.SNIPPET_SEP), 1)

    def test_one_giant_sentence_is_windowed_around_the_answer(self):
        ctx = "word " * 300 + "Answer here " + "word " * 300
        start = ctx.index("Answer")
        snip = ld.select_snippets("what is here", ctx, start, "Answer here")
        self.assertLessEqual(len(snip), ld.MAX_RESULT_CHARS)
        self.assertIn("Answer here", snip)
        snip = ld.select_snippets("what is here", ctx)
        self.assertLessEqual(len(snip), ld.MAX_RESULT_CHARS)

    def test_window_math(self):
        text = "".join(chr(97 + i % 26) for i in range(5000))
        for a in (0, 10, 2500, 4990):
            w = ld.window_around(text, a, a + 7, 600)
            self.assertLessEqual(len(w), 600)
            self.assertIn(text[a:a + 7], w)


class AbstainTests(unittest.TestCase):
    def test_every_reply_abstains_and_answers_do_not(self):
        for r in ld.UNANSWERABLE_REPLIES + ld.NOT_FOUND_REPLIES:
            self.assertTrue(ld.abstained(r), r)
            self.assertEqual(ld.prediction_from_reply(r), "")
        for r in ("911", "Rollo", "The Normans knew it was 911.", "I know it: Rollo"):
            self.assertFalse(ld.abstained(r), r)
        self.assertTrue(ld.abstained("I don’t know"))
        self.assertTrue(ld.abstained("i do not know that"))
        self.assertEqual(ld.prediction_from_reply(" 911 "), "911")


class ScoreTests(unittest.TestCase):
    def test_official_rules(self):
        self.assertEqual(ld.normalize_answer("The  Duchy, of Normandy!"), "duchy of normandy")
        self.assertEqual(ld.score_answer("the 911", ["911"]), (1.0, 1.0))
        em, f1 = ld.score_answer("Rollo of Normandy", ["Rollo"])
        self.assertEqual(em, 0.0)
        self.assertAlmostEqual(f1, 0.5)
        self.assertEqual(ld.score_answer("", []), (1.0, 1.0))
        self.assertEqual(ld.score_answer("Rollo", []), (0.0, 0.0))
        self.assertEqual(ld.score_answer("", ["911"]), (0.0, 0.0))
        self.assertEqual(ld.score_answer("Rollo", ["x", "Rollo"]), (1.0, 1.0))


class ConvertTests(unittest.TestCase):
    def test_kinds_and_protocol(self):
        out = list(ld.convert(fake_squad(), "train", 0))
        self.assertEqual([k for _r, k in out], ["answer", "unanswerable", "answer"])
        r1, r2, r3 = (r for r, _k in out)
        self.assertEqual([m["role"] for m in r1["messages"]], ["user", "lookup", "result", "mv2"])
        self.assertEqual(r1["messages"][3]["content"], "911")
        self.assertIn("911", r1["messages"][2]["content"])
        self.assertEqual(r1["messages"][1]["content"], r1["messages"][0]["content"])
        self.assertEqual(r2["messages"][3]["content"] in ld.UNANSWERABLE_REPLIES, True)
        self.assertNotEqual(r2["messages"][2]["content"], ld.NOT_FOUND)
        self.assertEqual(r2["gold"], [])
        self.assertEqual(r3["messages"][0]["content"], "Who led the Norse settlers?")  # spaces collapsed
        self.assertEqual(r3["messages"][3]["content"], "Rollo")

    def test_not_found_share(self):
        out = list(ld.convert(fake_squad(), "train", 100))
        self.assertEqual([k for _r, k in out], ["not-found", "unanswerable", "not-found"])
        r1 = out[0][0]
        self.assertEqual(r1["messages"][2]["content"], ld.NOT_FOUND)
        self.assertIn(r1["messages"][3]["content"], ld.NOT_FOUND_REPLIES)
        self.assertEqual(r1["gold"], ["911"])
        rate = sum(ld.is_not_found(f"id{i}", 10) for i in range(20000)) / 20000
        self.assertTrue(0.08 < rate < 0.12, rate)
        self.assertEqual(ld.is_not_found("id7", 10), ld.is_not_found("id7", 10))

    def test_skips(self):
        bad = [{"id": "q4", "question": "Bad offset?", "answers": [{"text": "911", "answer_start": 0}]},
               {"id": "q5", "question": "   ", "answers": []}]
        kinds = [k for _r, k in ld.convert(fake_squad(bad), "train", 0)]
        self.assertEqual(kinds[3:], ["answer-offset-mismatch", "empty-question"])

    def test_dialog_reads_it_and_masks_his_turns(self):
        rec = next(r for r, k in ld.convert(fake_squad(), "train", 0) if k == "answer")
        msgs, shape = dialog.normalize(rec)
        q = "In what year was the duchy founded?"
        self.assertEqual(shape, "messages")
        self.assertEqual([r for r, _t in msgs], ["user", "lookup", "result", "mv2"])
        self.assertEqual(msgs[3], ("mv2", "911"))
        ids, mask = dialog.encode_conversation(msgs, FakeTok(), SPECIAL_IDS)
        self.assertEqual(len(ids), len(mask))
        # trained: <|lookup|> + query + <|result|> + "911" + <|endoftext|>
        self.assertEqual(sum(mask), 1 + len(q) + 1 + 3 + 1)
        self.assertEqual((ids[-1], mask[-1]), (0, 1))
        self.assertEqual(ids.count(6), 1)
        self.assertEqual(ids.count(4), 2)  # <|mv2|> before the look-up and before the answer


class BuildTests(unittest.TestCase):
    def test_build_is_deterministic_and_readable(self):
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            d = Path(d)
            (d / "train.json").write_text(json.dumps(fake_squad()), encoding="utf-8")
            (d / "dev.json").write_text(json.dumps(fake_squad(title="Other")), encoding="utf-8")
            man = ld.build(d / "train.json", d / "dev.json", d / "out", not_found_pct=0)
            tr = man["splits"]["train"]
            self.assertEqual(tr["records"], 3)
            self.assertEqual(tr["kinds"], {"answer": 2, "unanswerable": 1})
            self.assertEqual(tr["articles"], 1)
            self.assertEqual(man["splits"]["dev"]["articles_also_in_train"], 0)
            lines = (d / "out" / "train.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            self.assertEqual(tr["jsonl_sha256"], hashlib.sha256((d / "out" / "train.jsonl").read_bytes()).hexdigest())
            self.assertEqual(len((d / "out" / "sample.jsonl").read_text(encoding="utf-8").splitlines()), 6)
            self.assertEqual(dialog.inspect([d / "out" / "train.jsonl"])["usable"], 3)
            man2 = ld.build(d / "train.json", None, d / "out2", not_found_pct=0)
            self.assertEqual(man2["splits"]["train"]["jsonl_sha256"], tr["jsonl_sha256"])
            self.assertNotIn("dev", man2["splits"])
            res = ld.main(["build", "--dev", str(d / "dev.json"), "--out", str(d / "out3")])
            self.assertEqual(res["splits"]["dev"]["records"], 3)
            self.assertEqual(json.loads((d / "out3" / "manifest.json").read_text(encoding="utf-8"))["version"],
                             ld.VERSION)


if __name__ == "__main__":
    unittest.main()
