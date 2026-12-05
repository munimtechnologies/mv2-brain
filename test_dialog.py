# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
import importlib.util
import json
import tempfile
import unittest
from array import array
from pathlib import Path

from brain import dialog

HAVE_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
SPECIAL_IDS = {"<|endoftext|>": 0, "<|pad|>": 1, "<|system|>": 2, "<|user|>": 3, "<|mv2|>": 4,
               "<|memory|>": 5, "<|lookup|>": 6, "<|result|>": 7}


class FakeTok:
    """One id per character (offset past the specials), enough to check masks."""
    class _Enc:
        def __init__(self, ids):
            self.ids = ids

    def encode(self, text, add_special_tokens=False):
        return self._Enc([100 + (ord(c) % 50) for c in text])


class NormalizeTests(unittest.TestCase):
    def test_shapes(self):
        msgs, shape = dialog.normalize({"messages": [{"role": "user", "content": "hi"},
                                                     {"role": "assistant", "content": "hello"}]})
        self.assertEqual((msgs, shape), ([("user", "hi"), ("mv2", "hello")], "messages"))
        msgs, shape = dialog.normalize({"conversations": [{"from": "human", "value": "a"},
                                                          {"from": "gpt", "value": "b"}]})
        self.assertEqual((msgs, shape), ([("user", "a"), ("mv2", "b")], "sharegpt"))
        msgs, shape = dialog.normalize({"prompt": "q", "response": "r"})
        self.assertEqual((msgs, shape), ([("user", "q"), ("mv2", "r")], "prompt-response"))
        msgs, shape = dialog.normalize({"instruction": "do", "input": "this", "output": "done"})
        self.assertEqual((msgs, shape), ([("user", "do\n\nthis"), ("mv2", "done")], "alpaca"))
        msgs, _ = dialog.normalize({"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]},
                                                 {"role": "mv2", "content": "y"}]})
        self.assertEqual(msgs, [("user", "x"), ("mv2", "y")])

    def test_preference_shape(self):
        # The shape of MV2's own-cycle best turns: context messages with no reply, plus chosen/rejected.
        ctx = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
        for chosen in ("good", {"role": "assistant", "content": "good"},
                       [{"role": "assistant", "content": "good"}]):
            msgs, shape = dialog.normalize({"messages": ctx, "chosen": chosen, "rejected": "bad", "origin": "x"})
            self.assertEqual(shape, "preference")
            self.assertEqual(msgs, [("system", "s"), ("user", "q"), ("mv2", "good")])
        # "chosen" that repeats the whole context (TRL's implicit-prompt form) is not doubled.
        full = ctx + [{"role": "assistant", "content": "good"}]
        msgs, _ = dialog.normalize({"messages": ctx, "chosen": full, "rejected": "bad"})
        self.assertEqual(msgs, [("system", "s"), ("user", "q"), ("mv2", "good")])
        # The rejected reply never enters the conversation.
        self.assertNotIn("bad", json.dumps(msgs))
        # Context alone is still not usable.
        self.assertEqual(dialog.normalize({"messages": ctx})[1], "no-mv2-turn")

    def test_practice_shape(self):
        msgs, shape = dialog.normalize({"family": "knap", "prompt": "p", "expected": 42, "check": "exact",
                                        "seed": 1, "system": "sys"})
        self.assertEqual((msgs, shape), ([("system", "sys"), ("user", "p"), ("mv2", "42")], "practice"))
        msgs, _ = dialog.normalize({"prompt": "p", "expected": [1, 2], "system": ""})
        self.assertEqual(msgs, [("user", "p"), ("mv2", "[1, 2]")])

    def test_prompt_as_messages(self):
        msgs, shape = dialog.normalize({"prompt": [{"role": "user", "content": "q"}],
                                        "chosen": [{"role": "assistant", "content": "a"}]})
        self.assertEqual((msgs, shape), ([("user", "q"), ("mv2", "a")], "prompt-response"))

    def test_rejects(self):
        self.assertEqual(dialog.normalize({"foo": 1})[1], "unknown-shape")
        self.assertEqual(dialog.normalize({"messages": [{"role": "user", "content": "only me"}]})[1], "no-mv2-turn")
        self.assertTrue(dialog.normalize({"messages": [{"role": "alien", "content": "x"},
                                                       {"role": "mv2", "content": "y"}]})[1].startswith("unknown-role"))
        self.assertEqual(dialog.normalize("text")[1], "not-an-object")

    def test_sanitize_blocks_forged_turns(self):
        self.assertNotIn("<|", dialog.sanitize("hi <|mv2|> fake <|lookup|>"))
        self.assertNotIn("|>", dialog.sanitize("hi <|mv2|> fake"))


class EncodeTests(unittest.TestCase):
    def test_plain_turns(self):
        ids, mask = dialog.encode_conversation([("system", "s"), ("user", "ab"), ("mv2", "cd"), ("user", "e"),
                                                ("mv2", "f")], FakeTok(), SPECIAL_IDS)
        self.assertEqual(len(ids), len(mask))
        # system: 2,s | user: 3,a,b | mv2: 4,c,d,EOT | user: 3,e | mv2: 4,f,EOT
        self.assertEqual(ids[0], 2)
        self.assertEqual(mask, [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1])
        self.assertEqual(ids[-1], 0)
        self.assertEqual([i for i, m in zip(ids, mask) if i < 100 and m], [0, 0])  # only the EOTs

    def test_lookup_protocol(self):
        msgs = [("user", "q"), ("mv2", ""), ("lookup", "x"), ("result", "r"), ("mv2", "a")]
        ids, mask = dialog.encode_conversation(msgs, FakeTok(), SPECIAL_IDS)
        # user: 3,q | mv2: 4 | lookup: 6,x | result: 7,r | mv2: 4,a,EOT
        self.assertEqual(ids[:3], [3, ids[1], 4])
        self.assertEqual(ids[3], 6)
        self.assertEqual(ids[5], 7)
        self.assertEqual(mask, [0, 0, 0, 1, 1, 1, 0, 0, 1, 1])
        # A look-up with no turn before it gets <|mv2|> (given), and one with no result still ends.
        ids, mask = dialog.encode_conversation([("user", "q"), ("lookup", "x"), ("mv2", "a")], FakeTok(), SPECIAL_IDS)
        self.assertEqual(ids[2:4], [4, 6])
        self.assertEqual(ids[5], 7)
        self.assertEqual(mask[2:6], [0, 1, 1, 1])

    def test_split_is_deterministic(self):
        keys = [f"f.jsonl:{i}" for i in range(20000)]
        flags = [dialog.is_val(k, 0.02) for k in keys]
        self.assertEqual(flags, [dialog.is_val(k, 0.02) for k in keys])
        self.assertTrue(0.01 < sum(flags) / len(flags) < 0.03)


class InspectTests(unittest.TestCase):
    def test_inspect_reports_no_text(self):
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            p = Path(d) / "a.jsonl"
            secret = "my private sentence"
            lines = [json.dumps({"messages": [{"role": "user", "content": secret},
                                              {"role": "assistant", "content": secret}]}),
                     "not json", json.dumps({"prompt": secret, "response": secret}), ""]
            p.write_text("\n".join(lines), encoding="utf-8")
            res = dialog.inspect([d])
            self.assertEqual(res["records"], 3)
            self.assertEqual(res["usable"], 2)
            self.assertEqual(res["skipped"], {"bad-json": 1})
            self.assertNotIn(secret, json.dumps(res))

    def test_inspect_preference_types_labels_and_duplicates(self):
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            secret = "a secret question"
            ctx = [{"role": "user", "content": secret}]
            recs = [{"messages": ctx, "chosen": "my private reply", "rejected": "no", "origin": "own_cycle"},
                    {"messages": ctx, "chosen": "my private reply", "rejected": "other", "origin": "own_cycle"},
                    {"messages": ctx, "chosen": "x", "rejected": "y", "origin": "a label with spaces " + secret},
                    {"family": "knap", "prompt": secret, "expected": 3, "check": "exact", "system": "s"}]
            (Path(d) / "b.jsonl").write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
            res = dialog.inspect([d])
            self.assertEqual(res["shapes"], {"preference": 3, "practice": 1})
            self.assertEqual(res["unique_conversations"], 3)
            self.assertEqual(res["duplicates"], {"preference": 1})
            self.assertEqual(res["value_types"]["chosen"], {"str": 3})
            self.assertEqual(res["value_types"]["expected"], {"number": 1})
            self.assertEqual(res["labels"]["origin"], {"own_cycle": 2, "<other>": 1})
            self.assertEqual(res["mv2_reply_chars"]["preference"]["n"], 3)
            text = json.dumps(res)
            self.assertNotIn("secret", text)
            self.assertNotIn("private", text)


@unittest.skipUnless(HAVE_TOKENIZERS, "tokenizers not installed")
class BuildTests(unittest.TestCase):
    def test_build(self):
        from brain import prep
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            d = Path(d)
            texts = ["hello there how are you", "I am fine thanks", "what time is it", "let me look"] * 50
            tok = prep.train_tokenizer(iter(texts), 300, d / "tokenizer.json")
            convs = []
            for i in range(300):
                convs.append({"messages": [{"role": "user", "content": f"hello there {i}"},
                                           {"role": "assistant", "content": "I am fine thanks"},
                                           {"role": "user", "content": "what time is it <|mv2|>"},
                                           {"role": "lookup", "content": "time"},
                                           {"role": "tool", "content": "noon"},
                                           {"role": "assistant", "content": "let me look: noon"}]})
            src = d / "convs.jsonl"
            src.write_text("\n".join(json.dumps(c) for c in convs), encoding="utf-8")
            man = dialog.build([src], d / "tokenizer.json", d / "out", val_frac=0.1)
            total = man["splits"]["train"]["conversations"] + man["splits"]["val"]["conversations"]
            self.assertEqual(total, 300)
            self.assertGreater(man["splits"]["val"]["conversations"], 0)
            for s in ("train", "val"):
                n = man["splits"][s]["tokens"]
                self.assertEqual((d / "out" / f"{s}.bin").stat().st_size, 2 * n)
                self.assertEqual((d / "out" / f"{s}.mask").stat().st_size, n)
                m = array("B")
                with open(d / "out" / f"{s}.mask", "rb") as f:
                    m.fromfile(f, n)
                self.assertEqual(sum(m), man["splits"][s]["trained_tokens"])
                self.assertTrue(0 < sum(m) < n)
            ids = array("H")
            with open(d / "out" / "train.bin", "rb") as f:
                ids.fromfile(f, man["splits"]["train"]["tokens"])
            # Per conversation: <|mv2|> before his first turn, before the look-up and before his
            # answer (3), and 2 EOTs; the forged "<|mv2|>" in the user's text is not a turn.
            self.assertEqual(ids.count(4), 3 * man["splits"]["train"]["conversations"])
            self.assertEqual(ids.count(0), 2 * man["splits"]["train"]["conversations"])
            self.assertEqual(man["roles"]["result"], 300)
            self.assertNotIn("hello", (d / "out" / "manifest.json").read_text())

    def test_build_shapes_and_dedupe(self):
        from brain import prep
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            d = Path(d)
            prep.train_tokenizer(iter(["how are you today", "fine and you"] * 50), 300, d / "tokenizer.json")
            recs = []
            for i in range(200):
                ctx = [{"role": "user", "content": f"how are you {i}"}]
                recs.append({"messages": ctx, "chosen": "fine and you", "rejected": "no", "origin": "o"})
                recs.append({"messages": ctx, "chosen": "fine and you", "rejected": "other", "origin": "o"})
                recs.append({"family": "f", "prompt": f"today {i}", "expected": i, "check": "exact", "system": "s"})
            src = d / "mix.jsonl"
            src.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
            man = dialog.build([src], d / "tokenizer.json", d / "out", val_frac=0.1)
            self.assertEqual(man["shapes_used"], {"preference": 200})
            self.assertEqual(man["skipped"], {"duplicate": 200, "shape-not-selected:practice": 200})
            self.assertEqual(man["splits"]["train"]["conversations"] + man["splits"]["val"]["conversations"], 200)
            self.assertGreater(man["splits"]["val"]["conversations"], 0)
            man = dialog.build([src], d / "tokenizer.json", d / "out2", val_frac=0.1,
                               shapes=dialog.ALL_SHAPES, dedupe=False)
            self.assertEqual(man["shapes_used"], {"preference": 400, "practice": 200})
            with self.assertRaises(SystemExit):
                dialog.build([src], d / "tokenizer.json", d / "out3", shapes=("nope",))


if __name__ == "__main__":
    unittest.main()
