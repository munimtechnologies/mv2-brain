# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
import importlib.util
import json
import random
import tempfile
import unittest
from array import array
from pathlib import Path

from brain import prep

HAVE_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
WORDS = ("the cat dog ball mummy daddy look at that is a big red blue little you want more juice "
         "no yes where did it go come here what are we doing today I like it").split()


def fake_corpus(folder: Path, lines_per_source: int = 3000, seed: int = 7) -> None:
    rng = random.Random(seed)
    for name in ("switchboard", "bnc_spoken"):
        fname = prep.SOURCES[name][0]
        with open(folder / fname, "w", encoding="utf-8") as f:
            for i in range(lines_per_source):
                if i % 50 == 7:
                    f.write("\n")  # empty lines are dropped
                f.write("  ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 12))) + " \t\n")


class CleanSplitTests(unittest.TestCase):
    def test_clean_line(self):
        self.assertEqual(prep.clean_line("  hello\t\tthere  you \n"), "hello there you")
        self.assertEqual(prep.clean_line("café"), "café")  # NFC
        self.assertEqual(prep.clean_line(" \t \n"), "")

    def test_split_is_deterministic_and_near_target(self):
        flags = [prep.is_val("childes", i) for i in range(40000)]
        self.assertEqual(flags, [prep.is_val("childes", i) for i in range(40000)])
        frac = sum(flags) / len(flags)
        self.assertTrue(0.003 < frac < 0.007, frac)
        self.assertNotEqual(flags, [prep.is_val("gutenberg", i) for i in range(40000)])

    def test_blocks_partition_the_lines(self):
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            p = Path(d) / "x.txt"
            p.write_text("".join(f"line {i}\n" for i in range(5000)), encoding="utf-8")
            train = [t for t, _ in prep.iter_blocks(p, "x", "train", block_lines=10, val_frac=0.2)]
            val = [t for t, _ in prep.iter_blocks(p, "x", "val", block_lines=10, val_frac=0.2)]
            self.assertTrue(val and train)
            lines = [ln for t in train + val for ln in t.split("\n")]
            self.assertEqual(sorted(lines), sorted(f"line {i}" for i in range(5000)))
            self.assertEqual(len(set(train) & set(val)), 0)
            limited = list(prep.iter_blocks(p, "x", "train", block_lines=10, val_frac=0.0, max_lines=95))
            self.assertEqual(sum(len(t.split("\n")) for t, _ in limited), 95)


@unittest.skipUnless(HAVE_TOKENIZERS, "tokenizers not installed")
class PipelineTests(unittest.TestCase):
    def test_end_to_end(self):
        from tokenizers import Tokenizer
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            raw, out = Path(d) / "raw", Path(d) / "out"
            raw.mkdir()
            fake_corpus(raw)
            # The fake corpus is tiny (about 30 default-size blocks), so use small blocks and a
            # large validation share; the real v1 build keeps the defaults (200 lines, 0.5%).
            man = prep.main(["--out", str(out), "--raw", str(raw), "--sources", "switchboard,bnc_spoken",
                             "--vocab", "400", "--no-download", "--block-lines", "20", "--val-frac", "0.2"])
            saved = json.loads((out / "manifest.json").read_text())
            self.assertEqual(saved["version"], "babylm26-strict-v1")
            self.assertEqual((saved["block_lines"], saved["val_frac"]), (20, 0.2))
            tok = Tokenizer.from_file(str(out / "tokenizer.json"))
            for i, name in enumerate(prep.SPECIALS):
                self.assertEqual(tok.token_to_id(name), i)
            for split in ("train", "val"):
                info = man["splits"][split]
                self.assertGreater(info["tokens"], 0)
                self.assertEqual((out / f"{split}.bin").stat().st_size, 2 * info["tokens"])
                self.assertEqual(info["sha256"], prep.sha256_file(out / f"{split}.bin"))
            ids = array("H")
            with open(out / "train.bin", "rb") as f:
                ids.fromfile(f, man["splits"]["train"]["tokens"])
            self.assertEqual(ids.count(0), man["splits"]["train"]["blocks"])
            first_block = ids[: ids.index(0)].tolist()
            text = tok.decode(first_block)
            self.assertTrue(all(w in WORDS for w in text.split()))
            # Train and val together hold every word exactly once, whatever the split settings.
            self.assertEqual(man["splits"]["train"]["words"] + man["splits"]["val"]["words"],
                             sum(len(t.split()) for n in ("switchboard", "bnc_spoken")
                                 for s in ("train", "val")
                                 for t, _ in prep.iter_blocks(raw / prep.SOURCES[n][0], n, s)))

    def test_empty_split_is_refused(self):
        # With the default 200-line blocks and 0.5% validation, this tiny corpus gets no
        # validation block at all (the v0.1.0 publish test found that); prep must say so.
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            raw, out = Path(d) / "raw", Path(d) / "out"
            raw.mkdir()
            fake_corpus(raw)
            with self.assertRaises(SystemExit):
                prep.main(["--out", str(out), "--raw", str(raw), "--sources", "switchboard,bnc_spoken",
                           "--vocab", "400", "--no-download"])


if __name__ == "__main__":
    unittest.main()
