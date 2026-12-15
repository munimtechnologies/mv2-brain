# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
"""Checks on scripts/blade_chain.sh that need no GPU and no data (v0.1.16).

The Blade chain takes a new commit only if every test passes there, so a bash syntax
error in the chain is caught here before the chain restarts itself on it. The other
tests pin the settings that EXPERIMENTS-2.md froze for L1b and S2r, so a later edit
cannot change them silently.
"""
import os
import re
import shutil
import subprocess
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHAIN = HERE / "scripts" / "blade_chain.sh"


def _lines_with(text: str, needle: str):
    return [ln for ln in text.splitlines() if needle in ln and not ln.lstrip().startswith("#")]


class ChainScript(unittest.TestCase):
    def setUp(self):
        self.text = CHAIN.read_text(encoding="utf-8").replace("\r\n", "\n")

    @unittest.skipIf(os.name == "nt" or shutil.which("bash") is None, "bash -n runs where bash is native (the Blade)")
    def test_bash_syntax(self):
        r = subprocess.run(["bash", "-n", str(CHAIN)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_l1b_data_is_the_t1_build(self):
        lines = _lines_with(self.text, '--out "$L1B_RAW"')
        self.assertEqual(len(lines), 1)
        self.assertIn("--twin-pct 35 --paired-dev", lines[0])

    def test_l1b_arms(self):
        t = _lines_with(self.text, 'run_sessions L1b-t ')
        tr = _lines_with(self.text, 'run_sessions L1b-tr ')
        self.assertEqual(len(t), 1)
        self.assertEqual(len(tr), 1)
        for ln in t + tr:
            self.assertIn('"$L1_CONFIG" "$L1B_DATA" --init-from "$RUN/best.pt"', ln)
        self.assertNotIn("--replay", t[0])
        self.assertTrue(tr[0].rstrip().endswith('--replay-data "$DATA" --replay-every 4'))

    def test_l1b_scoring(self):
        calls = _lines_with(self.text, 'lookup_score "L1b-')
        self.assertEqual(len(calls), 4)
        for arm in ("t", "tr"):
            ev = [c for c in calls if f'"L1b-{arm} eval"' in c]
            pa = [c for c in calls if f'"L1b-{arm} paired"' in c]
            self.assertEqual(len(ev), 1)
            self.assertEqual(len(pa), 1)
            self.assertIn('"$L1_RAW/dev.jsonl"', ev[0])
            self.assertIn('"" 45', ev[0])
            self.assertIn('"$L1B_RAW/dev-paired.jsonl"', pa[0])
            self.assertIn('"--calibrate" 90', pa[0])

    def test_s2r(self):
        lines = _lines_with(self.text, "run_sessions S2r ")
        self.assertEqual(len(lines), 1)
        self.assertIn('"$RUN2R" "$CONFIG2" "$DATA2" --init-from "$RUN/best.pt"', lines[0])
        self.assertTrue(lines[0].rstrip().endswith('--replay-data "$DATA" --replay-every 2'))
        self.assertIn('--ckpt "s2r=$RUN2R/best.pt"', self.text)

    def test_private_outputs_stay_out_of_reports(self):
        # S2r's GGUF and logs go to gguf/ and private/, never to reports/.
        for ln in _lines_with(self.text, "s2r"):
            if "gguf_export" in ln or "--out" in ln and "gguf" in ln:
                self.assertNotIn("$REPORTS", ln)
        self.assertIn('"$ROOT/gguf/s2r/mv2-brain-v0r.gguf"', self.text)
        self.assertRegex(self.text, re.compile(r'j1-s2r\.log" 2> "\$ROOT/private/j1-s2r\.err"'))

    def test_step_order(self):
        # L1b comes after T1's paired measure on L1 (its reference) and before the stage-2 data;
        # S2r comes after PS1.
        t = self.text
        self.assertLess(t.index("# 4d."), t.index("# 4e."))
        self.assertLess(t.index("# 4e."), t.index("# 5."))
        self.assertLess(t.index("# 9."), t.index("# 10."))


if __name__ == "__main__":
    unittest.main()
