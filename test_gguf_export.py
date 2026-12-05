# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch

from brain import gguf_export
from brain import model as M

HAVE_TOKENIZERS = importlib.util.find_spec("tokenizers") is not None
HAVE_GGUF = importlib.util.find_spec("gguf") is not None


def rope_adjacent_pairs(x: torch.Tensor, theta: float) -> torch.Tensor:
    """llama.cpp's llama rotary (adjacent pairs) for x of shape (t, head_dim)."""
    t, hd = x.shape
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    ang = torch.arange(t, dtype=torch.float32)[:, None] * inv[None, :]
    c, s = ang.cos(), ang.sin()
    x0, x1 = x[:, 0::2], x[:, 1::2]
    out = torch.empty_like(x)
    out[:, 0::2] = x0 * c - x1 * s
    out[:, 1::2] = x0 * s + x1 * c
    return out


class PermuteTests(unittest.TestCase):
    def test_permuted_weights_give_the_same_attention(self):
        torch.manual_seed(0)
        d, nh, t, theta = 32, 4, 7, 10000.0
        hd = d // nh
        wq, wk, x = torch.randn(d, d), torch.randn(d, d), torch.randn(t, d)
        cos, sin = M.rope_tables(t, hd, theta, "cpu", torch.float32)

        def brain_side(w):
            q = (x @ w.T).view(t, nh, hd)
            return torch.stack([M.apply_rope(q[:, h], cos, sin) for h in range(nh)], 1)

        def gguf_side(w):
            q = (x @ gguf_export.permute_qk(w, nh).T).view(t, nh, hd)
            return torch.stack([rope_adjacent_pairs(q[:, h], theta) for h in range(nh)], 1)

        qb, kb, qg, kg = brain_side(wq), brain_side(wk), gguf_side(wq), gguf_side(wk)
        # Same vectors, rows reordered: adjacent pair (2i, 2i+1) = halves (i, i + hd/2).
        expect = qb.view(t, nh, 2, hd // 2).transpose(2, 3).reshape(t, nh, hd)
        self.assertTrue(torch.allclose(qg, expect, atol=1e-5))
        # Hence identical attention scores.
        sb = torch.einsum("thd,shd->hts", qb, kb)
        sg = torch.einsum("thd,shd->hts", qg, kg)
        self.assertTrue(torch.allclose(sb, sg, atol=1e-4))

    def test_tensor_names_and_unrolling(self):
        cfg = M.BrainConfig(vocab_size=64, d_model=32, n_layer=2, n_head=4, n_loop=2, ctx=16)
        brain = M.Brain(cfg)
        ts = gguf_export.gguf_tensors(brain)
        self.assertEqual(len(ts), 3 + 9 * cfg.n_layer * cfg.n_loop)
        # Block 3 = loop 1 of layer 1: same weights as layer 1, q permuted, v not.
        self.assertTrue(torch.equal(ts["blk.3.attn_v.weight"], brain.layers[1].self_attn.v_proj.weight.detach()))
        self.assertTrue(torch.equal(ts["blk.3.attn_q.weight"],
                                    gguf_export.permute_qk(brain.layers[1].self_attn.q_proj.weight.detach(), 4)))
        self.assertTrue(torch.equal(ts["output.weight"], ts["token_embd.weight"]))  # tied


@unittest.skipUnless(HAVE_TOKENIZERS, "tokenizers not installed")
class VocabTests(unittest.TestCase):
    def test_vocab_padding_and_types(self):
        from brain import prep
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            p = Path(d) / "tokenizer.json"
            tok = prep.train_tokenizer(iter(["the cat sat on the mat", "a dog ran"] * 40), 290, p)
            n = tok.get_vocab_size()
            tokens, types, merges = gguf_export.vocab_from_tokenizer(p, 320)
            self.assertEqual(len(tokens), 320)
            self.assertEqual(tokens[:8], prep.SPECIALS)
            self.assertEqual(types[:8], [gguf_export.TOKEN_CONTROL] * 8)
            self.assertEqual(types[n - 1], gguf_export.TOKEN_NORMAL)
            self.assertEqual(set(types[n:]), {gguf_export.TOKEN_UNUSED})
            self.assertTrue(merges and all(isinstance(m, str) and m.count(" ") == 1 for m in merges))
            with self.assertRaises(SystemExit):
                gguf_export.vocab_from_tokenizer(p, n - 1)


@unittest.skipUnless(HAVE_TOKENIZERS and HAVE_GGUF, "tokenizers or gguf not installed")
class ExportTests(unittest.TestCase):
    def test_export_reads_back(self):
        import gguf
        from brain import prep
        with tempfile.TemporaryDirectory(prefix="mv2-brain-test-", ignore_cleanup_errors=True) as d:
            d = Path(d)
            prep.train_tokenizer(iter(["the cat sat on the mat", "a dog ran"] * 40), 290, d / "tokenizer.json")
            cfg = M.BrainConfig(vocab_size=320, d_model=32, n_layer=2, n_head=4, n_loop=2, ctx=64)
            brain = M.Brain(cfg)
            torch.save({"config": cfg.to_dict(), "model": brain.state_dict(), "step": 0, "tokens": 0}, d / "b.pt")
            res = gguf_export.export(d / "b.pt", d / "tokenizer.json", d / "out" / "x.gguf")
            self.assertEqual(res["blocks"], 4)
            r = gguf.GGUFReader(str(d / "out" / "x.gguf"))
            self.assertEqual(len(r.tensors), 3 + 9 * 4)
            f = r.get_field("llama.block_count")
            self.assertEqual(int(f.parts[f.data[0]][0]), 4)
            self.assertEqual(len(r.get_field("tokenizer.ggml.tokens").data), 320)
            del r, f  # release the memory map before the folder is removed (Windows)
            mf = (d / "out" / "Modelfile").read_text(encoding="utf-8")
            self.assertIn("FROM ./x.gguf", mf)
            self.assertIn("PARAMETER stop <|result|>", mf)
            self.assertIn('{{- if eq .Role "user" }}<|user|>{{ .Content }}', mf)


if __name__ == "__main__":
    unittest.main()
