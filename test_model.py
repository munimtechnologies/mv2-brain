# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
import importlib.util
import unittest

HAVE_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class ModelTests(unittest.TestCase):
    def setUp(self):
        import torch
        from brain.model import BrainConfig
        torch.manual_seed(0)
        self.torch = torch
        self.cfg = BrainConfig(vocab_size=97, d_model=32, n_layer=2, n_head=4, n_loop=1, ctx=24)

    def test_param_count_matches_formula(self):
        from brain.model import Brain, BrainConfig, expected_params
        for loop in (1, 3):
            for tie in (True, False):
                c = BrainConfig(vocab_size=97, d_model=32, n_layer=2, n_head=4, n_loop=loop, ctx=24,
                                tie_embeddings=tie)
                self.assertEqual(Brain(c).num_params(), expected_params(c))

    def test_base_config_size(self):
        import json
        from pathlib import Path
        from brain.model import BrainConfig, expected_params
        root = Path(__file__).resolve().parent
        base = BrainConfig.from_dict(json.loads((root / "configs" / "base-100m.json").read_text())["model"])
        self.assertTrue(90e6 < expected_params(base) < 110e6)
        flat6 = BrainConfig.from_dict(json.loads((root / "configs" / "e1-flat6.json").read_text())["model"])
        loop = BrainConfig.from_dict(json.loads((root / "configs" / "e1-loop2x3.json").read_text())["model"])
        flat2 = BrainConfig.from_dict(json.loads((root / "configs" / "e1-flat2.json").read_text())["model"])
        self.assertEqual(expected_params(loop), expected_params(flat2))
        self.assertEqual(flat6.n_layer * flat6.n_loop, loop.n_layer * loop.n_loop)

    def test_forward_shapes_and_loss(self):
        from brain.model import Brain
        m = Brain(self.cfg)
        x = self.torch.randint(0, 97, (3, 20))
        logits, loss = m(x, x)
        self.assertEqual(tuple(logits.shape), (3, 20, 97))
        self.assertTrue(abs(float(loss) - 4.575) < 1.0)  # about ln(97) at init

    def test_causal(self):
        from brain.model import Brain
        m = Brain(self.cfg).eval()
        x = self.torch.randint(0, 97, (1, 16))
        y = x.clone()
        y[0, 10:] = (y[0, 10:] + 1) % 97
        with self.torch.no_grad():
            a, _ = m(x)
            b, _ = m(y)
        self.assertTrue(self.torch.allclose(a[0, :10], b[0, :10], atol=1e-5))
        self.assertFalse(self.torch.allclose(a[0, 10:], b[0, 10:], atol=1e-5))

    def test_loop_reuses_weights(self):
        from brain.model import Brain, BrainConfig
        c1 = self.cfg
        c3 = BrainConfig(**{**c1.to_dict(), "n_loop": 3})
        m1, m3 = Brain(c1), Brain(c3)
        self.assertEqual(m1.num_params(), m3.num_params())
        m3.load_state_dict(m1.state_dict())
        x = self.torch.randint(0, 97, (2, 12))
        with self.torch.no_grad():
            self.assertFalse(self.torch.allclose(m1(x)[0], m3(x)[0]))

    def test_rejects_long_input(self):
        from brain.model import Brain
        m = Brain(self.cfg)
        with self.assertRaises(ValueError):
            m(self.torch.zeros(1, 25, dtype=self.torch.long))

    def test_learns_a_pattern(self):
        from brain.model import Brain
        m = Brain(self.cfg)
        opt = self.torch.optim.AdamW(m.parameters(), lr=1e-2)
        seq = self.torch.tensor([[i % 7 + 3 for i in range(25)]] * 4)
        x, y = seq[:, :-1], seq[:, 1:]
        first = None
        for _ in range(100):
            _, loss = m(x, y)
            first = float(loss) if first is None else first
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertLess(float(loss), 0.5 * first)

    def test_generate(self):
        from brain.model import Brain
        m = Brain(self.cfg)
        out = m.generate(self.torch.zeros(1, 1, dtype=self.torch.long), 30, top_k=5)
        self.assertEqual(out.shape[0], 1)
        self.assertEqual(out.shape[1], 31)

    def test_export_unrolls_loops(self):
        from brain.export_hf import hf_config, hf_state_dict
        from brain.model import Brain, BrainConfig
        c = BrainConfig(**{**self.cfg.to_dict(), "n_loop": 2})
        m = Brain(c)
        sd = hf_state_dict(m)
        conf = hf_config(c)
        self.assertEqual(conf["num_hidden_layers"], 4)
        self.assertIn("model.layers.3.mlp.down_proj.weight", sd)
        self.assertTrue(self.torch.equal(sd["model.layers.0.self_attn.q_proj.weight"],
                                         sd["model.layers.2.self_attn.q_proj.weight"]))
        per_layer = 9  # q k v o, gate up down, two norms
        self.assertEqual(len(sd), 3 + per_layer * 4)

    @unittest.skipUnless(importlib.util.find_spec("transformers") is not None, "transformers not installed")
    def test_export_matches_llama(self):
        from brain.export_hf import hf_config, hf_state_dict
        from brain.model import Brain, BrainConfig
        from transformers import LlamaConfig, LlamaForCausalLM
        c = BrainConfig(**{**self.cfg.to_dict(), "n_loop": 2})
        m = Brain(c).eval()
        conf = {k: v for k, v in hf_config(c).items() if k not in ("architectures", "model_type", "torch_dtype")}
        ref = LlamaForCausalLM(LlamaConfig(**conf)).eval()
        missing, unexpected = ref.load_state_dict(hf_state_dict(m), strict=False)
        self.assertEqual([k for k in missing if "rotary" not in k], [])
        x = self.torch.randint(0, 97, (2, 16))
        with self.torch.no_grad():
            ours = m(x)[0]
            theirs = ref(input_ids=x).logits
        self.assertTrue(self.torch.allclose(ours, theirs, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
