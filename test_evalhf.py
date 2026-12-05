# Copyright 2026 Munim, Inc. Licensed under the Apache License, Version 2.0 (Apache-2.0).
import unittest
from types import SimpleNamespace

import torch

from brain import evalhf, evalmp
from brain import model as M


class FakeHF(torch.nn.Module):
    """Stands in for a transformers model: forward(input_ids=...) -> object with .logits."""

    def __init__(self, brain):
        super().__init__()
        self.brain = brain

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.brain(input_ids)[0])


class EvalHFTests(unittest.TestCase):
    def test_wrapper_scores_like_a_brain(self):
        torch.manual_seed(0)
        brain = M.Brain(M.BrainConfig(vocab_size=50, d_model=32, n_layer=1, n_head=4, ctx=16))
        seqs = [[0, 5, 6, 7], [0, 9], [0, 3, 3, 3, 3, 3]]
        direct = evalmp.sequence_logprobs(brain, seqs)
        wrapped = evalmp.sequence_logprobs(evalhf.HFCausal(FakeHF(brain), 16), seqs)
        for a, b in zip(direct, wrapped):
            self.assertAlmostEqual(a, b, places=4)
        acc = evalmp.score_pairs(evalhf.HFCausal(FakeHF(brain), 16), lambda s: [ord(c) % 50 for c in s],
                                 [("ab", "ba"), ("abc", "cba")], 0)
        self.assertIn(acc, (0.0, 0.5, 1.0))

    def test_context_length(self):
        self.assertEqual(evalhf.context_length(SimpleNamespace(n_positions=1024)), 1023)
        self.assertEqual(evalhf.context_length(SimpleNamespace(max_position_embeddings=512)), 511)
        self.assertEqual(evalhf.context_length(SimpleNamespace()), 1023)


if __name__ == "__main__":
    unittest.main()
