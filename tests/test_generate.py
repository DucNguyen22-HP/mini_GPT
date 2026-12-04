import unittest

import torch
from torch.nn import functional as F

from generate import apply_temperature, sample_next_token, top_k_filter, top_p_filter


class TestLogitsFilters(unittest.TestCase):
    def test_apply_temperature_sharpens_and_preserves_input(self):
        logits = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
        orig = logits.clone()
        scaled = apply_temperature(logits, 0.5)

        self.assertTrue(torch.equal(logits, orig))
        probs_orig = F.softmax(logits, dim=-1)
        probs_scaled = F.softmax(scaled, dim=-1)
        self.assertGreater(probs_scaled.max().item(), probs_orig.max().item())

        with self.assertRaises(ValueError):
            apply_temperature(logits, 0.0)

    def test_top_k_filter_1d_and_2d(self):
        logits_1d = torch.tensor([1.0, 5.0, 2.0, 4.0, 3.0])
        orig_1d = logits_1d.clone()
        out_1d = top_k_filter(logits_1d, k=2)

        self.assertTrue(torch.equal(logits_1d, orig_1d))
        finite_1d = torch.isfinite(out_1d)
        self.assertEqual(int(finite_1d.sum().item()), 2)
        self.assertTrue(torch.equal(finite_1d, torch.tensor([False, True, False, True, False])))

        logits_2d = torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 1.0, 3.0, 2.0]])
        out_2d = top_k_filter(logits_2d, k=2)
        self.assertTrue(torch.equal(torch.isfinite(out_2d).sum(dim=-1), torch.tensor([2, 2])))

    def test_top_p_filter_hand_distribution_and_edge_cases(self):
        probs = torch.tensor([0.5, 0.3, 0.1, 0.05, 0.05], dtype=torch.float32)
        logits = torch.log(probs)
        orig = logits.clone()

        out_09 = top_p_filter(logits, p=0.9)
        self.assertTrue(torch.equal(logits, orig))
        kept = torch.isfinite(out_09)
        self.assertEqual(int(kept.sum().item()), 3)
        self.assertTrue(torch.equal(kept, torch.tensor([True, True, True, False, False])))

        out_tiny = top_p_filter(logits, p=1e-6)
        self.assertEqual(int(torch.isfinite(out_tiny).sum().item()), 1)
        self.assertTrue(torch.isfinite(out_tiny[0]).item())

        out_one = top_p_filter(logits, p=1.0)
        self.assertTrue(torch.equal(out_one, logits))


class TestSampleNextToken(unittest.TestCase):
    def test_greedy_and_zero_temperature_deterministic(self):
        logits = torch.tensor([0.1, 2.5, 1.3, 2.4], dtype=torch.float32)
        for _ in range(10):
            self.assertEqual(sample_next_token(logits, greedy=True), 1)
            self.assertEqual(sample_next_token(logits, temperature=0.0), 1)

    def test_same_seed_produces_identical_samples(self):
        logits = torch.randn(50, generator=torch.Generator().manual_seed(99))
        g1 = torch.Generator().manual_seed(1234)
        g2 = torch.Generator().manual_seed(1234)
        seq1 = [sample_next_token(logits, temperature=0.8, top_k=10, top_p=0.9, generator=g1) for _ in range(20)]
        seq2 = [sample_next_token(logits, temperature=0.8, top_k=10, top_p=0.9, generator=g2) for _ in range(20)]
        self.assertEqual(seq1, seq2)

    def test_top_k_5_never_samples_outside_top_5(self):
        logits = torch.arange(50, dtype=torch.float32)
        allowed = {45, 46, 47, 48, 49}
        gen = torch.Generator().manual_seed(7)
        for _ in range(2000):
            tok = sample_next_token(logits, temperature=1.0, top_k=5, generator=gen)
            self.assertIn(tok, allowed)

    def test_uniform_logits_roughly_uniform_distribution(self):
        logits = torch.zeros(5, dtype=torch.float32)
        gen = torch.Generator().manual_seed(42)
        counts = [0] * 5
        n_trials = 2500
        for _ in range(n_trials):
            tok = sample_next_token(logits, temperature=1.0, generator=gen)
            counts[tok] += 1
        for count in counts:
            freq = count / n_trials
            self.assertGreaterEqual(freq, 0.15)
            self.assertLessEqual(freq, 0.25)


if __name__ == "__main__":
    unittest.main()
