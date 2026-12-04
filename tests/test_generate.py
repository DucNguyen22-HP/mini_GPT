import unittest

import torch
from torch.nn import functional as F

from generate import apply_temperature, top_k_filter, top_p_filter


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


if __name__ == "__main__":
    unittest.main()
