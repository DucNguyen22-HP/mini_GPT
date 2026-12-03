import math
import unittest

import numpy as np
import torch
from torch import nn

from evaluate import compute_metrics, evaluate_model, iter_blocks, nll_sum_from_logits


class TestIterBlocks(unittest.TestCase):
    def test_iter_blocks_1000_tokens(self):
        # Use unique values at each position so we can verify both content and non-overlap.
        tokens = np.arange(1000, dtype=np.int64)
        blocks = list(iter_blocks(tokens, block_size=256))

        self.assertEqual(len(blocks), 4)
        self.assertEqual([len(y) for _, y in blocks], [256, 256, 256, 231])
        self.assertEqual([len(x) for x, _ in blocks], [256, 256, 256, 231])

        # (a) Total target tokens == N - 1 == 999
        total_targets = sum(len(y) for _, y in blocks)
        self.assertEqual(total_targets, 999)

        # (b) No overlapping target positions between any two blocks
        seen_positions = set()
        for _, y in blocks:
            y_positions = set(y.tolist())
            self.assertTrue(seen_positions.isdisjoint(y_positions))
            seen_positions.update(y_positions)

        # (c) Concatenating all y blocks equals tokens[1:]
        concat_y = np.concatenate([y for _, y in blocks])
        np.testing.assert_array_equal(concat_y, tokens[1:])


class TestMetricsAndNLL(unittest.TestCase):
    def test_compute_metrics_hand_calculation(self):
        vocab_size = 16384
        n_tokens = 100
        n_bytes = 500
        total_nll_nats = n_tokens * math.log(vocab_size)

        metrics = compute_metrics(total_nll_nats, n_tokens=n_tokens, n_bytes=n_bytes)

        self.assertAlmostEqual(metrics["nll_per_token"], math.log(vocab_size), places=12)
        self.assertAlmostEqual(metrics["ppl"], 16384.0, places=9)
        expected_bpb = n_tokens * math.log2(vocab_size) / n_bytes
        self.assertAlmostEqual(metrics["bpb"], expected_bpb, places=12)

    def test_nll_sum_from_logits_fp32_and_fp16(self):
        vocab_size = 16384
        batch, seq_len = 2, 10
        targets = torch.randint(0, vocab_size, (batch, seq_len), dtype=torch.long)
        expected_total_nll = batch * seq_len * math.log(vocab_size)

        logits_fp32 = torch.zeros((batch, seq_len, vocab_size), dtype=torch.float32)
        logits_fp16 = torch.zeros((batch, seq_len, vocab_size), dtype=torch.float16)

        self.assertAlmostEqual(nll_sum_from_logits(logits_fp32, targets), expected_total_nll, places=4)
        self.assertAlmostEqual(nll_sum_from_logits(logits_fp16, targets), expected_total_nll, places=4)


class DummyUniformModel(nn.Module):
    def __init__(self, vocab_size: int = 16384):
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_len = token_ids.shape
        return torch.zeros((batch, seq_len, self.vocab_size), device=token_ids.device, dtype=torch.float32)


class TestEvaluateModel(unittest.TestCase):
    def test_evaluate_model_dummy_uniform_1000_tokens(self):
        vocab_size = 16384
        tokens = np.arange(1000, dtype=np.int64) % vocab_size
        model = DummyUniformModel(vocab_size=vocab_size)
        model.train()

        total_nll, n_tokens = evaluate_model(
            model=model,
            tokens=tokens,
            block_size=256,
            device="cpu",
            batch_size=2,
            use_amp=False,
        )

        self.assertFalse(model.training)
        self.assertEqual(n_tokens, 999)
        metrics = compute_metrics(total_nll, n_tokens=n_tokens, n_bytes=500)
        self.assertLess(abs(metrics["ppl"] - 16384.0), 1e-3)


if __name__ == "__main__":
    unittest.main()
