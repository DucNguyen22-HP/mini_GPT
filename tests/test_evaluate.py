import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from evaluate import (
    build_model,
    compute_metrics,
    evaluate_model,
    iter_blocks,
    load_checkpoint,
    nll_sum_from_logits,
)
from models.gpt import GPT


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


class TestCheckpointAndBuildModel(unittest.TestCase):
    def test_build_model_unsupported_type_raises_and_preserves_cfg(self):
        cfg = {"type": "lstm", "block_size": 32, "n_layer": 2, "n_head": 4, "n_embd": 32}
        with self.assertRaisesRegex(ValueError, "chưa hỗ trợ"):
            build_model(cfg, vocab_size=100)
        self.assertEqual(cfg["type"], "lstm")

    def test_load_checkpoint_roundtrip_logits_and_meta(self):
        torch.manual_seed(42)
        vocab_size = 100
        model_cfg = {
            "block_size": 32,
            "n_layer": 2,
            "n_head": 4,
            "n_embd": 32,
            "dropout": 0.1,
        }
        orig_model = GPT(vocab_size=vocab_size, **model_cfg)
        orig_model.eval()

        x = torch.randint(0, vocab_size, (2, 16), dtype=torch.long)
        with torch.no_grad():
            orig_logits = orig_model(x)

        payload = {
            "model_state": orig_model.state_dict(),
            "config": {"model": model_cfg},
            "fingerprints": {"train": "0" * 64},
            "vocab_size": vocab_size,
            "step": 2500,
            "val_loss": 4.5,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "tiny.pt"
            torch.save(payload, ckpt_path)

            loaded_model, meta = load_checkpoint(ckpt_path, device="cpu")

        self.assertFalse(loaded_model.training)
        with torch.no_grad():
            loaded_logits = loaded_model(x)
        self.assertTrue(torch.allclose(orig_logits, loaded_logits))

        expected_total = sum(p.numel() for p in orig_model.parameters())
        expected_non_emb = sum(
            p.numel() for name, p in orig_model.named_parameters() if not name.startswith("embedding.")
        )
        self.assertEqual(meta["step"], 2500)
        self.assertEqual(meta["vocab_size"], vocab_size)
        self.assertEqual(len(meta["sha256"]), 64)
        self.assertEqual(meta["n_params"], expected_total)
        self.assertEqual(meta["n_params_non_embedding"], expected_non_emb)
        self.assertLess(meta["n_params_non_embedding"], meta["n_params"])


if __name__ == "__main__":
    unittest.main()
