from pathlib import Path
import unittest

import torch
import yaml

from models.lstm_lm import LSTMLM


class TestLSTMLM(unittest.TestCase):
    def test_parameter_counts_gpt_l_scale(self):
        model = LSTMLM(vocab_size=16384, n_embd=640, n_layer=2, dropout=0.3, block_size=256)
        n_params = sum(p.numel() for p in model.parameters())
        n_params_non_embedding = sum(
            p.numel() for name, p in model.named_parameters() if not name.startswith("embedding.")
        )

        self.assertEqual(n_params, 17_049_600)
        self.assertEqual(n_params_non_embedding, 6_563_840)

    def test_forward_output_shape(self):
        model = LSTMLM(vocab_size=16384, n_embd=640, n_layer=2, dropout=0.3, block_size=256)
        model.eval()
        idx = torch.randint(0, 16384, (2, 16), dtype=torch.long)
        with torch.no_grad():
            logits = model(idx)
        self.assertEqual(tuple(logits.shape), (2, 16, 16384))

    def test_weight_tying_shared_memory(self):
        model = LSTMLM(vocab_size=100, n_embd=32, n_layer=2, dropout=0.3, block_size=32)
        self.assertIs(model.embedding.weight, model.lm_head.weight)
        self.assertEqual(model.embedding.weight.data_ptr(), model.lm_head.weight.data_ptr())

    def test_causality_future_token_does_not_affect_past(self):
        torch.manual_seed(0)
        model = LSTMLM(vocab_size=100, n_embd=32, n_layer=2, dropout=0.3, block_size=32)
        model.eval()

        x1 = torch.randint(0, 100, (2, 16), dtype=torch.long)
        x2 = x1.clone()
        t = 7
        x2[:, t + 1] = (x2[:, t + 1] + 1) % 100

        with torch.no_grad():
            logits1 = model(x1)
            logits2 = model(x2)

        self.assertTrue(torch.allclose(logits1[:, : t + 1, :], logits2[:, : t + 1, :], atol=1e-6, rtol=1e-6))

    def test_eval_mode_reproducible(self):
        torch.manual_seed(1)
        model = LSTMLM(vocab_size=100, n_embd=32, n_layer=2, dropout=0.3, block_size=32)
        model.eval()
        idx = torch.randint(0, 100, (2, 16), dtype=torch.long)

        with torch.no_grad():
            out1 = model(idx)
            out2 = model(idx)

        self.assertTrue(torch.allclose(out1, out2))

    def test_build_from_lstm_yaml_config(self):
        cfg_path = Path("configs/lstm.yaml")
        with open(cfg_path, "r", encoding="utf-8") as stream:
            cfg = yaml.safe_load(stream)

        model_cfg = dict(cfg["model"])
        model_type = model_cfg.pop("type")
        self.assertEqual(model_type, "lstm")

        model = LSTMLM(vocab_size=16384, **model_cfg)
        n_params = sum(p.numel() for p in model.parameters())
        n_params_non_embedding = sum(
            p.numel() for name, p in model.named_parameters() if not name.startswith("embedding.")
        )

        self.assertEqual(n_params, 17_049_600)
        self.assertEqual(n_params_non_embedding, 6_563_840)


if __name__ == "__main__":
    unittest.main()
