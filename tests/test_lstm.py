import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from evaluate import evaluate_model, load_checkpoint
from models.lstm_lm import LSTMLM


class TestLSTMLM(unittest.TestCase):
    def test_train_uses_lstm_config_and_saves_loadable_checkpoint(self):
        config = yaml.safe_load(Path("configs/lstm.yaml").read_text(encoding="utf-8"))
        config["model"].update(block_size=4, n_embd=8, n_layer=1)
        config["training"].update(batch_size=1, accumulation_steps=1, warmup_steps=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            tokenizer_path = root / "tokenizer.json"
            Tokenizer(WordLevel({"a": 0, "b": 1})).save(str(tokenizer_path))
            tokens_path = root / "tokens.bin"
            np.array([0, 1, 0, 1, 0, 1], dtype=np.uint16).tofile(tokens_path)
            config["data"] = {
                "tokenizer": str(tokenizer_path),
                "train": str(tokens_path),
                "validation": str(tokens_path),
            }
            run_dir = root / "run"
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-B", "train.py", "--config", str(config_path),
                 "--run-dir", str(run_dir), "--device", "cpu", "--stop-after", "1"],
                capture_output=True, encoding="utf-8",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            model, meta = load_checkpoint(run_dir / "last.pt", device="cpu")

        self.assertIsInstance(model, LSTMLM)
        self.assertEqual(meta["step"], 1)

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

    def test_checkpoint_roundtrip_and_evaluate_model(self):
        torch.manual_seed(7)
        vocab_size = 100
        model_cfg = {
            "type": "lstm",
            "n_embd": 32,
            "n_layer": 2,
            "dropout": 0.3,
            "block_size": 32,
        }
        orig_cfg = dict(model_cfg)
        orig_cfg.pop("type")
        orig_model = LSTMLM(vocab_size=vocab_size, **orig_cfg)
        orig_model.eval()

        x = torch.randint(0, vocab_size, (2, 16), dtype=torch.long)
        with torch.no_grad():
            orig_logits = orig_model(x)

        payload = {
            "model_state": orig_model.state_dict(),
            "config": {"model": model_cfg},
            "vocab_size": vocab_size,
            "step": 100,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "lstm_tiny.pt"
            torch.save(payload, ckpt_path)
            loaded_model, meta = load_checkpoint(ckpt_path, device="cpu")

        self.assertFalse(loaded_model.training)
        with torch.no_grad():
            loaded_logits = loaded_model(x)
        self.assertTrue(torch.allclose(orig_logits, loaded_logits))
        self.assertEqual(meta["step"], 100)
        self.assertEqual(meta["vocab_size"], vocab_size)
        self.assertLess(meta["n_params_non_embedding"], meta["n_params"])

        tokens = np.arange(1000, dtype=np.int64) % vocab_size
        total_nll, n_tokens = evaluate_model(
            model=loaded_model,
            tokens=tokens,
            block_size=32,
            device="cpu",
            batch_size=4,
            use_amp=False,
        )
        self.assertEqual(n_tokens, 999)
        self.assertTrue(math.isfinite(total_nll))
        self.assertGreater(total_nll, 0.0)


if __name__ == "__main__":
    unittest.main()
