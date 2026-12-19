from contextlib import redirect_stdout
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from scripts.scaling.eval_scaling import evaluate_scaling_runs, main as eval_scaling_main, parse_args
from evaluate import PROTOCOL_DESCRIPTION
from models.gpt import GPT


EXPECTED_RESULT_KEYS = {
    "name",
    "split",
    "data_sha256",
    "checkpoint_sha256",
    "checkpoint_step",
    "tokenizer_sha256",
    "vocab_size",
    "context",
    "protocol",
    "precision",
    "device",
    "n_params",
    "n_params_non_embedding",
    "utf8_bytes",
    "target_tokens",
    "total_nll_nats",
    "mean_nll_nats",
    "perplexity",
    "bits_per_byte",
    "eval_seconds",
    "partial",
}


class TestEvalScaling(unittest.TestCase):
    @staticmethod
    def _create_fake_dataset(
        root: Path,
        vocab_size: int = 64,
        n_tokens: int = 120,
        utf8_bytes: int = 400,
    ) -> tuple[Path, str, str]:
        data_dir = root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(12345)
        tokens = rng.integers(0, vocab_size, size=n_tokens, dtype=np.uint16)
        bin_path = data_dir / "test.bin"
        tokens.tofile(bin_path)
        data_sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()

        tok_path = data_dir / "tokenizer.json"
        tok_path.write_text('{"version":"1.0","vocab_size":64}', encoding="utf-8")
        tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()

        manifest = {
            "vocab_size": vocab_size,
            "splits": {
                "test": {
                    "tokens": int(n_tokens),
                    "utf8_bytes": int(utf8_bytes),
                    "sha256": data_sha,
                }
            },
            "tokenizer": {
                "sha256": tok_sha,
            },
        }
        (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return data_dir, data_sha, tok_sha

    @staticmethod
    def _create_tiny_checkpoint(
        run_dir: Path,
        vocab_size: int,
        tokenizer_sha: str,
        step: int = 100,
        seed: int = 42,
    ) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(seed)
        model_cfg = {
            "block_size": 16,
            "n_layer": 1,
            "n_head": 2,
            "n_embd": 16,
            "dropout": 0.0,
        }
        model = GPT(vocab_size=vocab_size, **model_cfg)
        payload = {
            "model_state": model.state_dict(),
            "config": {"model": model_cfg},
            "fingerprints": {"tokenizer": tokenizer_sha},
            "vocab_size": vocab_size,
            "step": step,
            "val_loss": 4.0,
        }
        ckpt_path = run_dir / "best.pt"
        torch.save(payload, ckpt_path)
        return ckpt_path

    def test_parse_args_defaults(self):
        args = parse_args([])
        self.assertEqual(args.runs_dir, "runs/scaling")
        self.assertEqual(args.data_dir, "data/processed")
        self.assertEqual(args.out_dir, "results/scaling")
        self.assertEqual(args.split, "test")
        self.assertEqual(args.device, "auto")
        self.assertEqual(args.batch_size, 32)
        self.assertFalse(args.force)

    def test_evaluate_scaling_end_to_end_skip_missing_and_force(self):
        vocab_size = 64
        n_tokens = 120
        utf8_bytes = 400

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir, data_sha, tok_sha = self._create_fake_dataset(
                root, vocab_size=vocab_size, n_tokens=n_tokens, utf8_bytes=utf8_bytes
            )
            runs_dir = root / "runs" / "scaling"
            out_dir = root / "results" / "scaling"

            self._create_tiny_checkpoint(runs_dir / "xs_seed42", vocab_size, tok_sha, step=50, seed=42)
            # Thư mục thiếu best.pt
            (runs_dir / "xs_seed43").mkdir(parents=True, exist_ok=True)

            buf1 = io.StringIO()
            with redirect_stdout(buf1):
                statuses1 = evaluate_scaling_runs(
                    runs_dir=runs_dir,
                    data_dir=data_dir,
                    out_dir=out_dir,
                    split="test",
                    device="cpu",
                    batch_size=4,
                    force=False,
                )

            self.assertEqual(
                statuses1,
                {"xs_seed42": "evaluated", "xs_seed43": "missing_checkpoint"},
            )
            self.assertIn("chưa có checkpoint", buf1.getvalue())

            out_file = out_dir / "xs_seed42.json"
            self.assertTrue(out_file.exists())
            self.assertFalse((out_dir / "xs_seed43.json").exists())

            result = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(set(result.keys()), EXPECTED_RESULT_KEYS)
            self.assertEqual(result["name"], "xs_seed42")
            self.assertEqual(result["split"], "test")
            self.assertEqual(result["data_sha256"], data_sha)
            self.assertEqual(result["tokenizer_sha256"], tok_sha)
            self.assertEqual(result["checkpoint_step"], 50)
            self.assertEqual(result["vocab_size"], vocab_size)
            self.assertEqual(result["context"], 16)
            self.assertEqual(result["protocol"], PROTOCOL_DESCRIPTION)
            self.assertEqual(result["precision"], "fp32")
            self.assertEqual(result["device"], "cpu")
            self.assertEqual(result["utf8_bytes"], utf8_bytes)
            self.assertEqual(result["target_tokens"], n_tokens - 1)
            self.assertFalse(result["partial"])
            self.assertAlmostEqual(
                result["perplexity"],
                math.exp(result["mean_nll_nats"]),
                places=9,
            )
            self.assertAlmostEqual(
                result["bits_per_byte"],
                result["total_nll_nats"] / (math.log(2.0) * utf8_bytes),
                places=12,
            )

            # Lần 2 không có --force -> bỏ qua file đã tồn tại
            sentinel = {"sentinel": True}
            out_file.write_text(json.dumps(sentinel), encoding="utf-8")
            statuses2 = evaluate_scaling_runs(
                runs_dir=runs_dir,
                data_dir=data_dir,
                out_dir=out_dir,
                split="test",
                device="cpu",
                batch_size=4,
                force=False,
            )
            self.assertEqual(statuses2["xs_seed42"], "skipped_existing")
            self.assertEqual(json.loads(out_file.read_text(encoding="utf-8")), sentinel)

            # Lần 3 có --force -> ghi đè lại file kết quả
            rc = eval_scaling_main(
                [
                    "--runs-dir",
                    str(runs_dir),
                    "--data-dir",
                    str(data_dir),
                    "--out-dir",
                    str(out_dir),
                    "--split",
                    "test",
                    "--device",
                    "cpu",
                    "--batch-size",
                    "4",
                    "--force",
                ]
            )
            self.assertEqual(rc, 0)
            overwritten = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(set(overwritten.keys()), EXPECTED_RESULT_KEYS)
            self.assertEqual(overwritten["name"], "xs_seed42")
            self.assertAlmostEqual(overwritten["total_nll_nats"], result["total_nll_nats"], places=6)

    def test_tokenizer_fingerprint_mismatch_raises(self):
        vocab_size = 64
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            data_dir, _, _ = self._create_fake_dataset(root, vocab_size=vocab_size)
            runs_dir = root / "runs" / "scaling"
            out_dir = root / "results" / "scaling"

            self._create_tiny_checkpoint(runs_dir / "xs_seed42", vocab_size, tokenizer_sha="0" * 64)

            with self.assertRaisesRegex(ValueError, "SHA-256 tokenizer"):
                evaluate_scaling_runs(
                    runs_dir=runs_dir,
                    data_dir=data_dir,
                    out_dir=out_dir,
                    split="test",
                    device="cpu",
                    batch_size=4,
                )

    def test_missing_runs_dir_prints_notice_and_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            buf = io.StringIO()
            with redirect_stdout(buf):
                statuses = evaluate_scaling_runs(
                    runs_dir=root / "nonexistent",
                    data_dir=root / "nonexistent_data",
                    out_dir=root / "out",
                    device="cpu",
                )
            self.assertEqual(statuses, {})
            self.assertIn("chưa có checkpoint", buf.getvalue().lower())


if __name__ == "__main__":
    unittest.main()
