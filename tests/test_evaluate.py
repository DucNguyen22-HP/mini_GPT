from contextlib import redirect_stderr
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from evaluate import (
    build_model,
    build_result_payload,
    compare_with_reference,
    compute_metrics,
    evaluate_model,
    format_comparison_report,
    iter_blocks,
    load_checkpoint,
    load_split,
    main as evaluate_main,
    nll_sum_from_logits,
    verify_checkpoint_fingerprints,
    verify_tokenizer_sha256,
)
from models.gpt import GPT
from scripts.data.verify_data import count_utf8_bytes, is_nfc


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


class _CustomUnsafeObject:
    def __init__(self, value: int):
        self.value = value


class TestCheckpointAndBuildModel(unittest.TestCase):
    def test_build_model_unsupported_type_raises_and_preserves_cfg(self):
        cfg = {"type": "gru", "block_size": 32, "n_layer": 2, "n_head": 4, "n_embd": 32}
        with self.assertRaisesRegex(ValueError, "chưa hỗ trợ"):
            build_model(cfg, vocab_size=100)
        self.assertEqual(cfg["type"], "gru")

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

    def test_load_checkpoint_rejects_unsafe_custom_object(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "unsafe.pt"
            torch.save(_CustomUnsafeObject(123), ckpt_path)
            with self.assertRaisesRegex(ValueError, "weights_only=True"):
                load_checkpoint(ckpt_path, device="cpu")


class TestLoadSplitAndTokenizer(unittest.TestCase):
    @staticmethod
    def _create_temp_dataset(
        tmpdir: str,
        tokens_arr: np.ndarray,
        manifest_tokens: int | None = None,
        manifest_data_sha: str | None = None,
        manifest_tok_sha: str | None = None,
    ) -> tuple[Path, str, str]:
        data_dir = Path(tmpdir)
        bin_path = data_dir / "test.bin"
        tokens_arr.astype(np.uint16).tofile(bin_path)
        actual_data_sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()

        tok_path = data_dir / "tokenizer.json"
        tok_path.write_text('{"version":"1.0"}', encoding="utf-8")
        actual_tok_sha = hashlib.sha256(tok_path.read_bytes()).hexdigest()

        manifest = {
            "splits": {
                "test": {
                    "file": "C:\\old\\windows\\path\\test.bin",
                    "tokens": len(tokens_arr) if manifest_tokens is None else manifest_tokens,
                    "utf8_bytes": 1234,
                    "sha256": actual_data_sha if manifest_data_sha is None else manifest_data_sha,
                }
            },
            "tokenizer": {
                "sha256": actual_tok_sha if manifest_tok_sha is None else manifest_tok_sha,
            },
        }
        (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return data_dir, actual_data_sha, actual_tok_sha

    def test_load_split_and_tokenizer_valid(self):
        arr = np.array([1, 5, 10, 99], dtype=np.uint16)
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir, data_sha, tok_sha = self._create_temp_dataset(tmpdir, arr)
            tokens, info = load_split(data_dir, "test", vocab_size=100)
            checked_tok_sha = verify_tokenizer_sha256(data_dir)

        self.assertEqual(tokens.dtype, np.uint16)
        np.testing.assert_array_equal(tokens, arr)
        self.assertEqual(info["n_tokens"], 4)
        self.assertEqual(info["n_bytes"], 1234)
        self.assertEqual(info["data_sha256"], data_sha)
        self.assertEqual(checked_tok_sha, tok_sha)

    def test_load_split_token_count_mismatch(self):
        arr = np.array([1, 2, 3, 4], dtype=np.uint16)
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir, _, _ = self._create_temp_dataset(tmpdir, arr, manifest_tokens=99)
            with self.assertRaises(ValueError) as ctx:
                load_split(data_dir, "test")
        msg = str(ctx.exception)
        self.assertIn("4", msg)
        self.assertIn("99", msg)

    def test_load_split_sha256_mismatch(self):
        arr = np.array([1, 2, 3, 4], dtype=np.uint16)
        bad_sha = "f" * 64
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir, actual_sha, _ = self._create_temp_dataset(tmpdir, arr, manifest_data_sha=bad_sha)
            with self.assertRaises(ValueError) as ctx:
                load_split(data_dir, "test")
        msg = str(ctx.exception)
        self.assertIn(actual_sha, msg)
        self.assertIn(bad_sha, msg)

    def test_load_split_vocab_size_exceeded(self):
        arr = np.array([1, 2, 150, 4], dtype=np.uint16)
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir, _, _ = self._create_temp_dataset(tmpdir, arr)
            with self.assertRaises(ValueError) as ctx:
                load_split(data_dir, "test", vocab_size=100)
        msg = str(ctx.exception)
        self.assertIn("150", msg)
        self.assertIn("100", msg)

    def test_verify_tokenizer_sha256_mismatch(self):
        arr = np.array([1, 2, 3], dtype=np.uint16)
        bad_sha = "a" * 64
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir, _, actual_tok_sha = self._create_temp_dataset(tmpdir, arr, manifest_tok_sha=bad_sha)
            with self.assertRaises(ValueError) as ctx:
                verify_tokenizer_sha256(data_dir)
        msg = str(ctx.exception)
        self.assertIn(actual_tok_sha, msg)
        self.assertIn(bad_sha, msg)


class TestResultPayloadAndComparison(unittest.TestCase):
    @staticmethod
    def _sample_inputs():
        data_info = {
            "n_tokens": 1001,
            "n_bytes": 4000,
            "data_sha256": "d" * 64,
        }
        ckpt_meta = {
            "step": 2500,
            "vocab_size": 16384,
            "sha256": "c" * 64,
            "n_params": 123456,
            "n_params_non_embedding": 100000,
        }
        return data_info, ckpt_meta

    def test_build_result_payload_full_and_partial(self):
        data_info, ckpt_meta = self._sample_inputs()
        full_payload = build_result_payload(
            name="gpt_l",
            split="test",
            data_info=data_info,
            ckpt_meta=ckpt_meta,
            tokenizer_sha256="t" * 64,
            context=256,
            device_name="cpu",
            target_tokens=1000,
            total_nll_nats=4000.0,
            eval_seconds=12.5,
            partial=False,
        )
        expected_keys = {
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
            "target_tokens",
            "total_nll_nats",
            "mean_nll_nats",
            "perplexity",
            "name",
            "n_params",
            "n_params_non_embedding",
            "utf8_bytes",
            "bits_per_byte",
            "eval_seconds",
            "partial",
        }
        self.assertEqual(set(full_payload.keys()), expected_keys)
        self.assertFalse(full_payload["partial"])
        self.assertAlmostEqual(full_payload["mean_nll_nats"], 4.0, places=12)
        self.assertAlmostEqual(full_payload["perplexity"], math.exp(4.0), places=9)
        self.assertAlmostEqual(full_payload["bits_per_byte"], 4000.0 / (math.log(2.0) * 4000), places=12)

        partial_payload = build_result_payload(
            name="gpt_l",
            split="test",
            data_info=data_info,
            ckpt_meta=ckpt_meta,
            tokenizer_sha256="t" * 64,
            context=256,
            device_name="cpu",
            target_tokens=500,
            total_nll_nats=2000.0,
            eval_seconds=1.2,
            partial=True,
        )
        self.assertTrue(partial_payload["partial"])
        self.assertIsNone(partial_payload["bits_per_byte"])
        self.assertIn('"bits_per_byte": null', json.dumps(partial_payload))

    def test_compare_with_reference_match_and_mismatch(self):
        result = {"total_nll_nats": 5543655.0, "perplexity": 112.382}
        ref_close = {"total_nll_nats": 5543655.88, "perplexity": 112.38237}
        matched, rows = compare_with_reference(result, ref_close)
        self.assertTrue(matched)
        report_ok = format_comparison_report(matched, rows)
        self.assertIn("KHỚP", report_ok)

        ref_far = {"total_nll_nats": 5543655.0, "perplexity": 115.0}
        matched_bad, rows_bad = compare_with_reference(result, ref_far)
        self.assertFalse(matched_bad)
        report_bad = format_comparison_report(matched_bad, rows_bad)
        self.assertIn("LỆCH", report_bad)


class TestVerifyDataHelpers(unittest.TestCase):
    def test_count_utf8_bytes_ascii_and_vietnamese(self):
        self.assertEqual(count_utf8_bytes(""), 0)
        self.assertEqual(count_utf8_bytes("hello"), 5)
        # "Việt" = 'V'(1) + 'i'(1) + 'ệ'(3) + 't'(1) = 6 bytes
        self.assertEqual(count_utf8_bytes("Việt"), 6)
        self.assertEqual(count_utf8_bytes("🚀"), 4)

    def test_is_nfc(self):
        self.assertTrue(is_nfc("Tiếng Việt"))
        nfd = "Tie\u0302\u0301ng Vie\u0323\u0302t"
        self.assertFalse(is_nfc(nfd))


class TestVerifyCheckpointFingerprints(unittest.TestCase):
    def test_fingerprints_match(self):
        tok_sha = "a" * 64
        meta = {"vocab_size": 16384, "fingerprints": {"tokenizer": tok_sha}}
        verify_checkpoint_fingerprints(meta, tokenizer_sha256=tok_sha, vocab_size=16384)

    def test_fingerprints_tokenizer_hash_mismatch(self):
        ckpt_sha = "a" * 64
        data_sha = "b" * 64
        meta = {"vocab_size": 16384, "fingerprints": {"tokenizer": ckpt_sha}}
        with self.assertRaises(ValueError) as ctx:
            verify_checkpoint_fingerprints(meta, tokenizer_sha256=data_sha, vocab_size=16384)
        msg = str(ctx.exception)
        self.assertIn(ckpt_sha, msg)
        self.assertIn(data_sha, msg)

    def test_fingerprints_vocab_size_mismatch(self):
        tok_sha = "a" * 64
        meta = {"vocab_size": 16384, "fingerprints": {"tokenizer": tok_sha}}
        with self.assertRaises(ValueError) as ctx:
            verify_checkpoint_fingerprints(meta, tokenizer_sha256=tok_sha, vocab_size=32000)
        msg = str(ctx.exception)
        self.assertIn("16384", msg)
        self.assertIn("32000", msg)

    def test_fingerprints_missing_raises_or_warns_with_flag(self):
        tok_sha = "a" * 64
        meta = {"vocab_size": 16384, "fingerprints": None}
        with self.assertRaises(ValueError):
            verify_checkpoint_fingerprints(meta, tokenizer_sha256=tok_sha, vocab_size=16384, allow_missing=False)

        buf = io.StringIO()
        with redirect_stderr(buf):
            verify_checkpoint_fingerprints(meta, tokenizer_sha256=tok_sha, vocab_size=16384, allow_missing=True)
        self.assertIn("CẢNH BÁO", buf.getvalue())

    def test_load_checkpoint_returns_none_when_fingerprints_absent(self):
        model_cfg = {"block_size": 32, "n_layer": 2, "n_head": 4, "n_embd": 32}
        model = GPT(vocab_size=100, **model_cfg)
        payload = {
            "model_state": model.state_dict(),
            "config": {"model": model_cfg},
            "vocab_size": 100,
            "step": 10,
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "no_fp.pt"
            torch.save(payload, ckpt_path)
            _, meta = load_checkpoint(ckpt_path, device="cpu")
        self.assertIsNone(meta["fingerprints"])


class TestTrainFileVerification(unittest.TestCase):
    @staticmethod
    def _setup_workspace(tmpdir: str):
        root = Path(tmpdir)
        data_dir = root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        vocab_size = 64

        train_full = np.arange(40, dtype=np.uint16) % vocab_size
        train_a = np.arange(1, 21, dtype=np.uint16) % vocab_size
        train_b = np.arange(10, 35, dtype=np.uint16) % vocab_size
        val_arr = np.arange(5, 25, dtype=np.uint16) % vocab_size
        test_arr = np.arange(2, 32, dtype=np.uint16) % vocab_size

        train_full_path = data_dir / "train.bin"
        val_path = data_dir / "val.bin"
        test_path = data_dir / "test.bin"
        subsets_dir = data_dir / "subsets"
        subsets_dir.mkdir(parents=True, exist_ok=True)
        train_a_path = subsets_dir / "train_a.bin"
        train_b_path = subsets_dir / "train_b.bin"

        train_full.tofile(train_full_path)
        val_arr.tofile(val_path)
        test_arr.tofile(test_path)
        train_a.tofile(train_a_path)
        train_b.tofile(train_b_path)

        tok_path = data_dir / "tokenizer.json"
        tok_path.write_text('{"version":"1.0"}', encoding="utf-8")

        def _sha(p: Path) -> str:
            return hashlib.sha256(p.read_bytes()).hexdigest()

        hashes = {
            "tokenizer": _sha(tok_path),
            "train_full": _sha(train_full_path),
            "train_a": _sha(train_a_path),
            "train_b": _sha(train_b_path),
            "val": _sha(val_path),
            "test": _sha(test_path),
        }

        manifest = {
            "vocab_size": vocab_size,
            "tokenizer": {"sha256": hashes["tokenizer"]},
            "splits": {
                "train": {"tokens": len(train_full), "utf8_bytes": 200, "sha256": hashes["train_full"]},
                "val": {"tokens": len(val_arr), "utf8_bytes": 100, "sha256": hashes["val"]},
                "test": {"tokens": len(test_arr), "utf8_bytes": 150, "sha256": hashes["test"]},
            },
        }
        (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        model_cfg = {"block_size": 16, "n_layer": 1, "n_head": 2, "n_embd": 16, "dropout": 0.0}
        torch.manual_seed(0)
        model = GPT(vocab_size=vocab_size, **model_cfg)

        def _save_ckpt(name: str, train_sha: str, val_sha: str) -> Path:
            ckpt_path = root / name
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {"model": model_cfg},
                    "fingerprints": {
                        "tokenizer": hashes["tokenizer"],
                        "train": train_sha,
                        "validation": val_sha,
                    },
                    "vocab_size": vocab_size,
                    "step": 100,
                    "val_loss": 4.0,
                },
                ckpt_path,
            )
            return ckpt_path

        return {
            "root": root,
            "data_dir": data_dir,
            "train_a_path": train_a_path,
            "train_b_path": train_b_path,
            "train_a_tokens": len(train_a),
            "hashes": hashes,
            "save_ckpt": _save_ckpt,
        }

    def test_subset_checkpoint_passes_with_matching_train_file_and_logs_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = self._setup_workspace(tmpdir)
            ckpt = ws["save_ckpt"]("ckpt_a.pt", ws["hashes"]["train_a"], ws["hashes"]["val"])
            out_json = ws["root"] / "out_a.json"

            rc = evaluate_main(
                [
                    "--checkpoint", str(ckpt),
                    "--data-dir", str(ws["data_dir"]),
                    "--split", "test",
                    "--device", "cpu",
                    "--train-file", str(ws["train_a_path"]),
                    "--out", str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            result = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(result["train_file_sha256"], ws["hashes"]["train_a"])
            self.assertEqual(result["train_tokens"], ws["train_a_tokens"])

    def test_subset_checkpoint_fails_with_wrong_train_file_or_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = self._setup_workspace(tmpdir)
            ckpt = ws["save_ckpt"]("ckpt_a.pt", ws["hashes"]["train_a"], ws["hashes"]["val"])
            out_json = ws["root"] / "out_b.json"

            # Passing a different file B fails clearly with both hashes.
            with self.assertRaises(ValueError) as ctx_b:
                evaluate_main(
                    [
                        "--checkpoint", str(ckpt),
                        "--data-dir", str(ws["data_dir"]),
                        "--split", "test",
                        "--device", "cpu",
                        "--train-file", str(ws["train_b_path"]),
                        "--out", str(out_json),
                    ]
                )
            self.assertIn(ws["hashes"]["train_a"], str(ctx_b.exception))
            self.assertIn(ws["hashes"]["train_b"], str(ctx_b.exception))

            # Omitting --train-file compares against full train.bin and fails.
            with self.assertRaises(ValueError) as ctx_def:
                evaluate_main(
                    [
                        "--checkpoint", str(ckpt),
                        "--data-dir", str(ws["data_dir"]),
                        "--split", "test",
                        "--device", "cpu",
                        "--out", str(out_json),
                    ]
                )
            self.assertIn(ws["hashes"]["train_a"], str(ctx_def.exception))
            self.assertIn(ws["hashes"]["train_full"], str(ctx_def.exception))

    def test_default_train_file_behavior_unchanged_and_validation_still_enforced(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = self._setup_workspace(tmpdir)
            ckpt_full = ws["save_ckpt"]("ckpt_full.pt", ws["hashes"]["train_full"], ws["hashes"]["val"])
            out_json = ws["root"] / "out_full.json"

            rc = evaluate_main(
                [
                    "--checkpoint", str(ckpt_full),
                    "--data-dir", str(ws["data_dir"]),
                    "--split", "test",
                    "--device", "cpu",
                    "--out", str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            result = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertNotIn("train_file_sha256", result)
            self.assertNotIn("train_tokens", result)

            # Even with matching --train-file=A, validation mismatch must still raise.
            ckpt_bad_val = ws["save_ckpt"]("ckpt_bad_val.pt", ws["hashes"]["train_a"], "e" * 64)
            with self.assertRaises(ValueError) as ctx_val:
                evaluate_main(
                    [
                        "--checkpoint", str(ckpt_bad_val),
                        "--data-dir", str(ws["data_dir"]),
                        "--split", "test",
                        "--device", "cpu",
                        "--train-file", str(ws["train_a_path"]),
                        "--out", str(ws["root"] / "out_bad_val.json"),
                    ]
                )
            self.assertIn("validation", str(ctx_val.exception))


if __name__ == "__main__":
    unittest.main()
