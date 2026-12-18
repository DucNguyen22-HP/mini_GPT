"""Unit tests cho bộ thí nghiệm thống nhất GPT-Deep-27M (11 GPU configs, Bigram CPU parity, stratified subsets, priority order, analysis)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.ngram import NGramLM
from tokenizers import Tokenizer
import sft_train
from scripts.data.prepare_corpus_multidomain import parse_args as parse_prep_args
from scripts.scaling.analyze_deep_27m_suite import run_analysis
from scripts.scaling.run_bigram_multidomain import (
    count_bigrams,
    eval_bigram_nll,
    run_bigram_suite,
)
from scripts.scaling.run_deep_27m_suite import (
    SUITE_EXPERIMENTS,
    build_execution_plan,
    build_multidomain_subsets,
    determine_run_action,
    parse_args as parse_suite_args,
)


class TestDeep27MConfigs(unittest.TestCase):
    def test_all_11_configs_exist_and_match_spec(self) -> None:
        cfg_dir = REPO_ROOT / "configs" / "deep_27m_suite"
        expected = {
            "baseline_lstm.yaml": ("lstm", 2, None, 640, 0.3, None, True, "data/processed_multidomain/train.bin", 0.001, 0.0001),
            "scale_xs.yaml": ("gpt", 2, 4, 128, 0.0, "rope", True, "data/processed_multidomain/train.bin", 0.0006, 6.0e-05),
            "scale_s.yaml": ("gpt", 4, 6, 192, 0.0, "rope", True, "data/processed_multidomain/train.bin", 0.0006, 6.0e-05),
            "scale_m.yaml": ("gpt", 6, 8, 256, 0.0, "rope", True, "data/processed_multidomain/train.bin", 0.0006, 6.0e-05),
            "scale_l.yaml": ("gpt", 6, 6, 384, 0.0, "rope", True, "data/processed_multidomain/train.bin", 0.0006, 6.0e-05),
            "scale_27m.yaml": ("gpt", 12, 6, 384, 0.0, "rope", True, "data/processed_multidomain/train.bin", 0.0006, 6.0e-05),
            "data_10.yaml": ("gpt", 12, 6, 384, 0.0, "rope", True, "data/processed_multidomain/subsets/train_10.bin", 0.0006, 6.0e-05),
            "data_30.yaml": ("gpt", 12, 6, 384, 0.0, "rope", True, "data/processed_multidomain/subsets/train_30.bin", 0.0006, 6.0e-05),
            "abl_learned_pos.yaml": ("gpt", 12, 6, 384, 0.0, "learned", True, "data/processed_multidomain/train.bin", 0.0006, 6.0e-05),
            "abl_dropout_01.yaml": ("gpt", 12, 6, 384, 0.1, "rope", True, "data/processed_multidomain/train.bin", 0.0006, 6.0e-05),
            "abl_wide_6x512.yaml": ("gpt", 6, 8, 512, 0.0, "rope", True, "data/processed_multidomain/train.bin", 0.0006, 6.0e-05),
        }
        actual_files = {p.name for p in cfg_dir.glob("*.yaml")}
        self.assertEqual(actual_files, set(expected.keys()))

        for fname, (mtype, nl, nh, ne, drop, pos, bound, train_path, lr, min_lr) in expected.items():
            cfg = yaml.safe_load((cfg_dir / fname).read_text(encoding="utf-8"))
            m = cfg["model"]
            d = cfg["data"]
            t = cfg["training"]
            self.assertEqual(m.get("type", "gpt"), mtype, fname)
            self.assertEqual(m["block_size"], 512, fname)
            self.assertEqual((m["n_layer"], m["n_embd"]), (nl, ne), fname)
            self.assertEqual(m["dropout"], drop, fname)
            if mtype == "gpt":
                self.assertEqual(m["n_head"], nh, fname)
                self.assertEqual(m["position_encoding"], pos, fname)
                self.assertEqual(ne % nh, 0, fname)
                if pos == "rope":
                    self.assertEqual((ne // nh) % 2, 0, fname)
            self.assertEqual(d["train"], train_path, fname)
            self.assertEqual(d["tokenizer"], "data/processed_multidomain/tokenizer.json", fname)
            self.assertEqual(d["validation"], "data/processed_multidomain/val.bin", fname)
            self.assertEqual(t["seed"], 42, fname)
            self.assertEqual(t["respect_boundaries"], bound, fname)
            self.assertEqual(t["max_steps"], 5000, fname)
            self.assertEqual(t["warmup_steps"], 500, fname)
            self.assertEqual(t["batch_size"], 4, fname)
            self.assertEqual(t["accumulation_steps"], 16, fname)
            self.assertEqual(t["batch_size"] * t["accumulation_steps"] * m["block_size"], 32768, fname)
            self.assertEqual(t["learning_rate"], lr, fname)
            self.assertEqual(t["min_learning_rate"], min_lr, fname)


class TestPrepareTokenizerFlag(unittest.TestCase):
    def test_parse_args_accepts_tokenizer_path(self) -> None:
        args = parse_prep_args(["--tokenizer-path", "runs/gpt_deep_27m/tokenizer.json"])
        self.assertEqual(args.tokenizer_path, Path("runs/gpt_deep_27m/tokenizer.json"))


class TestBigramParity(unittest.TestCase):
    def test_vectorized_bigram_matches_ngram_lm_exactly(self) -> None:
        rng = np.random.default_rng(123)
        vocab_size = 64
        train_tokens = rng.integers(0, vocab_size, size=2500, dtype=np.uint16)
        test_tokens = rng.integers(0, vocab_size, size=1100, dtype=np.uint16)

        counts, context_totals = count_bigrams(train_tokens, vocab_size=vocab_size, chunk_size=400)
        for k in (0.1, 0.01, 0.001):
            lm = NGramLM(n=2, k=k, vocab_size=vocab_size)
            lm.train(train_tokens.tolist())
            ref_ppl, ref_nll, ref_m = lm.evaluate_perplexity(test_tokens.tolist(), block_size=512)
            mean_nll, total_nll, ppl, m = eval_bigram_nll(
                test_tokens, counts, context_totals, vocab_size=vocab_size, k=k, chunk_size=300
            )
            self.assertEqual(m, ref_m)
            self.assertAlmostEqual(total_nll, ref_nll, places=7)
            self.assertAlmostEqual(ppl, ref_ppl, places=7)
            self.assertAlmostEqual(mean_nll, ref_nll / ref_m, places=9)

    def test_run_bigram_suite_writes_wiki_and_mixed_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            results_dir = root / "results"
            data_dir.mkdir(parents=True)

            rng = np.random.default_rng(7)
            vocab_size = 32
            for split, length in (("train", 1200), ("val", 300), ("test_wiki", 250), ("test", 260)):
                rng.integers(0, vocab_size, size=length, dtype=np.uint16).tofile(data_dir / f"{split}.bin")

            manifest = {
                "vocab_size": vocab_size,
                "splits": {
                    "test_wiki": {"utf8_bytes": 950},
                    "test": {"utf8_bytes": 1000},
                },
            }
            (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

            outputs = run_bigram_suite(data_dir, results_dir, block_size=512)
            self.assertIn("test_wiki", outputs)
            self.assertIn("test", outputs)
            self.assertTrue((results_dir / "bigram_test_wiki.json").exists())
            self.assertTrue((results_dir / "bigram_test_mixed.json").exists())
            self.assertIn(outputs["test_wiki"]["best_k"], (0.1, 0.01, 0.001))


class TestSubsetsAndRunner(unittest.TestCase):
    def test_build_multidomain_subsets_stratified_nested_and_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "processed_multidomain"
            data_dir.mkdir(parents=True)

            # 40 tài liệu: 16 Wiki (0) + 24 FineWeb-2 (1) xen kẽ
            docs = [
                np.arange(100 + i * 10, 100 + i * 10 + (5 + (i % 7)), dtype=np.uint16)
                for i in range(40)
            ]
            sources = np.array([0 if i % 5 < 2 else 1 for i in range(40)], dtype=np.uint8)
            offsets = []
            cur = 0
            for d in docs:
                offsets.append(cur)
                cur += len(d)
            np.concatenate(docs).tofile(data_dir / "train.bin")
            np.save(data_dir / "train_offsets.npy", np.array(offsets, dtype=np.uint64))
            np.save(data_dir / "train_sources.npy", sources)

            manifest_path = build_multidomain_subsets(data_dir, fractions=(0.1, 0.3), seed=42)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertTrue(manifest["nested"])
            self.assertTrue(manifest["stratified"])
            self.assertAlmostEqual(manifest["subsets"]["train_10"]["wiki_ratio"], 0.5, delta=0.15)
            self.assertAlmostEqual(manifest["subsets"]["train_30"]["wiki_ratio"], 0.4167, delta=0.05)

            for tag in ("10", "30"):
                sub_bin = np.fromfile(data_dir / "subsets" / f"train_{tag}.bin", dtype=np.uint16)
                sub_off = np.load(data_dir / "subsets" / f"train_{tag}_offsets.npy")
                self.assertEqual(sub_off[0], 0)
                self.assertTrue(np.all(np.diff(sub_off) > 0))
                self.assertTrue(int(sub_off[-1]) < len(sub_bin))

    def test_determine_run_action_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "scale_xs"
            run_dir.mkdir(parents=True)
            self.assertEqual(determine_run_action(run_dir, 5000), "train")

            (run_dir / "last.pt").write_bytes(b"ckpt")
            (run_dir / "metrics.jsonl").write_text(json.dumps({"step": 2500}) + "\n", encoding="utf-8")
            self.assertEqual(determine_run_action(run_dir, 5000), "resume")

            (run_dir / "best.pt").write_bytes(b"best")
            (run_dir / "metrics.jsonl").write_text(json.dumps({"step": 5000}) + "\n", encoding="utf-8")
            self.assertEqual(determine_run_action(run_dir, 5000), "skip")

    def test_execution_plan_priority_order_and_train_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = parse_suite_args(
                [
                    "--dry-run",
                    "--nproc",
                    "2",
                    "--data-dir",
                    str(root / "data"),
                    "--raw-dir",
                    str(root / "raw"),
                    "--configs-dir",
                    str(REPO_ROOT / "configs" / "deep_27m_suite"),
                    "--runs-dir",
                    str(root / "runs"),
                    "--results-dir",
                    str(root / "results"),
                    "--figs-dir",
                    str(root / "figs"),
                ]
            )
            plan = build_execution_plan(args)
            ordered_keys = [(item["stage"], item["name"]) for item in plan if item["stage"] != "eval"]
            expected_prefix = [
                ("prepare", "prepare_corpus"),
                ("subsets", "make_subsets"),
                ("bigram", "bigram_addk"),
                ("anchor", "scale_27m"),
                ("model_scaling", "baseline_lstm"),
                ("model_scaling", "scale_xs"),
                ("model_scaling", "scale_s"),
                ("model_scaling", "scale_m"),
                ("model_scaling", "scale_l"),
                ("data_scaling", "data_10"),
                ("data_scaling", "data_30"),
                ("ablation_core", "abl_learned_pos"),
                ("ablation_core", "abl_dropout_01"),
                ("sft_ablation", "sft_no_replay"),
                ("ablation_xl", "abl_wide_6x512"),
                ("analyze", "analyze_suite"),
            ]
            self.assertEqual(ordered_keys, expected_prefix)

            eval_items = [item for item in plan if item["stage"] == "eval"]
            self.assertEqual(len(eval_items), len(SUITE_EXPERIMENTS) * 2)
            data_10_eval = next(item for item in eval_items if item["name"] == "data_10_test_wiki")
            self.assertIn("--train-file", data_10_eval["cmd"])


class TestAnalyzeDeep27MSuite(unittest.TestCase):
    def _write_eval(self, path: Path, n_params: int, n_non_emb: int, nll: float, bpb: float) -> None:
        payload = {
            "n_params": n_params,
            "n_params_non_embedding": n_non_emb,
            "mean_nll_nats": nll,
            "perplexity": float(np.exp(nll)),
            "bits_per_byte": bpb,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def _write_metrics(self, run_dir: Path, train_loss: float, val_loss: float, steps: int = 5000) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        rows = [
            {"step": 500, "tokens_seen": 16_384_000, "train_loss": train_loss + 0.2, "val_loss": val_loss + 0.2, "elapsed_h": 0.06},
            {
                "step": steps,
                "tokens_seen": steps * 32768,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_ppl": float(np.exp(val_loss)),
                "elapsed_h": 0.62,
            },
        ]
        (run_dir / "metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    def test_analyze_gracefully_handles_empty_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = run_analysis(
                runs_dir=root / "runs",
                results_dir=root / "results",
                figs_dir=root / "figs",
                data_dir=root / "data",
                baseline_run_dir=root / "baseline",
            )
            self.assertIn("token_scaling", summary)
            for stem in ("deep_27m_model_scaling", "deep_27m_data_scaling", "deep_27m_ablation"):
                self.assertTrue((root / "figs" / f"{stem}.pdf").exists())
                self.assertTrue((root / "figs" / f"{stem}.png").exists())

    def test_analyze_synthetic_full_suite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            results_dir = root / "results"
            figs_dir = root / "figs"
            data_dir = root / "data"
            base_dir = root / "baseline"
            results_dir.mkdir(parents=True)
            (data_dir / "subsets").mkdir(parents=True)
            base_dir.mkdir(parents=True)

            (data_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "splits": {
                            "train": {
                                "tokens": 310_000_000,
                                "documents": 1000,
                                "wiki_docs": 420,
                                "fineweb_docs": 580,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            (data_dir / "subsets" / "manifest.json").write_text(
                json.dumps(
                    {
                        "source_tokens": 310_000_000,
                        "source_wiki_ratio": 0.42,
                        "subsets": {
                            "train_10": {"tokens": 31_000_000, "wiki_ratio": 0.42},
                            "train_30": {"tokens": 93_000_000, "wiki_ratio": 0.42},
                        },
                    }
                ),
                encoding="utf-8",
            )

            # Bigram CPU result
            self._write_eval(results_dir / "bigram_test_wiki.json", 0, 0, 5.20, 1.54)
            self._write_eval(results_dir / "bigram_test_mixed.json", 0, 0, 5.25, 1.52)

            synthetic = [
                ("baseline_lstm", 17_050_000, 6_560_000, 4.45, 1.32),
                ("scale_xs", 2_530_000, 430_000, 4.20, 1.25),
                ("scale_s", 4_970_000, 1_820_000, 3.85, 1.14),
                ("scale_m", 9_000_000, 4_800_000, 3.55, 1.05),
                ("scale_l", 17_040_000, 10_650_000, 3.38, 1.00),
                ("scale_27m", 27_590_000, 21_290_000, 3.28, 0.97),
                ("data_10", 27_590_000, 21_290_000, 3.58, 1.06),
                ("data_30", 27_590_000, 21_290_000, 3.36, 1.00),
                ("abl_learned_pos", 27_790_000, 21_490_000, 3.40, 1.01),
                ("abl_dropout_01", 27_590_000, 21_290_000, 3.31, 0.98),
                ("abl_wide_6x512", 27_300_000, 18_910_000, 3.33, 0.99),
            ]
            for name, np_all, np_ne, nll, bpb in synthetic:
                self._write_eval(results_dir / f"{name}_test_wiki.json", np_all, np_ne, nll, bpb)
                self._write_eval(results_dir / f"{name}_test_mixed.json", np_all, np_ne, nll + 0.02, bpb - 0.01)
                self._write_metrics(runs_dir / name, train_loss=nll - 0.15, val_loss=nll + 0.02)

            # Deep-27M 30k + SFT 18% Replay vs 0% Replay
            self._write_eval(base_dir / "test_metrics_wiki.json", 27_590_000, 21_290_000, 3.12, 0.94)
            self._write_eval(base_dir / "test_metrics_mixed.json", 27_590_000, 21_290_000, 3.13, 0.92)
            self._write_metrics(base_dir, train_loss=2.85, val_loss=3.16, steps=30000)
            (base_dir / "metrics_pretrain.jsonl").write_text(
                (base_dir / "metrics.jsonl").read_text(encoding="utf-8"), encoding="utf-8"
            )
            self._write_eval(base_dir / "sft_test_metrics_wiki.json", 27_590_000, 21_290_000, 3.20, 0.96)
            (base_dir / "sft_metrics.jsonl").write_text(
                json.dumps({"epoch": 3, "opt_steps": 1704, "val_ppl": 6.55}) + "\n", encoding="utf-8"
            )

            no_rep_dir = runs_dir / "ablation_sft_no_replay"
            no_rep_dir.mkdir(parents=True)
            self._write_eval(no_rep_dir / "sft_test_metrics_wiki.json", 27_590_000, 21_290_000, 3.65, 1.09)
            (no_rep_dir / "sft_metrics.jsonl").write_text(
                json.dumps({"epoch": 3, "opt_steps": 1444, "val_ppl": 6.10}) + "\n", encoding="utf-8"
            )

            summary = run_analysis(runs_dir, results_dir, figs_dir, data_dir, base_dir)
            self.assertEqual(summary["model_scaling"]["fits_wiki"]["n_points"], 5)
            self.assertEqual(len(summary["data_scaling"]["runs"]), 3)
            self.assertEqual(len(summary["ablation"]["runs"]), 4)
            self.assertEqual(len(summary["token_scaling"]["runs"]), 2)
            self.assertEqual(summary["sft_ablation"]["no_replay_0pct"]["opt_steps"], 1444)
            self.assertTrue((results_dir / "summary.json").exists())
            self.assertTrue((results_dir / "summary.md").exists())
            self.assertTrue((results_dir / "tables.tex").exists())


class TestSftQaExportImport(unittest.TestCase):
    def test_export_and_load_qa_jsonl_preserves_splits_and_order(self) -> None:
        tok_path = REPO_ROOT / "runs" / "gpt_deep_27m" / "tokenizer.json"
        if not tok_path.exists():
            self.skipTest("Thiếu runs/gpt_deep_27m/tokenizer.json")
        tok = Tokenizer.from_file(str(tok_path))
        eos_id = tok.token_to_id("<|endoftext|>")
        records = [
            {
                "instruction": f"Câu hỏi kiểm tra số {i}",
                "output": f"Đây là câu trả lời tiếng Việt hợp lệ cho mẫu thứ {i}.",
                "source": "unit-test",
            }
            for i in range(6)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            qa_path = Path(tmp) / "qa.jsonl"
            digest = sft_train.export_qa_jsonl(records, val_size=2, out_path=qa_path)
            self.assertEqual(len(digest), 64)

            val_qa, train_qa = sft_train.load_qa_jsonl(qa_path, tok, eos_id=eos_id, max_len=512)
            self.assertEqual(len(val_qa), 2)
            self.assertEqual(len(train_qa), 4)

            expected_first_train = sft_train.encode_qa_pair(
                tok, eos_id, 512, records[2]["instruction"], records[2]["output"]
            )
            self.assertEqual(train_qa[0], expected_first_train)


if __name__ == "__main__":
    unittest.main()
