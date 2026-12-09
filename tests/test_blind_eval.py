import csv
import json
from pathlib import Path
import tempfile
import unittest

from scripts.evaluation.blind_eval import make_blind_eval, quadratic_weighted_kappa, score_blind_eval


class TestBlindEvalMake(unittest.TestCase):
    @staticmethod
    def _write_dummy_samples(path: Path) -> None:
        records = []
        for model in ("gpt_l", "lstm"):
            for prompt_id in (1, 2, 3):
                for sample_idx in (0, 1):
                    records.append(
                        {
                            "model": model,
                            "setting": "topp0.95",
                            "prompt_id": prompt_id,
                            "sample_idx": sample_idx,
                            "text": f"Văn bản mẫu {prompt_id}-{sample_idx} với nội dung tiếng Việt",
                        }
                    )
        # Extra setting that should be filtered out
        records.append(
            {
                "model": "gpt_l",
                "setting": "greedy",
                "prompt_id": 1,
                "sample_idx": 0,
                "text": "Không được chọn",
            }
        )
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
            encoding="utf-8",
        )

    def test_make_blind_eval_hides_model_names_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            samples_path = tmp / "samples.jsonl"
            self._write_dummy_samples(samples_path)

            out1 = tmp / "blind1"
            out2 = tmp / "blind2"
            key1 = make_blind_eval(samples_path, ["gpt_l", "lstm"], ["topp0.95"], seed=42, outdir=out1)
            key2 = make_blind_eval(samples_path, ["gpt_l", "lstm"], ["topp0.95"], seed=42, outdir=out2)

            # 2 models * 1 setting * 3 prompts = 6 items
            self.assertEqual(len(key1), 6)
            self.assertEqual(key1, key2)

            items_csv = (out1 / "items.csv").read_text(encoding="utf-8")
            self.assertNotIn("gpt_l", items_csv)
            self.assertNotIn("lstm", items_csv)
            self.assertEqual(items_csv, (out2 / "items.csv").read_text(encoding="utf-8"))

            with open(out1 / "items.csv", "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 6)
            self.assertEqual([r["item_id"] for r in rows], list(key1.keys()))

            with open(out1 / "ratings_template.csv", "r", encoding="utf-8", newline="") as f:
                tmpl_rows = list(csv.DictReader(f))
            self.assertEqual(len(tmpl_rows), 6)
            for r in tmpl_rows:
                self.assertEqual((r["fluency"], r["grammar"], r["coherence"]), ("", "", ""))

            combos = {(v["model"], v["setting"], v["prompt_id"]) for v in key1.values()}
            self.assertEqual(len(combos), 6)


class TestBlindEvalScore(unittest.TestCase):
    def test_qwk_identical_and_opposite(self):
        y = [1, 2, 3, 4, 5, 2, 4]
        self.assertAlmostEqual(quadratic_weighted_kappa(y, y), 1.0, places=12)

        y1 = [1, 1, 5, 5]
        y2 = [5, 5, 1, 1]
        kappa_opp = quadratic_weighted_kappa(y1, y2)
        self.assertLess(kappa_opp, 0.0)
        self.assertAlmostEqual(kappa_opp, -1.0, places=12)

    def test_score_hand_calculation_and_validation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            key_map = {
                "item_001": {"model": "gpt_l", "setting": "topp0.95", "prompt_id": 1, "sample_idx": 0},
                "item_002": {"model": "lstm", "setting": "topp0.95", "prompt_id": 1, "sample_idx": 0},
            }
            key_path = tmp / "key.json"
            key_path.write_text(json.dumps(key_map), encoding="utf-8")

            r1 = tmp / "ratings_1.csv"
            r2 = tmp / "ratings_2.csv"
            r1.write_text(
                "item_id,fluency,grammar,coherence\n"
                "item_001,4,5,3\n"
                "item_002,2,3,1\n",
                encoding="utf-8",
            )
            r2.write_text(
                "item_id,fluency,grammar,coherence\n"
                "item_001,4,5,3\n"
                "item_002,2,3,1\n",
                encoding="utf-8",
            )
            out_path = tmp / "blind_scores.json"
            res = score_blind_eval([str(tmp / "ratings_*.csv")], key_path, out_path=out_path)

            self.assertTrue(out_path.exists())
            self.assertEqual(res["num_raters"], 2)
            self.assertAlmostEqual(res["agreement_qwk"]["mean_kappa"], 1.0, places=12)

            by_model = {row["model"]: row["criteria"] for row in res["summary"]}
            self.assertAlmostEqual(by_model["gpt_l"]["fluency"]["mean"], 4.0)
            self.assertAlmostEqual(by_model["gpt_l"]["grammar"]["mean"], 5.0)
            self.assertAlmostEqual(by_model["lstm"]["coherence"]["mean"], 1.0)

            # Out-of-range rating raises ValueError
            bad_range = tmp / "bad_range.csv"
            bad_range.write_text(
                "item_id,fluency,grammar,coherence\nitem_001,6,5,3\nitem_002,2,3,1\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                score_blind_eval([bad_range], key_path)

            # Missing item raises ValueError
            missing = tmp / "missing.csv"
            missing.write_text(
                "item_id,fluency,grammar,coherence\nitem_001,4,5,3\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                score_blind_eval([missing], key_path)


if __name__ == "__main__":
    unittest.main()
