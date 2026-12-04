import csv
import json
from pathlib import Path
import tempfile
import unittest

from blind_eval import make_blind_eval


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


if __name__ == "__main__":
    unittest.main()
