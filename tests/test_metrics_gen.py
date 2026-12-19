import json
from pathlib import Path
import tempfile
import unittest

from scripts.evaluation.metrics_gen import distinct_n, main, repetition_rate_4gram, self_bleu


class TestDiversityAndRepetition(unittest.TestCase):
    def test_repeated_single_syllable_sentence(self):
        texts = ["a a a a a a"]
        self.assertAlmostEqual(distinct_n(texts, 1), 1.0 / 6.0, places=12)
        rep = repetition_rate_4gram(texts)
        self.assertGreater(rep, 0.0)
        self.assertAlmostEqual(rep, 2.0 / 3.0, places=12)

    def test_distinct_2_completely_different_sentences(self):
        texts = ["một hai ba bốn", "năm sáu bảy tám"]
        self.assertAlmostEqual(distinct_n(texts, 2), 1.0, places=12)

    def test_short_texts_skipped_in_repetition_4gram(self):
        self.assertEqual(repetition_rate_4gram(["a b c", "d e"]), 0.0)
        self.assertAlmostEqual(repetition_rate_4gram(["a b c", "a a a a a"]), 0.5, places=12)


class TestSelfBLEU(unittest.TestCase):
    def test_identical_texts_near_one(self):
        texts = ["việt nam là một quốc gia xinh đẹp"] * 4
        score = self_bleu(texts)
        self.assertGreater(score, 0.99)
        self.assertLessEqual(score, 1.0)

    def test_disjoint_texts_near_zero(self):
        texts = [
            "a b c d e",
            "f g h i j",
            "k l m n o",
        ]
        score = self_bleu(texts)
        self.assertLess(score, 1e-6)

    def test_single_text_raises_value_error(self):
        with self.assertRaises(ValueError):
            self_bleu(["chỉ có một mẫu"])


class TestCLIMetricsGen(unittest.TestCase):
    def test_cli_groups_by_model_and_setting(self):
        records = [
            {"model": "gpt_l", "setting": "greedy", "prompt_id": 0, "text": "a a a a a"},
            {"model": "gpt_l", "setting": "greedy", "prompt_id": 1, "text": "a a a a a"},
            {"model": "gpt_l", "setting": "top_p", "prompt_id": 0, "text": "một hai ba bốn năm"},
            {"model": "gpt_l", "setting": "top_p", "prompt_id": 1, "text": "sáu bảy tám chín mười"},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            samples_path = tmp / "samples.jsonl"
            out_path = tmp / "nested" / "gen_metrics.json"
            samples_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )

            exit_code = main(["--samples", str(samples_path), "--out", str(out_path)])
            self.assertEqual(exit_code, 0)
            self.assertTrue(out_path.exists())
            data = json.loads(out_path.read_text(encoding="utf-8"))

        results = data["results"]
        self.assertEqual(len(results), 2)

        greedy_res = results[0]
        self.assertEqual(greedy_res["model"], "gpt_l")
        self.assertEqual(greedy_res["setting"], "greedy")
        self.assertEqual(greedy_res["num_samples"], 2)
        self.assertAlmostEqual(greedy_res["avg_length_syllables"], 5.0)
        self.assertAlmostEqual(greedy_res["distinct_1"], 0.1)
        self.assertGreater(greedy_res["repetition_4gram"], 0.0)
        self.assertIsNone(greedy_res["self_bleu"])
        self.assertGreater(greedy_res["self_bleu_all_prompts"], 0.99)

        top_p_res = results[1]
        self.assertEqual(top_p_res["setting"], "top_p")
        self.assertAlmostEqual(top_p_res["distinct_2"], 1.0)
        self.assertEqual(top_p_res["repetition_4gram"], 0.0)
        self.assertIsNone(top_p_res["self_bleu"])
        self.assertLess(top_p_res["self_bleu_all_prompts"], 1e-6)

    def test_per_prompt_self_bleu_and_greedy_null(self):
        records = [
            # Group with 2 prompts, 3 identical samples within each prompt, disjoint across prompts
            {"model": "gpt_l", "setting": "topp0.95", "prompt_id": 1, "text": "a b c d e"},
            {"model": "gpt_l", "setting": "topp0.95", "prompt_id": 1, "text": "a b c d e"},
            {"model": "gpt_l", "setting": "topp0.95", "prompt_id": 1, "text": "a b c d e"},
            {"model": "gpt_l", "setting": "topp0.95", "prompt_id": 2, "text": "f g h i j"},
            {"model": "gpt_l", "setting": "topp0.95", "prompt_id": 2, "text": "f g h i j"},
            {"model": "gpt_l", "setting": "topp0.95", "prompt_id": 2, "text": "f g h i j"},
            # Group with only 1 sample per prompt -> self_bleu is None
            {"model": "gpt_l", "setting": "greedy", "prompt_id": 1, "text": "a b c d e"},
            {"model": "gpt_l", "setting": "greedy", "prompt_id": 2, "text": "f g h i j"},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            samples_path = tmp / "samples.jsonl"
            out_path = tmp / "gen_metrics.json"
            samples_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )
            exit_code = main(["--samples", str(samples_path), "--out", str(out_path)])
            self.assertEqual(exit_code, 0)
            data = json.loads(out_path.read_text(encoding="utf-8"))

        by_setting = {r["setting"]: r for r in data["results"]}
        self.assertIsNone(by_setting["greedy"]["self_bleu"])
        self.assertGreater(by_setting["topp0.95"]["self_bleu"], 0.99)
        self.assertIn("self_bleu_all_prompts", by_setting["topp0.95"])


if __name__ == "__main__":
    unittest.main()
