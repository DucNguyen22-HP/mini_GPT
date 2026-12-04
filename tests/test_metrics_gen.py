import unittest

from metrics_gen import distinct_n, repetition_rate_4gram, self_bleu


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


if __name__ == "__main__":
    unittest.main()
