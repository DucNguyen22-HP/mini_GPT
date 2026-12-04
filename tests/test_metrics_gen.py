import unittest

from metrics_gen import distinct_n, repetition_rate_4gram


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


if __name__ == "__main__":
    unittest.main()
