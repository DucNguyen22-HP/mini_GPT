import unittest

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


if __name__ == "__main__":
    unittest.main()
