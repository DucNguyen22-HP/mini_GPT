import unittest

import numpy as np

from evaluate import iter_blocks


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


if __name__ == "__main__":
    unittest.main()
