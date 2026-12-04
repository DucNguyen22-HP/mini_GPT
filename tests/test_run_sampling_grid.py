import json
from pathlib import Path
import unittest


class TestPromptsVi(unittest.TestCase):
    def test_prompts_file_valid(self):
        path = Path("prompts/prompts_vi.json")
        self.assertTrue(path.exists())
        prompts = json.loads(path.read_text(encoding="utf-8"))

        self.assertIsInstance(prompts, list)
        self.assertEqual(len(prompts), 20)

        ids = [item["id"] for item in prompts]
        self.assertEqual(ids, list(range(1, 21)))
        self.assertEqual(len(set(ids)), 20)

        for item in prompts:
            self.assertIsInstance(item["text"], str)
            self.assertGreater(len(item["text"].strip()), 0)


if __name__ == "__main__":
    unittest.main()
