import json
from pathlib import Path
import unittest

from run_sampling_grid import SETTINGS, build_jobs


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


class TestBuildJobs(unittest.TestCase):
    def test_settings_has_9_modes_and_820_jobs_for_20_prompts(self):
        self.assertEqual(len(SETTINGS), 9)
        prompts = json.loads(Path("prompts/prompts_vi.json").read_text(encoding="utf-8"))

        jobs_a = build_jobs(prompts, SETTINGS, samples_per_prompt=5)
        jobs_b = build_jobs(prompts, SETTINGS, samples_per_prompt=5)

        self.assertEqual(len(jobs_a), 820)
        self.assertEqual(jobs_a, jobs_b)

        keys = [(j.setting, j.prompt_id, j.sample_idx) for j in jobs_a]
        self.assertEqual(len(set(keys)), 820)


if __name__ == "__main__":
    unittest.main()
