import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from scripts.evaluation.run_sampling_grid import SETTINGS, build_jobs, load_existing_keys, run_grid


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


class _DummyEncoded:
    def __init__(self, ids: list[int]):
        self.ids = ids


class _DummyTokenizer:
    def token_to_id(self, token: str) -> int | None:
        return 0 if token == "<|endoftext|>" else None

    def encode(self, text: str) -> _DummyEncoded:
        return _DummyEncoded([1, 2])

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        filtered = [i for i in ids if not (skip_special_tokens and i == 0)]
        return " ".join(f"tok{i}" for i in filtered)


class _DummyModel(nn.Module):
    def __init__(self, vocab_size: int = 10):
        super().__init__()
        self.vocab_size = vocab_size
        self.calls = 0

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        batch, seq_len = idx.shape
        logits = torch.zeros((batch, seq_len, self.vocab_size), dtype=torch.float32)
        logits[..., 3] = 10.0
        return logits


class TestRunGridAndResume(unittest.TestCase):
    def test_write_jsonl_and_resume_skips_completed_jobs(self):
        prompts = [{"id": 1, "text": "p1"}, {"id": 2, "text": "p2"}]
        model = _DummyModel()
        tok = _DummyTokenizer()

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "samples.jsonl"
            # Pre-populate one completed job: (gpt_l, greedy, prompt_id=1, sample_idx=0)
            pre_record = {
                "model": "gpt_l",
                "setting": "greedy",
                "prompt_id": 1,
                "sample_idx": 0,
                "text": "existing",
                "prepend_eos": False,
            }
            out_path.write_text(json.dumps(pre_record) + "\n", encoding="utf-8")

            stats1 = run_grid(
                model=model,
                tokenizer=tok,
                prompts=prompts,
                model_name="gpt_l",
                out_path=out_path,
                block_size=16,
                max_new_tokens=3,
                setting_names=["greedy", "t0.8"],
                samples_per_prompt=2,
                prepend_eos=True,
                device="cpu",
                show_progress=False,
            )
            # Total jobs = 2 (greedy) + 4 (t0.8) = 6; 1 skipped -> 5 generated
            self.assertEqual(stats1["total_jobs"], 6)
            self.assertEqual(stats1["skipped"], 1)
            self.assertEqual(stats1["generated"], 5)

            keys = load_existing_keys(out_path)
            self.assertEqual(len(keys), 6)

            lines = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), 6)
            self.assertTrue(all(r["prepend_eos"] is True for r in lines[1:]))

            # Running again should skip all 6 jobs
            calls_before = model.calls
            stats2 = run_grid(
                model=model,
                tokenizer=tok,
                prompts=prompts,
                model_name="gpt_l",
                out_path=out_path,
                block_size=16,
                max_new_tokens=3,
                setting_names=["greedy", "t0.8"],
                samples_per_prompt=2,
                prepend_eos=True,
                device="cpu",
                show_progress=False,
            )
            self.assertEqual(stats2["skipped"], 6)
            self.assertEqual(stats2["generated"], 0)
            self.assertEqual(model.calls, calls_before)


if __name__ == "__main__":
    unittest.main()
