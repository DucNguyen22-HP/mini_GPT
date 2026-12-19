from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from models.gpt import GPT
from scripts.scaling import run_scaling


class TestScalingBaseConfigs(unittest.TestCase):
    def test_base_configs_match_recipe_and_non_embedding_params(self):
        ref_cfg = yaml.safe_load(
            Path("configs/gpt_l.yaml").read_text(encoding="utf-8")
        )
        for name in ("xs", "s", "m"):
            path = Path(f"configs/gpt_{name}.yaml")
            self.assertTrue(path.exists())
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["data"], ref_cfg["data"])
            self.assertEqual(cfg["training"], ref_cfg["training"])

            model_cfg = cfg["model"]
            model = GPT(vocab_size=16384, **model_cfg)
            n_params_non_embedding = sum(
                p.numel()
                for pname, p in model.named_parameters()
                if not pname.startswith("embedding.")
            )
            approx = 12 * model_cfg["n_layer"] * (model_cfg["n_embd"] ** 2)
            rel_diff = abs(n_params_non_embedding - approx) / approx
            self.assertLessEqual(rel_diff, 0.03)


class TestGeneratedScalingConfigs(unittest.TestCase):
    def test_nine_generated_configs_only_differ_in_seed(self):
        scaling_dir = Path("configs/scaling")
        yaml_files = sorted(scaling_dir.glob("*.yaml"))
        self.assertEqual(len(yaml_files), 9)

        for size in ("xs", "s", "m"):
            base_cfg = yaml.safe_load(Path(f"configs/gpt_{size}.yaml").read_text(encoding="utf-8"))
            for seed in (42, 43, 44):
                p = scaling_dir / f"{size}_seed{seed}.yaml"
                self.assertTrue(p.exists(), f"Thiếu {p}")
                cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
                self.assertEqual(cfg["model"], base_cfg["model"])
                self.assertEqual(cfg["data"], base_cfg["data"])
                self.assertEqual(cfg["training"]["seed"], seed)

                train_no_seed = {k: v for k, v in cfg["training"].items() if k != "seed"}
                base_no_seed = {k: v for k, v in base_cfg["training"].items() if k != "seed"}
                self.assertEqual(train_no_seed, base_no_seed)


class TestRunScalingDryRun(unittest.TestCase):
    def test_dry_run_prints_9_commands_and_executes_nothing(self):
        buf = io.StringIO()
        orig_build_run_plan = run_scaling.build_run_plan
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_runs_root = Path(tmpdir) / "runs" / "scaling"
            with patch.object(
                run_scaling, "build_run_plan",
                side_effect=lambda *args, **kwargs: orig_build_run_plan(
                    *args, runs_root=tmp_runs_root, **kwargs
                ),
            ), patch.object(run_scaling.subprocess, "run") as mock_run:
                with redirect_stdout(buf):
                    exit_code = run_scaling.main(["--dry-run"])

        self.assertEqual(exit_code, 0)
        mock_run.assert_not_called()

        lines = [line.strip() for line in buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 9)
        for line in lines:
            self.assertIn("train.py", line)
            self.assertIn("--config", line)
            self.assertIn("--run-dir", line)
            self.assertIn("runs", line)

    def test_determine_run_action_new_resume_skip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg_path = tmp / "xs_seed42.yaml"
            cfg_path.write_text("training:\n  max_steps: 2500\n", encoding="utf-8")
            run_dir = tmp / "runs" / "scaling" / "xs_seed42"

            # 1. Fresh directory -> new
            self.assertEqual(run_scaling.determine_run_action(run_dir, cfg_path), "new")

            # 2. Has last.pt but incomplete -> resume
            run_dir.mkdir(parents=True)
            (run_dir / "last.pt").write_bytes(b"dummy")
            (run_dir / "metrics.jsonl").write_text(json.dumps({"step": 500}) + "\n", encoding="utf-8")
            self.assertEqual(run_scaling.determine_run_action(run_dir, cfg_path), "resume")

            # 3. Has best.pt and metrics.jsonl reached max_steps -> skip
            (run_dir / "best.pt").write_bytes(b"dummy")
            with open(run_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": 2500}) + "\n")
            self.assertEqual(run_scaling.determine_run_action(run_dir, cfg_path), "skip")


if __name__ == "__main__":
    unittest.main()
