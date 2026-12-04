from pathlib import Path
import unittest

import yaml

from models.gpt import GPT


class TestScalingBaseConfigs(unittest.TestCase):
    def test_base_configs_match_recipe_and_non_embedding_params(self):
        ref_cfg = yaml.safe_load(
            Path("runs/dataset_10001_f49b08c7/gpt_l.yaml").read_text(encoding="utf-8")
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


if __name__ == "__main__":
    unittest.main()
