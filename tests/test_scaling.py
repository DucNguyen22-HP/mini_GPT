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


if __name__ == "__main__":
    unittest.main()
