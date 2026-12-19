import torch
import yaml

from train_ddp import main


def test_ddp_cpu_resume_keeps_sampler_state(tmp_path, monkeypatch):
    import numpy as np
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / "tokens.bin"
    np.arange(1, 40, dtype=np.uint16).tofile(path)
    tok_path = tmp_path / "tokenizer.json"
    Tokenizer(WordLevel({str(i): i for i in range(40)})).save(str(tok_path))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({
        "model": dict(block_size=4, n_layer=1, n_head=2, n_embd=8, dropout=0.1),
        "data": dict(tokenizer=str(tok_path), train=str(path), validation=str(path)),
        "training": dict(respect_boundaries=False, seed=42, precision="fp32", batch_size=2,
                         grad_clip=1.0, accumulation_steps=2, eval_every=2, log_every=1,
                         max_steps=4, warmup_steps=1, weight_decay=0.1, learning_rate=0.001,
                         min_learning_rate=0.0001),
    }), encoding="utf-8")
    uninterrupted, resumed = tmp_path / "full", tmp_path / "resume"
    def run(where, *options):
        assert main(["--config", str(config), "--run-dir", str(where), *options]) == 0

    run(uninterrupted)
    run(resumed, "--stop-after", "2")
    run(resumed, "--resume")
    a = torch.load(uninterrupted / "last.pt", weights_only=True)
    b = torch.load(resumed / "last.pt", weights_only=True)
    assert a["step"] == b["step"] == 4
    assert all(torch.equal(a["model_state"][key], b["model_state"][key]) for key in a["model_state"])
