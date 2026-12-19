import numpy as np
import pytest
import torch

from xl_v2_windows import DocumentWindows


def windows(tmp_path):
    ids = np.array([10, 11, 0, 20, 21, 22, 0, 30, 31, 32, 0], dtype="<u2")
    ids.tofile(tmp_path / "train.bin")
    np.save(tmp_path / "train_offsets.npy", np.array([0, 3, 7, 11]))
    np.save(tmp_path / "train_domains.npy", np.array([0, 1, 2]))
    return dict(bin_path=tmp_path / "train.bin", offsets_path=tmp_path / "train_offsets.npy",
                domains_path=tmp_path / "train_domains.npy", block_size=3, seed=42)


def test_same_windows(tmp_path):
    args = windows(tmp_path)
    a, b = DocumentWindows(**args), DocumentWindows(**args)
    for _ in range(10):
        x, y = a.get_batch(2)
        bx, by = b.get_batch(2)
        assert torch.equal(x, bx) and torch.equal(y, by)
        assert torch.equal(x[:, 1:], y[:, :-1])
        assert np.sum(a.last_counts) == 6


def test_resume_across_document_and_epoch_boundaries(tmp_path):
    args = windows(tmp_path)
    original = DocumentWindows(**args)
    original.get_batch(3)
    snapshot = original.state_dict()
    restored = DocumentWindows(**args)
    restored.load_state_dict(snapshot)
    for _ in range(10):
        assert all(torch.equal(a, b) for a, b in zip(original.get_batch(2), restored.get_batch(2)))
        assert np.array_equal(original.last_counts, restored.last_counts)


def test_reject_swapped_offsets(tmp_path):
    args = windows(tmp_path)
    np.save(args["offsets_path"], np.array([0, 4, 7, 11]))
    with pytest.raises(ValueError, match="EOS"):
        DocumentWindows(**args)


def test_train_resume_matches_continuous_cpu(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from train import train

    torch.set_num_threads(1)
    args = windows(tmp_path)
    vocab = {str(i): i for i in range(40)}
    tokenizer = tmp_path / "tokenizer.json"
    Tokenizer(WordLevel(vocab=vocab, unk_token="1")).save(str(tokenizer))
    config = {
        "model": {"block_size": 3, "n_layer": 1, "n_head": 2, "n_embd": 12, "dropout": 0.1},
        "data": dict(tokenizer=str(tokenizer), train=str(args["bin_path"]),
                     validation=str(args["bin_path"]), train_offsets=str(args["offsets_path"]),
                     train_domains=str(args["domains_path"])),
        "training": dict(seed=42, batch_size=2, accumulation_steps=1, max_steps=6, warmup_steps=1,
                         learning_rate=0.001, min_learning_rate=0.0001, weight_decay=0.1,
                         grad_clip=1.0, precision="fp32", eval_every=6, log_every=1),
    }
    device = torch.device("cpu")
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    train(config, full, device)
    train(config, resumed, device, stop_after=3)
    train(config, resumed, device, resume=True)
    a = torch.load(full / "last.pt", weights_only=True)
    b = torch.load(resumed / "last.pt", weights_only=True)
    assert a["document_windows"] == b["document_windows"]
    assert a["tokens_by_domain"] == b["tokens_by_domain"]
    assert sum(b["tokens_by_domain"]) == 36
    assert a["optimizer_state"]["param_groups"] == b["optimizer_state"]["param_groups"]
    assert all(torch.equal(a["model_state"][k], b["model_state"][k]) for k in a["model_state"])
    bad = np.array([0, 1, 1])
    np.save(args["domains_path"], bad)
    with pytest.raises(ValueError, match="same config, data"):
        train(config, resumed, device, resume=True)


def test_xl_size():
    from models.factory import build_model

    config = dict(block_size=256, n_layer=6, n_head=8, n_embd=512, dropout=0.1)
    for position, expected in [("rope", 27_303_936), ("learned", 27_435_008)]:
        model = build_model(config | {"position_encoding": position}, 16_384)
        assert sum(p.numel() for p in model.parameters()) == expected
