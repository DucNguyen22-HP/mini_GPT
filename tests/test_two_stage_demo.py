import json
from pathlib import Path

import pytest

from demo import available_pairs
from scripts.evaluation.final_evidence import MODEL_FILES, sha256, verified_paths


def test_swapped_bpe(tmp_path):
    checkpoint, tokenizer, metrics, step = MODEL_FILES["xl_rope_5000"]
    for path in (checkpoint, tokenizer, metrics):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / checkpoint).write_bytes(b"weights")
    (tmp_path / tokenizer).write_text('{"vocab_size": 16384, "different": true}')
    (tmp_path / metrics).write_text(json.dumps({
        "checkpoint_step": step, "checkpoint_sha256": sha256(tmp_path / checkpoint),
        "tokenizer_sha256": "e" * 64,
    }))
    with pytest.raises(ValueError, match="tokenizer"):
        verified_paths("xl_rope_5000", tmp_path)


def test_compare_roster():
    assert available_pairs({"xl_rope_5000"}) == {}
    assert available_pairs({"xl_rope_5000", "gpt_deep_27m", "gpt_deep_27m_sft"}) == {
        "continue": ("xl_rope_5000", "gpt_deep_27m")}


def test_matched_sft_pair():
    assert available_pairs({"gpt_deep_27m_sft_zero", "gpt_deep_27m_sft"}) == {
        "qa": ("gpt_deep_27m_sft_zero", "gpt_deep_27m_sft")}


def test_compare_labels_come_from_current_roster():
    from demo import HTML_PAGE

    assert 'GPT-XL (6L · 120MB)' not in HTML_PAGE
    assert "comparePairs[key].map(" in HTML_PAGE


def test_deep_is_first_and_roster_matches_report():
    from demo import MODEL_REGISTRY

    ids = [model["id"] for model in MODEL_REGISTRY]
    assert ids == [
        "gpt_deep_27m", "xl_rope_5000", "lstm_rebuilt", "bigram",
        "gpt_deep_27m_sft", "gpt_deep_27m_sft_zero",
    ]

def test_bigram_logits_match_add_k():
    import numpy as np
    import torch
    from models.ngram import BigramNextToken, NGramLM

    tokens = np.array([0, 1, 2, 1, 2, 3, 1, 0], dtype=np.uint16)
    bigram = NGramLM(n=2, k=0.01, vocab_size=5)
    bigram.train(tokens)
    logits = BigramNextToken(tokens, k=0.01, vocab_size=5)(torch.tensor([[2, 1], [0, 4]]))
    expected = torch.tensor([[bigram.get_prob((last,), t) for t in range(5)] for last in (1, 4)])
    torch.testing.assert_close(logits[:, -1, :].softmax(-1), expected)
