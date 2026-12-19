import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from scripts.evaluation.final_samples import check_pairs, continuation


def test_new_only():
    tok = Tokenizer(WordLevel({"<eos>": 0, "Việt Nam": 1, "khác": 2}))
    assert continuation(tok, [1, 0, 2], 0) == "Việt Nam"
    assert continuation(tok, [0], 0) == ""


def test_missing_pair():
    with pytest.raises(ValueError):
        check_pairs([], {"xl_rope_140m", "gpt_deep_27m"}, {("greedy", 11, 0)})


def test_duplicate_pair():
    row = {"model": "xl_rope_140m", "setting": "greedy", "prompt_id": 11, "sample_idx": 0}
    with pytest.raises(ValueError, match="duplicate"):
        check_pairs([row, row], {"xl_rope_140m"}, {("greedy", 11, 0)})


def test_qa_summary_counts_structure_and_repetition():
    from scripts.evaluation.final_samples import summarize_qa

    rows = [
        {"model": "pretrain", "text": "một hai ba bốn một hai ba bốn",
         "ended_eos": False, "identical_qa_train_prompt": False},
        {"model": "pretrain", "text": "### Câu hỏi: khác",
         "ended_eos": True, "identical_qa_train_prompt": True},
        {"model": "pretrain", "text": " ", "ended_eos": True,
         "identical_qa_train_prompt": False},
    ]
    summary = summarize_qa(rows)["pretrain"]
    assert summary == {"samples": 3, "independent_samples": 2, "ended_eos": 2,
                       "clean_format": 1, "repeats_4gram": 1, "empty": 1}



def test_deep_sweep_matches_published_settings():
    from scripts.evaluation.final_samples import SETTINGS_DEEP_SWEEP, build_grid

    jobs = build_grid([{"id": 1, "text": "Hà Nội"}], SETTINGS_DEEP_SWEEP, 64, 1, True)
    assert len(jobs) == 9
    assert jobs["topk40", 1, 0]["decoding"] == {"top_k": 40}
    sample = jobs["anti_repeat", 1, 0]
    assert sample["max_new_tokens"] == 64
    assert sample["decoding"] == dict(temperature=0.7, top_k=40, top_p=0.9,
                                      repetition_penalty=1.15, no_repeat_ngram_size=3)
