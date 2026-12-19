import pytest

from sft_train import check_replay, load_frozen_qa


def test_qa_order_change(tmp_path):
    qa = tmp_path / "qa.jsonl"
    qa.write_text('{"split":"train","instruction":"X","output":"Y"}\n')
    with pytest.raises(ValueError, match="SHA"):
        load_frozen_qa(qa, None, "0" * 64)


def test_missing_replay(tmp_path):
    check_replay(0.0, tmp_path / "train.bin")
    with pytest.raises(FileNotFoundError):
        check_replay(0.18, tmp_path / "train.bin")
