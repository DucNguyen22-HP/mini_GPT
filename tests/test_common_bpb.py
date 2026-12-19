import pytest

from scripts.evaluation.common_bpb import checked_ids, doc_key, overlap_reasons, select_docs


def test_leaked_document():
    assert select_docs(["Hà   Nội", "Đà Nẵng"], {doc_key("hà nội")}) == ["Đà Nẵng"]


def test_byte_mismatch():
    class Tokenizer:
        def encode(self, text):
            return type("Encoding", (), {"ids": [4]})()

        def decode(self, ids, skip_special_tokens=False):
            return "khác"

    with pytest.raises(ValueError, match="UTF-8"):
        checked_ids(Tokenizer(), "Hà Nội")


def test_fifty_word_overlap_across_offsets():
    words = [str(i) for i in range(100)]
    docs = [" ".join(words), "văn bản độc lập", " ".join(words[38:87] + ["x"])]
    matches = overlap_reasons(docs, [("train", "a " + " ".join(words[38:88]) + " b")])
    assert matches == {0: "train:span_50"}
