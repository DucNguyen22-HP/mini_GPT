import numpy as np
import pytest

from scripts.xl_v2.matrix import matrix, nested_indices, verify_result


@pytest.mark.parametrize("size", ["xl", "l"])
def test_matrix_design(size):
    rows = matrix("rope", 5000, study_size=size)
    assert len(rows) == len({r["id"] for r in rows}) == 17
    ids = {r["id"]: r for r in rows}
    standard = ids[f"gpt_{size}_s42"]
    for fraction in ("10", "30"):
        r = ids[f"gpt_{size}_data_{fraction}"]
        assert r["model"] == standard["model"]
        assert r["training"] == standard["training"]
        assert r["corpus"] == f"train_{fraction}"
    assert ids[f"gpt_{size}_dropout_0"]["model"] == standard["model"] | {"dropout": 0.0}
    assert ids[f"gpt_{size}_position_alt"]["model"] == standard["model"] | {"position_encoding": "learned"}
    assert ids["gpt_xl_s42"]["training"]["max_steps"] == 17090
    assert ids["gpt_xl_s42"]["stop_after"] == 5000


def test_nested_by_group():
    records = [{"source": "a", "id": f"a{i}", "work_group": f"chapter-{i//2}"} for i in range(20)]
    records += [{"source": "b", "id": f"b{i}"} for i in range(10)]
    selected = nested_indices(records, np.full(len(records), 100, dtype=np.int64), seed=42)
    assert set(selected[10]) < set(selected[30]) < set(selected[100])
    for pct in (10, 30):
        ids = set(selected[pct])
        assert all((i in ids) == (i + 1 in ids) for i in range(0, 20, 2))
        assert len(ids) == round(len(records) * pct / 100)


def test_compare_reject_mismatched_fingerprints():
    expected = {"run_id": "gpt_xl_s42", "data_sha256": "val", "tokenizer_sha256": "bpe",
                "checkpoint_step": 5000, "tokens_seen": 40_960_000, "checkpoint_sha256": "abc"}
    verify_result(expected, dict(expected))
    for field, bad in (("data_sha256", "wrong"), ("tokenizer_sha256", "other"),
                       ("checkpoint_step", 2500), ("tokens_seen", 20_480_000)):
        with pytest.raises(ValueError, match=field):
            verify_result(expected, expected | {field: bad})


def test_ngram_reject_mismatched_generation():
    expected = {"run_id": "ngram", "order": 2, "k": 0.01, "tokenizer_sha256": "bpe"}
    with pytest.raises(ValueError, match="order"):
        verify_result(expected, expected | {"order": 3})
