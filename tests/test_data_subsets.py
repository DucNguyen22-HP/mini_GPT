import copy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.data.make_data_subsets import (
    build_subsets,
    load_doc_spans,
    select_nested_doc_indices,
    sha256_file,
)


EOS_ID = 0


def _make_synthetic_dataset(data_dir: Path, num_docs: int = 20) -> list[np.ndarray]:
    """Create a small synthetic train.bin (uint16) and train_offsets.npy (uint64)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    docs: list[np.ndarray] = []
    offsets: list[int] = []
    cursor = 0
    for doc_id in range(num_docs):
        # Distinct content per doc (values >= 10) ending with EOS_ID (0).
        length = 3 + (doc_id % 7)
        body = np.arange(1, length + 1, dtype=np.uint16) + np.uint16((doc_id + 1) * 100)
        doc = np.append(body, np.uint16(EOS_ID))
        docs.append(doc)
        offsets.append(cursor)
        cursor += int(doc.size)

    all_tokens = np.concatenate(docs).astype(np.uint16)
    all_tokens.tofile(data_dir / "train.bin")
    np.save(data_dir / "train_offsets.npy", np.array(offsets, dtype=np.uint64))
    return docs


def test_load_doc_spans_valid_and_contiguous(tmp_path: Path):
    docs = _make_synthetic_dataset(tmp_path, num_docs=10)
    total_tokens = sum(len(d) for d in docs)

    spans = load_doc_spans(tmp_path / "train_offsets.npy", total_tokens)
    assert spans.shape == (10, 2)
    assert spans[0, 0] == 0
    assert spans[-1, 1] == total_tokens
    assert np.all(spans[:, 1] > spans[:, 0])
    assert np.all(spans[1:, 0] == spans[:-1, 1])
    assert int(np.sum(spans[:, 1] - spans[:, 0])) == total_tokens


def test_load_doc_spans_rejects_invalid_offsets(tmp_path: Path):
    # Non-zero start
    bad_start = tmp_path / "bad_start.npy"
    np.save(bad_start, np.array([2, 5, 8], dtype=np.uint64))
    with pytest.raises(ValueError):
        load_doc_spans(bad_start, 10)

    # Non-increasing / overlapping offsets
    bad_order = tmp_path / "bad_order.npy"
    np.save(bad_order, np.array([0, 5, 5, 8], dtype=np.uint64))
    with pytest.raises(ValueError):
        load_doc_spans(bad_order, 10)

    # Last offset >= total_tokens
    bad_end = tmp_path / "bad_end.npy"
    np.save(bad_end, np.array([0, 4, 10], dtype=np.uint64))
    with pytest.raises(ValueError):
        load_doc_spans(bad_end, 10)


def test_subsets_nested_token_counts_dtype_and_content(tmp_path: Path):
    docs = _make_synthetic_dataset(tmp_path / "data", num_docs=30)
    out_dir = tmp_path / "subsets"
    manifest_path = tmp_path / "manifest.json"

    manifest = build_subsets(
        data_dir=tmp_path / "data",
        out_dir=out_dir,
        fractions=(0.1, 0.3),
        seed=42,
        manifest_path=manifest_path,
    )

    assert manifest["seed"] == 42
    assert manifest["source"]["num_docs"] == 30
    assert manifest["source"]["num_tokens"] == sum(len(d) for d in docs)
    assert len(manifest["subsets"]) == 2

    sub_10, sub_30 = manifest["subsets"]
    assert sub_10["fraction"] == pytest.approx(0.1)
    assert sub_30["fraction"] == pytest.approx(0.3)
    assert sub_10["num_docs"] == round(0.1 * 30)
    assert sub_30["num_docs"] == round(0.3 * 30)

    # Nested: 10% subset of doc indices is strictly contained in 30% subset.
    idx_10 = set(sub_10["doc_indices"])
    idx_30 = set(sub_30["doc_indices"])
    assert idx_10.issubset(idx_30)
    assert sub_10["doc_indices"] == sorted(sub_10["doc_indices"])
    assert sub_30["doc_indices"] == sorted(sub_30["doc_indices"])

    # Verify token count, uint16 dtype, exact doc content and EOS preservation.
    spans = load_doc_spans(tmp_path / "data" / "train_offsets.npy", manifest["source"]["num_tokens"])
    for sub in (sub_10, sub_30):
        bin_path = Path(sub["path"])
        assert bin_path.exists()
        assert bin_path.stat().st_size == sub["num_tokens"] * np.dtype(np.uint16).itemsize

        expected_tokens = int(np.sum(spans[sub["doc_indices"], 1] - spans[sub["doc_indices"], 0]))
        assert sub["num_tokens"] == expected_tokens

        arr = np.fromfile(bin_path, dtype=np.uint16)
        assert arr.dtype == np.uint16
        assert len(arr) == expected_tokens

        reconstructed = np.concatenate([docs[i] for i in sub["doc_indices"]])
        assert np.array_equal(arr, reconstructed)

        # Every doc in the subset ends with EOS_ID and has the exact expected EOS count.
        assert int(np.sum(arr == EOS_ID)) == sub["num_docs"]
        assert arr[-1] == EOS_ID

        # Manifest sha256 matches file on disk.
        assert sub["sha256"] == sha256_file(bin_path)

    # Manifest file written to disk matches returned dict.
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest


def test_deterministic_byte_identical_reruns(tmp_path: Path):
    _make_synthetic_dataset(tmp_path / "data", num_docs=25)

    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    manifest_a = build_subsets(
        data_dir=tmp_path / "data",
        out_dir=out_a,
        fractions=(0.1, 0.3),
        seed=42,
        manifest_path=tmp_path / "manifest_a.json",
    )
    manifest_b = build_subsets(
        data_dir=tmp_path / "data",
        out_dir=out_b,
        fractions=(0.1, 0.3),
        seed=42,
        manifest_path=tmp_path / "manifest_b.json",
    )

    for sub_a, sub_b in zip(manifest_a["subsets"], manifest_b["subsets"]):
        assert sub_a["sha256"] == sub_b["sha256"]
        assert sub_a["doc_indices_sha256"] == sub_b["doc_indices_sha256"]
        assert Path(sub_a["path"]).read_bytes() == Path(sub_b["path"]).read_bytes()


def test_select_nested_doc_indices_property():
    selections = select_nested_doc_indices(num_docs=9000, fractions=[0.1, 0.3], seed=42)
    idx_10 = selections[0.1]
    idx_30 = selections[0.3]
    assert len(idx_10) == 900
    assert len(idx_30) == 2700
    assert set(idx_10.tolist()).issubset(set(idx_30.tolist()))


def test_data_scaling_configs_match_gpt_l_except_data_train():
    ref_path = Path("configs/gpt_l.yaml")
    cfg_10_path = Path("configs/data_scaling/gpt_l_10.yaml")
    cfg_30_path = Path("configs/data_scaling/gpt_l_30.yaml")

    ref_cfg = yaml.safe_load(ref_path.read_text(encoding="utf-8"))
    cfg_10 = yaml.safe_load(cfg_10_path.read_text(encoding="utf-8"))
    cfg_30 = yaml.safe_load(cfg_30_path.read_text(encoding="utf-8"))

    assert cfg_10["data"]["train"] == "data/processed/subsets/train_10.bin"
    assert cfg_30["data"]["train"] == "data/processed/subsets/train_30.bin"

    def _without_train(cfg: dict) -> dict:
        stripped = copy.deepcopy(cfg)
        stripped["data"].pop("train")
        return stripped

    assert _without_train(cfg_10) == _without_train(ref_cfg)
    assert _without_train(cfg_30) == _without_train(ref_cfg)
    assert _without_train(cfg_10) == _without_train(cfg_30)
