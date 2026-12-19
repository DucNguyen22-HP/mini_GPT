import json

import pytest

from scripts.evaluation.final_evidence import sha256, validate_evidence


def test_no_unmeasured_claim(tmp_path):
    record = {
        "source": "missing-result.json", "sha256": "a" * 64, "split": "test",
        "metric": "ppl", "model": "xl", "step": 5000, "value": 64.42,
    }
    with pytest.raises(ValueError, match="source"):
        validate_evidence([record], tmp_path)


def test_mismatched_summary_value(tmp_path):
    file = tmp_path / "test.json"
    file.write_text(json.dumps({"ppl": 37.10}))
    record = {
        "source": file.name, "sha256": sha256(file), "split": "test",
        "metric": "ppl", "model": "xl", "step": 17090, "value": 37.11,
    }
    with pytest.raises(ValueError, match="value"):
        validate_evidence([record], tmp_path)
    validate_evidence([dict(record, value=37.10)], tmp_path)
