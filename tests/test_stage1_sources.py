import json

import pytest

from scripts.evaluation.final_evidence import STUDY, validate_stage1_sources


def test_self_consistent_summary_does_not_override_original_result(tmp_path):
    scope = tmp_path / STUDY / "evaluation/step_05000"
    scope.mkdir(parents=True)
    (scope / "gpt_m_s42.json").write_text(json.dumps({"mean_nll_nats": 4.5261}))
    summary = {"5000": {"rows": {"gpt_m_s42": {"mean_nll_nats": 4.535}}}, "17090": {"rows": {}}}
    with pytest.raises(ValueError, match="gpt_m_s42"):
        validate_stage1_sources(summary, tmp_path)
