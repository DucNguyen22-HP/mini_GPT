import math

import pytest

from scripts.evaluation.final_evidence import render_tables, validate_stage1


@pytest.fixture
def study():
    ids = [
        *(f"gpt_{size}_s{seed}" for size in ("xs", "s", "m") for seed in (42, 43, 44)),
        "gpt_l_s42", "gpt_xl_s42", "lstm_s42", "gpt_xl_data_10", "gpt_xl_data_30",
        "gpt_xl_position_alt", "gpt_xl_dropout_0", "gpt_xl_historical",
    ]
    manifest = {"files": {"test.bin": "a" * 64, "tokenizer.json": "b" * 64}}
    matrix = {"runs": [{"id": key, "corpus": "xl", "training": {"seed": 42}} for key in ids]}

    def row(key, step, ppl):
        loss = math.log(ppl)
        return {
            "run_id": key, "checkpoint_step": step, "tokens_seen": step * 8192,
            "data_sha256": "a" * 64, "tokenizer_sha256": "b" * 64,
            "target_tokens": 1_174_250, "utf8_bytes": 5_678_413, "partial": False,
            "mean_nll_nats": loss, "perplexity": ppl, "corpus": "xl", "seed": 42,
            "precision": "fp32", "bits_per_byte": loss * 1_174_250 / (5_678_413 * math.log(2)),
        }

    scores = {"gpt_xl_s42": 64.42, "gpt_xl_data_30": 60.62, "gpt_xl_dropout_0": 57.86}
    summary = {
        "ngram": row("ngram", 0, 160),
        "5000": {
            "rows": {key: row(key, 5000, scores.get(key, 100)) for key in ids},
            "missing": [], "model_scaling": [
                {"size": size, "n_seeds": count, "mean_nll": 4., "std_nll": None,
                 "n_params_non_embedding": 1}
                for size, count in zip(("xs", "s", "m", "l", "xl"), (3, 3, 3, 1, 1))
            ],
        },
        "17090": {"rows": {key: row(key, 17090, 40) for key in ("gpt_xl_s42", "gpt_xl_historical")}},
    }
    return summary, matrix, manifest


def test_missing_m(study):
    summary, matrix, manifest = study
    del summary["5000"]["rows"]["gpt_m_s44"]
    with pytest.raises(ValueError, match="gpt_m_s44"):
        validate_stage1(summary, matrix, manifest)


def test_mixed_split(study):
    summary, matrix, manifest = study
    summary["5000"]["rows"]["gpt_xl_s42"]["data_sha256"] = "4a44054f"
    with pytest.raises(ValueError, match="data_sha256"):
        validate_stage1(summary, matrix, manifest)


def test_valid_tables(study):
    summary, matrix, manifest = study
    validate_stage1(summary, matrix, manifest)
    assert all(value in render_tables(summary, matrix) for value in ("64,42", "60,62", "57,86"))
