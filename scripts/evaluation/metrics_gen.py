import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable
import json
import math
from pathlib import Path
import sys


def _ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    if n < 1:
        raise ValueError("n must be >= 1")
    if len(tokens) < n:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(texts: Iterable[str], n: int) -> float:
    """Compute pooled Distinct-n: unique n-grams / total n-grams across all texts."""
    if n < 1:
        raise ValueError("n must be >= 1")
    total = 0
    unique: set[tuple[str, ...]] = set()
    for text in texts:
        grams = _ngrams(text.split(), n)
        total += len(grams)
        unique.update(grams)
    if total == 0:
        return 0.0
    return len(unique) / total


def repetition_rate_4gram(texts: Iterable[str]) -> float:
    """Compute mean per-sample (1 - unique_4grams / total_4grams), skipping texts with < 4 syllables."""
    rates: list[float] = []
    for text in texts:
        tokens = text.split()
        if len(tokens) < 4:
            continue
        grams = _ngrams(tokens, 4)
        rates.append(1.0 - (len(set(grams)) / len(grams)))
    if not rates:
        return 0.0
    return sum(rates) / len(rates)


def _sentence_bleu(
    hyp_tokens: list[str],
    hyp_counts_by_n: dict[int, Counter],
    ref_lengths: list[int],
    ref_counts_by_n: list[dict[int, Counter]],
    max_n: int,
) -> float:
    c = len(hyp_tokens)
    if c == 0:
        return 0.0

    precisions: list[float] = []
    for n in range(1, max_n + 1):
        hyp_counts = hyp_counts_by_n[n]
        total = sum(hyp_counts.values())
        clipped = 0
        for gram, count in hyp_counts.items():
            max_ref = max((rc[n].get(gram, 0) for rc in ref_counts_by_n), default=0)
            clipped += min(count, max_ref)

        if n == 1:
            p_n = (clipped / total) if total > 0 else 0.0
        else:
            p_n = (clipped + 1.0) / (total + 1.0)

        if p_n <= 0.0:
            return 0.0
        precisions.append(p_n)

    closest_ref_len = min(ref_lengths, key=lambda r: (abs(r - c), r))
    bp = 1.0 if c > closest_ref_len else math.exp(1.0 - closest_ref_len / c)
    geo_mean = math.exp(sum(math.log(p) for p in precisions) / max_n)
    return bp * geo_mean


def self_bleu(texts: Iterable[str], max_n: int = 4) -> float:
    """Compute Self-BLEU across texts (each text evaluated against all others as references)."""
    if max_n < 1:
        raise ValueError("max_n must be >= 1")
    text_list = list(texts)
    if len(text_list) < 2:
        raise ValueError(f"self_bleu cần ít nhất 2 mẫu (nhận được {len(text_list)})")

    tokenized = [t.split() for t in text_list]
    lengths = [len(toks) for toks in tokenized]
    counts_by_doc = [
        {n: Counter(_ngrams(toks, n)) for n in range(1, max_n + 1)}
        for toks in tokenized
    ]

    scores: list[float] = []
    for i in range(len(text_list)):
        ref_lengths = [lengths[j] for j in range(len(text_list)) if j != i]
        ref_counts = [counts_by_doc[j] for j in range(len(text_list)) if j != i]
        scores.append(
            _sentence_bleu(
                hyp_tokens=tokenized[i],
                hyp_counts_by_n=counts_by_doc[i],
                ref_lengths=ref_lengths,
                ref_counts_by_n=ref_counts,
                max_n=max_n,
            )
        )
    return sum(scores) / len(scores)


def load_samples_jsonl(path: str | Path) -> list[dict]:
    """Read non-empty JSON lines from path."""
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records


def compute_group_metrics(records: list[dict]) -> list[dict]:
    """Group sample records by (model, setting) and compute generation metrics."""
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in records:
        key = (str(rec["model"]), str(rec["setting"]))
        grouped[key].append(rec)

    results: list[dict] = []
    for (model_name, setting_name) in sorted(grouped.keys()):
        group_records = grouped[(model_name, setting_name)]
        texts = [str(r["text"]) for r in group_records]
        lengths = [len(t.split()) for t in texts]
        avg_len = sum(lengths) / len(lengths) if lengths else 0.0

        by_prompt: dict[object, list[str]] = defaultdict(list)
        for idx, r in enumerate(group_records):
            pid = r.get("prompt_id", f"__row_{idx}")
            by_prompt[pid].append(str(r["text"]))

        prompt_bleus = [
            self_bleu(prompt_texts)
            for prompt_texts in by_prompt.values()
            if len(prompt_texts) >= 2
        ]
        per_prompt_self_bleu = (
            sum(prompt_bleus) / len(prompt_bleus) if prompt_bleus else None
        )
        all_prompts_self_bleu = self_bleu(texts) if len(texts) >= 2 else None

        results.append(
            {
                "model": model_name,
                "setting": setting_name,
                "num_samples": len(texts),
                "avg_length_syllables": avg_len,
                "distinct_1": distinct_n(texts, 1),
                "distinct_2": distinct_n(texts, 2),
                "distinct_3": distinct_n(texts, 3),
                "repetition_4gram": repetition_rate_4gram(texts),
                "self_bleu": per_prompt_self_bleu,
                "self_bleu_all_prompts": all_prompts_self_bleu,
            }
        )
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tính chỉ số đa dạng và lặp cho văn bản sinh")
    parser.add_argument("--samples", required=True, help="Đường dẫn file JSONL chứa mẫu văn bản")
    parser.add_argument("--out", required=True, help="Đường dẫn file JSON kết quả")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    records = load_samples_jsonl(args.samples)
    results = compute_group_metrics(records)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "samples_file": str(args.samples),
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
