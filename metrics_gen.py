from collections import Counter
from collections.abc import Iterable
import math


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
