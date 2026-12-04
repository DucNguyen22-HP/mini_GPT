from collections.abc import Iterable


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
