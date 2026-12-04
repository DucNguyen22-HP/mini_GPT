import torch
from torch.nn import functional as F


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale logits by 1 / temperature without modifying the input tensor."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    return logits / float(temperature)


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep only the top-k largest logits along the last dimension; mask the rest with -inf."""
    if k <= 0:
        raise ValueError("top_k must be positive")
    if k >= logits.shape[-1]:
        return logits.clone()
    top_values, top_indices = torch.topk(logits, k, dim=-1)
    filtered = torch.full_like(logits, float("-inf"))
    return filtered.scatter(-1, top_indices, top_values)


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus filtering: keep the smallest set of tokens whose cumulative probability >= p."""
    if not (0.0 < p <= 1.0):
        raise ValueError("top_p must be in (0, 1]")
    if p == 1.0:
        return logits.clone()

    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = F.softmax(sorted_logits.to(dtype=torch.float32), dim=-1)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    sorted_remove = (cumulative_probs - sorted_probs) >= p
    sorted_remove[..., 0] = False

    remove_mask = sorted_remove.scatter(-1, sorted_indices, sorted_remove)
    return logits.masked_fill(remove_mask, float("-inf"))


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    greedy: bool = False,
    generator: torch.Generator | None = None,
) -> int | torch.Tensor:
    """Sample next token ID(s) from 1D (V,) or 2D (B, V) logits."""
    if greedy or temperature == 0.0:
        idx = torch.argmax(logits, dim=-1)
        return int(idx.item()) if logits.ndim == 1 else idx

    filtered = apply_temperature(logits, temperature)
    if top_k is not None:
        filtered = top_k_filter(filtered, top_k)
    if top_p is not None:
        filtered = top_p_filter(filtered, top_p)

    probs = F.softmax(filtered.to(dtype=torch.float32), dim=-1)
    sampled = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
    return int(sampled.item()) if logits.ndim == 1 else sampled
