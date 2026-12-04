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
