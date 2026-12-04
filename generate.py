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


def generate(
    model,
    prompt_ids: list[int],
    max_new_tokens: int,
    block_size: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    greedy: bool = False,
    eos_id: int | None = None,
    seed: int | None = None,
    device: str | torch.device = "cpu",
) -> list[int]:
    """Autoregressively generate new token IDs without KV/state caching."""
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    device_obj = torch.device(device)
    model.eval()

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device_obj)
        generator.manual_seed(seed)

    context_ids = list(prompt_ids)
    generated: list[int] = []

    with torch.no_grad():
        for _ in range(max_new_tokens):
            window = context_ids[-block_size:]
            idx = torch.tensor(window, dtype=torch.long, device=device_obj).unsqueeze(0)
            logits = model(idx)
            next_logits = logits[0, -1, :]
            next_id = sample_next_token(
                next_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                greedy=greedy,
                generator=generator,
            )
            generated.append(next_id)
            context_ids.append(next_id)
            if eos_id is not None and next_id == eos_id:
                break

    return generated
