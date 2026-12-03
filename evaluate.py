import math

import torch
from torch.nn import functional as F


def iter_blocks(tokens, block_size: int = 256):
    """Yield non-overlapping (x, y) blocks covering all N - 1 target tokens."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    n_tokens = len(tokens)
    if n_tokens < 2:
        return

    for start in range(0, n_tokens - 1, block_size):
        end = min(start + block_size, n_tokens - 1)
        x = tokens[start:end]
        y = tokens[start + 1 : end + 1]
        yield x, y


def compute_metrics(total_nll_nats: float, n_tokens: int, n_bytes: int) -> dict[str, float]:
    """Compute mean NLL (nats/token), perplexity (PPL), and bits per byte (BPB)."""
    if n_tokens <= 0:
        raise ValueError("n_tokens must be positive")
    if n_bytes <= 0:
        raise ValueError("n_bytes must be positive")

    total_nll = float(total_nll_nats)
    nll_per_token = total_nll / n_tokens
    ppl = math.exp(nll_per_token)
    bpb = total_nll / (math.log(2.0) * n_bytes)
    return {
        "nll_per_token": nll_per_token,
        "ppl": ppl,
        "bpb": bpb,
    }


def nll_sum_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute total NLL in nats using float32 accumulation even for fp16 logits."""
    if logits.shape[:-1] != targets.shape:
        raise ValueError(
            f"Logits prefix shape {tuple(logits.shape[:-1])} does not match targets shape {tuple(targets.shape)}"
        )

    flat_logits = logits.reshape(-1, logits.shape[-1]).to(dtype=torch.float32)
    flat_targets = targets.reshape(-1).to(dtype=torch.long)
    return float(F.cross_entropy(flat_logits, flat_targets, reduction="sum").item())

