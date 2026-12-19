import argparse
import sys

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from evaluate import load_checkpoint, resolve_device, sha256_file, verify_checkpoint_fingerprints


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


def apply_repetition_penalty(
    logits: torch.Tensor, seen_token_ids: list[int] | set[int], penalty: float = 1.0
) -> torch.Tensor:
    """Apply Keskar et al. repetition penalty to tokens already seen in context."""
    if penalty <= 0.0:
        raise ValueError("repetition_penalty must be positive")
    if penalty == 1.0 or not seen_token_ids:
        return logits
    penalized = logits.clone()
    unique_ids = torch.tensor(sorted(set(seen_token_ids)), dtype=torch.long, device=logits.device)
    vals = penalized.index_select(-1, unique_ids)
    vals = torch.where(vals > 0, vals / penalty, vals * penalty)
    penalized.index_copy_(-1, unique_ids, vals)
    return penalized


def apply_no_repeat_ngram(
    logits: torch.Tensor, context_ids: list[int], ngram_size: int = 0
) -> torch.Tensor:
    """Ban any next token that would recreate an n-gram already present in context_ids."""
    if ngram_size < 2 or len(context_ids) < ngram_size - 1:
        return logits
    prefix = tuple(context_ids[-(ngram_size - 1) :])
    banned: set[int] = set()
    limit = len(context_ids) - ngram_size + 1
    for i in range(limit):
        if tuple(context_ids[i : i + ngram_size - 1]) == prefix:
            banned.add(context_ids[i + ngram_size - 1])
    if not banned or len(banned) >= logits.shape[-1]:
        return logits
    masked = logits.clone()
    idx = torch.tensor(sorted(banned), dtype=torch.long, device=logits.device)
    masked.index_fill_(-1, idx, float("-inf"))
    return masked


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    greedy: bool = False,
    generator: torch.Generator | None = None,
    repetition_penalty: float = 1.0,
    seen_token_ids: list[int] | set[int] | None = None,
    no_repeat_ngram_size: int = 0,
    context_ids: list[int] | None = None,
) -> int | torch.Tensor:
    """Sample next token ID(s) from 1D (V,) or 2D (B, V) logits."""
    if repetition_penalty != 1.0 and seen_token_ids:
        logits = apply_repetition_penalty(logits, seen_token_ids, repetition_penalty)
    if no_repeat_ngram_size >= 2 and context_ids is not None:
        logits = apply_no_repeat_ngram(logits, context_ids, no_repeat_ngram_size)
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
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    penalize_prompt: bool = True,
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
            seen_ids = window if penalize_prompt else generated
            next_id = sample_next_token(
                next_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                greedy=greedy,
                generator=generator,
                repetition_penalty=repetition_penalty,
                seen_token_ids=seen_ids,
                no_repeat_ngram_size=no_repeat_ngram_size,
                context_ids=context_ids,
            )
            generated.append(next_id)
            context_ids.append(next_id)
            if eos_id is not None and next_id == eos_id:
                break

    return generated


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sinh văn bản từ checkpoint GPT hoặc LSTM")
    parser.add_argument("--checkpoint", required=True, help="Đường dẫn file checkpoint (.pt)")
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Đường dẫn tokenizer.json đúng với checkpoint",
    )
    parser.add_argument("--prompt", required=True, help="Chuỗi văn bản mồi (prompt)")
    parser.add_argument("--max-new-tokens", type=int, default=100, help="Số token sinh tối đa")
    parser.add_argument("--temperature", type=float, default=0.8, help="Nhiệt độ lấy mẫu")
    parser.add_argument("--top-k", type=int, default=None, help="Lọc top-k token lớn nhất")
    parser.add_argument("--top-p", type=float, default=None, help="Lọc nucleus top-p")
    parser.add_argument("--greedy", action="store_true", help="Dùng giải mã tham lam (argmax)")
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="Hệ số phạt lặp token (>1.0 giảm lặp, vd: 1.15)",
    )
    parser.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=0,
        help="Chặn lặp cụm n-gram (0 = tắt, khuyến nghị 3)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Seed ngẫu nhiên")
    parser.add_argument("--num-samples", type=int, default=1, help="Số mẫu cần sinh")
    parser.add_argument("--device", default="auto", help="Thiết bị chạy: auto, cpu, cuda, ...")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    if args.num_samples < 1:
        raise ValueError("--num-samples phải >= 1")

    device_obj = resolve_device(args.device)
    model, ckpt_meta = load_checkpoint(args.checkpoint, device=device_obj)
    block_size = int(ckpt_meta["config"]["model"]["block_size"])

    tokenizer = Tokenizer.from_file(args.tokenizer)
    verify_checkpoint_fingerprints(
        ckpt_meta,
        tokenizer_sha256=sha256_file(args.tokenizer),
        vocab_size=tokenizer.get_vocab_size(),
        allow_missing=True,
    )
    prompt_ids = tokenizer.encode(args.prompt).ids
    if not prompt_ids:
        raise ValueError("Prompt sau khi mã hóa không có token nào")
    eos_id = tokenizer.token_to_id("<|endoftext|>")

    for i in range(args.num_samples):
        sample_seed = args.seed + i if args.seed is not None else None
        new_ids = generate(
            model=model,
            prompt_ids=prompt_ids,
            max_new_tokens=args.max_new_tokens,
            block_size=block_size,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            greedy=args.greedy,
            eos_id=eos_id,
            seed=sample_seed,
            device=device_obj,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
        )
        decoded = tokenizer.decode(prompt_ids + new_ids, skip_special_tokens=True)
        print(f"=== Mẫu {i + 1}/{args.num_samples} ===")
        print(decoded)

    return 0


if __name__ == "__main__":
    sys.exit(main())
