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
