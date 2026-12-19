import torch
from torch import nn


class LSTMLM(nn.Module):
    """Causal LSTM language model matched in parameter scale to GPT-L."""

    def __init__(
        self,
        vocab_size: int,
        n_embd: int = 640,
        n_layer: int = 2,
        dropout: float = 0.3,
        block_size: int = 256,
    ):
        super().__init__()
        if min(vocab_size, n_embd, n_layer, block_size) < 1:
            raise ValueError("Model sizes must be positive")
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.block_size = block_size

        # Keep attribute name `embedding` so evaluate.py excludes `embedding.*` in non-embedding count.
        self.embedding = nn.Embedding(vocab_size, n_embd)
        self.emb_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            n_embd,
            n_embd,
            num_layers=n_layer,
            dropout=dropout if n_layer > 1 else 0.0,
            batch_first=True,
        )
        self.out_dropout = nn.Dropout(dropout)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        for name, param in self.lstm.named_parameters():
            if "bias" in name:
                with torch.no_grad():
                    param.zero_()
                    # PyTorch LSTM gates order: (input, forget, cell, output).
                    param[self.n_embd : 2 * self.n_embd].fill_(1.0)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        length = idx.shape[1]
        if not 1 <= length <= self.block_size:
            raise ValueError(f"Expected 1 to {self.block_size} input tokens per sequence")
        x = self.emb_dropout(self.embedding(idx))
        x, _ = self.lstm(x)
        x = self.out_dropout(x)
        return self.lm_head(x)
