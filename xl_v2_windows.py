"""Deterministic, resumable next-token windows over shuffled complete documents."""

from pathlib import Path

import numpy as np
import torch


class DocumentWindows:
    def __init__(self, bin_path, offsets_path, domains_path, block_size, seed):
        self.data = np.memmap(Path(bin_path), dtype="<u2", mode="r")
        self.total_tokens = len(self.data)
        self.block_size = block_size
        self.offsets = np.load(offsets_path, allow_pickle=False)
        self.domains = np.load(domains_path, allow_pickle=False)
        self.seed = seed
        self.epoch = 0
        self.cursor = 0
        self._cached_epoch = None
        if (self.offsets.ndim != 1 or self.domains.ndim != 1
            or len(self.offsets) != len(self.domains) + 1 or not len(self.domains)
            or self.offsets.dtype.kind not in "iu" or self.domains.dtype.kind not in "iu"
            or self.offsets[0] != 0 or self.offsets[-1] != self.total_tokens
            or np.any(np.diff(self.offsets.astype(np.int64)) < 2)):
            raise ValueError("Invalid document offsets or domains")
        sizes = np.diff(self.offsets.astype(np.int64))
        if np.any(self.data[self.offsets[1:] - 1] != 0) or np.count_nonzero(self.data == 0) != len(sizes):
            raise ValueError("Document offsets must match the EOS markers")
        if max(self.domains) >= 255 or min(self.domains) < 0:
            raise ValueError("Document domain IDs must be in [0, 255)")
        self.domain_count = int(max(self.domains)) + 1
        self.last_counts = np.zeros(self.domain_count, dtype=np.int64)

    def __len__(self):
        return max(0, self.total_tokens - self.block_size)

    def state_dict(self):
        return {"epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, state):
        epoch, cursor = state["epoch"], state["cursor"]
        if type(epoch) is not int or epoch < 0 or type(cursor) is not int or not 0 <= cursor < self.total_tokens:
            raise ValueError("Invalid document sampler cursor")
        self.epoch, self.cursor = epoch, cursor

    def _load_epoch(self, epoch):
        if epoch == self._cached_epoch:
            return
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
        order = rng.permutation(len(self.domains))
        self._tokens = np.empty(self.total_tokens, dtype="<u2")
        self._domain_ids = np.empty(self.total_tokens, dtype=np.uint8)
        destination = 0
        for index in order:
            start, end = self.offsets[index:index + 2]
            stop = destination + end - start
            self._tokens[destination:stop] = self.data[start:end]
            self._domain_ids[destination:stop] = self.domains[index]
            destination = stop
        self._cached_epoch = epoch

    def get_batch(self, batch_size, device="cpu"):
        count = batch_size * self.block_size
        token_ids = np.empty(count + 1, dtype=np.int64)
        label_ids = np.empty(count + 1, dtype=np.uint8)
        position = 0
        epoch, cursor = self.epoch, self.cursor
        while position <= count:
            self._load_epoch(epoch)
            size = min(count + 1 - position, self.total_tokens - cursor)
            token_ids[position:position + size] = self._tokens[cursor:cursor + size]
            label_ids[position:position + size] = self._domain_ids[cursor:cursor + size]
            position += size
            cursor += size
            if cursor == self.total_tokens:
                epoch, cursor = epoch + 1, 0
        epochs, self.cursor = divmod(self.cursor + count, self.total_tokens)
        self.epoch += epochs
        self.last_counts = np.bincount(label_ids[1:], minlength=self.domain_count)
        x = torch.from_numpy(token_ids[:-1].reshape(batch_size, self.block_size).copy())
        y = torch.from_numpy(token_ids[1:].reshape(batch_size, self.block_size).copy())
        if torch.device(device).type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        return x, y
