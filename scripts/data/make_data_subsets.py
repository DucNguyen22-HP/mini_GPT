import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


DEFAULT_DATA_DIR = Path("data/processed")
DEFAULT_MANIFEST_PATH = Path("results/data_subsets_manifest.json")
DEFAULT_DTYPE = np.dtype(np.uint16)
MAX_INLINE_DOC_INDICES = 100


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_doc_indices(indices: Sequence[int]) -> str:
    """Compute deterministic SHA-256 hex digest for a sequence of document indices."""
    payload = json.dumps([int(i) for i in indices], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_doc_spans(offsets_path: str | Path, total_tokens: int) -> np.ndarray:
    """
    Load document start offsets from a .npy file and return a (num_docs, 2) int64
    array of half-open token spans [start, end).

    Validates that spans are non-empty, contiguous, non-overlapping, and cover
    exactly [0, total_tokens).
    """
    if isinstance(total_tokens, bool) or not isinstance(total_tokens, (int, np.integer)) or total_tokens <= 0:
        raise ValueError(f"total_tokens must be a positive integer, got {total_tokens!r}")
    total_tokens = int(total_tokens)

    offsets = np.load(Path(offsets_path))
    if offsets.ndim != 1 or offsets.size == 0:
        raise ValueError(f"offsets must be a non-empty 1D array, got shape {offsets.shape}")
    if not np.issubdtype(offsets.dtype, np.integer):
        raise ValueError(f"offsets must have an integer dtype, got {offsets.dtype}")

    starts = offsets.astype(np.int64, copy=False)
    if starts[0] != 0:
        raise ValueError(f"First document offset must be 0, got {starts[0]}")
    if starts[-1] >= total_tokens:
        raise ValueError(
            f"Last document start offset ({starts[-1]}) must be < total_tokens ({total_tokens})"
        )
    if starts.size > 1 and not np.all(np.diff(starts) > 0):
        raise ValueError("Document offsets must be strictly increasing")

    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = total_tokens

    spans = np.column_stack((starts, ends))

    if spans[0, 0] != 0 or spans[-1, 1] != total_tokens:
        raise ValueError("Document spans do not cover [0, total_tokens)")
    if not np.all(spans[:, 1] > spans[:, 0]):
        raise ValueError("Document spans must all have positive length")
    if spans.shape[0] > 1 and not np.all(spans[1:, 0] == spans[:-1, 1]):
        raise ValueError("Document spans are not contiguous or overlap")
    if int(np.sum(spans[:, 1] - spans[:, 0])) != total_tokens:
        raise ValueError("Sum of document span lengths does not equal total_tokens")

    return spans


def format_fraction_tag(fraction: float) -> str:
    """Format a fraction (e.g. 0.1 -> '10', 0.3 -> '30', 0.125 -> '12p5') for filenames."""
    pct = fraction * 100.0
    rounded = round(pct)
    if abs(pct - rounded) < 1e-9:
        return str(int(rounded))
    return f"{pct:g}".replace(".", "p")


def select_nested_doc_indices(
    num_docs: int, fractions: Iterable[float], seed: int = 42
) -> dict[float, np.ndarray]:
    """
    Generate a single deterministic permutation of [0, num_docs) with
    numpy.random.default_rng(seed) and return sorted document index arrays
    for each requested fraction. Smaller fractions are strict prefixes of larger
    fractions in permutation order, so subsets are nested.
    """
    if num_docs <= 0:
        raise ValueError(f"num_docs must be positive, got {num_docs}")
    frac_list = [float(f) for f in fractions]
    if not frac_list:
        raise ValueError("fractions must be non-empty")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_docs)

    selections: dict[float, np.ndarray] = {}
    for frac in frac_list:
        if not (0.0 < frac <= 1.0):
            raise ValueError(f"Each fraction must be in (0, 1], got {frac}")
        n_docs = round(frac * num_docs)
        if not (1 <= n_docs <= num_docs):
            raise ValueError(
                f"Fraction {frac} yielded invalid document count {n_docs} for num_docs={num_docs}"
            )
        selections[frac] = np.sort(perm[:n_docs]).astype(np.int64)
    return selections


def write_subset_bin(
    tokens: np.ndarray,
    spans: np.ndarray,
    doc_indices: np.ndarray,
    out_path: Path,
    dtype: np.dtype = DEFAULT_DTYPE,
) -> tuple[int, str]:
    """
    Concatenate token spans for doc_indices (preserving original order and EOS)
    and write them to out_path with the specified dtype.
    Returns (num_tokens, sha256).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    total_written = 0

    with out_path.open("wb") as stream:
        for idx in doc_indices:
            start, end = int(spans[idx, 0]), int(spans[idx, 1])
            chunk = np.asarray(tokens[start:end], dtype=dtype)
            raw = chunk.tobytes()
            stream.write(raw)
            digest.update(raw)
            total_written += int(chunk.size)

    return total_written, digest.hexdigest()


def _format_manifest_path(path: Path) -> str:
    return path.as_posix()


def build_subsets(
    data_dir: str | Path,
    out_dir: str | Path | None = None,
    fractions: Sequence[float] = (0.1, 0.3),
    seed: int = 42,
    manifest_path: str | Path | None = DEFAULT_MANIFEST_PATH,
    dtype: np.dtype | type = DEFAULT_DTYPE,
) -> dict:
    """Build nested document-level training subsets and optionally write manifest JSON."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir) if out_dir is not None else data_dir / "subsets"
    np_dtype = np.dtype(dtype)

    train_bin_path = data_dir / "train.bin"
    offsets_path = data_dir / "train_offsets.npy"
    if not train_bin_path.exists():
        raise FileNotFoundError(f"Missing train.bin at {train_bin_path}")
    if not offsets_path.exists():
        raise FileNotFoundError(f"Missing train_offsets.npy at {offsets_path}")

    byte_size = train_bin_path.stat().st_size
    if byte_size % np_dtype.itemsize != 0:
        raise ValueError(
            f"train.bin size ({byte_size} bytes) is not a multiple of {np_dtype} itemsize ({np_dtype.itemsize})"
        )

    tokens = np.memmap(train_bin_path, dtype=np_dtype, mode="r")
    total_tokens = int(tokens.size)
    spans = load_doc_spans(offsets_path, total_tokens)
    num_docs = int(spans.shape[0])

    selections = select_nested_doc_indices(num_docs, fractions, seed=seed)
    source_sha256 = sha256_file(train_bin_path)

    subset_entries = []
    for frac in sorted(selections.keys()):
        doc_indices = selections[frac]
        tag = format_fraction_tag(frac)
        subset_path = out_dir / f"train_{tag}.bin"
        num_tokens, subset_sha256 = write_subset_bin(
            tokens, spans, doc_indices, subset_path, dtype=np_dtype
        )
        indices_list = [int(i) for i in doc_indices.tolist()]
        entry = {
            "fraction": float(frac),
            "num_docs": len(indices_list),
            "num_tokens": int(num_tokens),
            "sha256": subset_sha256,
            "path": _format_manifest_path(subset_path),
            "doc_indices_sha256": sha256_doc_indices(indices_list),
        }
        if len(indices_list) <= MAX_INLINE_DOC_INDICES:
            entry["doc_indices"] = indices_list
        subset_entries.append(entry)

    manifest = {
        "seed": int(seed),
        "source": {
            "train_bin": _format_manifest_path(train_bin_path),
            "offsets_file": _format_manifest_path(offsets_path),
            "dtype": np_dtype.name,
            "sha256": source_sha256,
            "num_docs": num_docs,
            "num_tokens": total_tokens,
        },
        "subsets": subset_entries,
    }

    if manifest_path is not None:
        manifest_file = Path(manifest_path)
        manifest_file.parent.mkdir(parents=True, exist_ok=True)
        manifest_file.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create nested document-level training subsets from train.bin and train_offsets.npy."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing train.bin and train_offsets.npy",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for document permutation (default: 42)",
    )
    parser.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=[0.1, 0.3],
        help="Subset fractions of documents (default: 0.1 0.3)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for subset .bin files (default: <data-dir>/subsets)",
    )
    parser.add_argument(
        "--manifest-path",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Path to write JSON manifest (default: results/data_subsets_manifest.json)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = build_subsets(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        fractions=args.fractions,
        seed=args.seed,
        manifest_path=args.manifest_path,
    )
    print(
        f"Source: {manifest['source']['num_docs']} docs, "
        f"{manifest['source']['num_tokens']:,} tokens, "
        f"sha256={manifest['source']['sha256']}"
    )
    for sub in manifest["subsets"]:
        print(
            f"Subset {sub['fraction']:.0%}: {sub['num_docs']} docs, "
            f"{sub['num_tokens']:,} tokens, sha256={sub['sha256']} -> {sub['path']}"
        )


if __name__ == "__main__":
    main()
