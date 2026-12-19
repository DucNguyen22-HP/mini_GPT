import copy
from pathlib import Path

import yaml


SIZES = ("xs", "s", "m")
SEEDS = (42, 43, 44)


def generate_scaling_configs(
    base_dir: str | Path = "configs",
    out_dir: str | Path = "configs/scaling",
    sizes: tuple[str, ...] = SIZES,
    seeds: tuple[int, ...] = SEEDS,
) -> list[Path]:
    """Generate per-seed scaling YAML configs from base gpt_{xs,s,m}.yaml files."""
    base_path = Path(base_dir)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for size in sizes:
        src_path = base_path / f"gpt_{size}.yaml"
        base_cfg = yaml.safe_load(src_path.read_text(encoding="utf-8"))
        for seed in seeds:
            cfg = copy.deepcopy(base_cfg)
            cfg["training"]["seed"] = int(seed)
            out_path = target_dir / f"{size}_seed{seed}.yaml"
            header = f"# sinh tự động từ {src_path.as_posix()} (seed={seed})\n"
            body = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
            out_path.write_text(header + body, encoding="utf-8")
            written.append(out_path)
    return written


def main() -> int:
    files = generate_scaling_configs()
    print(f"Đã sinh {len(files)} file config tại configs/scaling/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
