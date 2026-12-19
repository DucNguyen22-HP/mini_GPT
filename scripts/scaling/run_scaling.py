import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

import yaml


DEFAULT_SIZES = ("xs", "s", "m")
DEFAULT_SEEDS = (42, 43, 44)


@dataclass(frozen=True)
class ScalingRunSpec:
    name: str
    config_path: Path
    run_dir: Path
    log_path: Path
    cmd: list[str]
    action: str


def _last_logged_step(metrics_path: Path) -> int | None:
    if not metrics_path.exists():
        return None
    last_step: int | None = None
    with open(metrics_path, "r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if "step" in row:
                last_step = int(row["step"])
    return last_step


def determine_run_action(run_dir: Path, config_path: Path) -> str:
    """Return 'skip' if best.pt exists and metrics.jsonl reached max_steps; 'resume' if last.pt exists; else 'new'."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    max_steps = int(cfg["training"]["max_steps"])

    best_pt = run_dir / "best.pt"
    metrics_path = run_dir / "metrics.jsonl"
    last_step = _last_logged_step(metrics_path)
    if best_pt.exists() and last_step is not None and last_step >= max_steps:
        return "skip"

    if (run_dir / "last.pt").exists():
        return "resume"
    return "new"


def build_run_plan(
    sizes: tuple[str, ...] | list[str] = DEFAULT_SIZES,
    seeds: tuple[int, ...] | list[int] = DEFAULT_SEEDS,
    config_dir: str | Path = "configs/scaling",
    runs_root: str | Path = "runs/scaling",
    logs_root: str | Path = "logs",
    device: str = "auto",
) -> list[ScalingRunSpec]:
    """Build ordered list of subprocess commands for scaling runs."""
    cfg_base = Path(config_dir)
    runs_base = Path(runs_root)
    logs_base = Path(logs_root)

    plan: list[ScalingRunSpec] = []
    for size in sizes:
        for seed in seeds:
            name = f"{size}_seed{seed}"
            cfg_path = cfg_base / f"{name}.yaml"
            if not cfg_path.exists():
                raise FileNotFoundError(f"Không tìm thấy config '{cfg_path}'")
            run_dir = runs_base / name
            log_path = logs_base / f"scaling_{name}.log"

            action = determine_run_action(run_dir, cfg_path)
            cmd = [
                sys.executable,
                "train.py",
                "--config",
                str(cfg_path),
                "--run-dir",
                str(run_dir),
                "--device",
                device,
            ]
            if action == "resume":
                cmd.append("--resume")

            plan.append(
                ScalingRunSpec(
                    name=name,
                    config_path=cfg_path,
                    run_dir=run_dir,
                    log_path=log_path,
                    cmd=cmd,
                    action=action,
                )
            )
    return plan


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chạy tuần tự các thí nghiệm scaling XS/S/M x 3 seed")
    parser.add_argument("--only", default=None, help="Chỉ chạy cỡ mô hình: xs, s, m (hoặc cách nhau bằng dấu phẩy)")
    parser.add_argument("--seeds", default=None, help="Danh sách seed cách nhau bằng dấu phẩy (mặc định: 42,43,44)")
    parser.add_argument("--device", default="auto", help="Thiết bị chạy: auto, cpu, cuda")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ in lệnh, không chạy subprocess")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sizes = (
        DEFAULT_SIZES
        if args.only is None
        else [s.strip().lower() for s in args.only.split(",") if s.strip()]
    )
    seeds = (
        DEFAULT_SEEDS
        if args.seeds is None
        else [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    )

    plan = build_run_plan(sizes=sizes, seeds=seeds, device=args.device)
    for spec in plan:
        cmd_str = subprocess.list2cmdline(spec.cmd)
        if spec.action == "skip":
            print(f"[SKIP] {spec.name}: đã hoàn tất tại {spec.run_dir}")
            continue
        if args.dry_run:
            print(cmd_str)
            continue

        spec.log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[RUN:{spec.action}] {spec.name} -> log: {spec.log_path}", flush=True)
        with open(spec.log_path, "w", encoding="utf-8") as log_f:
            subprocess.run(spec.cmd, stdout=log_f, stderr=subprocess.STDOUT, check=True)
        print(f"[DONE] {spec.name}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
