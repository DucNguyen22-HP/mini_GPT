import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import sys


def _load_jsonl(path: str | Path) -> list[dict]:
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            records.append(json.loads(stripped))
    return records


def make_blind_eval(
    samples_path: str | Path,
    models: list[str],
    settings: list[str],
    seed: int = 42,
    outdir: str | Path = "blind",
) -> dict[str, dict]:
    """Select one sample per (model, setting, prompt_id), shuffle, and write blind eval files."""
    model_set = set(models)
    setting_set = set(settings)
    records = _load_jsonl(samples_path)

    grouped: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for rec in records:
        m = str(rec["model"])
        s = str(rec["setting"])
        if m in model_set and s in setting_set:
            grouped[(m, s, int(rec["prompt_id"]))].append(rec)

    if not grouped:
        raise ValueError("Không tìm thấy mẫu nào khớp với models và settings đã chỉ định")

    rng = random.Random(seed)
    selected: list[dict] = []
    for key in sorted(grouped.keys()):
        candidates = sorted(grouped[key], key=lambda r: int(r["sample_idx"]))
        selected.append(rng.choice(candidates))

    rng.shuffle(selected)

    out_path = Path(outdir)
    out_path.mkdir(parents=True, exist_ok=True)

    key_map: dict[str, dict] = {}
    items_path = out_path / "items.csv"
    template_path = out_path / "ratings_template.csv"
    key_path = out_path / "key.json"

    with (
        open(items_path, "w", encoding="utf-8", newline="") as items_f,
        open(template_path, "w", encoding="utf-8", newline="") as tmpl_f,
    ):
        items_writer = csv.writer(items_f)
        tmpl_writer = csv.writer(tmpl_f)
        items_writer.writerow(["item_id", "text"])
        tmpl_writer.writerow(["item_id", "fluency", "grammar", "coherence"])

        for idx, rec in enumerate(selected, start=1):
            item_id = f"item_{idx:03d}"
            items_writer.writerow([item_id, rec["text"]])
            tmpl_writer.writerow([item_id, "", "", ""])
            key_map[item_id] = {
                "model": str(rec["model"]),
                "setting": str(rec["setting"]),
                "prompt_id": int(rec["prompt_id"]),
                "sample_idx": int(rec["sample_idx"]),
            }

    key_path.write_text(json.dumps(key_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return key_map


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Công cụ tạo bộ chấm mù và tính điểm đồng thuận")
    subparsers = parser.add_subparsers(dest="command", required=True)

    make_parser = subparsers.add_parser("make", help="Tạo items.csv, ratings_template.csv và key.json")
    make_parser.add_argument("--samples", required=True, help="Đường dẫn file JSONL mẫu")
    make_parser.add_argument("--models", required=True, help="Danh sách model cách nhau bằng dấu phẩy")
    make_parser.add_argument("--settings", required=True, help="Danh sách setting cách nhau bằng dấu phẩy")
    make_parser.add_argument("--seed", type=int, default=42, help="Seed trộn ngẫu nhiên")
    make_parser.add_argument("--outdir", default="blind", help="Thư mục đầu ra")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "make":
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        settings = [s.strip() for s in args.settings.split(",") if s.strip()]
        key_map = make_blind_eval(
            samples_path=args.samples,
            models=models,
            settings=settings,
            seed=args.seed,
            outdir=args.outdir,
        )
        print(f"Đã tạo {len(key_map)} item chấm mù tại '{args.outdir}'")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
