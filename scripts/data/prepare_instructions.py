import json
import argparse
import unicodedata
from pathlib import Path

CANDIDATE_DATASETS = [
    ("bkai-foundation-models/vi-alpaca", "train"),
    ("vilm/vietnamese-alpaca", "train"),
    ("5CD-AI/Vietnamese-395k-open-hermes", "train"),
]


def norm_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip()


def extract_pair(item: dict):
    """Trích xuất (instruction, output) từ các schema phổ biến trên Hugging Face."""
    if "instruction" in item and "output" in item:
        inst = norm_nfc(item.get("instruction", ""))
        inp = norm_nfc(item.get("input", ""))
        out = norm_nfc(item.get("output", ""))
        if inp:
            inst = f"{inst}\n{inp}"
        return inst, out
    if "conversations" in item and isinstance(item["conversations"], list):
        convs = item["conversations"]
        if len(convs) >= 2:
            inst = norm_nfc(convs[0].get("value", ""))
            out = norm_nfc(convs[1].get("value", ""))
            return inst, out
    return "", ""


def generate_instruction_dataset(
    output_path: Path,
    heldout_path: Path,
    tok_path: Path,
    num_samples: int = 3500,
    heldout_size: int = 20,
    max_tokens: int = 256,
):
    """Tải tập hỏi-đáp tiếng Việt thật từ Hugging Face, lọc <= 256 token, chuẩn hóa NFC và tách 20 câu held-out."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[!] Chưa cài đặt thư viện 'datasets'. Vui lòng chạy: pip install datasets")
        return

    tokenizer = None
    if tok_path.exists():
        try:
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(tok_path))
        except Exception:
            pass

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_needed = num_samples + heldout_size
    samples = []
    seen = set()

    for repo_id, split in CANDIDATE_DATASETS:
        print(f"[*] Đang thử tải từ Hugging Face: {repo_id} ({split})...")
        try:
            ds = load_dataset(repo_id, split=split, streaming=True)
            for item in ds:
                inst, out = extract_pair(item)
                if not inst or not out or len(out) < 10:
                    continue
                lower_pair = (inst + " " + out).lower()
                if any(tok in lower_pair for tok in ("def ", "import ", "print(", "return ", "```", "<html>")):
                    continue
                if inst in seen:
                    continue
                formatted = f"### Câu hỏi: {inst}\n### Trả lời: {out}<|endoftext|>"
                if tokenizer is not None:
                    if len(tokenizer.encode(formatted).ids) > max_tokens:
                        continue
                elif len(formatted) > 600:
                    continue
                seen.add(inst)
                samples.append({
                    "instruction": inst,
                    "output": out,
                    "formatted_text": formatted,
                })
                if len(samples) >= total_needed:
                    break
            if samples:
                print(f"[+] Đã lấy {len(samples)} mẫu từ {repo_id}")
                break
        except Exception as e:
            print(f"[!] Không tải được {repo_id}: {e}")

    if not samples:
        print("[!] Không tải được dataset nào từ Hugging Face.")
        return

    heldout_samples = samples[:heldout_size]
    train_samples = samples[heldout_size:]

    with open(output_path, "w", encoding="utf-8") as f:
        for item in train_samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(heldout_path, "w", encoding="utf-8") as f:
        for item in heldout_samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[+] Đã lưu {len(train_samples)} mẫu train tại: {output_path}")
    print(f"[+] Đã lưu {len(heldout_samples)} mẫu held-out tại: {heldout_path}")


def main():
    parser = argparse.ArgumentParser(description="Tạo tập dữ liệu Instruction-Tuning tiếng Việt (Thành viên 1)")
    parser.add_argument("--output", type=str, default="data/instructions.jsonl", help="Đường dẫn file jsonl train")
    parser.add_argument("--heldout", type=str, default="data/instruct_heldout.jsonl", help="Đường dẫn 20 câu held-out")
    parser.add_argument("--tokenizer", type=str, default="data/processed/tokenizer.json", help="Đường dẫn tokenizer.json")
    parser.add_argument("--num_samples", type=int, default=3500, help="Số lượng mẫu hỏi-đáp train")
    parser.add_argument("--heldout_size", type=int, default=20, help="Số lượng câu hỏi held-out")
    args = parser.parse_args()

    generate_instruction_dataset(
        Path(args.output),
        Path(args.heldout),
        Path(args.tokenizer),
        num_samples=args.num_samples,
        heldout_size=args.heldout_size,
    )


if __name__ == "__main__":
    main()

