"""Prepare the 310 referenced MMSearch-Plus questions in original row order."""
import argparse
import base64
import hashlib
import io
import json
import os
import sys
from pathlib import Path


DATASET_ID = "Cie1/MMSearch-Plus"
CANARY = "MMSearch-Plus"
IMAGE_FIELDS = tuple(f"img_{i}" for i in range(1, 6))


def decrypt_text(ciphertext_b64, password=CANARY):
    """Official MMSearch-Plus XOR/SHA-256 text decryption algorithm."""
    if not ciphertext_b64:
        return ciphertext_b64
    encrypted = base64.b64decode(ciphertext_b64)
    digest = hashlib.sha256(password.encode()).digest()
    key = digest * (len(encrypted) // len(digest)) + digest[:len(encrypted) % len(digest)]
    return bytes(a ^ b for a, b in zip(encrypted, key)).decode("utf-8")


def _as_pil(value):
    """Accept the representations returned by different datasets versions."""
    if value is None:
        return None
    if hasattr(value, "save") and hasattr(value, "convert"):
        return value
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            from PIL import Image
            return Image.open(io.BytesIO(value["bytes"]))
        if value.get("path"):
            from PIL import Image
            return Image.open(value["path"])
    raise TypeError(f"unsupported image value: {type(value).__name__}")


def _save_image(value, path):
    image = _as_pil(value)
    if image is None:
        return False
    # JPEG is compact and is already the runner's canonical input encoding.
    image.convert("RGB").save(path, format="JPEG", quality=95)
    return True


def prepare_dataset(dataset, out_path, images_dir):
    """Convert a loaded HF dataset. Kept separate so conversion is unit-testable."""
    out_path, images_dir = Path(out_path).resolve(), Path(images_dir).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    count = 0
    try:
        with tmp_path.open("w", encoding="utf-8") as fout:
            for idx, sample in enumerate(dataset):
                question = decrypt_text(sample.get("question"))
                answers = [decrypt_text(a) for a in (sample.get("answer") or []) if a]
                if not question:
                    raise ValueError(f"sample {idx} has an empty decrypted question")

                if idx == 246 and answers:
                    raise ValueError("Source row 246 has a reference. Use the documented dataset revision.")
                if not answers:
                    if idx != 246:
                        raise ValueError(f"Unexpected missing reference at source row {idx}")
                    continue

                images = []
                for image_no, field in enumerate(IMAGE_FIELDS, 1):
                    if sample.get(field) is None:
                        continue
                    image_path = images_dir / f"{idx:04d}_{image_no}.jpg"
                    if _save_image(sample[field], image_path):
                        images.append(str(image_path))
                expected = int(sample.get("num_images") or 0)
                if len(images) != expected:
                    raise ValueError(f"sample {idx}: expected {expected} images, wrote {len(images)}")

                record = {
                    "id": idx,
                    "question": question,
                    "images": images,
                    "answer": answers[0],
                    "answer_aliases": answers,
                    "has_ground_truth": bool(answers),
                    "num_images": expected,
                    "category": sample.get("category", ""),
                    "difficulty": sample.get("difficulty", ""),
                    "subtask": sample.get("subtask", ""),
                    "arxiv_id": decrypt_text(sample.get("arxiv_id")),
                    "video_url": decrypt_text(sample.get("video_url")),
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
        if count != 310 or idx != 310:
            raise ValueError(f"Expected 310 scored questions, got {count}")
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        raise
    return count


def load_local_arrow(raw_dir):
    """Yield Python records from the locally downloaded HF Arrow shards."""
    try:
        import pyarrow.ipc as ipc
    except ImportError as exc:
        raise RuntimeError(
            "reading local Arrow files requires pyarrow; use a Python installation that has it"
        ) from exc
    shards = sorted(Path(raw_dir).rglob("data-*.arrow"))
    if not shards:
        raise FileNotFoundError(f"no data-*.arrow files found under {raw_dir}")
    for shard in shards:
        with ipc.open_stream(shard) as reader:
            for batch in reader:
                yield from batch.to_pylist()


def main(argv=None):
    here = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Convert local MMSearch-Plus Arrow into runner JSONL")
    parser.add_argument("--raw-dir", default=str(here / "data" / "MMSearch-Plus" / "raw"),
                        help="directory containing the official Arrow shards")
    parser.add_argument("--out", default=str(here / "data" / "mmsearch_plus.jsonl"))
    parser.add_argument("--images-dir", default=str(here / "data" / "MMSearch-Plus" / "images"))
    parser.add_argument("--force", action="store_true", help="rebuild an existing JSONL")
    args = parser.parse_args(argv)

    if os.path.isfile(args.out) and not args.force:
        with open(args.out, encoding="utf-8") as f:
            count = sum(1 for line in f if line.strip())
        print(f"[skip] {args.out} already exists ({count} rows); pass --force to rebuild")
        return 0
    try:
        count = prepare_dataset(load_local_arrow(args.raw_dir), args.out, args.images_dir)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2
    print(f"[done] wrote {count} rows to {Path(args.out).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
