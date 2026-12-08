"""Prepare the official BrowseComp-V3 questions and local image paths."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

PASSPHRASE = "A_Visual_Vertical_Verifiable_Benchmark_for_Multimodal_Browsing_Agents"


def prepare(source, output):
    source = source.resolve()
    sys.path.insert(0, str(source / "scripts"))
    from encryption_utils import decrypt_text, derive_key

    key = derive_key(PASSPHRASE)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            count = 0
            with (source / "data/train.jsonl").open(encoding="utf-8") as records:
                for line in records:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    images = []
                    paths = item.get("image_paths") or []
                    for relative in json.loads(paths) if isinstance(paths, str) else paths:
                        path = (source / relative).resolve()
                        if not path.is_relative_to(source) or not path.is_file():
                            raise ValueError(f"Missing benchmark image for row {count}")
                        images.append(str(path))
                    row = {"id": item.get("id", count), "images": images}
                    for field in ("question", "answer"):
                        row[field] = decrypt_text(json.loads(item["encrypted_" + field]), key)
                        if not row[field]:
                            raise ValueError(f"Missing {field} in row {count}")
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
            if count != 300:
                raise ValueError(f"Expected 300 questions, got {count}")
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, output)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(f"Prepared {prepare(args.src, args.out)} questions")
