"""Two-branch path sampling and image contact sheets for model input."""

from __future__ import annotations


from dataclasses import dataclass

from pathlib import Path

from typing import Any, Dict, List, Mapping, Sequence

from PIL import Image, ImageDraw


from three_hop_visual_qa import (
    _compact_grid_layout,
    _download_image,
    _load_bounded_thumbnail,
)


@dataclass(frozen=True)
class MotifV2Config:
    incident_scan_limit: int = 1200
    references_per_anchor: int = 3
    anchor_limit: int = 24
    structural_candidate_limit: int = 180
    sampled_path_limit: int = 18
    visual_attempt_limit: int = 3
    branch_scan_limit: int = 200
    confuser_limit: int = 6
    request_timeout: int = 60
    model_timeout: int = 90
    second_edge_limit: int = 12
    branch_similarity_min: float = 0.03
    branch_similarity_max: float = 0.90


def _render_candidate_sheet(
    rows: Sequence[Mapping[str, Any]], path: Path, image_dir: Path, timeout: int
) -> List[Dict[str, Any]]:
    if not 1 <= len(rows) <= 6:
        raise ValueError("candidate sheet requires 1-6 images")
    images, mapping = [], []
    for row in rows:
        local = image_dir / (str(row["image_key"]) + ".img")
        _download_image(str(row["public_image_url"]), local, timeout)
        images.append(_load_bounded_thumbnail(local, max_side=350))
        mapping.append({**dict(row), "local_path": str(local)})
    size, positions = _compact_grid_layout(
        [image.size for image in images], cols=3, gap=4
    )
    canvas = Image.new("RGB", size, (238, 238, 238))
    draw = ImageDraw.Draw(canvas, "RGBA")
    for image, (x, y), row in zip(images, positions, mapping):
        canvas.paste(image, (x, y))
        draw.rounded_rectangle(
            (x + 5, y + 5, x + 55, y + 30), radius=4, fill=(0, 0, 0, 180)
        )
        draw.text((x + 10, y + 9), str(row["slot"]), fill=(255, 255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="JPEG", quality=90)
    return mapping
