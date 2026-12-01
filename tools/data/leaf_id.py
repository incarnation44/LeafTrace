"""PlantVillage 파일명 -> 독립 잎 ID. 못 찾으면 None(평가 세트 금지, train 전용)."""
from __future__ import annotations

import json
import re
from pathlib import Path


def load_map(path: str | Path) -> dict[str, list[str]]:
    """Load PlantVillage leaf-map.json mapping."""
    with Path(path).open(encoding="utf-8") as fp:
        return json.load(fp)


def canonical_stem(filename: str) -> str:
    """Normalize color and segmented filenames to a shared stem for pair matching."""
    stem = Path(filename).stem
    if stem.lower().endswith("_final_masked"):
        stem = stem[: -len("_final_masked")]
    return stem.lower()


def leaf_id(filename: str, cls: str, leaf_map: dict[str, list[str]]) -> str | None:
    """Resolve a unique leaf identifier for a PlantVillage filename, or None if unmatched."""
    key = filename.split("___")[-1].rsplit(".", 1)[0].lower()
    key = re.sub(r"\s+", " ", key).strip()
    if cls == "Tomato___Target_Spot":  # 파일은 com.g_tgs_fl, 표는 com.g_fl
        key = key.replace("com.g_tgs_fl", "com.g_fl")
    hit = [v for v in leaf_map.get(key, []) if v.startswith(f"{cls}:::")]
    return hit[0] if len(hit) == 1 else None
