from __future__ import annotations

import json
from dataclasses import dataclass,field

from pathlib import Path

@dataclass
class ImageRecord:
    image_id: str
    path: str 
    thumbnail_path = ""
    metadata: dict = field(default_factory=dict)
    
@dataclass
class SearchResult:
    image_id: str
    score: float   # cosine simimiliarity
    path: str
    thumbnail_path: str
    caption: str = ""
    
    
    
def save_captions(records: list[ImageRecord], path: Path) -> None:
    
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [{"image_id": r.image_id, "caption": r.caption} for r in records if r.caption]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    
    
def load_captions(path: Path)->list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data:
        raise ValueError(f"No captions found XoXo in {path}")
    
    return data