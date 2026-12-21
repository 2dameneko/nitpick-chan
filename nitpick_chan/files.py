"""
File discovery and tier parsing helpers.
"""

import re
from pathlib import Path
from typing import List, Union

from .constants import IMAGE_EXTS


def is_image_file(path: Union[str, Path]) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTS


def gather_files(input_path: Union[str, Path], recursive: bool = True) -> List[Path]:
    p = Path(input_path)
    if p.is_file():
        return [p] if is_image_file(p) else []
    if p.is_dir():
        if recursive:
            return sorted([f for f in p.rglob("*") if f.is_file() and is_image_file(f)])
        return sorted([f for f in p.iterdir() if f.is_file() and is_image_file(f)])
    return []


def parse_tier(folder_name: str) -> int:
    match = re.match(r"^(\d+)", folder_name.strip())
    return int(match.group(1)) if match else -1
