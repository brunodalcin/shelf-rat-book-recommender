"""Reads and writes compressed JSON files, since the host limits the size of the site."""

import gzip
import json
from pathlib import Path


def read_json(path: Path):
    return json.loads(gzip.decompress(path.read_bytes()))


def write_json(path: Path, content) -> None:
    text = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    # without the time, the same content always makes the same file
    path.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
