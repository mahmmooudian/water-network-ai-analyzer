"""Immutable source manifests and cryptographic verification."""
from __future__ import annotations
import hashlib,json
from pathlib import Path

def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def canonical_hash(value) -> str:
    encoded=json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()

def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path: Path,value) -> None:
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")

def check_source(path: Path, entry: dict) -> None:
    path=Path(path)
    if not path.is_file() or path.stat().st_size!=entry["size_bytes"]:
        raise ValueError(f"Missing or size-mismatched benchmark source: {entry['network']}")
    if sha256_file(path)!=entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {entry['network']}")
