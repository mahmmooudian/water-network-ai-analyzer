"""Fetch only declared public benchmark pressure artifacts and verify their bytes."""
from __future__ import annotations
import urllib.request
from pathlib import Path
from .manifests import check_source,read_json

def fetch_sources(sources_path:Path,directory:Path) -> None:
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    for entry in read_json(sources_path):
        name=entry["network"]
        if Path(name).name!=name or not entry["url"].startswith("https://huggingface.co/datasets/rugds/ditec-wdn/resolve/"):
            raise ValueError("Unsupported source path.")
        path=directory/f"{name}.parquet"
        if path.is_file():
            check_source(path,entry);continue
        temp=path.with_suffix(".part")
        try:
            count=0
            with urllib.request.urlopen(entry["url"],timeout=90) as response,temp.open("wb") as f:
                for block in iter(lambda:response.read(1024*1024),b""):
                    count+=len(block)
                    if count>entry["size_bytes"]:raise ValueError("Source exceeded size manifest.")
                    f.write(block)
            check_source(temp,entry)
            temp.replace(path)
        finally:
            if temp.exists():temp.unlink()
