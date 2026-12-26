"""Prepare Castle Local from the public Castle5000 archives and model files."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile

from castle.catalog import EXTENSIONS
from castle.config import load_config
from castle.siglip2 import TOKENIZER_NAME, WEIGHTS_NAME


ASSETS = (
    (WEIGHTS_NAME,
     "https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-384/resolve/"
     "fec784dabb3081a5f101fc74eefaf9d1ed08237b/open_clip_model.safetensors",
     4544235176, "8ceec00df3c462d155d172933339cd9178a86bfab72f4458dbe84bd54f5ad026"),
    (TOKENIZER_NAME, "https://storage.googleapis.com/big_vision/gemma_tokenizer.model",
     4241111, "6969e64047744a44bb3abfb5c50f8de0f7ed8b571d5444426ef931f651d1a0ef"),
)
RELEASE_URL = "https://media.githubusercontent.com/media/nguyenanfms/castle5000-image-retrieval/ae08357/runtime/"
RELEASE_ARCHIVES = (
    ("castle5000-media.zip", 1350345209, "8447f640836220a9a1689f0426b45e3e0f8d3d274cbe69d796942cfa64f4d145"),
    ("castle5000-siglip2.zip", 729284236, "20c71ceb1b435400e811c0a0e59568661941bf76c5da6a8008f8d88b0dc2d973"),
)
FRAME = re.compile(r"[0-9]{2}_[0-9]+\.jpg")


def archive(path):
    if not path.is_file() or path.stat().st_size < 1024:
        raise ValueError(f"Missing Git LFS archive: {path}. Fetch the two archives listed in the README.")
    return ZipFile(path)


def extract(bundle, entry, destination):
    info = bundle.getinfo(entry)
    if destination.is_file() and destination.stat().st_size == info.file_size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    with bundle.open(info) as source, partial.open("wb") as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)
    partial.replace(destination)


def download(url, destination, size, sha256):
    if destination.is_file() and destination.stat().st_size == size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if partial.is_file() and partial.stat().st_size > size:
        partial.unlink()
    # Start a new curl process per attempt so it resumes from the bytes
    # written by the last attempt, including when the connection stalled.
    for _ in range(5):
        if partial.is_file() and partial.stat().st_size == size:
            break
        subprocess.run(["curl.exe", "--fail", "--location", "--connect-timeout", "30",
                        "--speed-limit", "1024", "--speed-time", "45",
                        "--continue-at", "-", "--output", str(partial), url], check=False)
    if not partial.is_file() or partial.stat().st_size != size:
        raise OSError(f"Incomplete download for {destination.name}; rerun setup to resume.")
    with partial.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != sha256:
            partial.unlink()
            raise ValueError(f"Checksum mismatch for {destination.name}; retry the download.")
    partial.replace(destination)


def prepare(cfg, runtime, *, download_models=True):
    if cfg.siglip2_dir is None or cfg.image_metadata_dir is None:
        raise ValueError("Set siglip2_dir and image_metadata_dir in config.json.")
    print("Checking the Castle5000 release archives...", flush=True)
    with archive(runtime / "castle5000-siglip2.zip") as indexes, archive(runtime / "castle5000-media.zip") as media:
        ids = json.loads(indexes.read("ids.json"))
        if len(ids) != 5000 or len(set(ids)) != 5000 or not all(FRAME.fullmatch(item) for item in ids):
            raise ValueError("The SigLIP 2 release must contain 5,000 unique frame IDs.")
        image_entries = [name for name in media.namelist() if name.startswith("images/") and not name.endswith("/")]
        if len(image_entries) != len(ids) or set(image_entries) != {f"images/{item}" for item in ids}:
            raise ValueError("The image archive does not match the SigLIP 2 frame IDs.")
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        existing = [p for p in cfg.data_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS]
        if any(p.parent != cfg.data_dir for p in existing):
            # Preserve the original Batch layout when the operator has already supplied it.
            if len(existing) != len(ids) or {p.name for p in existing} != set(ids):
                raise ValueError("Existing Batch folders must contain all 5,000 original frames exactly once.")
        else:
            if {p.name for p in existing} - set(ids):
                raise ValueError("The data directory contains images outside the Castle5000 release.")
            for item in ids:
                extract(media, f"images/{item}", cfg.data_dir / item)

        exclusions = cfg.data_dir / "exclude.txt"
        if not exclusions.exists():
            lines = (cfg.root / "evaluation/calibration_exclusions.txt").read_text(encoding="utf-8-sig").splitlines()
            exclusions.write_text("\n".join(Path(line).name for line in lines if line and not line.startswith("#")) + "\n",
                                  encoding="utf-8")
        for entry in ("ids.json", "index.faiss", "regions-siglip2/text_parity.json"):
            extract(indexes, entry, cfg.siglip2_dir / Path(entry).name)
        for name in ("metadata.jsonl", "manifest.json", "missing.json"):
            extract(indexes, f"image-metadata/{name}", cfg.image_metadata_dir / name)

    for name, url, size, checksum in ASSETS:
        destination = cfg.siglip2_dir / name
        if download_models and not destination.is_file():
            download(url, destination, size, checksum)
        if not destination.is_file():
            raise FileNotFoundError(f"Missing SigLIP 2 asset: {destination}")
    print(f"Release prepared: {len(ids)} images, SigLIP 2 and shared metadata.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--runtime", type=Path, help="Folder containing the two Git LFS archives.")
    parser.add_argument("--offline", action="store_true", help="Use SigLIP 2 model files already on disk.")
    parser.add_argument("--fetch-archives", action="store_true", help="Fetch missing archives from the public GitHub CDN.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    runtime = args.runtime or cfg.root.parent / "runtime"
    if args.fetch_archives:
        for name, size, checksum in RELEASE_ARCHIVES:
            download(RELEASE_URL + name, runtime / name, size, checksum)
    prepare(cfg, runtime, download_models=not args.offline)
