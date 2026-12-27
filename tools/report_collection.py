"""Recompute the Castle5000 collection statistics using the supplied index and captions."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

import torch  # Load before FAISS on Windows.
import faiss
import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "runtime-data"


def seconds(name):
    hour, offset = Path(name).stem.split("_")
    return int(hour) * 3600 + int(offset)


def clock(t):
    return f"{t // 3600:02}:{t // 60 % 60:02}:{t % 60:02}"


def similarities(vectors):
    # Keep the original random sample, but avoid materializing 200,000 full vectors at once.
    a, b = np.random.default_rng(0).integers(0, len(vectors), (2, 200_000))
    scores = np.empty(len(a), dtype=np.float32)
    for start in range(0, len(a), 1024):
        block = slice(start, start + 1024)
        scores[block] = (vectors[a[block]] * vectors[b[block]]).sum(axis=1)
    return np.median(scores[a != b])


def main():
    ids = json.loads((DATA / "ids.json").read_text(encoding="utf-8"))
    with (DATA / "image-metadata/metadata.jsonl").open(encoding="utf-8") as stream:
        metadata = {r["image_id"]: r["metadata"] for r in map(json.loads, stream)}
    index = faiss.read_index(str(DATA / "index.faiss"))
    if set(ids) != set(metadata) or len(ids) != len(metadata) or len(ids) != index.ntotal:
        raise ValueError("Index, image IDs and metadata must cover the same collection")
    vectors = index.reconstruct_n(0, index.ntotal)
    positions = {name: i for i, name in enumerate(ids)}
    names = sorted(ids, key=seconds)
    sizes = Counter()
    total = 0
    for name in names:
        path = DATA / "images" / name
        total += path.stat().st_size
        with Image.open(path) as image:
            sizes[image.size] += 1
    times = list(map(seconds, names))
    gaps = np.diff(times)
    hours = Counter(name[:2] for name in names)
    print("Image sizes", dict(sizes), "GB", round(total / 1e9, 2))
    print("Time range", clock(times[0]), clock(times[-1]), "per hour", min(hours.values()), max(hours.values()))
    print("Gap in seconds (median/max)", np.median(gaps), max(gaps))
    people = {n: metadata[n]["people_count_estimate"] for n in names if metadata[n]["frame_type"] == "scene"}
    cards = Counter(clock(seconds(n))[:5] for n in names if n not in people)
    print("Scenes", len(people), "cards", cards.total(), dict(cards))
    counts = list(people.values())
    print("People (min/median/max)", min(counts), median(counts), max(counts),
          "empty", counts.count(0), "5+", sum(x >= 5 for x in counts))
    for hour in hours:
        values = [v for n, v in people.items() if n[:2] == hour]
        if values:
            print(hour, "mean", round(mean(values), 2), "empty", f"{values.count(0) / len(values):.0%}")
    scenes = vectors[[positions[n] for n in people]]
    print("Cosine medians for consecutive scenes, random scenes and random frames:",
          np.median((scenes[:-1] * scenes[1:]).sum(1)), similarities(scenes), similarities(vectors))


if __name__ == "__main__":
    main()
