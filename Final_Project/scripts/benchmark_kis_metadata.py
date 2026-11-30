"""Evaluate person-aware metadata on fixed and expanded KIS candidate pools."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np

from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from castle.structured_metadata import build_structured_metadata, structured_rows
from scripts.benchmark_kis_replay import (DEPTH, DRAWS, SEED, LEVELS, best_rank, compare_hits, hybrid,
                                         read_json, score_order)
from scripts.benchmark_kis_sequences import SECONDS


def rss_mib():
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / 2**20


def summarize(rows):
    result = {}
    previous_method = {"flat": "flat", "fielded": "flat", "same_person": "fielded",
                       "ownership": "same_person", "expanded": "ownership"}
    for level in SECONDS:
        group = [row for row in rows if row["second"] == level]
        ids = [row["case_id"] for row in group]
        draw = np.random.default_rng(SEED).integers(len(ids), size=(DRAWS, len(ids)))
        for method in group[0]["rank"]:
            rank = np.array([row["rank"][method] or DEPTH + 1 for row in group])
            flat = np.array([row["rank"]["flat"] or DEPTH + 1 for row in group])
            reference = np.array([row["rank"][previous_method[method]] or DEPTH + 1 for row in group])
            result.setdefault(level, {})[method] = {
                "hits": {k: int((rank <= k).sum()) for k in LEVELS},
                "vs_flat": {k: compare_hits(flat <= k, rank <= k, ids, draw) for k in (24, 100, DEPTH)},
                "vs_previous": {k: compare_hits(reference <= k, rank <= k, ids, draw) for k in (24, 100, DEPTH)},
            }
    return result


def load_scorer(index):
    cfg = index.cfg
    flat = index.metadata_matcher
    if flat is None:
        raise ValueError(f"Metadata is unavailable: {index.metadata_error}")
    names = list(flat.ids)
    source_file = cfg.image_metadata_dir / "metadata.jsonl"
    start = time.perf_counter()
    memory_before = rss_mib()
    metadata = structured_rows(source_file, names)
    if any("relations" in row for row in metadata):
        raise ValueError("Metadata now contains explicit relations; audit their schema before this benchmark.")
    scorer = build_structured_metadata(flat, metadata)
    build_seconds = time.perf_counter() - start
    memory_after = rss_mib()
    audit = {
        "matched_frames": len(metadata), "people": len(scorer.owner),
        "people_with_position": sum(bool(p["position"]) for row in metadata for p in row["people"]),
        "people_with_holding": sum(bool(p["holding"]) for row in metadata for p in row["people"]),
        "frames_with_visible_text": sum(bool(row["visible_text"]) for row in metadata),
        "metadata_bytes": source_file.stat().st_size,
        "metadata_sha256": hashlib.sha256(source_file.read_bytes()).hexdigest(),
        "build_seconds": build_seconds,
        "rss_mib_before": memory_before, "rss_mib_after": memory_after,
    }
    return scorer, audit


def run(source, out, encoder="clip"):
    manifest = read_json(source / "manifest.json")
    cfg = load_config()
    index = SearchIndex(cfg)
    flat = index.metadata_matcher
    names = [record["filename"] for record in manifest["records"]]
    if (manifest["generation"] != index.stats["generation"] or flat is None or
            list(flat.ids) != names or set(manifest["hidden_test_cards"]) != index.hidden_filenames):
        raise ValueError("Score export and current image or metadata IDs differ.")
    eligible = np.array([i for i, name in enumerate(names) if name not in index.hidden_filenames])
    scorer, audit = load_scorer(index)
    with np.load(source / "scores.npz", allow_pickle=False) as archive:
        clip, siglip, matches = (archive[field] for field in ("clip", "siglip", "bm25_match"))
    dense, other_dense = (clip, siglip) if encoder == "clip" else (siglip, clip)
    weight = manifest["metadata_weight"]
    rows = []
    i = 0
    for case in manifest["cases"]:
        targets = set(case["targets"])
        for second, query in zip(SECONDS, case["queries"], strict=True):
            current = flat.match(query)
            if not np.array_equal(matches[i], current):
                raise ValueError(f"Flat BM25 differs from the saved run at {case['id']}/{second}s")
            original = hybrid(dense[i], current, weight)
            other = hybrid(other_dense[i], current, weight)
            fixed = np.union1d(*[eligible[score_order(score[eligible])[:DEPTH]] for score in (original, other)])
            start = time.perf_counter()
            fielded, actor, ownership, clauses = scorer.match(query, current)
            elapsed_ms = (time.perf_counter() - start) * 1000
            lexical = eligible[score_order(ownership[eligible])[:DEPTH]]
            expanded = np.union1d(fixed, lexical)
            values = {"flat": original, "fielded": hybrid(dense[i], fielded, weight),
                      "same_person": hybrid(dense[i], actor, weight), "ownership": hybrid(dense[i], ownership, weight)}
            rank = {name: best_rank(fixed[score_order(scores[fixed])[:DEPTH]], targets)
                    for name, scores in values.items()}
            rank["expanded"] = best_rank(expanded[score_order(values["ownership"][expanded])[:DEPTH]], targets)
            corpus_rank = {name: best_rank(eligible[score_order(scores[eligible])[:DEPTH]], targets)
                           for name, scores in values.items()}
            rows.append({
                "case_id": case["id"], "cohort": case["case_set"], "split": case["split"],
                "second": second, "query": query, "clauses": clauses, "rank": rank,
                "corpus_rank": corpus_rank, "ms": elapsed_ms,
                "fixed_size": len(fixed), "expanded_size": len(expanded),
                "fixed_has_target": any(item in targets for item in fixed),
                "expanded_has_target": any(item in targets for item in expanded),
            })
            i += 1
    groups = {"all": rows}
    for field in ("cohort", "split"):
        for label in {row[field] for row in rows}:
            groups[label] = [row for row in rows if row[field] == label]
    report = {"generation": manifest["generation"], "encoder": encoder, "indexed": len(names), "eligible": len(eligible),
              "audit": audit, "p50_p95_ms": np.percentile([row["ms"] for row in rows], [50, 95]).tolist(),
              "summary": {label: summarize(group) for label, group in groups.items()},
              "corpus_summary": {label: summarize([{**row, "rank": row["corpus_rank"]} for row in group])
                                 for label, group in groups.items()}, "rows": rows}
    atomic_json(out, report)
    print(f"Verified {len(rows)} cached baseline rows, wrote {out}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="KIS replay manifest and score directory.")
    parser.add_argument("--encoder", choices=("clip", "siglip"), default="clip")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.scores, args.out, args.encoder)


if __name__ == "__main__":
    main()
