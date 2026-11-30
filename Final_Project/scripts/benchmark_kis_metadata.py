"""Evaluate person-aware metadata on fixed and expanded KIS candidate pools."""

import argparse
from collections import Counter
from importlib import import_module
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np

from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from scripts.benchmark_kis_replay import (DEPTH, DRAWS, SEED, LEVELS, best_rank, compare_hits, hybrid,
                                         read_json, score_order, zscore)
from scripts.benchmark_kis_sequences import SECONDS


COLOR = r"(?:grey|white|black|dark|light|blue|red|orange|pink|purple|green|cream|yellow|brown|navy)"
GARMENT = r"(?:shirt|sweater|apron|hoodie|jacket|top|cap|hat|scarf|jeans|shoe|trousers|pants)"
PERSON = re.compile(
    rf"\b(?:a|an|one|another|third) (?:(?:{COLOR}|{GARMENT}|lone|third|second|young|"
    r"older|shirted|polo|plaid|striped|[a-z]+-(?:haired|shirted)) ){0,5}(?:man|woman|person|wearer)\b"
    r"|\b(?:another|the other) (?=(?:in|wearing|hold|stand|sit|face|lean|look|walk)\b)")
CLOTHES = re.compile(
    rf"\b(?:(?:{COLOR}|plaid|striped|patterned|zip-up) ){{0,4}}{GARMENT}(?:ed|s)?\b"
    rf"|\b(?:in|wearing) ((?:{COLOR} ){{0,2}}{COLOR})(?![a-z-])")
LOCATION = re.compile(
    r"\b(?:foreground|background|left(?! of)|right(?! of)|edge|center|doorway|"
    r"(?:at|by|behind|near|beside|over) (?:the )?(?:kitchen )?(?:island|stove|sink|counter|door|fridge|sofa|table))\b")
ACTION = re.compile(r"\b(?:stand|sit|hold|walk|lean|bend|reach|wash|look|face|cook|talk|open|raise|adjust|carry"
                    r"|pass|cut|wipe|work)(?:s|ing|es)?\b")
HELD = re.compile(r"\bhold (?!by\b)(.+?)(?=\s(?:at|near|by|beside|above|below|in|on|with|while|as)\b|[,.]|$)")
OCR = re.compile(r"\b(?:qr|text|word|letter|reads|written|sign|label|logo)\b")
HOLDING_QUALIFIERS = frozenset(
    "grey white black dark light blue red orange pink purple green cream yellow brown navy "
    "reddish bright large small patterned plaid striped left right hand grip both".split())


def normalize(text):
    text = re.sub(r"\b(?:gray|checked|checkered|holding|holds|held|sitting|sits|facing|faces|raising|"
                  r"raises|walking|walks|standing|stands|leaning|leans|looking|looks)\b",
                  lambda hit: {
                      "gray": "grey", "checked": "plaid", "checkered": "plaid",
                      "holding": "hold", "holds": "hold", "held": "hold", "sitting": "sit", "sits": "sit",
                      "facing": "face", "faces": "face", "raising": "raise", "raises": "raise",
                      "walking": "walk", "walks": "walk", "standing": "stand", "stands": "stand",
                      "leaning": "lean", "leans": "lean", "looking": "look", "looks": "look",
                  }[hit.group()], text.lower())
    return re.sub(r"(?<=\w)-(?=shirted\b)", " ", text)


def people_clauses(query):
    matches = list(PERSON.finditer(query))
    clauses = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(query)
        span = query[match.start():end]
        # Relative positions need an explicit pair in source data. Keep only absolute cues.
        span = re.split(r"\b(?:left|right) of\b", span, maxsplit=1)[0]
        fields = {
            "clothes": " ".join(m.group(1) or m.group() for m in CLOTHES.finditer(span)),
            "position": " ".join(m.group() for m in LOCATION.finditer(span)),
            "action": " ".join(m.group() for m in ACTION.finditer(span)),
        }
        held = HELD.search(span)
        if held and i and re.search(r"\b(?:pass(?:es)?|next to|beside)\s*$", query[:match.start()]) and "," in span[:held.start()]:
            held = None  # A dangling clause can refer to the preceding person.
        if any(fields.values()):
            clauses.append({**fields, "holding": held.group(1) if held else ""})
    # Avoid treating a long free-form query as a bounded set of explicit people.
    return clauses if len(clauses) <= 4 else []


def positive_z(values):
    return np.maximum(zscore(values), 0)


def distinct_assignment(candidates):
    """Maximum soft score with at most one role per person and one person per role."""
    images, people, roles = candidates.shape
    if roles == 1:
        return candidates[:, :, 0].max(axis=1)
    states = np.full((images, 1 << roles), -np.inf, dtype=np.float32)
    states[:, 0] = 0
    masks = np.arange(1 << roles)
    edges = [(masks[masks & (1 << role) == 0], 1 << role) for role in range(roles)]
    for person in range(people):
        following = states.copy()
        for role, (available, bit) in enumerate(edges):
            used = available | bit
            following[:, used] = np.maximum(following[:, used],
                                            states[:, available] + candidates[:, person, role, None])
        states = following
    return states.max(axis=1) / roles


class StructuredMetadata:
    def __init__(self, rows, bm25, tokens):
        self.tokens = lambda text: tokens(normalize(text).replace("camera", "cameraobject"))
        scene, people, objects, ocr = [], [], [], []
        person_fields = {name: [] for name in ("clothes", "position", "action", "holding")}
        owner, slots = [], []
        for i, row in enumerate(rows):
            scene.append(f"{row['caption']} {row['activity']}")
            objects.append(" ".join(f"{obj['name']} {obj['location']} {obj['state']}" for obj in row["objects"]))
            ocr.append(" ".join(row["visible_text"]))
            aggregate = []
            for slot, person in enumerate(row["people"]):
                fields = (f"{person['upper_clothing']} {person['lower_clothing']} {person['headwear']}",
                          person["position"], f"{person['action']} {person['posture']}", " ".join(person["holding"]))
                for field, value in zip(person_fields, fields, strict=True):
                    person_fields[field].append(value)
                aggregate.extend(fields)
                owner.append(i)
                slots.append(slot)
            people.append(" ".join(aggregate))
        self.size = len(rows)
        self.owner = np.asarray(owner, dtype=np.int32)
        self.slots = np.asarray(slots, dtype=np.int32)
        self.max_people = max(slots, default=0) + 1

        def build(documents):
            return bm25([Counter(self.tokens(doc)) for doc in documents])

        self.scene = [build(docs) for docs in (scene, people, objects, ocr)]
        self.person = {field: build(docs) for field, docs in person_fields.items()}

    def person_scores(self, clauses):
        per_person = np.zeros((len(self.owner), len(clauses)), dtype=np.float32)
        ownership = np.zeros_like(per_person)
        for role, clause in enumerate(clauses):
            weight_sum = 0
            for field, weight in (("clothes", 3), ("position", 2), ("action", 2), ("holding", 1)):
                words = self.tokens(clause[field])
                if field == "holding":
                    words = [word for word in words if word not in HOLDING_QUALIFIERS]
                if not words:
                    continue
                index = self.person[field]
                evidence = np.minimum(1, index.scores(words) / index.ceiling(words))
                if field == "holding":
                    ownership[:, role] = evidence
                else:
                    per_person[:, role] += weight * evidence
                    weight_sum += weight
            if weight_sum:
                per_person[:, role] /= weight_sum
        padded = np.zeros((self.size, self.max_people, len(clauses)), dtype=np.float32)
        padded[self.owner, self.slots] = per_person
        same = distinct_assignment(padded)
        padded[self.owner, self.slots] += 0.25 * ownership
        return same, distinct_assignment(padded) - same

    def match(self, query, flat):
        words = self.tokens(query)
        scene_weights = (0.5, 0.25, 0.25, 0.15 if OCR.search(query.lower()) else 0)
        field_match = sum(weight * positive_z(index.scores(words))
                          for index, weight in zip(self.scene, scene_weights, strict=True) if weight)
        fielded = 0.5 * flat + 0.5 * field_match / sum(scene_weights)
        clauses = people_clauses(normalize(query))
        if not clauses:
            return fielded, fielded, fielded, clauses
        same, added = self.person_scores(clauses)
        actor = fielded + 0.25 * positive_z(same)
        return fielded, actor, actor + np.maximum(added, 0), clauses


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


def run(source, out):
    manifest = read_json(source / "manifest.json")
    cfg = load_config()
    index = SearchIndex(cfg)
    flat = index.metadata_matcher
    names = [record["filename"] for record in manifest["records"]]
    if (manifest["generation"] != index.stats["generation"] or flat is None or
            list(flat.ids) != names or set(manifest["hidden_test_cards"]) != index.hidden_filenames):
        raise ValueError("Score export and current image or metadata IDs differ.")
    eligible = np.array([i for i, name in enumerate(names) if name not in index.hidden_filenames])
    source_file = cfg.image_metadata_dir / "metadata.jsonl"
    module = import_module(type(flat).__module__)
    start = time.perf_counter()
    memory_before = rss_mib()
    indexed = set(names)
    by_name = {}
    with source_file.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            name = row["image_id"]
            if name in indexed:
                if name in by_name:
                    raise ValueError(f"Duplicate metadata ID: {name}")
                by_name[name] = row["metadata"]
    metadata = [by_name[name] for name in names]
    if any("relations" in row for row in metadata):
        raise ValueError("Metadata now contains explicit relations; audit their schema before this benchmark.")
    scorer = StructuredMetadata(metadata, module._BM25, module.tokens)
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
    del by_name, metadata
    with np.load(source / "scores.npz", allow_pickle=False) as archive:
        clip, siglip, matches = (archive[field] for field in ("clip", "siglip", "bm25_match"))
    weight = manifest["metadata_weight"]
    rows = []
    i = 0
    for case in manifest["cases"]:
        targets = set(case["targets"])
        for second, query in zip(SECONDS, case["queries"], strict=True):
            current = flat.match(query)
            if not np.array_equal(matches[i], current):
                raise ValueError(f"Flat BM25 differs from the saved run at {case['id']}/{second}s")
            original = hybrid(clip[i], current, weight)
            other = hybrid(siglip[i], current, weight)
            fixed = np.union1d(*[eligible[score_order(score[eligible])[:DEPTH]] for score in (original, other)])
            start = time.perf_counter()
            fielded, actor, ownership, clauses = scorer.match(query, current)
            elapsed_ms = (time.perf_counter() - start) * 1000
            lexical = eligible[score_order(ownership[eligible])[:DEPTH]]
            expanded = np.union1d(fixed, lexical)
            values = {"flat": original, "fielded": hybrid(clip[i], fielded, weight),
                      "same_person": hybrid(clip[i], actor, weight), "ownership": hybrid(clip[i], ownership, weight)}
            rank = {name: best_rank(fixed[score_order(scores[fixed])[:DEPTH]], targets)
                    for name, scores in values.items()}
            rank["expanded"] = best_rank(expanded[score_order(values["ownership"][expanded])[:DEPTH]], targets)
            rows.append({
                "case_id": case["id"], "cohort": case["case_set"], "split": case["split"],
                "second": second, "query": query, "clauses": clauses, "rank": rank, "ms": elapsed_ms,
                "fixed_size": len(fixed), "expanded_size": len(expanded),
                "fixed_has_target": any(item in targets for item in fixed),
                "expanded_has_target": any(item in targets for item in expanded),
            })
            i += 1
    groups = {"all": rows}
    for field in ("cohort", "split"):
        for label in {row[field] for row in rows}:
            groups[label] = [row for row in rows if row[field] == label]
    report = {"generation": manifest["generation"], "indexed": len(names), "eligible": len(eligible),
              "audit": audit, "p50_p95_ms": np.percentile([row["ms"] for row in rows], [50, 95]).tolist(),
              "summary": {label: summarize(group) for label, group in groups.items()}, "rows": rows}
    atomic_json(out, report)
    print(f"Verified {len(rows)} cached baseline rows, wrote {out}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="KIS replay manifest and score directory.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.scores, args.out)


if __name__ == "__main__":
    main()
