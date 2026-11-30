"""Soft BM25 evidence for explicit people without merging their attributes."""

from collections import Counter
from importlib import import_module
import json
import re

import numpy as np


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
    return np.maximum((values - values.mean()) / max(float(values.std()), 1e-12), 0)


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


def structured_rows(source_file, names):
    by_name = {}
    indexed = set(names)
    with source_file.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            name = row["image_id"]
            if name in indexed:
                if name in by_name:
                    raise ValueError(f"Duplicate metadata ID: {name}")
                by_name[name] = row["metadata"]
    return [by_name[name] for name in names]


def build_structured_metadata(matcher, rows):
    module = import_module(type(matcher).__module__)
    return StructuredMetadata(rows, module._BM25, module.tokens)
