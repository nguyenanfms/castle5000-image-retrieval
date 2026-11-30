"""Who appears in the corpus, from the image metadata: groups of person descriptions that look like one person.

Used to plan which frames a "how many different people" question reads. Reading the frames most similar to
the question repeats the same few people; one frame per description group covers everyone who appears often.
The groups are a plan, not the answer: text descriptions vary ('blue shirt' / 'blue button-down shirt'), so the
final count still comes from comparing the people seen in those frames.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

_COLORS = {"black", "white", "grey", "gray", "blue", "red", "green", "yellow", "orange", "pink", "purple", "brown",
           "beige", "cream", "navy", "dark", "light", "maroon", "khaki", "teal", "burgundy", "olive", "tan"}
_PATTERNS = {"plaid", "checkered", "striped", "stripes", "stripe", "patterned", "floral", "graphic", "logo"}
_GARMENTS = {"shirt", "t-shirt", "top", "sweater", "hoodie", "jacket", "polo", "jersey", "blouse", "cardigan",
             "fleece", "vest", "dress", "apron", "coat", "jumper", "sweatshirt"}
_SAME = {"gray": "grey", "navy": "blue", "stripes": "striped", "stripe": "striped", "checkered": "plaid",
         "jumper": "sweater", "sweatshirt": "sweater", "t-shirt": "tshirt", "blouse": "top"}


def _words(text):
    return [_SAME.get(w, w) for w in re.findall(r"[a-z]+(?:-[a-z]+)?", (text or "").lower())]


def signature(person) -> tuple | None:
    """(gender, colours, patterns, garment, head camera) of one person record, or None when too vague."""
    desc = _words(person.description)
    upper = _words(person.upper_clothing) or desc
    gender = "woman" if {"woman", "girl", "female", "lady"} & set(desc) else \
        "man" if {"man", "boy", "male", "guy"} & set(desc) else "?"
    colours = frozenset(w for w in upper if w in _COLORS and w not in {"dark", "light"})
    patterns = frozenset(w for w in upper if w in _PATTERNS)
    garment = next((w for w in upper if w in _GARMENTS or w == "tshirt"), None)
    camera = "camera" in " ".join(_words(person.headwear)) or "head-mounted" in person.description.lower()
    if not colours or garment is None:
        return None
    return gender, colours, patterns, garment, camera


@dataclass
class Group:
    key: tuple
    frames: list = field(default_factory=list)   # (image_id, people in the frame)
    variants: Counter = field(default_factory=Counter)

    @property
    def label(self):
        gender, colours, patterns, garment, camera = self.key
        parts = [gender if gender != "?" else "person", "/".join(sorted(colours)), " ".join(sorted(patterns)), garment]
        return " ".join(p for p in parts if p) + (" + head camera" if camera else "")

    def representative(self):
        """A frame where this person is easy to see: fewest people, then earliest."""
        return min(self.frames, key=lambda f: (f[1], f[0]))[0]


def people_groups(store, ids, min_frames=15):
    """Description groups seen in at least `min_frames` frames, most frequent first."""
    groups: dict[tuple, Group] = {}
    for image_id in ids:
        meta = store.get(image_id)
        if meta is None:
            continue
        for person in meta.people:
            key = signature(person)
            if key is None:
                continue
            g = groups.setdefault(key, Group(key))
            g.frames.append((image_id, len(meta.people)))
            g.variants[person.upper_clothing.lower()] += 1
    # A head-camera flag missed on some frames should not split a person in two.
    merged: dict[tuple, Group] = {}
    for key, g in sorted(groups.items(), key=lambda kv: -len(kv[1].frames)):
        base = key[1:4]
        # Same clothing with the head-camera flag or the gender missing on some frames is the same group.
        target = next((m for k, m in merged.items() if k[1:4] == base and (k[0] == key[0] or "?" in (k[0], key[0]))),
                      None)
        if target is None:
            merged[key] = g
        else:
            target.frames += g.frames
            target.variants.update(g.variants)
    out = [g for g in merged.values() if len(g.frames) >= min_frames]
    return sorted(out, key=lambda g: -len(g.frames))


def coverage_frames(store, ids, limit, min_frames=None, clear=3):
    """Frames that together show as many frequent clothing groups as possible, each person clearly.

    The most crowded frame comes first (its people are certainly different people). Then, greedily, the frame
    that adds the most groups not yet shown, counting only people not marked partly visible; ties go to the
    frame with fewer people (larger, clearer people). One frame per group wasted frames on groups that are the
    same person and on far or hidden people; this covers more people with the same number of frames."""
    if min_frames is None:
        # 15 frames (~2 minutes) over the whole day; fewer for a smaller scope such as one hour.
        min_frames = max(1, min(15, len(ids) // 300))
    groups = people_groups(store, ids, min_frames)
    wanted = {g.key[1:4] for g in groups}
    seen_in = {}
    for image_id in ids:
        meta = store.get(image_id)
        if meta is None:
            continue
        keys = set()
        for person in meta.people:
            key = signature(person)
            if key is not None and key[1:4] in wanted and not person.partly_visible:
                keys.add(key[1:4])
        if keys:
            seen_in[image_id] = (keys, len(meta.people))
    crowded = max_simultaneous(store, ids)[1]
    picks = [crowded] if crowded else []
    shown = set(seen_in.get(crowded, (set(), 0))[0]) if crowded else set()
    # Clear frames first (at most `clear` people, so each person is large), then any frame for groups that
    # never appear in a clear one. Crowded frames alone covered every group but people were too small to match.
    for most in (clear, None):
        while len(picks) < limit:
            best, gain = None, 0
            for image_id, (keys, people) in seen_in.items():
                if most is not None and people > most:
                    continue
                new = len(keys - shown)
                if new > gain or (new == gain and new and best is not None and people < seen_in[best][1]):
                    best, gain = image_id, new
            if best is None or gain == 0:
                break
            picks.append(best)
            shown |= seen_in[best][0]
    return picks


def max_simultaneous(store, ids):
    """Largest head count in any one frame (a lower bound on how many people took part) and its frame."""
    best = (0, None)
    for image_id in ids:
        meta = store.get(image_id)
        if meta is not None and meta.people_count_estimate > best[0]:
            best = (meta.people_count_estimate, image_id)
    return best


def brief_metadata(meta, limit=700) -> str:
    """Compact frame description for the QA reader: head count, each person, objects and states."""
    parts = [f"about {meta.people_count_estimate} people"]
    for i, p in enumerate(meta.people, 1):
        bits = [p.description, p.position, p.action]
        if p.holding:
            bits.append("holding " + ", ".join(p.holding))
        parts.append(f"P{i}: " + "; ".join(b for b in bits if b))
    objects = [o.name + (f" ({o.state})" if o.state else "") for o in meta.objects[:10]]
    if objects:
        parts.append("objects: " + ", ".join(objects))
    states = [f"{s.thing} {s.state}" for s in meta.states]
    if states:
        parts.append("states: " + ", ".join(states))
    text = " | ".join(parts)
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _norm_outfit_key(person):
    """Collapse multi-color striped-sweater wording variants into one group key."""
    k = signature(person)
    if k is None:
        return None
    gender, colours, patterns, garment, _ = k
    if "striped" in patterns and garment == "sweater" and (colours & {"white", "cream", "brown", "tan"}):
        colours = frozenset({"striped_warm"})
    return gender, colours, patterns, garment


def _event_close(a: str, b: str, seconds: int = 120) -> bool:
    try:
        ha, sa = a.rsplit(".", 1)[0].split("_")
        hb, sb = b.rsplit(".", 1)[0].split("_")
        return ha == hb and abs(int(sa) - int(sb)) <= seconds
    except (ValueError, IndexError):
        return a == b


def default_people_subqueries(vi: bool = True) -> list[tuple[str, str]]:
    """Six orthogonal scene/outfit sub-queries for whole-session participant coverage."""
    return [
        ("Tụ tập đông quanh đảo bếp & bếp nấu" if vi else "Crowded gathering around kitchen island & stove",
         "large group of people standing together around the kitchen island and cooking at the stove"),
        ("Bàn ăn & chuẩn bị bữa ăn đông người" if vi else "Dining table & group meal preparation",
         "group of people around dining table kitchen counter chef coat preparing meal"),
        ("Nhóm nấu bếp & rửa bát (tạp dề, áo đấu/polo)" if vi else "Cooking & dishwashing crew (aprons, jersey/polo)",
         "people wearing apron blue polo sports jersey washing dishes at sink cooking"),
        ("Nhóm đảo bếp & trò chuyện (áo len sọc, áo khoác đen)" if vi else "Island conversation & afternoon group",
         "people at kitchen island striped sweater black jacket holding mug preparing food"),
        ("Nhóm nấu ăn & dọn dẹp (áo phông, mũ lưỡi trai)" if vi else "Casual t-shirt & cap cooking/cleanup crew",
         "people in t-shirt baseball cap washing dishes cutting fruit cooking at stove"),
        ("Khu vực ghế sofa phòng khách & tủ lạnh" if vi else "Living room sofa & refrigerator area",
         "people sitting or lying on sofa in living room background or opening refrigerator"),
    ]


def summarize_corpus_signals(store, ids: list[str]) -> dict:
    """Mine real corpus metadata signals (anchor outfits, uncovered outfit groups, hour peaks, zones)."""
    crowded_count, anchor = max_simultaneous(store, ids)
    anchor_meta = store.get(anchor) if anchor else None
    anchor_outfits: set[tuple] = set()
    anchor_people: list[str] = []
    if anchor_meta is not None:
        for p in anchor_meta.people:
            anchor_people.append(p.description)
            ns = _norm_outfit_key(p)
            if ns is not None:
                anchor_outfits.add(ns[1:4])

    groups = people_groups(store, ids, min_frames=max(1, min(10, len(ids) // 400)))
    uncovered: list[dict] = []
    for g in groups:
        base_key = g.key[1:4]
        if base_key in anchor_outfits:
            continue
        if "striped" in g.key[2] and g.key[3] == "sweater" and (g.key[1] & {"white", "cream", "brown", "tan"}):
            norm_base = (frozenset({"striped_warm"}), g.key[2], g.key[3])
            if norm_base in anchor_outfits:
                continue
        uncovered.append({
            "label": g.label,
            "frames": len(g.frames),
            "sample_variant": g.variants.most_common(1)[0][0] if g.variants else g.label,
        })
        if len(uncovered) >= 12:
            break

    hours_map: dict[str, dict] = {}
    zone_counts: Counter = Counter()
    for image_id in ids:
        meta = store.get(image_id)
        if meta is None:
            continue
        h = image_id.split("_")[0] if "_" in image_id else ""
        est = int(meta.people_count_estimate or len(meta.people))
        if h:
            slot = hours_map.setdefault(h, {"hour": h, "images": 0, "max_people": 0, "best_frame": image_id})
            slot["images"] += 1
            if est > slot["max_people"]:
                slot["max_people"] = est
                slot["best_frame"] = image_id
        for p in meta.people:
            pos = (p.position or "").lower()
            for zone in ("kitchen island", "stove", "sink", "dining table", "living room", "sofa", "refrigerator", "counter"):
                if zone in pos:
                    zone_counts[zone] += 1

    hour_peaks = [hours_map[h] for h in sorted(hours_map)]
    return {
        "total_images": len(ids),
        "anchor_frame": anchor,
        "anchor_people_count": crowded_count,
        "anchor_outfits": anchor_people[:12],
        "uncovered_groups": uncovered,
        "hour_peaks": hour_peaks,
        "top_zones": [z for z, _ in zone_counts.most_common(8)],
    }


def data_driven_people_subqueries(signals: dict, vi: bool = True) -> list[dict]:
    """Build 6 complementary {label, query, rationale} specs from mined corpus signals."""
    uncovered = signals.get("uncovered_groups") or []
    anchor = signals.get("anchor_frame") or ""
    specs: list[dict] = [
        {
            "label": "Tụ tập đông quanh đảo bếp & bếp nấu" if vi else "Peak gathering around island & stove",
            "query": "large group of people standing together around the kitchen island and cooking at the stove",
            "rationale": (f"Gom khung đông nhất ({anchor}) cùng các giờ cao điểm khác" if vi
                          else f"Cover peak frame ({anchor}) and other high-occupancy shifts"),
        },
        {
            "label": "Bàn ăn & chuẩn bị bữa ăn đông người" if vi else "Dining table & group meal preparation",
            "query": "group of people around dining table kitchen counter chef coat preparing meal",
            "rationale": ("Tìm các người ở khu bàn ăn/chuẩn bị bữa trưa và áo đầu bếp" if vi
                          else "Find participants around dining table and chef-coat meal prep"),
        },
    ]
    if uncovered:
        u1 = ", ".join(g["sample_variant"] for g in uncovered[:3])
        u2 = ", ".join(g["sample_variant"] for g in uncovered[3:6])
        specs.append({
            "label": ("Nhóm trang phục ngoài khung gốc #1" if vi else "Uncovered outfit cluster #1"),
            "query": f"people wearing {u1} in the kitchen cooking or washing dishes at sink",
            "rationale": (f"Nhắm các nhóm trang phục không có ở khung gốc: {u1}" if vi
                          else f"Target outfit groups absent from anchor: {u1}"),
        })
        if u2:
            specs.append({
                "label": ("Nhóm trang phục ngoài khung gốc #2" if vi else "Uncovered outfit cluster #2"),
                "query": f"people at kitchen island wearing {u2}",
                "rationale": (f"Bổ sung các nhóm trang phục khác: {u2}" if vi
                              else f"Cover additional missing outfit groups: {u2}"),
            })
    defaults = [
        {
            "label": "Nhóm nấu bếp & rửa bát (tạp dề, áo đấu/polo)" if vi else "Cooking & dishwashing crew (aprons, jersey/polo)",
            "query": "people wearing apron blue polo sports jersey washing dishes at sink cooking",
            "rationale": "Tìm người đứng rửa bát/nấu bếp mặc áo polo, áo đấu hoặc tạp dề" if vi else "Find sink/stove crew in polo, jersey, or apron",
        },
        {
            "label": "Nhóm nấu ăn & dọn dẹp (áo phông, mũ lưỡi trai)" if vi else "Casual t-shirt & cap cooking/cleanup crew",
            "query": "people in t-shirt baseball cap washing dishes cutting fruit cooking at stove",
            "rationale": "Tìm người tham gia ca chiều/tối mặc áo phông hoặc đội mũ lưỡi trai" if vi else "Find afternoon/evening participants in t-shirts or caps",
        },
        {
            "label": "Khu vực ghế sofa phòng khách & tủ lạnh" if vi else "Living room sofa & refrigerator area",
            "query": "people sitting or lying on sofa in living room background or opening refrigerator",
            "rationale": "Tìm người ở khu phòng khách/sofa hoặc ít xuất hiện quanh đảo bếp" if vi else "Find peripheral participants on sofa or at refrigerator",
        },
    ]
    seen = {s["query"].casefold() for s in specs}
    for d in defaults:
        if len(specs) >= 6:
            break
        if d["query"].casefold() not in seen:
            seen.add(d["query"].casefold())
            specs.append(d)
    return specs[:6]


def select_people_subquery_frames(
    store,
    ids: list[str],
    limit: int,
    matcher=None,
    custom_subqueries: list[str] | None = None,
    custom_labels: list[str] | None = None,
    smart_specs: list[dict] | None = None,
    vi: bool = True,
) -> tuple[list[str], list[dict]]:
    """Select diverse frames across sub-queries, clothing groups, and hours of the session."""
    if matcher is None or len(ids) <= max(limit * 2, 12):
        frames = coverage_frames(store, ids, limit)
        if not frames:
            return [], []
        label = "Tổng hợp khung đại diện toàn buổi" if vi else "Representative session coverage"
        query = (custom_subqueries[0] if custom_subqueries else "people appearing across the session")
        return frames, [{"index": 1, "label": label, "query": query, "rationale": "",
                         "candidate_count": len(ids), "selected_ids": list(frames)}]

    specs: list[dict] = []
    seen_q: set[str] = set()
    generic = {"person", "people", "a person in the scene", "people in the scene", "participants", "people in room"}

    for item in (smart_specs or []):
        q = " ".join((item.get("query") or "").split()).strip()
        if not q or q.casefold() in generic or q.casefold() in seen_q:
            continue
        seen_q.add(q.casefold())
        specs.append({
            "label": (item.get("label") or "").strip() or (f"Nhánh {len(specs) + 1}" if vi else f"Branch {len(specs) + 1}"),
            "query": q,
            "rationale": (item.get("rationale") or "").strip(),
        })

    if not specs:
        labels = list(custom_labels or [])
        for idx, q in enumerate(custom_subqueries or []):
            cleaned = " ".join((q or "").split()).strip()
            if not cleaned or cleaned.casefold() in generic or cleaned.casefold() in seen_q:
                continue
            seen_q.add(cleaned.casefold())
            lbl = (labels[idx] if idx < len(labels) and labels[idx].strip()
                   else (f"Nhánh bổ sung {len(specs) + 1}" if vi else f"Custom branch {len(specs) + 1}"))
            specs.append({"label": lbl, "query": cleaned, "rationale": ""})
            if len(specs) >= 2:
                break
        signals = summarize_corpus_signals(store, ids)
        for item in data_driven_people_subqueries(signals, vi=vi):
            if item["query"].casefold() not in seen_q:
                seen_q.add(item["query"].casefold())
                specs.append(item)

    n_sub = min(6, max(2, limit // 2))
    specs = specs[:n_sub]

    def frame_info(image_id: str):
        meta = store.get(image_id)
        if meta is None:
            return set(), 0
        sigs = set()
        for person in meta.people:
            if person.partly_visible:
                continue
            ns = _norm_outfit_key(person)
            if ns is not None:
                sigs.add(ns[1:4])
                sigs.add(ns)
        return sigs, int(meta.people_count_estimate or len(meta.people))

    allowed = set(ids)
    index_of = {x: i for i, x in enumerate(getattr(matcher, "ids", ids))}
    _, anchor = max_simultaneous(store, ids)
    picked = [anchor] if anchor else []
    covered = set(frame_info(anchor)[0]) if anchor else set()
    picked_hours = {anchor.split("_")[0]} if anchor and "_" in anchor else set()

    base_slots, rem = divmod(limit, len(specs))
    sub_plans: list[dict] = []
    for idx_sq, spec in enumerate(specs):
        label, sq, rationale = spec["label"], spec["query"], spec.get("rationale", "")
        slots = base_slots + (1 if idx_sq < rem else 0)
        sub_picks = [anchor] if idx_sq == 0 and anchor and slots > 0 else []
        need = max(0, slots - len(sub_picks))
        scores = matcher.match(sq, [])
        scored_ids = sorted(
            (x for x in ids if x in allowed and x in index_of and float(scores[index_of[x]]) > 0),
            key=lambda x: -float(scores[index_of[x]]),
        )
        candidate_count = len(scored_ids)
        pool = scored_ids[:120] if scored_ids else [x for x in ids if x in allowed][:120]
        for _ in range(need):
            best, best_val = None, -1e9
            for rank_pos, cid in enumerate(pool):
                if cid in picked or any(_event_close(cid, x, 120) for x in picked):
                    continue
                sigs, est = frame_info(cid)
                if est < 1:
                    continue
                new_outfits = len(sigs - covered)
                clear_bonus = (0.3 if est > 6 else 0.8) if idx_sq == 0 else (1.0 if 2 <= est <= 6 else (0.3 if est > 6 else -0.4))
                hour = cid.split("_")[0] if "_" in cid else ""
                hour_bonus = 0.7 if hour and hour not in picked_hours else 0.0
                sc = float(scores[index_of[cid]]) if cid in index_of else 0.0
                val = sc * 1.4 + new_outfits * 1.6 + min(est, 10) * 0.22 + clear_bonus + hour_bonus - rank_pos * 0.015
                if val > best_val:
                    best, best_val = cid, val
            if best is None:
                break
            picked.append(best)
            sub_picks.append(best)
            covered |= frame_info(best)[0]
            if "_" in best:
                picked_hours.add(best.split("_")[0])
        sub_plans.append({
            "index": idx_sq + 1,
            "label": label,
            "query": sq,
            "rationale": rationale,
            "candidate_count": candidate_count,
            "selected_ids": sub_picks,
        })

    if len(picked) < limit:
        for cid in coverage_frames(store, ids, limit * 2):
            if len(picked) >= limit:
                break
            if cid not in picked and not any(_event_close(cid, x, 120) for x in picked):
                picked.append(cid)
                if sub_plans:
                    sub_plans[-1]["selected_ids"].append(cid)
    return picked[:limit], sub_plans
