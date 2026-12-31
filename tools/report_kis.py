"""Offline KIS replay and official hint ranks. See README for private input formats."""
import argparse
import asyncio
import io
import json
import os
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "dcfab0f80de7dfa9a1deef5818f84ad4ed5b22de"


def load_snapshot(folder):
    """Use the pinned backend in a fresh process without touching the current checkout."""
    archive = subprocess.check_output(["git", "archive", COMMIT, "backend"], cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for entry in tar:
            if entry.isfile() and entry.name.endswith(".py"):
                tar.extract(entry, folder, filter="data")
    sys.path.insert(0, str(folder))


def lost_at(row):
    rank = row["rank"]
    if rank["logged"] is not None:
        return "top 50"
    if rank["one_per_event"] is None:
        return "event grouping"
    if rank["one_per_event"] > 100:
        return "initial ranking"
    if row["mode"] != "clip_region":
        return "region checks skipped"
    return "region checks"


async def replay(engine, tasks, log):
    import numpy as np
    from backend.app.events import frame_key, one_per_event, smooth
    from backend.app.schemas import SearchCondition

    def seconds(image_id):
        hour, second = frame_key(image_id)
        return hour * 3600 + second

    ids, vectors = engine.vector_index.ids, engine._global_vectors
    near = engine.event_neighbours()
    s = engine.settings

    def place(order, targets, slack=None):
        ok = targets.__contains__ if slack is None else lambda x: any(abs(seconds(x) - seconds(t)) <= slack for t in targets)
        return next((n for n, i in enumerate(order, 1) if ok(ids[int(i)])), None)

    db = sqlite3.connect(log.resolve().as_uri() + "?mode=ro", uri=True)
    events = [(datetime.fromisoformat(t).timestamp() * 1000, json.loads(e)) for t, e in
              db.execute("select timestamp, event_json from search_events where endpoint='/api/search'")]
    db.close()
    out = {"code": COMMIT, "searches": []}
    names = {t["id"]: t for t in tasks["template"]["tasks"]}
    for run in tasks["tasks"]:
        task = names[run["templateId"]]
        if task["taskGroup"].upper() != "KIS":
            continue
        targets = {x["item"]["location"] for x in task["targets"]}
        for ts, e in events:
            if not run["started"] <= ts <= run["ended"]:
                continue
            conditions = [SearchCondition.model_validate(c) for c in e["conditions"]]
            original = (e.get("original_query") or "").strip()
            logged = [r["image_id"] for r in e["ranking"]]
            rows, _, mode, _, examined = await engine.search_demo(e["query"], e["requested_k"], e["detail_queries"],
                                                                  e["requested_mode"], conditions, original=original)
            caption = await engine.encode_text(e["query"])
            vec = await engine.query_vector(e["query"], original, s.search_original_weight)
            steps = {"caption": vectors @ caption[0], "caption+typed": vectors @ vec[0]}
            steps["+metadata"] = engine.global_scores(e["query"], vec, e["detail_queries"])
            steps["+smoothing"] = smooth(steps["+metadata"], near, s.search_event_share)
            orders = {name: np.argsort(-x, kind="stable") for name, x in steps.items()}
            listed = one_per_event(orders["+smoothing"], ids, near, len(ids))
            checked = [r["id"] for r in rows]
            out["searches"].append({
                "task": task["name"], "at_s": round((ts - run["started"]) / 1000),
                "condition_kinds": [c.kind for c in conditions], "mode": mode, "examined": examined,
                "same_as_log": checked == logged,
                "rank": {**{name: place(order, targets) for name, order in orders.items()},
                         "one_per_event": place(listed, targets), "one_per_event_14s": place(listed, targets, 14),
                         "final": next((i for i, x in enumerate(checked, 1) if x in targets), None),
                         "logged": next((i for i, x in enumerate(logged, 1) if x in targets), None),
                         "logged_14s": next((i for i, x in enumerate(logged, 1)
                                             if any(abs(seconds(x) - seconds(t)) <= 14 for t in targets)), None)}})
    rows = out["searches"]
    print("searches", len(rows), "| identical to the log:", sum(r["same_as_log"] for r in rows))
    if not rows:
        raise ValueError("No matching searches in the log. Check contest times and log source.")
    if not all(r["same_as_log"] for r in rows):
        raise ValueError("Replay differs from logged results. Check the index and search settings.")
    out["counts"] = dict(Counter(lost_at(r) for r in rows))
    print(out["counts"])
    return out


async def rank_hints(engine, contest):
    from tools.evaluate_kis_temporal import contest_cases, offline_plan

    engine.settings.search_one_per_event = False
    weight = engine.settings.search_metadata_weight
    rows, per_task = [], {}
    for case in contest_cases(contest):
        targets = set(case["ground_truth"])
        row = {"task": case["id"], "start": case["start"]}
        plain = offline_plan(case["query"]).global_query_en
        for label, text in (("given", case["query"]), ("no_time", plain)):
            vector = await engine.query_vector(text, "", 0.5)
            for mode, bonus in (("bm25", weight), ("image", 0.0)):
                engine.settings.search_metadata_weight = bonus
                ranking = engine.rank_global(text, vector, len(engine.vector_index.ids))
                row[label + "_" + mode] = next(i for i, item in enumerate(ranking, 1)
                                                if item["id"] in targets)
        rows.append(row)
        per_task.setdefault(case["id"], []).append(row["given_bm25"])
    if not rows:
        raise ValueError("Contest contains no KIS hints")
    print("Task / best rank / number of hints")
    for task, ranks in per_task.items():
        print(task, min(ranks), ranks.index(min(ranks)) + 1)
    for mode in ("bm25", "image"):
        pairs = [(r["given_" + mode], r["no_time_" + mode]) for r in rows]
        print(mode, "improved / changed without time words:",
              sum(y < x for x, y in pairs), "/", sum(y != x for x, y in pairs))
    return {"hints": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contest", type=Path, required=True)
    parser.add_argument("--log", type=Path, help="Replay this SQLite log instead of ranking official hints")
    args = parser.parse_args()
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        if args.log:
            load_snapshot(Path(tmp))
        import torch  # Load before FAISS on Windows.
        from backend.app.config import Settings
        from backend.app.search import SearchEngine

        data = ROOT / "runtime-data"
        settings = Settings(_env_file=None, index_path=data / "index.faiss", ids_path=data / "ids.json",
                            images_dir=data / "images", thumbs_dir=data / "thumbs",
                            image_metadata_dir=data / "image-metadata", region_index_dir=data / "regions-siglip2",
                            embed_model_name="ViT-SO400M-16-SigLIP2-384", embed_pretrained="webli",
                            search_region_threshold=0.1088)
        engine = SearchEngine(settings)
        if args.log:
            tasks = json.loads(args.contest.read_text(encoding="utf-8"))
            result = asyncio.run(replay(engine, tasks, args.log))
            name = "contest-replay.json"
        else:
            result = asyncio.run(rank_hints(engine, args.contest))
            name = "contest-hints.json"
        output = ROOT / "output/evaluation" / name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
