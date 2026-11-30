"""Measure checklist decisions on visually reviewed images without using DRES."""

import json
from pathlib import Path
from time import monotonic

from castle.auto_answer import AutoAnswer, AutoAnswerError, hint_deadline
from castle.config import load_config
from castle.index import SearchIndex, atomic_json


def main():
    cfg = load_config()
    index = SearchIndex(cfg)
    records = {r["filename"]: r for r in index.records}
    cases = {case["id"]: case for case in map(json.loads, Path("evaluation/kis_staged.jsonl").read_text().splitlines())}
    review = json.loads(Path("evaluation/kis_checklist_review.json").read_text(encoding="utf-8"))
    model = AutoAnswer(cfg)
    rows = []
    try:
        for case_id, groups in review.items():
            clue = cases[case_id]["queries"][3]
            conditions = model._extract_kis_conditions(clue)
            for label, names in groups.items():
                for name in names:
                    row = {"case": case_id, "filename": name, "label": label, "accepted": None}
                    rows.append(row)
                    if label == "uncertain":
                        continue
                    start = monotonic()
                    token = hint_deadline.set(start + cfg.auto_budget_seconds)
                    try:
                        result = model._verify_kis_conditions(conditions, records[name])
                        row["accepted"] = result is not None
                        if result:
                            row["evidence"] = result.observation
                    except (AutoAnswerError, TimeoutError) as exc:
                        row["error"] = str(exc)
                    finally:
                        hint_deadline.reset(token)
                    row["seconds"] = round(monotonic() - start, 2)
            print(case_id, len(rows), "reviewed pairs", flush=True)
    finally:
        model.close()
        summary = {}
        for label in ("positive", "negative", "uncertain"):
            classified = [row for row in rows if row["label"] == label]
            summary[label] = {"n": len(classified), "accepted": sum(row["accepted"] is True for row in classified),
                              "rejected": sum(row["accepted"] is False for row in classified),
                              "errors": sum("error" in row for row in classified)}
        report = "kis_checklist_review_gemini.json" if model.provider == "gemini" else "kis_checklist_review.json"
        atomic_json(cfg.artifacts_dir / report,
                    {"provider": model.provider, "model": model.model, "summary": summary, "rows": rows})
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
