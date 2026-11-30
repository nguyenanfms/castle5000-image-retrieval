"""Run the saved Hydrogen checklist inputs against the local Ollama verifier."""

from collections import Counter
from itertools import groupby
import json

from castle.auto_answer import AutoAnswer, OLLAMA_FRAME_MODEL
from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from scripts.benchmark_kis_cascade import check_image, checklist_summary


class LocalChecklist(AutoAnswer):
    def _generate(self, prompt, schema, images=(), *, num_ctx=4096, num_predict=512):
        return super()._generate(prompt, schema, images, num_ctx=num_ctx, num_predict=num_predict)


def paired_summary(local, reference):
    matched = {(r["case"], r["filename"], r["label"]): r for r in reference if "result" in r}
    left, right = [], []
    changes = {label: Counter() for label in ("positive", "negative", "uncertain")}
    for row in local:
        other = matched.get((row["case"], row["filename"], row["label"]))
        if other is None or "result" not in row:
            continue
        left.append(row)
        right.append(other)
        pair = (row["result"]["accepted"], other["result"]["accepted"])
        outcome = {(True, True): "both_accept", (True, False): "only_ollama", (False, True): "only_hydrogen",
                   (False, False): "both_reject"}[pair]
        changes[row["label"]][outcome] += 1
    return {"pairs": len(left), "ollama": checklist_summary(left), "hydrogen": checklist_summary(right),
            "decisions": changes}


def main():
    cfg = load_config()
    reference_path = cfg.artifacts_dir / "kis_checklist_hydrogen.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if (reference["state"], reference["model"], len(reference["rows"])) != ("complete", "gemini-4-hydrogen", 96):
        raise ValueError("Expected the completed 96-pair Hydrogen benchmark")
    conditions = reference["conditions"]
    records = {record["filename"]: record for record in SearchIndex(cfg).records}
    source = reference["rows"]
    if any(not conditions[row["case"]].get("result") or row["filename"] not in records for row in source):
        raise ValueError("Missing saved conditions or image")

    output = cfg.artifacts_dir / "kis_ollama_hydrogen_paired.json"
    rows = []
    answerer = LocalChecklist(cfg, provider="ollama", model=OLLAMA_FRAME_MODEL)

    def save(state):
        report = {"state": state, "model": answerer.model, "reference": reference_path.name,
                  "local_workers": 1, "local_num_ctx": 4096, "local_thinking": False,
                  "reference_workers": reference["workers"], "reference_thinking": reference["thinking"],
                  "ollama": checklist_summary(rows), "hydrogen": checklist_summary(source),
                  "paired": paired_summary(rows, source), "rows": rows}
        atomic_json(output, report)
        return report

    try:
        for case_id, group in groupby(source, key=lambda row: row["case"]):
            for row in group:
                job = (case_id, row["label"], records[row["filename"]])
                rows.append(check_image(answerer, conditions[case_id], job))
            save("running")
            print(f"Compared {len(rows)}/{len(source)} pairs", flush=True)
    except Exception:
        save("interrupted")
        raise
    finally:
        answerer.close()
    report = save("complete")
    print(json.dumps({k: report[k] for k in ("ollama", "hydrogen", "paired")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
