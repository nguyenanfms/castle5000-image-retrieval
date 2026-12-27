"""Tables 7, 8 and 12 from local DRES exports. No participant IDs or answers are printed."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def attempts(run, team):
    entries = sorted((s for s in run["submissions"] if s["teamName"] == team),
                     key=lambda s: s["timestamp"])
    wrong = 0
    first = None
    for entry in entries:
        status = entry["answers"][0]["status"]
        if status == "CORRECT" and first is None:
            first = ((entry["timestamp"] - run["started"]) / 1000, wrong)
        wrong += status == "WRONG"
    return first, wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contest", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path)
    parser.add_argument("--team", default="ramdomly")
    args = parser.parse_args()
    data = json.loads(args.contest.read_text(encoding="utf-8"))
    templates = {t["id"]: t for t in data["template"]["tasks"]}
    runs = {templates[r["templateId"]]["name"]: r for r in data["tasks"]}
    scores = defaultdict(dict)
    with args.scores.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if not row["task"]:
                continue
            if row["task"] in scores[row["team"]]:
                raise ValueError("Duplicate team/task score")
            scores[row["team"]][row["task"]] = float(row["score"])
    if args.team not in scores or any(set(s) != set(runs) for s in scores.values()):
        raise ValueError("Check the team name and task coverage in the two exports")
    print("Rank Team KIS QA Overall Solved(KIS+QA) First-try Wrong")
    for rank, team in enumerate(sorted(scores, key=lambda t: -mean(scores[t].values())), 1):
        groups = defaultdict(list)
        counts = defaultdict(int)
        first_try = wrong = 0
        for name, run in runs.items():
            group = templates[run["templateId"]]["taskGroup"].upper()
            groups[group].append(scores[team][name])
            first, count = attempts(run, team)
            counts[group] += first is not None  # A solved task can score zero.
            first_try += first is not None and first[1] == 0
            wrong += count
        solved = "+".join(str(counts[g]) for g in ("KIS", "QA"))
        print(rank, team, *(f"{mean(groups[g]):.2f}" for g in ("KIS", "QA")),
              f"{mean(scores[team].values()):.2f}", solved, first_try, wrong)

    time_loss = wrong_loss = unsolved = 0
    print(args.team, "task / score / seconds / wrong before success (all if unsolved)")
    for name, run in runs.items():
        first, count = attempts(run, args.team)
        score = scores[args.team][name]
        if first is None:
            unsolved += 1000
            print(name, score, "-", count)
            continue
        seconds, wrong = first
        delay = 500 * seconds / templates[run["templateId"]]["duration"]
        if abs(1000 - delay - 100 * wrong - score) > 0.01:
            raise ValueError(f"Score differs from the report formula for {name}")
        time_loss += delay
        wrong_loss += 100 * wrong
        print(name, f"{score:.1f}", round(seconds), wrong)
    print("Points lost to time / unsolved / wrong:", round(time_loss), unsolved, wrong_loss)


if __name__ == "__main__":
    main()
