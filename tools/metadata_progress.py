"""Live progress of the Gemini metadata run, refreshed every few seconds. Read-only.

Usage: python tools/metadata_progress.py [--every 5]
"""
import argparse
import collections
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "metadata"
DATA = OUT / "metadata_gemini.jsonl"
LOG = OUT / "gemini_run.log"
IDS = ROOT / "data" / "ids.json"
MODEL = "gemini-3.1-flash-lite"
RESUME_AT = "15:05"  # scheduled resume after the daily quota reset


def read_rows():
    good, failed = set(), collections.Counter()
    if DATA.exists():
        for line in DATA.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("model") == MODEL and "metadata" in row:
                good.add(row["image_id"])
            elif "error" in row:
                failed[row["image_id"]] += 1
    return good, {i: n for i, n in failed.items() if i not in good}


def current_run():
    """Lines of the latest run: from its '... done, ... to do' header to the end of the log."""
    if not LOG.exists():
        return [], ""
    lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max((i for i, l in enumerate(lines) if " done, " in l and " to do " in l), default=0)
    return lines[start:], lines[start] if lines else ""


def bar(done, total, width=40):
    filled = int(width * done / total) if total else 0
    return "#" * filled + "-" * (width - filled)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--every", type=float, default=5)
    args = parser.parse_args()
    os.system("")  # enable ANSI escapes in the Windows console
    total = len(json.loads(IDS.read_text(encoding="utf-8")))
    history = collections.deque(maxlen=120)  # (time, done) samples for the recent rate
    while True:
        good, failed = read_rows()
        now = time.time()
        history.append((now, len(good)))
        run, header = current_run()
        keys = re.search(r"(\d+) key\(s\)", header)
        n_keys = int(keys.group(1)) if keys else 0
        stopped = sorted({int(m.group(1)) for l in run if (m := re.match(r"key (\d+): daily quota", l))})
        finished = any(l.startswith("finished:") for l in run)
        log_age = now - LOG.stat().st_mtime if LOG.exists() else 1e9
        running = not finished and log_age < 300

        old = next(((t, d) for t, d in history if now - t <= 300), history[0])
        rate = (len(good) - old[1]) / max((now - old[0]) / 60, 1e-9) if now - old[0] > 20 else 0
        left = total - len(good)

        out = ["\x1b[2J\x1b[H", f"  Castle5000 metadata  ·  {MODEL}  ·  {datetime.now():%H:%M:%S}", ""]
        out.append(f"  [{bar(len(good), total)}] {len(good)}/{total}  ({100 * len(good) / total:.1f}%)")
        out.append(f"  remaining {left}")
        out.append("")
        if running:
            eta = f"~{left / rate:.0f} min at this rate" if rate > 0 else "measuring..."
            out.append(f"  status    RUNNING   {rate:.0f} images/min (last 5 min)   {eta}")
        elif finished:
            out.append(f"  status    STOPPED   (daily quota of every key used up or all done)")
            out.append(f"            next run scheduled at {RESUME_AT} after the quota reset" if left else "            ALL DONE")
        else:
            out.append(f"  status    IDLE      (no log activity for {log_age / 60:.0f} min)")
        if n_keys:
            active = [k for k in range(1, n_keys + 1) if k not in stopped]
            out.append(f"  keys      {len(active)}/{n_keys} working   " + "  ".join(
                f"{k}:{'stop' if k in stopped else 'ok'}" for k in range(1, n_keys + 1)))
        out.append(f"  errors    {len(failed)} image(s) to redo" + (f": {', '.join(sorted(failed))[:90]}" if failed else ""))
        out.append("")
        out.append("  recent events")
        events = [l for l in run if re.search(r"quota|failed|finished|Traceback|Error", l)][-6:]
        out.extend(f"    {l[:110]}" for l in events or ["(none)"])
        out.append("")
        out.append("  Ctrl+C to close this window (the metadata run is not affected)")
        print("\n".join(out), flush=True)
        time.sleep(args.every)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
