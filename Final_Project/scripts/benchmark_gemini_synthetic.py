"""Measure live Gemini latency on generated scenes, without reading the Castle5000 dataset."""

import argparse
import asyncio
import base64
from collections import Counter
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import statistics
from time import perf_counter

import httpx
from PIL import Image, ImageDraw


MODELS = {"gemini-3.8-flash": "LOW", "gemini-3.5-flash-lite": "MINIMAL", "gemini-4-hydrogen": "LOW"}
SCHEMA = {"type": "object", "properties": {"holder": {"type": "string", "enum": ["red", "blue", "green"]},
                                           "on_left": {"type": "boolean"}},
          "required": ["holder", "on_left"]}
LOCAL_TZ = timezone(timedelta(hours=7))


def scene(example):
    colors = ("red", "blue", "green")
    shirts = colors[example % 3:] + colors[:example % 3]
    person = (example // 3) % 3
    with Image.new("RGB", (480, 260), "white") as picture:
        draw = ImageDraw.Draw(picture)
        for i, (x, color) in enumerate(zip((90, 240, 390), shirts, strict=True)):
            draw.ellipse((x - 20, 30, x + 20, 70), fill="#e0ad81", outline="black")
            draw.rectangle((x - 30, 72, x + 30, 153), fill=color)
            draw.line((x + 15, 82, x + 48, 122), fill=color, width=12)
            draw.line((x - 14, 150, x - 21, 212), fill="#333333", width=14)
            draw.line((x + 14, 150, x + 21, 212), fill="#333333", width=14)
            if i == person:
                draw.rectangle((x + 45, 114, x + 61, 140), fill="black")
                draw.rectangle((x + 48, 117, x + 58, 136), fill="yellow")
        with io.BytesIO() as buffer:
            picture.save(buffer, format="JPEG", quality=85)
            image = base64.b64encode(buffer.getvalue()).decode("ascii")
    parts = [{"text": "Three illustrated people are in a row. Which shirt color belongs to the person holding "
                      "the black phone with the yellow screen? Set on_left to true if that person is left of the "
                      "person in the middle."},
             {"inlineData": {"mimeType": "image/jpeg", "data": image}}]
    return parts, {"holder": shirts[person], "on_left": person == 0}


async def probe(client, model, level, example, phase, timeout):
    parts, expected = scene(example)
    row = {"model": model, "thinking": level, "phase": phase, "example": example,
           "started_at": datetime.now(LOCAL_TZ).isoformat(timespec="seconds")}
    start = perf_counter()
    try:
        async with asyncio.timeout(timeout):
            response = await client.post(f"v1beta/models/{model}:generateContent", json={
                "contents": [{"parts": parts}],
                "generationConfig": {"thinkingConfig": {"thinkingLevel": level},
                                     "responseMimeType": "application/json", "responseJsonSchema": SCHEMA},
            })
        row["http"] = response.status_code
        if response.is_success:
            parts = response.json()["candidates"][0]["content"]["parts"]
            visible = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            row["correct"] = json.loads(visible) == expected
    except (TimeoutError, httpx.TimeoutException):
        row["error"] = "timeout"
    except httpx.RequestError as exc:
        row["error"] = type(exc).__name__
    except (ValueError, KeyError, IndexError, TypeError):
        row["error"] = "invalid_output"
    row["seconds"] = round(perf_counter() - start, 3)
    return row


def save(path, state, rows, next_wave=None):
    summary = {}
    for phase in dict.fromkeys(row["phase"] for row in rows):
        group = summary[phase] = {}
        for model in MODELS:
            selected = [row for row in rows if row["phase"] == phase and row["model"] == model]
            if not selected:
                continue
            success = [row["seconds"] for row in selected if "correct" in row]
            delays = [row["seconds"] for row in selected]
            group[model] = {"attempts": len(selected), "parsed": len(success),
                            "correct": sum(row.get("correct", False) for row in selected),
                            "outcomes": dict(Counter(str(row.get("http", row.get("error"))) for row in selected)),
                            "latency_all": percentiles(delays), "latency_parsed": percentiles(success)}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"state": state, "next_wave": next_wave, "summary": summary, "rows": rows},
                                    indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def percentiles(delays):
    if not delays:
        return None
    p95 = statistics.quantiles(delays, n=20, method="inclusive")[-1] if len(delays) > 1 else delays[0]
    return {"p50": round(statistics.median(delays), 3), "p95": round(p95, 3)}


async def run(args, key):
    rows = []
    save(args.output, "running", rows)
    async with httpx.AsyncClient(base_url="https://generativelanguage.googleapis.com/", follow_redirects=False,
                                 timeout=httpx.Timeout(args.timeout, connect=4), headers={"x-goog-api-key": key}) as client:
        try:
            response = await client.get("v1beta/models/gemini-3.8-flash")
        except httpx.RequestError:
            save(args.output, "connection_error", rows)
            return 1
        if response.status_code in (400, 401, 403):
            save(args.output, f"key_http_{response.status_code}", rows)
            return 1

        for wave in range(args.followups + 1):
            if wave:
                due = datetime.now(LOCAL_TZ) + timedelta(minutes=args.gap_minutes)
                save(args.output, "waiting_for_next_wave", rows, due.isoformat(timespec="seconds"))
                await asyncio.sleep(args.gap_minutes * 60)
            for example in range(args.repetitions if wave == 0 else 5):
                for model, level in MODELS.items():
                    row = await probe(client, model, level, example + wave * 100, f"serial_wave_{wave + 1}", args.timeout)
                    rows.append(row)
                    save(args.output, "running", rows)
                    print(model, row.get("http", row.get("error")), row["seconds"], flush=True)
                    if row.get("http") in (401, 403):
                        save(args.output, f"key_http_{row['http']}", rows)
                        return 1
            if wave == 0 and args.parallel:
                model = "gemini-3.8-flash"
                rows.extend(await asyncio.gather(*(probe(client, model, MODELS[model], i, "parallel", args.timeout)
                                                  for i in range(args.parallel))))
                save(args.output, "running", rows)
    save(args.output, "complete", rows)
    return 0


async def compare(args, key):
    models = ("gemini-3.8-flash", "gemini-4-hydrogen")
    rows = []
    save(args.output, "running", rows)
    async with httpx.AsyncClient(base_url="https://generativelanguage.googleapis.com/", follow_redirects=False,
                                 timeout=httpx.Timeout(args.timeout, connect=4),
                                 headers={"x-goog-api-key": key}) as client:
        for model in models:
            try:
                response = await client.get(f"v1beta/models/{model}")
            except httpx.RequestError:
                save(args.output, "connection_error", rows)
                return 1
            if not response.is_success:
                save(args.output, f"preflight_http_{response.status_code}", rows)
                return 1
        for round_number in (1, 2):
            if round_number == 2:
                due = datetime.now(LOCAL_TZ) + timedelta(minutes=args.gap_minutes)
                save(args.output, "waiting_for_next_wave", rows, due.isoformat(timespec="seconds"))
                await asyncio.sleep(args.gap_minutes * 60)
            for start in range(0, args.repetitions, 2):
                batch = await asyncio.gather(*(probe(client, model, "LOW", example, f"round_{round_number}", args.timeout)
                                               for example in range(start, min(start + 2, args.repetitions))
                                               for model in models))
                rows.extend(batch)
                save(args.output, "running", rows)
                print(f"Round {round_number}: {min(start + 2, args.repetitions)}/{args.repetitions} pairs", flush=True)
                if any(row.get("http") in (401, 403) for row in batch):
                    save(args.output, "key_rejected", rows)
                    return 1
    save(args.output, "complete", rows)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--parallel", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=15)
    parser.add_argument("--followups", type=int, default=0)
    parser.add_argument("--gap-minutes", type=float, default=120)
    parser.add_argument("--compare", action="store_true", help="Run two paired Flash 3.8 and Hydrogen rounds, four requests at once")
    parser.add_argument("--output", type=Path, default=Path("artifacts/gemini_synthetic_benchmark.json"))
    args = parser.parse_args()
    if args.repetitions < 1 or args.parallel < 0 or args.timeout < 4 or args.followups < 0 or args.gap_minutes <= 0:
        parser.error("Invalid benchmark settings")
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        parser.error("Set GEMINI_API_KEY in this process before starting")
    runner = compare if args.compare else run
    return asyncio.run(runner(args, key))


if __name__ == "__main__":
    raise SystemExit(main())
