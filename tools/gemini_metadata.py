"""Annotate the frames that still lack metadata with Gemini (same schema and prompt as the Kaggle notebook).

Reads every output/metadata/metadata_*.jsonl, skips images that already have valid metadata, and appends
rows to output/metadata/metadata_gemini.jsonl, so it can be stopped and restarted at any time. One worker per
API key (every GEMINI_API_KEYS entry in .env); a key that reports its daily quota is used up is dropped,
a per-minute limit is waited out. One model and one frame per request, so every record reads alike.
Merge afterwards with tools/merge_metadata.py.

Usage:
    python tools/gemini_metadata.py --limit 6          # try a few first
    python tools/gemini_metadata.py                    # everything still missing
"""
import argparse
import base64
import io
import json
import re
import sys
import threading
import time
from pathlib import Path

import httpx
from dotenv import dotenv_values
from PIL import Image
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.config import Settings  # noqa: E402
from app.image_metadata import PROMPT, ImageMetadata, json_schema  # noqa: E402

API = "https://generativelanguage.googleapis.com/v1beta"
OUT_DIR = ROOT / "output" / "metadata"
# One model for the whole corpus so every record reads alike (chosen 2026-11-23 after comparing
# 3.5-flash-lite, 3.5-flash, 3.6-flash and 3.1-flash-lite on crowded frames). Free tier: about 500
# requests per key per day for it; a key that runs out stops until the quota resets.
MODELS = ["gemini-3.1-flash-lite"]


def valid_ids(models=None):
    """Images with valid metadata from one of `models` (any model when None)."""
    done = set()
    for path in sorted(OUT_DIR.glob("metadata_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if models is not None and row.get("model") not in models:
                continue
            try:
                ImageMetadata.model_validate(row["metadata"])
                done.add(row["image_id"])
            except (KeyError, ValidationError):
                pass
    return done


def lean(schema):
    """Drop length limits and decoration: Gemini rejects the full schema ("too many states for serving").
    The limits are applied afterwards by trim()."""
    if isinstance(schema, list):
        return [lean(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    drop = {"maxLength", "maxItems", "title", "default", "additionalProperties"}
    return {k: lean(v) for k, v in schema.items() if k not in drop}


def response_schema(n):
    """JSON schema for n frames: {"frames": [{"image_number": k, "metadata": ImageMetadata}, ...]}."""
    single = lean(json_schema())
    defs = single.pop("$defs", {})
    defs["ImageMetadata"] = single
    return {
        "type": "object", "$defs": defs, "required": ["frames"],
        "properties": {"frames": {"type": "array", "minItems": n, "maxItems": n, "items": {
            "type": "object", "required": ["image_number", "metadata"],
            "properties": {"image_number": {"type": "integer", "minimum": 1, "maximum": n},
                           "metadata": {"$ref": "#/$defs/ImageMetadata"}}}}},
    }


def trim(value, schema, defs):
    """Cut strings and lists down to the schema limits so a slightly long answer is not thrown away."""
    if "$ref" in schema:
        schema = defs[schema["$ref"].rsplit("/", 1)[-1]]
    if "anyOf" in schema:
        for option in schema["anyOf"]:
            if option.get("type") != "null":
                schema = option
                break
    if isinstance(value, str) and "maxLength" in schema:
        return value[:schema["maxLength"]]
    if isinstance(value, list):
        items = value[:schema.get("maxItems", len(value))]
        return [trim(v, schema.get("items", {}), defs) for v in items]
    if isinstance(value, dict):
        props = schema.get("properties", {})
        return {k: trim(v, props[k], defs) for k, v in value.items() if k in props}
    return value


SINGLE = json_schema()
DEFS = SINGLE.get("$defs", {})


def clean(metadata):
    try:
        return ImageMetadata.model_validate(metadata).model_dump()
    except ValidationError:
        return ImageMetadata.model_validate(trim(metadata, SINGLE, DEFS)).model_dump()


def encode(path, max_side):
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class QuotaExhausted(Exception):
    pass


def call(client, key, model, images, batch, max_side, thinking="MINIMAL"):
    n = len(batch)
    instruction = PROMPT + (
        f"\n\nThere are {n} separate frames below, labelled Image 1 to Image {n}. Annotate each one on its own, "
        "never mixing people or objects between frames. Return one entry per frame with its image_number."
        if n > 1 else "")
    parts = [{"text": instruction}]
    for k, image_id in enumerate(batch, 1):
        parts.append({"text": f"Image {k}:"})
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": encode(images / image_id, max_side)}})
    # Thinking tokens count against maxOutputTokens. Typical frames use 3-4k; 18_2129 thought for 11.5k and
    # its JSON was cut at 12k, so every request gets the same, larger budget (the setting only caps length,
    # so answers that fit under 12k come out the same).
    payload = {"contents": [{"role": "user", "parts": parts}], "generationConfig": {
        "temperature": 0.0, "maxOutputTokens": 32000 * n, "responseMimeType": "application/json",
        "responseJsonSchema": response_schema(n), "thinkingConfig": {"thinkingLevel": thinking}}}
    while True:
        resp = client.post(f"{API}/models/{model}:generateContent", params={"key": key}, json=payload, timeout=180)
        if resp.status_code == 429:
            # A per-minute limit also answers 429 and its body can mention per-day quotas, so only a
            # violated PerDay quota with a long retry delay counts as the day's quota being used up.
            text = resp.text
            wait = re.search(r'"retryDelay":\s*"(\d+)', text)
            delay = int(wait.group(1)) if wait else 30
            if delay > 300 and any("PerDay" in q for q in re.findall(r'"quotaId":\s*"([^"]+)"', text)):
                raise QuotaExhausted()
            time.sleep(min(delay, 300) + 1)
            continue
        if resp.status_code in (500, 502, 503, 504):
            time.sleep(10)
            continue
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        candidate = body["candidates"][0]
        text = "".join(p.get("text", "") for p in candidate.get("content", {}).get("parts", []))
        return json.loads(text)["frames"], candidate.get("finishReason"), body.get("usageMetadata", {})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-request", type=int, default=1)  # 3 per request gave much thinner answers
    parser.add_argument("--limit", type=int, default=0, help="only this many images (0 = all missing)")
    parser.add_argument("--max-side", type=int, default=1024)
    parser.add_argument("--images", type=Path, default=ROOT / "runtime-data" / "images")
    parser.add_argument("--ids", type=Path, default=ROOT / "data" / "ids.json")
    parser.add_argument("--only", default="", help="comma list of image ids (ignores what is already done)")
    parser.add_argument("--out", type=Path, default=OUT_DIR / "metadata_gemini.jsonl")
    parser.add_argument("--thinking", default="HIGH", help="MINIMAL | LOW | MEDIUM | HIGH")
    parser.add_argument("--models", default=",".join(MODELS),
                        help="comma list; a key moves to the next model when its daily quota for one is used up")
    parser.add_argument("--threads-per-key", type=int, default=3)
    args = parser.parse_args()

    env = dotenv_values(ROOT / ".env")
    models = [m for m in args.models.split(",") if m]
    # Every GEMINI_API_KEYS entry: one worker per key.
    keys = Settings(_env_file=None, gemini_api_keys=env.get("GEMINI_API_KEYS") or "").gemini_keys
    if not keys:
        sys.exit("No GEMINI_API_KEYS in .env")
    done = valid_ids(models)
    # From the end of the list: Kaggle shards walk from the front, so the two never overlap while both run.
    todo = [i for i in reversed(json.loads(args.ids.read_text(encoding="utf-8"))) if i not in done]
    if args.only:
        todo = args.only.split(",")
    if args.limit:
        todo = todo[:args.limit]
    batches = [todo[i:i + args.per_request] for i in range(0, len(todo), args.per_request)]
    print(f"{len(done)} done, {len(todo)} to do in {len(batches)} requests, models {models}, {len(keys)} key(s)", flush=True)

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    stats = {"ok": 0, "bad": 0, "tokens": 0, "started": time.time()}

    def write(rows):
        with lock, out_path.open("a", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats["ok" if "metadata" in row else "bad"] += 1
            n = stats["ok"] + stats["bad"]
            rate = (time.time() - stats["started"]) / max(n, 1)
            print(f"{n}/{len(todo)}  {rate:.1f} s/image  eta {rate * (len(todo) - n) / 60:.0f} min  "
                  f"invalid {stats['bad']}  tokens {stats['tokens']}", flush=True)

    key_model = [0] * len(keys)  # index into models, shared by the threads of one key

    def worker(index, key):
        with httpx.Client() as client:
            while True:
                with lock:
                    if not batches or key_model[index] >= len(models):
                        return
                    batch = batches.pop(0)
                    m = key_model[index]
                model = models[m]
                try:
                    frames, finish, usage = call(client, key, model, args.images, batch, args.max_side, args.thinking)
                except QuotaExhausted:
                    with lock:
                        batches.insert(0, batch)
                        if key_model[index] == m:
                            key_model[index] += 1
                            nxt = models[m + 1] if m + 1 < len(models) else "none left; stopping this key"
                            print(f"key {index + 1}: daily quota of {model} used up -> {nxt}", flush=True)
                    continue
                except Exception as exc:
                    print(f"key {index + 1} {model}: request failed ({str(exc)[:200]})", flush=True)
                    write([{"image_id": i, "error": "request"} for i in batch])
                    continue
                by_number = {f.get("image_number"): f.get("metadata") for f in frames}
                rows = []
                for k, image_id in enumerate(batch, 1):
                    try:
                        rows.append({"image_id": image_id, "model": model, "metadata": clean(by_number[k])})
                    except (KeyError, TypeError, ValidationError):
                        rows.append({"image_id": image_id, "error": f"invalid:{finish}"})
                with lock:
                    stats["tokens"] += usage.get("totalTokenCount", 0)
                write(rows)

    threads = [threading.Thread(target=worker, args=(i, k)) for i, k in enumerate(keys)
               for _ in range(args.threads_per_key)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    left = sum(len(b) for b in batches)
    print(f"finished: {stats['ok']} written, {stats['bad']} invalid, {left} not attempted (quota)")


if __name__ == "__main__":
    main()
