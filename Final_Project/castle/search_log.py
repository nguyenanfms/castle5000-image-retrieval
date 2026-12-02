from datetime import datetime, timezone
import json
import logging
from threading import Lock
from uuid import uuid4


class SearchLog:
    def __init__(self, artifacts_dir):
        started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = artifacts_dir / "search_logs" / f"search-{started}-{uuid4().hex[:12]}.jsonl"
        self.lock = Lock()

    def record(self, *, source, request, context, search_mode, index_generation,
               results, took_ms, hint=None, status_code=200, rerank=None):
        if not (request["query"].strip() or request.get("image_key")):
            return None
        search_id = uuid4().hex
        entry = {
            "schema_version": 1, "search_id": search_id, "source": source,
            "type": "image" if request.get("image_key") else "text", **context,
            "query": request["query"], "hint": hint, "image_key": request.get("image_key"),
            "filters": {"batch": request.get("batch", ""), "hour": request.get("hour")},
            "requested_k": request["k"], "requested_mode": request["mode"],
            "search_mode": search_mode, "index_generation": index_generation,
            "took_ms": took_ms, "status_code": status_code,
            "results": [
                {"rank": rank, **{name: result[name] for name in
                                 ("key", "item_name", "filename", "batch", "score")},
                 **({"qwen": result["qwen"]} if "qwen" in result else {})}
                for rank, result in enumerate(results, 1)
            ],
        }
        if rerank is not None:
            entry["rerank"] = rerank
        try:
            with self.lock:
                entry["time"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                self.path.parent.mkdir(parents=True, exist_ok=True)
                line = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
                with self.path.open("ab", buffering=0) as stream:
                    offset = stream.tell()
                    try:
                        if stream.write(line) != len(line):
                            raise OSError("Incomplete search log entry")
                    except OSError:
                        stream.truncate(offset)
                        raise
        except OSError:
            logging.getLogger(__name__).exception("Could not write search results to %s", self.path)
            return None
        return search_id
