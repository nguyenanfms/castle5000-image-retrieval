import hashlib
import json
import os
import time
import uuid
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .catalog import scan, chronological
from .model import ClipEncoder, ClipTextEncoder
from .partner_metadata import load_metadata_matcher
from .siglip2 import SiglipRetrieval
from .structured_metadata import build_structured_metadata, structured_rows


PEOPLE_MODE = "siglip2_people"
SIGLIP2_MODES = {"siglip2", "siglip2_hybrid", PEOPLE_MODE}
HYBRID_MODES = {"hybrid", "siglip2_hybrid", PEOPLE_MODE}


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def build(cfg, encoder_factory=ClipEncoder):
    started = time.perf_counter()
    records = scan(cfg)
    usable = [r for r in records if not r["excluded"]]
    if not usable:
        raise ValueError("Tat ca anh deu bi exclude.")
    model_tag = hashlib.sha256(json.dumps(cfg.model_id, sort_keys=True).encode()).hexdigest()[:16]
    cache = cfg.artifacts_dir / "features" / model_tag
    thumbs = cfg.artifacts_dir / "thumbs"
    cache.mkdir(parents=True, exist_ok=True)
    thumbs.mkdir(parents=True, exist_ok=True)
    errors, vectors, indexed, pending = [], [], [], []
    print(f"Scan: {len(records)} anh; exclude: {len(records)-len(usable)}. Tao thumbnail...", flush=True)
    for position, r in enumerate(usable, 1):
        thumb = thumbs / (r["fingerprint"] + ".jpg")
        try:
            # Verify the source even when its feature is cached.
            with Image.open(cfg.data_dir / r["path"]) as original:
                im = ImageOps.exif_transpose(original).convert("RGB")
                if not thumb.exists():
                    im.thumbnail((400, 300))
                    im.save(thumb, "JPEG", quality=85)
            feature = cache / (r["fingerprint"] + ".npy")
            if feature.exists():
                vector = np.load(feature, allow_pickle=False)
                if vector.ndim != 1 or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-8:
                    raise ValueError("Cache vector khong hop le; xoa file feature nay va build lai.")
                vectors.append(vector)
                indexed.append(r)
            else:
                pending.append(r)
        except Exception as exc:
            errors.append({"path": r["path"], "error": str(exc)})
        if position % 1000 == 0 or position == len(usable):
            print(f"Thumbnail/source check: {position}/{len(usable)}; cached: {len(indexed)}; pending: {len(pending)}; errors: {len(errors)}", flush=True)
    encoder = encoder_factory(cfg) if pending else None
    batch_size = max(1, int(cfg.batch_size))
    i = 0
    while i < len(pending):
        chunk = pending[i:i+batch_size]
        images, valid = [], []
        for r in chunk:
            try:
                with Image.open(cfg.data_dir / r["path"]) as im:
                    images.append(ImageOps.exif_transpose(im).convert("RGB"))
                valid.append(r)
            except Exception as exc:
                errors.append({"path": r["path"], "error": str(exc)})
        try:
            feats = encoder.images(images) if images else []
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and batch_size > 1:
                batch_size = max(1, batch_size // 2)
                encoder.clear_oom()
                print(f"GPU thieu VRAM; giam batch_size xuong {batch_size} va thu lai.", flush=True)
                continue
            raise
        finally:
            for im in images:
                im.close()
        if len(feats) != len(valid):
            raise ValueError("So vector khong khop so anh.")
        for r, feature in zip(valid, feats):
            target = cache / (r["fingerprint"] + ".npy")
            temp = target.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.save(f, feature, allow_pickle=False)
            os.replace(temp, target)
            vectors.append(feature)
            indexed.append(r)
        i += len(chunk)
        print(f"Embedding: {i}/{len(pending)}; cached: {len(usable)-len(pending)-len(errors)}", flush=True)
    if not indexed:
        raise ValueError("Khong co anh doc duoc. Kiem tra build_errors.json va du lieu.")
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Embedding matrix khong hop le.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError("Embedding vector bang 0.")
    matrix /= norms
    # Publish one complete generation. CURRENT changes only after all files exist.
    generation = uuid.uuid4().hex
    folder = cfg.artifacts_dir / "indexes" / generation
    folder.mkdir(parents=True)
    np.save(folder / "embeddings.npy", matrix, allow_pickle=False)
    stats = {"scanned": len(records), "indexed": len(indexed), "excluded": len(records)-len(usable),
             "errors": errors, "dimension": matrix.shape[1], "model": cfg.model_id,
             "elapsed_s": round(time.perf_counter()-started, 2),
             "device": encoder.device if encoder else "cache", "generation": generation}
    atomic_json(folder / "manifest.json", {"model": cfg.model_id, "item_prefix": cfg.item_prefix,
                                          "records": indexed, "stats": stats})
    atomic_json(cfg.artifacts_dir / "build_report.json", stats)
    atomic_json(cfg.artifacts_dir / "CURRENT.json", {"generation": generation})
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return stats


class SearchIndex:
    def __init__(self, cfg, encoder_factory=ClipEncoder):
        self.cfg = cfg
        self.encoder_factory = encoder_factory
        self.encoder = None
        self.siglip2 = None
        self.model_lock = threading.Lock()
        current = json.loads((cfg.artifacts_dir / "CURRENT.json").read_text(encoding="utf-8"))
        generation = current["generation"]
        if not generation.isalnum():
            raise ValueError("Generation khong hop le.")
        folder = cfg.artifacts_dir / "indexes" / generation
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if manifest["model"] != cfg.model_id:
            raise ValueError("Model trong config da doi. Chay build lai truoc khi search.")
        if manifest.get("item_prefix", cfg.item_prefix) != cfg.item_prefix:
            raise ValueError("item_prefix da doi. Chay build lai de cap nhat ma DRES.")
        self.records = manifest["records"]
        self.stats = manifest["stats"]
        self.matrix = np.load(folder / "embeddings.npy", allow_pickle=False)
        if self.matrix.ndim != 2 or len(self.matrix) != len(self.records) or not np.isfinite(self.matrix).all():
            raise ValueError("Index hong hoac manifest khong khop. Chay build lai.")
        self.lookup = {r["key"]: i for i, r in enumerate(self.records)}
        self.ordered = sorted(self.records, key=chronological)
        self.metadata_matcher = None
        self.metadata_error = None
        self.people_matcher = None
        self.people_error = None
        try:
            self.metadata_matcher = load_metadata_matcher(cfg, self.records)
        except (OSError, ImportError, SyntaxError, ValueError, KeyError, AttributeError, TypeError) as exc:
            self.metadata_error = str(exc)[:230]
        self.hidden_filenames = (getattr(self.metadata_matcher, "test_card_filenames", frozenset())
                                 if cfg.filter_test_cards else frozenset())

    def load_siglip2(self):
        self.siglip2 = SiglipRetrieval(self.cfg.siglip2_dir, self.records)

    def load_people_metadata(self):
        matcher = self.metadata_matcher
        if matcher is None or self.cfg.image_metadata_dir is None:
            return
        try:
            rows = structured_rows(self.cfg.image_metadata_dir / "metadata.jsonl", matcher.ids)
            self.people_matcher = build_structured_metadata(matcher, rows)
        except (OSError, ImportError, ValueError, KeyError, AttributeError, TypeError) as exc:
            self.people_error = str(exc)[:230]

    @property
    def default_search_mode(self):
        if self.siglip2 is not None:
            return "siglip2_hybrid" if self.metadata_matcher is not None else "siglip2"
        return "hybrid" if self.metadata_matcher is not None else "clip"

    def search_generation(self, mode):
        return self.siglip2.generation if mode in SIGLIP2_MODES else self.stats["generation"]

    @lru_cache(maxsize=128)
    def query_vector(self, query):
        with self.model_lock:
            if self.encoder is None:
                if self.siglip2 is not None:
                    self.siglip2.release()
                use_text_tower = (self.siglip2 is not None and self.encoder_factory is ClipEncoder
                                  and self.cfg.model_name == "ViT-B-32" and self.cfg.pretrained == "laion2b_s34b_b79k")
                self.encoder = (ClipTextEncoder if use_text_tower else self.encoder_factory)(self.cfg)
            return self.encoder.text(query)

    def siglip_query_vector(self, query):
        with self.model_lock:
            # Only one full text model needs to be resident on this machine.
            self.encoder = None
            return self.siglip2.text(query)

    def record(self, key):
        if key not in self.lookup:
            raise KeyError("Khong tim thay anh trong index.")
        return self.records[self.lookup[key]]

    @staticmethod
    def public(record, score=None):
        result = {k: record[k] for k in ("key", "filename", "batch", "hour", "frame", "item_name", "ambiguous_item", "description")}
        result["score"] = float(score) if score is not None else None
        result["thumb"] = f"/api/image/{record['key']}?thumb=true"
        return result

    def effective_mode(self, mode, query, image_key=None):
        text = query.strip() and not image_key
        hybrid = text and mode in HYBRID_MODES and self.metadata_matcher is not None
        if mode in SIGLIP2_MODES and self.siglip2 is not None and (text or image_key):
            if hybrid and mode == PEOPLE_MODE and self.people_matcher is not None:
                return PEOPLE_MODE
            return "siglip2_hybrid" if hybrid else "siglip2"
        return "hybrid" if hybrid else "clip"

    def search(self, query="", k=60, batch="", hour=None, image_key=None, mode="clip"):
        mode = self.effective_mode(mode, query, image_key)
        siglip = self.siglip2 if mode in SIGLIP2_MODES else None
        matrix = siglip.matrix if siglip is not None else self.matrix
        indices = [i for i, r in enumerate(self.records)
                   if r["filename"] not in self.hidden_filenames
                   and (not batch or r["batch"] == batch) and (hour is None or r["hour"] == hour)]
        if not indices:
            return []
        if image_key:
            vector = matrix[self.lookup[self.record(image_key)["key"]]]
        elif query.strip():
            encode = self.siglip_query_vector if siglip is not None else self.query_vector
            vector = np.asarray(encode(query.strip()), dtype=np.float32)
        else:
            filtered = {self.records[i]["key"] for i in indices}
            return [self.public(r) for r in self.ordered if r["key"] in filtered][:k]
        if vector.shape != (matrix.shape[1],) or not np.isfinite(vector).all():
            raise ValueError("Query embedding khong khop index.")
        vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
        if mode in HYBRID_MODES:
            visual_scores = matrix @ vector
            if mode == PEOPLE_MODE:
                flat = self.metadata_matcher.match(query)
                _, people_match, _, _ = self.people_matcher.match(query, flat)
                bonus = (self.cfg.metadata_weight * float(visual_scores.std()) * people_match).astype(visual_scores.dtype)
            else:
                bonus = self.metadata_matcher.bonus(query, visual_scores, self.cfg.metadata_weight)
            scores = (visual_scores + bonus)[indices]
        else:
            scores = matrix[indices] @ vector
        order = np.argsort(-scores, kind="stable")[:k]
        return [self.public(self.records[indices[j]], scores[j]) for j in order]

    def neighbors(self, key, radius=6):
        current = self.record(key)
        if current["frame"] is None:
            return [self.public(current)]
        # Cross Batch boundaries only for the same source and hour with unique frames.
        group = [r for r in self.ordered if r["source"] == current["source"] and r["hour"] == current["hour"]]
        if len({r["frame"] for r in group}) != len(group):
            group = [r for r in group if r["batch"] == current["batch"]]
        pos = next(i for i, r in enumerate(group) if r["key"] == key)
        return [self.public(r) for r in group[max(0, pos-radius):pos+radius+1]]
