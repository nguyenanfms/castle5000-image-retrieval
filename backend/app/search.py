from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

# torch and faiss each bundle their own OpenMP runtime; on macOS loading both
# in one process aborts at import time ("OMP: Error #15"), and merely
# silencing that abort (KMP_DUPLICATE_LIB_OK alone) still segfaults once real
# work runs on both pools concurrently. Forcing everything to 1 OpenMP thread
# avoids that -- cheap here since we only encode one short query string per
# request; MPS/GPU work (used offline in tools/build_index.py) is unaffected.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import faiss
import numpy as np
import open_clip
import torch

faiss.omp_set_num_threads(1)
torch.set_num_threads(1)

from .config import Settings
from .image_metadata import MetadataStore
from .metadata_search import MetadataMatcher
from .events import neighbour_lists, one_per_event, smooth
from .temporal import Timeline
from .person_crops import PersonCrops
from .regions import RegionIndex, iou
from .regionclip import RegionClipIndex, SigLipRegionIndex
from .search_conditions import canonical_label, positive_checks, rank_checked_shortlist
from .ondemand_detector import OnDemandDetector


class IndexNotBuiltError(RuntimeError):
    pass


class VectorIndex:
    """Pure top-k search over a FAISS flat index + parallel id table.

    Kept separate from the CLIP model so the top-k logic (order, k-limit,
    unknown-id lookups) can be unit tested without downloading any model
    weights -- see backend/tests/test_search.py.
    """

    def __init__(self, index: faiss.Index, ids: list[str]):
        if index.ntotal != len(ids):
            raise IndexNotBuiltError(
                f"Index has {index.ntotal} vectors but {len(ids)} ids were given"
            )
        self.index = index
        self.ids = ids
        self.id_set = set(ids)

    @classmethod
    def load(cls, index_path: Path, ids_path: Path) -> "VectorIndex":
        if not index_path.exists() or not ids_path.exists():
            raise IndexNotBuiltError(
                f"Missing index at {index_path} or ids at {ids_path}. "
                "Run `python tools/build_index.py` first."
            )
        ids = json.loads(ids_path.read_text())
        index = faiss.read_index(str(index_path))
        return cls(index, ids)

    @property
    def num_images(self) -> int:
        return len(self.ids)

    def has_id(self, image_id: str) -> bool:
        return image_id in self.id_set

    def search_vector(self, vec: np.ndarray, k: int) -> list[dict]:
        k = min(k, self.num_images)
        if k <= 0:
            return []
        scores, idxs = self.index.search(vec, k)
        results: list[dict] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            results.append({"id": self.ids[idx], "score": float(score)})
        return results


class SearchEngine:
    """Loads the FAISS index + CLIP text encoder once and serves text->image search.

    Encoding a query is the expensive part, so concurrent encodes are bounded
    by a semaphore (per technical note section 4/8) instead of letting 40
    simultaneous requests fight over CPU with DRES.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[tuple, tuple[list[dict], int | None]] = OrderedDict()
        self._semaphore = asyncio.Semaphore(settings.encode_concurrency)
        self.vector_index = VectorIndex.load(settings.index_path, settings.ids_path)
        self.condition_detections, self.condition_detector_version = {}, None
        self.detector = OnDemandDetector(settings.images_dir, settings.detection_model_dir,
                                         threads=settings.detection_threads)
        self.person_crops = self._load_person_crops()
        self.region_index = None
        self.region_notice = 'Chỉ mục vùng chưa sẵn sàng; điều kiện chi tiết dùng toàn ảnh làm dự phòng.'
        try:
            self.region_index = self._load_regions(settings.region_index_dir)
            self.region_notice = None
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            logging.getLogger('retrieval').warning('Region index unavailable: %s', exc)
        self._global_vectors = self.vector_index.index.reconstruct_n(0, self.num_images)
        self.timeline = Timeline(self.vector_index.ids)
        self._image_positions = {image_id: i for i, image_id in enumerate(self.vector_index.ids)}
        self.image_metadata, self.metadata_matcher = self._load_image_metadata()
        self._load_model()
        if isinstance(self.region_index, SigLipRegionIndex):
            self._validate_siglip_parity(self.region_index, settings.region_index_dir)

    def _load_image_metadata(self):
        """Gemini metadata (tools/merge_metadata.py). Missing or broken: search runs on SigLIP alone."""
        path = getattr(self.settings, 'image_metadata_dir', None)
        if path is None or not (Path(path) / 'manifest.json').exists():
            return None, None
        try:
            store = MetadataStore.load(path, self.vector_index.ids)
            matcher = MetadataMatcher(store, self.vector_index.ids)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logging.getLogger('retrieval').warning('image_metadata_unavailable path=%s error=%s', path, exc)
            return None, None
        logging.getLogger('retrieval').info('image_metadata_loaded images=%d', matcher.coverage)
        return store, matcher

    def global_scores(self, query: str, vec: np.ndarray, details=()) -> np.ndarray:
        """SigLIP score of every image plus the metadata text match (search_metadata_weight)."""
        scores = self._global_vectors @ vec[0]
        weight = getattr(self.settings, 'search_metadata_weight', 0.0)
        matcher = getattr(self, 'metadata_matcher', None)
        if matcher is not None and weight > 0 and query:
            scores = scores + matcher.bonus(query, scores, weight, details)
        return scores

    def event_neighbours(self):
        cached = getattr(self, '_event_neighbours', None)
        window = int(getattr(self.settings, 'search_event_window_s', 0))
        if cached is None or cached[0] != window:
            cached = (window, neighbour_lists(self.vector_index.ids, window) if window > 0 else None)
            self._event_neighbours = cached
        return cached[1]

    def rank_global(self, query: str, vec: np.ndarray, k: int, details=(), temporal_scores=None) -> list[dict]:
        """Rows like VectorIndex.search_vector, ranked by global_scores, smoothed over each event's frames,
        and (search_one_per_event) one frame per event."""
        has_metadata = (getattr(self, 'metadata_matcher', None) is not None
                        and getattr(self.settings, 'search_metadata_weight', 0.0) > 0 and query)
        neighbours = self.event_neighbours() if hasattr(self, 'vector_index') else None
        if not has_metadata and neighbours is None and temporal_scores is None:
            return self.vector_index.search_vector(vec, k)
        scores = self.global_scores(query, vec, details) if has_metadata else self._global_vectors @ vec[0]
        if temporal_scores is not None and scores.size:
            low, high = np.percentile(scores, [10, 90])
            temporal_scores = max(high - low, 1e-6) * temporal_scores
        if neighbours is not None:
            scores = smooth(scores, neighbours, float(getattr(self.settings, 'search_event_share', 0.0)))
        if temporal_scores is not None:
            scores = scores + temporal_scores
        k = min(k, len(scores))
        if neighbours is not None and getattr(self.settings, 'search_one_per_event', False):
            order = np.argsort(-scores, kind='stable')
            top = one_per_event(order, self.vector_index.ids, neighbours, k)
        else:
            top = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
            top = top[np.argsort(-scores[top], kind='stable')]
        return [{'id': self.vector_index.ids[i], 'score': float(scores[i])} for i in top]

    def _load_person_crops(self):
        path = getattr(self.settings, 'person_crops_dir', None)
        if path is None or not (Path(path) / 'manifest.json').exists():
            return None
        try:
            store = PersonCrops.load(path, self.vector_index.ids, self.settings.embed_model_name,
                                     self.settings.embed_pretrained)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logging.getLogger('retrieval').warning('person_crops_unavailable path=%s error=%s', path, exc)
            return None
        self.detector.precomputed.update(store.detections)
        logging.getLogger('retrieval').info('person_crops_loaded labels=%s images=%d crops=%d', ','.join(store.detections), store.manifest['num_images'], len(store.vectors))
        return store

    def _load_regions(self, path):
        index = self._load_region_index(path)
        if isinstance(index, RegionClipIndex):
            index.global_label = self.settings.embed_model_name
        return index

    def _load_region_index(self, path):
        manifest=json.loads((path/'manifest.json').read_text())
        if manifest.get('schema')=='siglip-regions-v1':
            return SigLipRegionIndex.load(path, self.vector_index.ids,
                lambda texts: self._encode_text_sync(texts),
                self.settings.embed_model_name, self.settings.embed_pretrained)
        if manifest.get('schema')=='regionclip-v1':
            return RegionClipIndex.load(path,self.vector_index.ids)
        return RegionIndex.load(path,self.vector_index.ids,self.settings.embed_model_name,self.settings.embed_pretrained,self.vector_index.index.d)

    def person_regions(self):
        """Per image, boxes of indexed regions of kind "person"; computed once per region index."""
        index = self.region_index
        records = getattr(index, 'records', None)
        if not records:
            return None
        cached = getattr(self, '_person_regions', None)
        if cached is not None and cached[0] == index.version:
            return cached[1]
        boxes = {}
        for record in records:
            if record.get('kind') == 'person' and record.get('box'):
                boxes.setdefault(record['id'], []).append(record['box'])
        self._person_regions = (index.version, boxes)
        return boxes

    def refresh_regions(self):
        """Activate a completed build without disrupting whole-image search."""
        if self.region_index is not None:
            return
        path = self.settings.region_index_dir
        if not (path / 'manifest.json').exists():
            return
        try:
            loaded = self._load_regions(path)
        except (OSError, ValueError, KeyError, RuntimeError):
            return
        if isinstance(loaded, SigLipRegionIndex) and not self._validate_siglip_parity(loaded, path):
            return
        self.region_index = loaded
        self.region_notice = None
        with self._cache_lock:
            self._cache.clear()

    def _validate_siglip_parity(self, index, path):
        try:
            parity = json.loads((path / 'text_parity.json').read_text(encoding='utf-8'))
            actual = index.encode(parity['texts'])
            expected = np.asarray(parity['vectors'], dtype=np.float32)
            if expected.shape != actual.shape or not np.isfinite(expected).all():
                raise ValueError('Invalid reference text vectors')
            norms = np.linalg.norm(expected, axis=1, keepdims=True)
            if np.any(norms < 1e-8) or np.any(np.sum(actual * (expected / norms), axis=1) < .99):
                raise ValueError('Text encoder parity below 0.99')
            return True
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
            logging.getLogger('retrieval').warning('SigLIP region index disabled: %s', exc)
            if self.region_index is index:
                self.region_index = None
            self.region_notice = 'Chỉ mục vùng SigLIP chưa tương thích; đang dùng tìm kiếm toàn ảnh.'
            return False

    def _load_model(self) -> None:
        s = self.settings
        self.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model, _, self._image_preprocess = open_clip.create_model_and_transforms(
            s.embed_model_name, pretrained=s.embed_pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(s.embed_model_name)

    @property
    def num_images(self) -> int:
        return self.vector_index.num_images

    def has_id(self, image_id: str) -> bool:
        return self.vector_index.has_id(image_id)

    def _encode_text_sync(self, query: str) -> np.ndarray:
        tokens = self.tokenizer([query] if isinstance(query, str) else query).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return np.ascontiguousarray(feats.cpu().numpy().astype("float32"))

    async def encode_text(self, query: str) -> np.ndarray:
        async with self._semaphore:
            return await asyncio.to_thread(self._encode_text_sync, query)

    async def query_vector(self, query: str, original: str = "", weight: float = 0.0) -> np.ndarray:
        """The English plan's text vector, blended with the user's own words (e.g. the Vietnamese they typed) when
        weight > 0. SigLIP 2 reads many languages; the blend damps how much one LLM paraphrase ('sports' vs
        'athletic' vs 'sportswear' shirt) moves the ranking."""
        vec = await self.encode_text(query)
        if original and weight > 0 and original.strip() != query.strip():
            vec = vec + weight * await self.encode_text(original)
            vec = (vec / np.linalg.norm(vec, axis=1, keepdims=True)).astype("float32")
        return vec

    def _encode_image_crops_sync(self, crops):
        vectors = []
        # The app runs torch on one thread (see top of file); like Grounding DINO, crop encoding
        # borrows the detector's thread count, which stays 1 on macOS. 8 SigLIP2 crops: 42 s -> a few s.
        previous = torch.get_num_threads()
        torch.set_num_threads(max(1, int(getattr(self.detector, 'threads', 1) or 1)))
        try:
            for start in range(0, len(crops), 16):
                batch = torch.stack([self._image_preprocess(image) for image in crops[start:start + 16]]).to(self.device)
                with torch.no_grad():
                    features = self.model.encode_image(batch)
                    features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                vectors.append(features.cpu().numpy().astype('float32'))
        finally:
            torch.set_num_threads(previous)
        return np.concatenate(vectors) if vectors else np.empty((0, 0), dtype='float32')

    def crop_vectors_share_space(self):
        """True when region-index vectors are crops encoded by the same model as encode_image_crops."""
        index = self.region_index
        return (index is not None and getattr(index, 'records', None) is not None
                and getattr(index, 'model_name', None) == self.settings.embed_model_name
                and getattr(index, 'pretrained', None) == self.settings.embed_pretrained)

    def indexed_crop_vector(self, image_id, box, min_iou=0.85):
        """Precomputed vector of an indexed region that is almost the same box, else None.

        Exact crops reproduce the stored vector (cosine 1.0); a 5% box shift still gives 0.93-0.99,
        so only near-identical boxes are reused and the rest are encoded.
        """
        store = getattr(self, 'person_crops', None)
        if store is not None:
            vector = store.vector_for(image_id, box)
            if vector is not None:
                return vector
        if not self.crop_vectors_share_space():
            return None
        index = self.region_index
        best, row = 0.0, None
        for candidate in index.rows_by_image.get(image_id, ()):
            overlap = iou(box, index.records[candidate]['box'])
            if overlap > best:
                best, row = overlap, candidate
        return np.asarray(index.vectors[row], dtype=np.float32) if row is not None and best >= min_iou else None

    def diverse_person_images(self, ranked_ids, k, threshold):
        """Pick up to k images that show people not yet covered, using indexed person-region vectors.

        Greedy coverage: each step takes the image with the most person regions whose best cosine to
        every already-covered region is below threshold (ties keep the retrieval order). Images without
        indexed people, or once nothing new is gained, follow in retrieval order. Without a region index
        in the crop vector space the retrieval order is returned unchanged.
        """
        ranked_ids = list(dict.fromkeys(ranked_ids))
        if k <= 0 or not self.crop_vectors_share_space():
            return ranked_ids[:max(0, k)]
        index = self.region_index
        rows = {image_id: [r for r in index.rows_by_image.get(image_id, ())
                           if index.records[r].get('kind') == 'person'] for image_id in ranked_ids}
        pool = [image_id for image_id in ranked_ids if rows[image_id]]
        if not pool:
            return ranked_ids[:k]
        vectors = {image_id: np.asarray(index.vectors[rows[image_id]], dtype=np.float32) for image_id in pool}
        covered = np.empty((0, index.vectors.shape[1]), dtype=np.float32)
        chosen = []
        while len(chosen) < k:
            best, best_gain = None, 0
            for image_id in pool:
                if image_id in chosen:
                    continue
                v = vectors[image_id]
                gain = int(len(v)) if not len(covered) else int(((v @ covered.T).max(axis=1) < threshold).sum())
                if gain > best_gain:
                    best, best_gain = image_id, gain
            if best is None:
                break
            chosen.append(best)
            covered = np.concatenate([covered, vectors[best]])
        return (chosen + [x for x in ranked_ids if x not in chosen])[:k]

    async def encode_image_crops(self, crops):
        async with self._semaphore:
            return await asyncio.to_thread(self._encode_image_crops_sync, crops)

    async def detect_candidates(self, image_ids, labels, deadline):
        return await asyncio.to_thread(self.detector.detect_many, image_ids, labels, deadline)

    def _cache_get(self, key: tuple) -> tuple[list[dict], int | None] | None:
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        return None

    def _cache_put(self, key: tuple, value: tuple[list[dict], int | None]) -> None:
        with self._cache_lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self.settings.search_cache_size:
                self._cache.popitem(last=False)

    async def retrieve_shortlist(self, query, k, details, candidate_k, threshold, weight, context_weight=0.0):
        index = self.region_index
        return await self._retrieve_shortlist(index, query, k, details, candidate_k, threshold, weight, context_weight)

    async def _retrieve_shortlist(self, index, query, k, details, candidate_k, threshold, weight, context_weight=0.0,
                                  vec=None, temporal_scores=None):
        vec = vec if vec is not None else await self.encode_text(query)
        if not details or not isinstance(index, RegionClipIndex):
            return self.rank_global(query, vec, k, details, temporal_scores)
        baseline = self.rank_global(query, vec, max(k, candidate_k), details, temporal_scores)
        ranked = await asyncio.to_thread(index.rank_shortlist, baseline, details,
                                         candidate_k, threshold, weight, context_weight)
        return ranked[:k]

    async def search_demo(self, query, k, details, mode, conditions=(), original='', original_weight=None,
                          temporal=None):
        blend = float(getattr(self.settings, 'search_original_weight', 0.0) if original_weight is None else original_weight)
        original = original if blend > 0 and not temporal else ''
        conditions = tuple(dict.fromkeys(conditions))
        index = self.region_index if isinstance(self.region_index, RegionClipIndex) else None
        candidate_k = min(self.settings.search_candidate_k, self.num_images)
        threshold = self.settings.search_region_threshold
        weight = self.settings.search_region_weight
        version = index.version if index else None
        # Grounding DINO in search is opt-in: without it, conditions use RegionCLIP regions only.
        use_detector = bool(conditions) and getattr(self.settings, 'search_detection_enabled', False)
        detector_version = 'grounding-dino-on-demand-v1' if use_detector else ('regions-only' if conditions else None)
        actual_mode = 'clip_region' if mode == 'clip_region' and (conditions or (details and index)) else 'clip'
        key = ('demo', query, original, blend, k, tuple(details), conditions, mode, version, detector_version,
               candidate_k, threshold, weight, temporal.model_dump_json() if temporal else None)
        cached = self._cache_get(key)
        if cached is not None:
            results, checked = cached
            return results, 0, actual_mode, version, checked
        started = time.perf_counter()
        checked = None
        temporal_scores = None
        temporal_evidence = []
        if temporal:
            descriptions = dict.fromkeys(item.description_en for item in temporal.context)
            if temporal.boundary:
                descriptions[temporal.boundary.description_en] = None
            text_scores = {}
            for description in descriptions:
                vec = await self.encode_text(description)
                text_scores[description] = self._global_vectors @ vec[0]
            temporal_scores = await asyncio.to_thread(self.timeline.score, temporal, text_scores, temporal_evidence)
        if actual_mode == 'clip_region' and conditions:
            baseline = self.rank_global(query, await self.query_vector(query, original, blend), self.num_images,
                                        details, temporal_scores)
            labels = {canonical_label(value) for c in conditions
                      if c.kind not in {'action', 'other'} for value in (c.subject, c.target) if value} if use_detector else set()
            labels.discard(None)
            limit = min(len(baseline), self.settings.detection_max_images)
            detections = await self.detect_candidates([row['id'] for row in baseline[:limit]], labels,
                time.monotonic() + self.settings.detection_timeout_s) if labels else {}
            ranked, examined = await asyncio.to_thread(
                rank_checked_shortlist, index, baseline, details, conditions, candidate_k, threshold, weight,
                detections, target_k=k, person_regions=None if use_detector else self.person_regions(),
            )
            checked = len(detections) if use_detector else examined
        elif actual_mode == 'clip_region':
            ranked = await self._retrieve_shortlist(index, query, k, details, candidate_k, threshold, weight,
                                                    vec=await self.query_vector(query, original, blend),
                                                    temporal_scores=temporal_scores)
            checked = candidate_k
        else:
            ranked = self.rank_global(query, await self.query_vector(query, original, blend), k, details, temporal_scores)
        results = []
        for rank, row in enumerate(ranked, 1):
            region_label = getattr(index, 'model_label', 'RegionCLIP-RN50')
            # Keep labels set by the index (whole-image fallbacks, detector checks); label the rest.
            matches = [{**match, 'source': match.get('source') or 'region',
                        'model': match.get('model') or region_label} for match in row.get('matches', [])]
            checks = row.get('conditions') if 'conditions' in row else positive_checks(matches)
            if temporal_evidence:
                position = self._image_positions[row['id']]
                evidence = [
                    {**item.model_dump(), 'image_id': self.vector_index.ids[other], 'delta_seconds': delta}
                    for item, frames in temporal_evidence if position in frames
                    for other, delta in [frames[position]]
                ]
                row = {**row, 'temporal_evidence': evidence}
            results.append({**row, 'final_rank': rank, 'clip_rank': row.get('clip_rank', rank),
                            'region_evaluated': row.get('region_evaluated', False),
                            'matches': matches, 'conditions': checks})
        # An interrupted scan must be retried, not cached as complete.
        if not (actual_mode == 'clip_region' and conditions and labels and checked < limit):
            self._cache_put(key, (results, checked))
        return results, int((time.perf_counter() - started) * 1000), actual_mode, version, checked

    async def search(self, query: str, k: int, detail_queries: list[str] | None = None) -> tuple[list[dict], int]:
        details = tuple(detail_queries or [])
        version = self.region_index.version if self.region_index else 'global-fallback'
        key = (query, k, details, version)
        cached = self._cache_get(key)
        if cached is not None:
            return cached[0], 0

        t0 = time.perf_counter()
        if not details:
            vec = await self.encode_text(query)
            results = self.rank_global(query, vec, k)
        elif isinstance(self.region_index,RegionClipIndex):
            baseline=query or '. '.join(details)
            vec=await self.encode_text(baseline)
            scores=self.global_scores(baseline,vec,details)
            results=await asyncio.to_thread(self.region_index.rank_fused,list(details),scores,self.vector_index.ids,k,bool(query))
        else:
            vectors = await self.encode_text(([query] if query else []) + list(details))
            whole = vectors[0] if query else None
            detail_vectors = vectors[1:] if query else vectors
            regions = self.region_index or RegionIndex(np.empty((0, self.vector_index.index.d), dtype='float32'), [], self.vector_index.ids, version)
            results = await asyncio.to_thread(regions.rank, detail_vectors, self._global_vectors, self.vector_index.ids, k, whole, list(details))
        took_ms = int((time.perf_counter() - t0) * 1000)

        self._cache_put(key, (results, None))
        return results, took_ms
