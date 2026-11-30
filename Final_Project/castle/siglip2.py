"""Local SigLIP 2 text tower and partner image-vector alignment."""

from functools import lru_cache
import hashlib
import json
from math import prod
import mmap
from threading import Lock
import warnings

import numpy as np


SIGLIP2_MODEL = {"model_name": "ViT-SO400M-16-SigLIP2-384", "pretrained": "webli"}
WEIGHTS_NAME = "siglip2-so400m-384-text.safetensors"
TOKENIZER_NAME = "gemma_tokenizer.model"


def map_cpu_weights(weights, torch, parameter_names):
    # A read-only file mapping keeps the 2.8 GB checkpoint backed by the file on Windows.
    # The safetensors PyTorch mapping can charge the full copy-on-write mapping to virtual memory.
    with weights.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= 100_000:
            raise ValueError("Invalid text checkpoint safetensors header.")
        header = json.loads(stream.read(size))
        backing = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
    offsets = []
    for source, key in parameter_names.items():
        info = header.get(source)
        if info is None:
            raise ValueError(f"Missing text tensor: {source}")
        first, last = info["data_offsets"]
        shape = info["shape"]
        if (info["dtype"] != "F32" or not 0 <= first < last <= len(backing) - 8 - size
                or first % 4 or not all(isinstance(n, int) and n > 0 for n in shape)
                or last - first != prod(shape) * 4):
            raise ValueError(f"Invalid tensor in the text checkpoint: {source}")
        offsets.append((first, last, key, shape))
    ranges = sorted(offsets)
    if any(before[1] > after[0] for before, after in zip(ranges, ranges[1:])):
        raise ValueError("Overlapping text checkpoint tensors.")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given buffer is not writable")
        return {key: torch.frombuffer(backing, dtype=torch.float32, offset=8 + size + first,
                                      count=(last - first) // 4).reshape(shape)
                for first, last, key, shape in offsets}


class SiglipTextEncoder:
    """Encode queries from the text tower of the partner's OpenCLIP checkpoint."""

    model_name = SIGLIP2_MODEL["model_name"]

    def __init__(self, weights, device, tokenizer_path=None):
        import open_clip
        import torch
        from open_clip.model import _build_text_tower

        self.torch = torch
        self.device = device
        config = open_clip.get_model_config(self.model_name)
        with torch.device("meta"):
            tower = _build_text_tower(config["embed_dim"], config["text_cfg"])
        if device == "cpu":
            state = map_cpu_weights(weights, torch, {"text." + key: key for key in tower.state_dict()})
        else:
            from safetensors import safe_open

            with safe_open(weights, framework="pt", device="cpu") as archive:
                state = {key.removeprefix("text."): archive.get_tensor(key)
                         for key in archive.keys() if key.startswith("text.")}
        tower.load_state_dict(state, strict=True, assign=True)
        self.tower = tower.eval().requires_grad_(False).to(device)
        if tokenizer_path and tokenizer_path.is_file():
            import sentencepiece
            from open_clip.tokenizer import get_clean_fn

            text_cfg = config["text_cfg"]
            processor = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path))
            if (processor.vocab_size(), processor.pad_id(), processor.eos_id()) != (text_cfg["vocab_size"], 0, 1):
                raise ValueError("SentencePiece vocabulary does not match SigLIP 2.")
            clean = get_clean_fn(text_cfg["tokenizer_kwargs"]["clean"])
            context = text_cfg["context_length"]

            def tokenize(queries):
                rows = []
                for query in queries:
                    tokens = processor.encode(clean(query), out_type=int)[:context - 1] + [1]
                    rows.append(tokens + [0] * (context - len(tokens)))
                return torch.tensor(rows, dtype=torch.long)

            self.tokenizer = tokenize
        elif tokenizer_path:
            from open_clip.tokenizer import HFTokenizer

            text_cfg = config["text_cfg"]
            self.tokenizer = HFTokenizer(str(tokenizer_path), context_length=text_cfg["context_length"],
                                         **text_cfg["tokenizer_kwargs"], local_files_only=True)
        else:
            self.tokenizer = open_clip.get_tokenizer(self.model_name)

    def text(self, query):
        with self.torch.inference_mode():
            tokens = self.tokenizer([query]).to(self.device)
            vector = self.tower(tokens).float()[0]
            return (vector / vector.norm().clamp_min(1e-8)).cpu().numpy()


def aligned_image_vectors(directory, records):
    import faiss

    items = json.loads((directory / "ids.json").read_text(encoding="utf-8"))
    source = faiss.read_index(str(directory / "index.faiss"))
    if len(set(items)) != len(items) or source.ntotal != len(items):
        raise ValueError("SigLIP index and IDs do not agree.")
    lookup = {item: i for i, item in enumerate(items)}
    if missing := set(r["filename"] for r in records) - lookup.keys():
        raise ValueError(f"SigLIP 2 lacks vectors for {len(missing)} indexed filenames.")
    if len({r["filename"] for r in records}) != len(records):
        raise ValueError("SigLIP 2 filenames must be unique in the Castle catalog.")
    vectors = source.reconstruct_n(0, source.ntotal)[[lookup[r["filename"]] for r in records]]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or (norms < 1e-8).any():
        raise ValueError("Invalid SigLIP index vectors.")
    vectors /= norms
    return vectors


def check_text_parity(directory, text_vector, dimension):
    if text_vector("a kitchen").shape != (dimension,):
        raise ValueError("SigLIP query dimension does not match the partner index.")
    parity_path = directory / "text_parity.json"
    if parity_path.is_file():
        parity = json.loads(parity_path.read_text(encoding="utf-8"))
        reference = np.asarray(parity["vectors"], dtype=np.float32)
        actual = np.stack([text_vector(q) for q in parity["texts"]])
        if reference.shape != actual.shape or not np.isfinite(reference).all() or not np.isfinite(actual).all():
            raise ValueError("Invalid SigLIP reference vectors.")
        similarity = np.sum(reference * actual, axis=1) / np.maximum(np.linalg.norm(reference, axis=1), 1e-8)
        if np.any(similarity < 0.99):
            raise ValueError("SigLIP encoder failed the partner text parity check.")
        print(f"SigLIP text parity min cosine: {similarity.min():.6f}", flush=True)


class SiglipRetrieval:
    def __init__(self, directory, records):
        self.directory = directory
        self.device = "cpu"
        self.encoder = None
        self.validated = False
        self.lock = Lock()
        for name in (WEIGHTS_NAME, TOKENIZER_NAME, "text_parity.json"):
            if not (directory / name).is_file():
                raise FileNotFoundError(f"Missing SigLIP 2 asset: {name}")
        import sentencepiece  # Validate optional runtime support before offering SigLIP 2 in the UI.

        self.matrix = aligned_image_vectors(directory, records)
        self.generation = "siglip2-" + hashlib.sha256(self.matrix.tobytes()).hexdigest()[:24]

    @lru_cache(maxsize=128)
    def text(self, query):
        with self.lock:
            if self.encoder is None:
                encoder = SiglipTextEncoder(self.directory / WEIGHTS_NAME, self.device,
                                           self.directory / TOKENIZER_NAME)
                if not self.validated:
                    check_text_parity(self.directory, lru_cache(maxsize=8)(encoder.text), self.matrix.shape[1])
                    self.validated = True
                self.encoder = encoder
            return self.encoder.text(query)

    def release(self):
        with self.lock:
            self.encoder = None
