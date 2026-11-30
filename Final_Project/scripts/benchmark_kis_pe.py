"""Build a local PE-Core index and replay the labeled Castle5000 KIS hints."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps

from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from scripts.benchmark_kis_replay import hybrid
from scripts.benchmark_kis_sequences import SECONDS, min_rank_order, rank_positions, score_order


SOURCE = "3e352cca660658d4b5c90f42a7808b11469e4c66"
LEVELS = (5, 24, 48, 100, 200)
BASELINE = "siglip2_bm25"
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Checkpoint:
    revision: str
    sha256: str
    image_size: int
    dimension: int


CHECKPOINTS = {
    "PE-Core-B16-224": Checkpoint("a16450b46fef32363459920c2685a1b4ef13dcd9",
                                 "0a5c220aa083488e0fc9221f766dced8a576b7074662d9b9da923da1e8844fce",
                                 224, 1024),
    "PE-Core-S16-384": Checkpoint("aabf3b990573d8114ae6e501b4697106beac8f19",
                                 "ccc8340a14ea3ebf557a288ba4ed4a5bc026ab98bb4da42fc745d44b4c5c5ffb",
                                 384, 512),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_revision(assets, name):
    checkpoint = assets / f"{name}.pt"
    digest = sha256(checkpoint)
    if digest != CHECKPOINTS[name].sha256:
        raise ValueError(f"{name} checkpoint checksum differs: {digest}")
    return checkpoint


def load_encoder(assets, checkpoint, tower, device):
    import torch

    sys.path[:0] = [str(assets / "perception_models"), str(assets / "deps")]
    from core.vision_encoder import pe, transforms

    name = checkpoint.stem
    state = torch.load(str(checkpoint), map_location="cpu", mmap=True, weights_only=True)
    state = state.get("state_dict", state.get("weights", state))
    state = {name.removeprefix("module."): value for name, value in state.items()}
    if tower == "image":
        # The official vision tower keeps rotary frequencies outside the checkpoint.
        model = pe.VisionTransformer.from_config(name)
        model.load_state_dict({name.removeprefix("visual."): value for name, value in state.items()
                               if name.startswith("visual.")}, assign=True)
        prepare = transforms.get_image_transform(model.image_size)
    else:
        with torch.device("meta"):
            model = pe.TextTransformer(**asdict(pe.PE_TEXT_CONFIG[name]))
        model.load_state_dict({name: value for name, value in state.items()
                               if not name.startswith("visual.") and name != "logit_scale"}, assign=True)
        if model.attn_mask is not None:
            model.attn_mask = model.build_causal_mask()
        prepare = transforms.get_text_tokenizer(model.context_length)
    return model.eval().to(device), prepare


def vectors(model, batch, device, dimension):
    import torch

    with torch.inference_mode(), torch.autocast("cuda", enabled=device == "cuda"):
        output = model(batch.to(device))
        array = torch.nn.functional.normalize(output.float(), dim=-1).cpu().numpy()
    if array.shape != (len(batch), dimension) or not np.isfinite(array).all():
        raise ValueError("PE-Core returned invalid vectors")
    if not np.allclose(np.linalg.norm(array, axis=1), 1.0, atol=1e-5):
        raise ValueError("PE-Core vectors are not unit length")
    return array


def image_vectors(assets, checkpoint, index, positions, device, batch_size):
    import torch

    started = time.perf_counter()
    model, prepare = load_encoder(assets, checkpoint, "image", device)
    print(f"Image tower ready after {time.perf_counter() - started:.2f}s ({device}).", flush=True)
    dimension = CHECKPOINTS[checkpoint.stem].dimension
    image_matrix = np.empty((len(positions), dimension), dtype=np.float32)
    for start in range(0, len(positions), batch_size):
        selected = positions[start:start + batch_size]
        images = []
        for i in selected:
            with Image.open(index.cfg.data_dir / index.records[i]["path"]) as image:
                images.append(prepare(ImageOps.exif_transpose(image)))
        end = start + len(images)
        image_matrix[start:end] = vectors(model, torch.stack(images), device, dimension)
        if end % (batch_size * 25) == 0 or end == len(positions):
            print(f"PE-Core {end}/{len(positions)} images, {time.perf_counter() - started:.1f}s.", flush=True)
    return image_matrix, {
        "device": device, "batch_size": batch_size,
        "inference_precision": "fp16 autocast" if device == "cuda" else "fp32",
        "seconds": time.perf_counter() - started,
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2) if device == "cuda" else None,
    }


def prompt_vectors(assets, checkpoint, manifest, device):
    started = time.perf_counter()
    model, tokenizer = load_encoder(assets, checkpoint, "text", device)
    dimension = CHECKPOINTS[checkpoint.stem].dimension
    hints = [(case["id"], second, query) for case in manifest["cases"]
             for second, query in zip(SECONDS, case["queries"], strict=True)]
    short_hints = read_json(ROOT / "evaluation" / "kis_pe_short_hints.json")
    outputs, alternatives, rows = [], {}, []
    loaded_seconds = time.perf_counter() - started
    for case, second, query in hints:
        tokens = len(tokenizer.encode(query)) + 2
        started = time.perf_counter()
        outputs.append(vectors(model, tokenizer([query]), device, dimension)[0])
        rows.append({"case_id": case, "second": second, "query": query, "tokens": tokens,
                     "truncated": tokens > model.context_length, "seconds": time.perf_counter() - started})
    for i, row in enumerate(rows):
        if row["second"] == 90 and row["case_id"] in short_hints:
            short = short_hints[row["case_id"]]
            tokens = len(tokenizer.encode(short)) + 2
            if not row["truncated"] or tokens > model.context_length:
                raise ValueError(f"Short hint is incompatible with {row['case_id']}: {tokens} tokens")
            row.update(short_query=short, short_tokens=tokens)
            alternatives[i] = vectors(model, tokenizer([short]), device, dimension)[0]
    warm = [row["seconds"] for row in rows[1:]]
    latency = np.percentile(warm, [50, 95]).tolist()
    return np.stack(outputs), alternatives, {"device": device, "context_length": model.context_length,
                                            "load_seconds": loaded_seconds, "warm_p50_seconds": latency[0],
                                            "warm_p95_seconds": latency[1], "queries": rows}


def comparison(rows, cases):
    modes = tuple(rows[0]["ranks"])
    included = set(cases)
    rows = [row for row in rows if row["case_id"] in included]
    draws = np.random.default_rng(314).integers(0, len(cases), size=(10000, len(cases)))
    first = {mode: {case: next((row["second"] for row in rows
                                if row["case_id"] == case and row["ranks"][mode] <= 24), None)
                    for case in cases} for mode in modes}
    base = first[BASELINE]
    results = {}
    for mode in modes:
        first_mode = first[mode]
        gained = [case for case in cases if first_mode[case] is not None and base[case] is None]
        lost = [case for case in cases if first_mode[case] is None and base[case] is not None]
        paired = np.array([int(first_mode[case] is not None) - int(base[case] is not None) for case in cases])
        changed = {case: [base[case], first_mode[case]] for case in cases if base[case] != first_mode[case]}
        results[mode] = {
            "hit_by_second": {second: {level: sum(row["ranks"][mode] <= level for row in rows
                                                  if row["second"] == second) for level in LEVELS}
                              for second in SECONDS},
            "first_top24": first_mode,
            "top24_by_30": sum(value is not None and value <= 30 for value in first_mode.values()),
            "top24_ever": sum(value is not None for value in first_mode.values()),
            "first_top24_changes_vs_siglip2": changed,
            "ever_gained_vs_siglip2": gained,
            "ever_lost_vs_siglip2": lost,
            "ever_paired_bootstrap95_pp": np.percentile(100 * paired[draws].mean(axis=1), [2.5, 97.5]).tolist(),
        }
    return results


def replay(source, manifest, image_matrix, text_matrix, alternatives):
    records = manifest["records"]
    hidden = set(manifest["hidden_test_cards"])
    eligible = np.array([i for i, record in enumerate(records) if record["filename"] not in hidden])
    with np.load(source / "scores.npz", allow_pickle=False) as archive:
        clip, siglip, match = (archive[name] for name in ("clip", "siglip", "bm25_match"))
    pe = text_matrix @ image_matrix.T
    if not (clip.shape == siglip.shape == match.shape == pe.shape):
        raise ValueError("PE-Core and reference score rows differ")
    reference = read_json(source / "replay" / "report.json")
    if reference["generation"] != manifest["generation"] or reference["eligible"] != len(eligible):
        raise ValueError("Reference replay and PE-Core corpus differ")
    rows = []
    mappings = {"clip_bm25": "clip", BASELINE: "siglip2", "clip_siglip2_min_rank": "min_rank"}
    for case in manifest["cases"]:
        targets = np.flatnonzero(np.isin(eligible, case["targets"]))
        if len(targets) != len(case["targets"]) or not len(targets):
            raise ValueError(f"Missing eligible labels for {case['id']}")
        for second in SECONDS:
            i = len(rows)
            clip_order, siglip_order, pe_order = (score_order(hybrid(scores[i], match[i],
                                                                   manifest["metadata_weight"])[eligible])
                                                 for scores in (clip, siglip, pe))
            orders = {
                "clip_bm25": clip_order,
                BASELINE: siglip_order,
                "clip_siglip2_min_rank": min_rank_order((clip_order, siglip_order)),
                "pe": score_order(pe[i, eligible]),
                "pe_bm25": pe_order,
                "siglip2_pe_min_rank": min_rank_order((siglip_order, pe_order)),
                "clip_siglip2_pe_min_rank": min_rank_order((clip_order, siglip_order, pe_order)),
            }
            short_order = pe_order
            if i in alternatives:
                short_scores = image_matrix @ alternatives[i]
                short_order = score_order(hybrid(short_scores, match[i], manifest["metadata_weight"])[eligible])
            orders["pe_bm25_short"] = short_order
            orders["siglip2_pe_min_rank_short"] = min_rank_order((siglip_order, short_order))
            ranks = {mode: int(rank_positions(order)[targets].min()) for mode, order in orders.items()}
            expected = reference["rows"][i]
            if (expected["case_id"], expected["second"]) != (case["id"], second) or any(
                    (ranks[mode] if ranks[mode] <= 200 else None) != expected["ranks"][name]
                    for mode, name in mappings.items()):
                raise ValueError(f"Could not reproduce the baseline for {case['id']} at {second}s")
            rows.append({"case_id": case["id"], "second": second, "ranks": ranks,
                         "top24_ids": {mode: [records[eligible[j]]["item_name"] for j in order[:24]]
                                       for mode, order in orders.items()}})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "build", "replay"))
    parser.add_argument("--model", choices=CHECKPOINTS, default="PE-Core-B16-224")
    parser.add_argument("--assets", type=Path, default=ROOT / ".runtime" / "pe-eval")
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts" / "kis_replay_20261129")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    os.environ["HF_HUB_OFFLINE"] = "1"
    cfg = load_config()
    index = SearchIndex(cfg)
    manifest = read_json(args.source / "manifest.json")
    records = [{key: record[key] for key in ("key", "item_name", "filename")} for record in index.records]
    if (index.stats["generation"] != manifest["generation"] or records != manifest["records"]
            or len({record["key"] for record in records}) != len(records)
            or sorted(index.hidden_filenames) != manifest["hidden_test_cards"]):
        raise ValueError("Current Castle index and reference manifest disagree")
    checkpoint = checkpoint_revision(args.assets, args.model)
    spec = CHECKPOINTS[args.model]
    args.out = args.out or ROOT / "artifacts" / f"kis_{args.model.lower()}_20261130"
    args.out.mkdir(parents=True, exist_ok=True)
    index_folder = args.assets / args.model
    index_folder.mkdir(exist_ok=True)
    matrix_path = index_folder / "image_vectors.npy"
    index_path = index_folder / "image_manifest.json"
    identity = {"model": args.model, "revision": spec.revision, "source": SOURCE, "sha256": spec.sha256,
                "generation": manifest["generation"], "records": records,
                "transform": f"Meta standard full-frame {spec.image_size}px bilinear after EXIF transpose"}
    if args.stage in ("build", "pilot"):
        positions = list(range(len(records)))
        if args.stage == "pilot":
            cases = {case["id"]: case for case in manifest["cases"]}
            positions = [cases[name]["targets"][0] for name in ("stove-group", "phone-edge", "island-sink")]
        matrix, timing = image_vectors(args.assets, checkpoint, index, positions,
                                       args.device or "cuda", args.batch)
        if args.stage == "pilot":
            prompt_matrix, _, text = prompt_vectors(args.assets, checkpoint, manifest, "cpu")
            atomic_json(args.out / "pilot.json", {"image_shape": list(matrix.shape), "image": timing, "text": text,
                                                "max_token_count": max(row["tokens"] for row in text["queries"]),
                                                "finite_pair_scores": bool(np.isfinite(prompt_matrix @ matrix.T).all())})
            print("Pilot image and text inference complete.", flush=True)
        else:
            temp = matrix_path.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.save(stream, matrix, allow_pickle=False)
            temp.replace(matrix_path)
            atomic_json(index_path, {**identity, "timing": timing, "vectors_sha256": sha256(matrix_path)})
    else:
        saved = read_json(index_path)
        matrix = np.load(matrix_path, allow_pickle=False)
        if (any(saved[key] != value for key, value in identity.items())
                or saved["vectors_sha256"] != sha256(matrix_path)
                or matrix.shape != (len(records), spec.dimension) or matrix.dtype != np.float32
                or not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5)):
            raise ValueError("PE-Core image manifest or matrix is incompatible")
        prompts, alternatives, text = prompt_vectors(args.assets, checkpoint, manifest, args.device or "cpu")
        rows = replay(args.source, manifest, matrix, prompts, alternatives)
        cases = manifest["cases"]
        groups = {"all": [case["id"] for case in cases]}
        for field in ("case_set", "split"):
            for value in sorted({case[field] for case in cases}):
                groups[f"{field}:{value}"] = [case["id"] for case in cases if case[field] == value]
        atomic_json(args.out / "report.json", {
            **{key: value for key, value in identity.items() if key != "records"},
            "indexed": len(records), "eligible": len(records) - len(manifest["hidden_test_cards"]),
            "image": saved["timing"], "image_vectors_sha256": saved["vectors_sha256"], "text": text,
            "short_hints_method": "Hand shortened before replay, changing only the PE text tower input",
            "summary": {name: comparison(rows, ids) for name, ids in groups.items()}, "rows": rows,
        })
        print(f"Compared {len(rows)} hints from {len(cases)} cases and reproduced all baseline ranks through top 200.",
              flush=True)


if __name__ == "__main__":
    main()
