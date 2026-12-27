"""Write the Kaggle notebook that re-encodes the RegionCLIP boxes with SigLIP 2, plus its input dataset.

The 160,000 boxes of runtime-data/regions-siglip2/regions.json (RegionCLIP RPN proposals) are kept; only the region
embedding changes: every box is cropped from the photo and encoded with the same SigLIP 2 model as the
whole-image index, once as is and once expanded by 20% for context. Region and whole-image vectors then
share one text encoder. No training.

Usage:
    python tools/make_siglip_region_notebook.py --boxes-only
    Omit --boxes-only to regenerate the notebook and Kaggle metadata as well.
"""
import argparse
import hashlib
import json
from pathlib import Path

from make_siglip_notebook import CASES, code, md

ROOT = Path(__file__).resolve().parents[1]
REGIONS = ROOT / "runtime-data" / "regions-siglip2"
NOTEBOOK = ROOT / "notebooks" / "Castle5000_SigLIP_Regions.ipynb"
KERNEL_DIR = ROOT / "output" / "kaggle_siglip_region"
BOXES_DIR = ROOT / "output" / "kaggle_siglip_region_boxes"
KERNEL_ID = "nguyenanfms/castle5000-siglip-region-index"
BOXES_DATASET = "nguyenanfms/castle5000-siglip-region-boxes"
IMAGES_DATASET = "nguyenanfms/castle5000-region-index-input"
GLOBAL_KERNEL = "nguyenanfms/castle5000-siglip-clip-index"
MODEL, PRETRAINED = "ViT-SO400M-16-SigLIP2-384", "webli"
CONTEXT_EXPANSION = 0.2

# Short object phrases per known-item case, as the search planner would split them (detail_queries).
DETAILS = {
    "19_1560.jpg": ["woman with long black hair", "long-sleeved white shirt", "black stove"],
    "11_419.jpg": ["orange towel hanging over the sink", "two pineapples on the counter"],
    "14_1192.jpg": ["steel cooking pots", "dirty mugs on the counter", "pot on the stove"],
    "09_1748.jpg": ["man in a gray plaid shirt", "frying pan", "glass bowl"],
    "12_3142.jpg": ["man in a blue shirt holding a bowl of tomatoes", "person washing hands at the sink",
                    "man in a gray sweatshirt"],
    "17_169.jpg": ["woman with long hair and brown trousers", "man in a horizontally striped sweater",
                   "man in a gray shirt cooking at the stove"],
    "15_450.jpg": ["red and white checkered towel over the shoulder", "man mixing food in a bowl with his hands"],
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_boxes_dataset(boxes_only=False):
    manifest = json.loads((REGIONS / "manifest.json").read_text(encoding="utf-8"))
    records = json.loads((REGIONS / "regions.json").read_text(encoding="utf-8"))
    ids = json.loads((REGIONS.parent / "ids.json").read_text(encoding="utf-8"))
    if sha256(REGIONS / "regions.json") != manifest["regions_sha256"]:
        raise ValueError("regions.json does not match the SigLIP 2 manifest")
    position = {image_id: i for i, image_id in enumerate(ids)}
    rows = [[position[r["id"]], *[round(v, 6) for v in r["box"]]] for r in records]
    if len(rows) != manifest["num_regions"] or len(position) != manifest["num_images"]:
        raise ValueError("Check the number of images and region proposals")
    if any(a[0] > b[0] for a, b in zip(rows, rows[1:])):
        raise ValueError("Region order does not match ids.json")
    BOXES_DIR.mkdir(parents=True, exist_ok=True)
    (BOXES_DIR / "region_boxes.json").write_text(json.dumps({
        "schema": "region-boxes-v1", "source_version": manifest["source_version"],
        "regions_sha256": sha256(REGIONS / "regions.json"), "ids": ids, "rows": rows,
    }, separators=(",", ":")), encoding="utf-8")
    if boxes_only:
        print(f"wrote {len(rows)} boxes for {len(ids)} images to", BOXES_DIR / "region_boxes.json")
        return
    (BOXES_DIR / "dataset-metadata.json").write_text(json.dumps({
        "title": "Castle5000 SigLIP region boxes", "id": BOXES_DATASET,
        "licenses": [{"name": "other"}],
    }, indent=1), encoding="utf-8")
    print(f"wrote {len(rows)} boxes for {len(ids)} images to {BOXES_DIR}")


CELLS = [
    md(f"""
# Castle5000 · mã hóa vùng bằng SigLIP 2

Giữ nguyên 160.000 khung của RegionCLIP (RPN), chỉ thay bộ mã hóa vùng: mỗi khung được cắt từ ảnh gốc và mã hóa bằng
`{MODEL}` (cùng mô hình với chỉ mục toàn ảnh), một lần đúng khung và một lần nới {int(CONTEXT_EXPANSION * 100)}% làm ngữ cảnh.
Không huấn luyện.

Kết quả: `/kaggle/working/castle5000_siglip2_regions.zip` gồm `regions.npy`, `context.npy` (float16, đã chuẩn hóa),
`text_parity.json`, `manifest.json`; và `eval.json` so sánh trên các ca thử.
"""),
    code("""
import torch, sys
assert torch.cuda.is_available(), "Bật GPU trong Settings > Accelerator"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| python", sys.version.split()[0])
"""),
    code("""
!pip install -q "open_clip_torch>=3.2" "faiss-cpu>=1.8" "timm>=1.0" sentencepiece
"""),
    code(f"""
import glob, hashlib, json, time, zipfile
from pathlib import Path
import numpy as np
boxes_path = next(Path(p) for p in glob.glob('/kaggle/input/**/region_boxes.json', recursive=True))
BOXES = json.loads(boxes_path.read_text())
ids = BOXES['ids']
rows = np.asarray(BOXES['rows'], dtype=np.float64)
owners = rows[:, 0].astype(np.int64)
boxes = rows[:, 1:]
ids_path = next(Path(p) for p in sorted(glob.glob('/kaggle/input/**/data/ids.json', recursive=True)))
IMAGES = ids_path.parent.parent / 'images'
assert json.loads(ids_path.read_text()) == ids, 'Thứ tự ảnh của dataset khác chỉ mục vùng'
assert np.all(np.diff(owners) >= 0), 'Các vùng phải xếp theo ảnh'
assert np.all((boxes[:, 0] < boxes[:, 2]) & (boxes[:, 1] < boxes[:, 3]))
missing = [i for i in ids if not (IMAGES / i).is_file()]
assert not missing, missing[:5]
starts = np.searchsorted(owners, np.arange(len(ids) + 1))
OUT = Path('/kaggle/working')
MODEL, PRETRAINED, EXPANSION = {MODEL!r}, {PRETRAINED!r}, {CONTEXT_EXPANSION!r}
print('Ảnh:', len(ids), '| vùng:', len(boxes), '| ảnh không có vùng:', int((np.diff(starts) == 0).sum()))
"""),
    code("""
import open_clip
from PIL import Image
from torch.utils.data import Dataset, DataLoader

model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED, device='cuda')
model.eval()
tokenizer = open_clip.get_tokenizer(MODEL)

def expand(box, fraction):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * fraction, (y2 - y1) * fraction
    return [max(0., x1 - dx), max(0., y1 - dy), min(1., x2 + dx), min(1., y2 + dy)]

def crop(image, box):
    w, h = image.size
    x1, y1 = int(np.floor(box[0] * w)), int(np.floor(box[1] * h))
    x2, y2 = max(x1 + 2, int(np.ceil(box[2] * w))), max(y1 + 2, int(np.ceil(box[3] * h)))
    return image.crop((x1, y1, min(w, x2), min(h, y2)))

class Crops(Dataset):
    # One item per image: its region crops followed by the same regions with context.
    def __len__(self):
        return len(ids)
    def __getitem__(self, i):
        lo, hi = starts[i], starts[i + 1]
        if lo == hi:
            return i, torch.empty(0, 3, 384, 384)
        with Image.open(IMAGES / ids[i]) as image:
            image = image.convert('RGB')
            views = [crop(image, b) for b in boxes[lo:hi]] + [crop(image, expand(b, EXPANSION)) for b in boxes[lo:hi]]
            return i, torch.stack([preprocess(v) for v in views])

def collate(items):
    return [i for i, _ in items], torch.cat([t for _, t in items])
"""),
    code("""
with torch.no_grad():
    probe = model.encode_text(tokenizer(['probe']).cuda())
dim = probe.shape[-1]
regions = np.zeros((len(boxes), dim), dtype=np.float16)
context = np.zeros((len(boxes), dim), dtype=np.float16)
loader = DataLoader(Crops(), batch_size=2, num_workers=4, collate_fn=collate)
started = time.time()
with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
    for step, (images, batch) in enumerate(loader):
        if not len(batch):
            continue
        vectors = []
        for part in batch.split(64):
            features = model.encode_image(part.cuda(non_blocking=True)).float()
            vectors.append(torch.nn.functional.normalize(features, dim=-1).cpu())
        vectors = torch.cat(vectors).numpy()
        offset = 0
        for i in images:
            lo, hi = starts[i], starts[i + 1]
            n = hi - lo
            regions[lo:hi] = vectors[offset:offset + n]
            context[lo:hi] = vectors[offset + n:offset + 2 * n]
            offset += 2 * n
        if step % 100 == 0:
            done = starts[images[-1] + 1]
            rate = done / max(time.time() - started, 1e-6)
            print(f'{done}/{len(boxes)} vùng | {rate:.0f} vùng/s | còn ~{(len(boxes) - done) / max(rate, 1e-6) / 60:.0f} phút', flush=True)
seconds = time.time() - started
norms = np.linalg.norm(regions.astype(np.float32), axis=1)
assert np.allclose(norms, 1, atol=2e-2), 'Thiếu vector vùng'
print(f'Xong {len(boxes)} vùng trong {seconds / 60:.1f} phút')
"""),
    code(f"""
CASES = {json.dumps(CASES, ensure_ascii=False, indent=1)}
DETAILS = {json.dumps(DETAILS, ensure_ascii=False, indent=1)}
"""),
    code("""
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

folder = OUT / 'siglip2_regions'
folder.mkdir(exist_ok=True)
np.save(folder / 'regions.npy', regions)
np.save(folder / 'context.npy', context)
parity_texts = [p for c in CASES[:2] for p in DETAILS[c['target']]] + [CASES[0]['vi']]
with torch.no_grad():
    text = torch.nn.functional.normalize(model.encode_text(tokenizer(parity_texts).cuda()).float(), dim=-1).cpu().numpy()
(folder / 'text_parity.json').write_text(json.dumps({'texts': parity_texts, 'vectors': text.tolist()}, ensure_ascii=False))
manifest = {'schema': 'siglip-regions-v1', 'model': MODEL, 'pretrained': PRETRAINED, 'dim': int(regions.shape[1]),
            'dtype': 'float16', 'num_images': len(ids), 'num_regions': len(boxes), 'context_expansion': EXPANSION,
            'source_version': BOXES['source_version'], 'regions_sha256': BOXES['regions_sha256'],
            'seconds': round(seconds, 1), 'complete': True,
            'files': {f: sha256(folder / f) for f in ['regions.npy', 'context.npy', 'text_parity.json']}}
(folder / 'manifest.json').write_text(json.dumps(manifest, indent=1))
with zipfile.ZipFile(OUT / 'castle5000_siglip2_regions.zip', 'w', zipfile.ZIP_STORED) as archive:
    for f in ['regions.npy', 'context.npy', 'text_parity.json', 'manifest.json']:
        archive.write(folder / f, f)
print(json.dumps({k: v for k, v in manifest.items() if k != 'files'}, indent=1))
"""),
    md("""
## So sánh trên các ca thử
Như ứng dụng: lấy 100 ảnh đầu của chỉ mục toàn ảnh SigLIP 2, chấm mỗi cụm chi tiết bằng vùng tốt nhất của ảnh, rồi gộp thứ
hạng `1/(60+hạng toàn ảnh) + w/(60+hạng vùng)`. `moment` là hạng của ảnh đầu tiên cùng khoảnh khắc (cùng giờ, cách ≤ 60 giây).
`ctx` trộn vector ngữ cảnh: `(1-ctx)·vùng + ctx·ngữ cảnh`.
"""),
    code("""
import faiss, pandas as pd
global_path = next(iter(glob.glob('/kaggle/input/**/siglip2/index.faiss', recursive=True)), None)
assert global_path, 'Thêm output của notebook castle5000-siglip-clip-index làm input'
global_index = faiss.read_index(global_path)
global_vectors = global_index.reconstruct_n(0, global_index.ntotal)
R, C = regions.astype(np.float32), context.astype(np.float32)

def encode(texts):
    with torch.no_grad():
        return torch.nn.functional.normalize(model.encode_text(tokenizer(texts).cuda()).float(), dim=-1).cpu().numpy()

def same_moment(a, b, seconds=60):
    ha, fa = a[:-4].split('_'); hb, fb = b[:-4].split('_')
    return ha == hb and abs(int(fa) - int(fb)) <= seconds

def first_moment(order, target):
    return next(k + 1 for k, i in enumerate(order) if same_moment(ids[i], target))

results = []
for case in CASES:
    target = case['target']
    whole = encode([case['en']])[0]
    order = np.argsort(-(global_vectors @ whole), kind='stable')
    shortlist, tail = order[:100], order[100:]
    detail = encode(DETAILS[target])
    for ctx in (0.0, 0.3):
        sims = (1 - ctx) * (R @ detail.T) + ctx * (C @ detail.T)
        region_score = np.array([sims[starts[i]:starts[i + 1]].max(axis=0).mean() if starts[i + 1] > starts[i] else -1
                                 for i in shortlist])
        region_rank = np.empty(len(shortlist)); region_rank[np.argsort(-region_score, kind='stable')] = np.arange(1, len(shortlist) + 1)
        for w in (0.0, 0.25, 0.5, 1.0):
            if w == 0 and ctx:
                continue
            fused = 1 / (60 + np.arange(1, len(shortlist) + 1)) + w / (60 + region_rank)
            reranked = np.concatenate([shortlist[np.argsort(-fused, kind='stable')], tail])
            results.append({'target': target, 'ctx': ctx, 'w': w, 'moment': first_moment(reranked, target),
                            'rank': int(np.where(reranked == ids.index(target))[0][0]) + 1})

table = pd.DataFrame(results)
print(table.pivot_table(index='target', columns=['ctx', 'w'], values='moment').to_string())
summary = table.groupby(['ctx', 'w'])['moment'].agg(['median', 'min', 'max', lambda s: int((s <= 10).sum()), lambda s: int((s <= 50).sum())])
summary.columns = ['median', 'best', 'worst', 'hits@10', 'hits@50']
print(summary.to_string())
(OUT / 'eval.json').write_text(json.dumps({'model': MODEL, 'details': DETAILS, 'results': results}, indent=1, ensure_ascii=False))
"""),
    md("""
## Dùng kết quả
Tải `castle5000_siglip2_regions.zip` và `eval.json` từ tab Output. `regions_sha256` trong manifest phải khớp với
`runtime-data/regions-siglip2/regions.json` trên máy (cùng thứ tự khung); bộ mã hóa câu là SigLIP 2 của chỉ mục toàn ảnh.
"""),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes-only", action="store_true", help="Leave the notebook unchanged")
    args = parser.parse_args()
    write_boxes_dataset(args.boxes_only)
    if args.boxes_only:
        return
    notebook = {
        "cells": CELLS,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}, "accelerator": "GPU"},
        "nbformat": 4, "nbformat_minor": 5,
    }
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)
    (KERNEL_DIR / NOTEBOOK.name).write_text(NOTEBOOK.read_text(encoding="utf-8"), encoding="utf-8")
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps({
        "id": KERNEL_ID, "title": "Castle5000 SigLIP Region Index", "code_file": NOTEBOOK.name,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "dataset_sources": [IMAGES_DATASET, BOXES_DATASET],
        "competition_sources": [], "kernel_sources": [GLOBAL_KERNEL],
    }, indent=1), encoding="utf-8")
    print("wrote", NOTEBOOK, "and", KERNEL_DIR)


if __name__ == "__main__":
    main()
