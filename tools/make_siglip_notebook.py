"""Write notebooks/Castle5000_SigLIP_Index.ipynb and its Kaggle kernel folder.

The notebook encodes the 5,000 images with stronger image-text models (SigLIP 2, CLIP ViT-L/14-336)
plus the current CLIP ViT-B/32 as a baseline, saves one FAISS index per model, and ranks the
known-item test cases with each model. Feature extraction only, no training.

Usage: python tools/make_siglip_notebook.py   (then: kaggle kernels push -p output/kaggle_siglip)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "Castle5000_SigLIP_Index.ipynb"
KERNEL_DIR = ROOT / "output" / "kaggle_siglip"
KERNEL_ID = "nguyenanfms/castle5000-siglip-clip-index"
DATASET = "nguyenanfms/castle5000-region-index-input"

# Known-item cases written while testing on 2026-11-21/22 (English as planned by Gemini, plus Vietnamese).
CASES = [
    {"target": "19_1560.jpg",
     "en": "A woman with long black hair stands at a kitchen counter near a black stove in the evening. She wears a long-sleeved white shirt and dark shorts.",
     "vi": "Một người phụ nữ tóc dài màu đen, mặc áo trắng dài tay và quần short tối màu, đứng ở quầy bếp cạnh bếp nấu màu đen vào buổi tối."},
    {"target": "11_419.jpg",
     "en": "An empty kitchen in daylight with nobody in it, an orange towel hanging over the sink and two pineapples on the island counter.",
     "vi": "Căn bếp trống không có ai, ban ngày, một chiếc khăn màu cam vắt trên bồn rửa và hai quả dứa trên đảo bếp."},
    {"target": "14_1192.jpg",
     "en": "An empty kitchen with no people, several steel cooking pots, plates and dirty mugs on the island counter, and a pot on the stove.",
     "vi": "Căn bếp không có người, trên đảo bếp có nhiều nồi inox, đĩa và cốc bẩn, một cái nồi đặt trên bếp nấu."},
    {"target": "09_1748.jpg",
     "en": "A man in a gray plaid shirt and khaki pants bends over the kitchen island, reaching for items near a frying pan and a glass bowl.",
     "vi": "Người đàn ông mặc áo sơ mi caro xám, quần kaki, đang cúi người với tay lấy đồ trên bàn đảo bếp, gần chảo và tô thủy tinh."},
    {"target": "12_3142.jpg",
     "en": "A man in a blue shirt holds a bowl of tomatoes at the kitchen island while another person washes hands at the sink. A man in a gray sweatshirt stands on the right side of the island.",
     "vi": "Một người đàn ông áo xanh dương đang cầm tô cà chua ở bàn đảo, bên cạnh có người đang rửa tay ở bồn rửa; một người mặc áo nỉ xám đứng phía bên phải bàn đảo."},
    {"target": "17_169.jpg",
     "en": "A woman with long hair in a dark top and brown trousers stands on the left of the kitchen island next to a man in a horizontally striped sweater with his back turned. A man in a gray shirt cooks at the stove on the right.",
     "vi": "Một phụ nữ tóc dài mặc áo tối màu và quần nâu đứng ở bên trái bàn đảo, cạnh một người đàn ông mặc áo len kẻ sọc ngang đứng quay lưng; một người đàn ông áo xám đang nấu ở bếp bên phải."},
    {"target": "15_450.jpg",
     "en": "A man with a red and white checkered towel over his shoulder stands at the end of the kitchen island, facing a man in a gray shirt who mixes food in a bowl with both hands.",
     "vi": "Một người đàn ông vắt khăn caro đỏ trắng trên vai đứng ở đầu bàn đảo, đối diện một người áo xám đang dùng hai tay trộn đồ trong tô."},
]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


CELLS = [
    md("""
# Castle5000 · chỉ mục toàn ảnh bằng SigLIP 2 và CLIP ViT-L/14

Trích đặc trưng (không huấn luyện) cho 5.000 ảnh bằng ba mô hình, rồi so trên các ca thử:

| Khóa | Mô hình | Vai trò |
|---|---|---|
| `clip_b32` | CLIP ViT-B/32 LAION (đang dùng) | mốc so sánh |
| `clip_l14_336` | CLIP ViT-L/14, 336 px | CLIP lớn hơn |
| `siglip2` | SigLIP 2, 384 px, đa ngôn ngữ | ứng viên chính |

Kết quả: `/kaggle/working/castle5000_<khóa>_index.zip` và `eval.json`. RegionCLIP giữ nguyên, không chạy lại ở đây.
"""),
    code("""
import torch, sys
assert torch.cuda.is_available(), "Bật GPU trong Settings > Accelerator"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| python", sys.version.split()[0])
"""),
    code("""
!pip install -q "open_clip_torch>=3.2" "faiss-cpu>=1.8" "timm>=1.0" sentencepiece
"""),
    code("""
import glob, hashlib, json, time, zipfile
from pathlib import Path
ids_path = next(Path(p) for p in sorted(glob.glob('/kaggle/input/**/data/ids.json', recursive=True)))
DATA_ROOT = ids_path.parent.parent
IMAGES = DATA_ROOT / 'images'
ids = json.loads(ids_path.read_text())
missing = [i for i in ids if not (IMAGES / i).is_file()]
assert len(ids) == 5000 and not missing, (len(ids), missing[:5])
OUT = Path('/kaggle/working')
print('Ảnh:', len(ids), '| thư mục:', IMAGES)
"""),
    code("""
import open_clip
available = set(map(tuple, open_clip.list_pretrained()))
PREFS = {
    'clip_b32': [('ViT-B-32', 'laion2b_s34b_b79k')],
    'clip_l14_336': [('ViT-L-14-336', 'openai'), ('ViT-L-14-336-quickgelu', 'openai')],
    'siglip2': [('ViT-SO400M-16-SigLIP2-384', 'webli'), ('ViT-SO400M-14-SigLIP2-378', 'webli'),
                ('ViT-L-16-SigLIP2-384', 'webli'), ('ViT-B-16-SigLIP2-384', 'webli')],
}
MODELS = {}
for key, options in PREFS.items():
    found = next((o for o in options if o in available), None)
    if found is None:
        print('Không có trong open_clip:', key, options)
    else:
        MODELS[key] = found
print(json.dumps(MODELS, indent=1))
assert 'siglip2' in MODELS, 'Phiên bản open_clip này chưa có SigLIP 2'
"""),
    code("""
import numpy as np, faiss
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader

class Corpus(Dataset):
    def __init__(self, ids, preprocess):
        self.ids, self.preprocess = ids, preprocess
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, i):
        with Image.open(IMAGES / self.ids[i]) as image:
            image = ImageOps.exif_transpose(image).convert('RGB')
        return self.preprocess(image)

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

ENCODERS = {}

def encode_corpus(key, name, tag, batch_size=32):
    model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=tag, device='cuda')
    model.eval()
    tokenizer = open_clip.get_tokenizer(name)
    loader = DataLoader(Corpus(ids, preprocess), batch_size=batch_size, num_workers=2)
    started, parts = time.time(), []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for batch in loader:
            features = model.encode_image(batch.cuda(non_blocking=True))
            parts.append(torch.nn.functional.normalize(features.float(), dim=-1).cpu())
    vectors = torch.cat(parts).numpy().astype('float32')
    seconds = time.time() - started
    folder = OUT / key
    folder.mkdir(exist_ok=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(folder / 'index.faiss'))
    (folder / 'ids.json').write_text(json.dumps(ids))
    # Text vectors computed here let the local CPU encoder be checked against the GPU one.
    parity_texts = [c['en'] for c in CASES[:3]] + [c['vi'] for c in CASES[:2]]
    with torch.no_grad():
        text = model.encode_text(tokenizer(parity_texts).cuda()).float()
        text = torch.nn.functional.normalize(text, dim=-1).cpu().numpy()
    (folder / 'text_parity.json').write_text(json.dumps({'texts': parity_texts, 'vectors': text.tolist()}))
    size = getattr(model.visual, 'image_size', None)
    manifest = {'schema': 'global-index-v1', 'key': key, 'model': name, 'pretrained': tag,
                'dim': int(vectors.shape[1]), 'image_size': list(size) if isinstance(size, (tuple, list)) else size,
                'num_images': len(ids), 'seconds': round(seconds, 1), 'complete': True,
                'files': {f: sha256(folder / f) for f in ['index.faiss', 'ids.json', 'text_parity.json']}}
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    with zipfile.ZipFile(OUT / f'castle5000_{key}_index.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for f in ['index.faiss', 'ids.json', 'text_parity.json', 'manifest.json']:
            archive.write(folder / f, f)
    ENCODERS[key] = (model, tokenizer, vectors)
    print(f'{key}: {name}/{tag} dim={vectors.shape[1]} size={size} {seconds:.0f}s')
"""),
    code("CASES = " + json.dumps(CASES, ensure_ascii=False, indent=1)),
    code("""
for key, (name, tag) in MODELS.items():
    encode_corpus(key, name, tag)
"""),
    md("""
## So sánh trên các ca thử
`rank` là hạng của đúng ảnh mục tiêu trên 5.000 ảnh; `moment` là hạng của ảnh đầu tiên cùng khoảnh khắc (cùng giờ, cách ≤ 60 giây), đúng với luật DRES nộp một ảnh bất kỳ của sự kiện.
"""),
    code("""
def same_moment(a, b, seconds=60):
    ha, fa = a[:-4].split('_'); hb, fb = b[:-4].split('_')
    return ha == hb and abs(int(fa) - int(fb)) <= seconds

def ranks(key, text):
    model, tokenizer, vectors = ENCODERS[key]
    with torch.no_grad():
        q = model.encode_text(tokenizer([text]).cuda()).float()
        q = torch.nn.functional.normalize(q, dim=-1).cpu().numpy()[0]
    order = np.argsort(-(vectors @ q), kind='stable')
    return order

results = []
for case in CASES:
    for lang in ('en', 'vi'):
        for key in ENCODERS:
            if lang == 'vi' and key != 'siglip2':
                continue  # only SigLIP 2 is multilingual
            order = ranks(key, case[lang])
            names = [ids[i] for i in order]
            results.append({'target': case['target'], 'lang': lang, 'model': key,
                            'rank': names.index(case['target']) + 1,
                            'moment': next(k + 1 for k, x in enumerate(names) if same_moment(x, case['target']))})

import pandas as pd
table = pd.DataFrame(results)
print(table.pivot_table(index=['target'], columns=['model', 'lang'], values='moment').to_string())
summary = table.groupby(['model', 'lang'])['moment'].agg(['median', 'min', 'max',
    lambda s: int((s <= 10).sum()), lambda s: int((s <= 50).sum())])
summary.columns = ['median', 'best', 'worst', 'hits@10', 'hits@50']
print(summary.to_string())
(OUT / 'eval.json').write_text(json.dumps({'models': MODELS, 'results': results}, indent=1, ensure_ascii=False))
"""),
    md("""
## Dùng kết quả
Tải `castle5000_siglip2_index.zip` (và `eval.json`) từ tab Output của notebook về thư mục project. Máy cục bộ cần cùng mô hình
(`open_clip` tự tải trọng số lần đầu) để mã hóa câu tìm; `text_parity.json` dùng để kiểm tra bộ mã hóa trên CPU khớp với GPU.
"""),
]


def main():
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
        "id": KERNEL_ID, "title": "Castle5000 SigLIP CLIP Index", "code_file": NOTEBOOK.name,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "dataset_sources": [DATASET],
        "competition_sources": [], "kernel_sources": [],
    }, indent=1), encoding="utf-8")
    print("wrote", NOTEBOOK, "and", KERNEL_DIR)


if __name__ == "__main__":
    main()
