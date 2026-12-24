"""Write the Kaggle GPU notebook that runs tools/build_person_crops.py over the whole corpus.

On this CPU the build takes about 20 s per image (CASTLE frames average 5-6 people), so a day for
5000 images; a Kaggle T4/P100 does it in well under an hour. The notebook runs the very same code as
the app (packed from backend/app into a small private dataset), so stored boxes and vectors match
what QA would compute.

Usage:
    python tools/make_person_crops_notebook.py
    kaggle datasets create -p output/kaggle_person_crops_code      (first time; later: datasets version -m "...")
    kaggle kernels push -p output/kaggle_person_crops
    # when it finishes: download castle5000_person_crops.zip from the kernel output and unzip into data/person-crops
"""
import json
import shutil
import zipfile
from pathlib import Path

from make_siglip_notebook import code, md

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "Castle5000_Person_Crops.ipynb"
KERNEL_DIR = ROOT / "output" / "kaggle_person_crops"
CODE_DIR = ROOT / "output" / "kaggle_person_crops_code"
KERNEL_ID = "nguyenanfms/castle5000-person-crops"
CODE_DATASET = "nguyenanfms/castle5000-person-crops-code"
IMAGES_DATASET = "nguyenanfms/castle5000-region-index-input"  # images/ + data/ids.json, as for the region index

import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "backend"))
from app.config import Settings  # noqa: E402

# Kaggle has no .env: the notebook gets the app's embedding model and image size from here.
_settings = Settings(_env_file=ROOT / ".env")
EMBED_MODEL, EMBED_PRETRAINED, MAX_SIDE = (_settings.embed_model_name, _settings.embed_pretrained,
                                           _settings.qa_image_max_side)


def write_code_dataset():
    if CODE_DIR.exists():
        shutil.rmtree(CODE_DIR)
    CODE_DIR.mkdir(parents=True)
    with zipfile.ZipFile(CODE_DIR / "castle5000_code.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "backend" / "app").rglob("*.py")):
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.write(ROOT / "tools" / "build_person_crops.py", "tools/build_person_crops.py")
        archive.write(ROOT / "requirements.txt", "requirements.txt")
    (CODE_DIR / "dataset-metadata.json").write_text(json.dumps({
        "title": "Castle5000 person crops code", "id": CODE_DATASET, "licenses": [{"name": "other"}],
    }, indent=1), encoding="utf-8")


CELLS = [
    md("""
# Castle5000 · khung người/đồ vật + vector crop tính sẵn

Chạy `tools/build_person_crops.py` (cùng mã với app) trên toàn bộ 5000 ảnh: Grounding DINO tìm người và các vật rời đếm được (cốc, bát, đĩa, chai, nồi, chảo), cắt crop đúng như
QA và mã hóa bằng SigLIP 2. Kết quả `castle5000_person_crops.zip` giải nén vào `data/person-crops` trên máy; khi có thư
mục này QA bỏ qua bước dò DINO và mã hóa crop cho các ảnh đã tính.
"""),
    code("""
import torch, sys
assert torch.cuda.is_available(), "Bật GPU trong Settings > Accelerator"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| python", sys.version.split()[0])
"""),
    code("""
import glob, zipfile
from pathlib import Path
code_zip = next(Path(p) for p in glob.glob('/kaggle/input/**/castle5000_code.zip', recursive=True))
APP = Path('/kaggle/working/app'); APP.mkdir(exist_ok=True)
zipfile.ZipFile(code_zip).extractall(APP)
ids_path = next(Path(p) for p in sorted(glob.glob('/kaggle/input/**/data/ids.json', recursive=True)))
IMAGES = ids_path.parent.parent / 'images'
print(code_zip, ids_path, IMAGES, sum(1 for _ in IMAGES.iterdir()))
"""),
    code("""
!pip install -q "open_clip_torch>=3.2" "timm>=1.0" sentencepiece pydantic-settings faiss-cpu
"""),
    code(f"""
%cd /kaggle/working/app
!python tools/build_person_crops.py --images {{IMAGES}} --ids {{ids_path}} --out /kaggle/working/person-crops \\
    --model-dir IDEA-Research/grounding-dino-tiny --embed-model {EMBED_MODEL} --embed-pretrained {EMBED_PRETRAINED} \\
    --max-side {MAX_SIDE} --save-every 200
"""),
    code("""
import shutil, json
out = Path('/kaggle/working/person-crops')
(out / 'partial.json').unlink(missing_ok=True)
print(json.loads((out / 'manifest.json').read_text()))
shutil.make_archive('/kaggle/working/castle5000_person_crops', 'zip', out)
"""),
    md("""
## Dùng kết quả
Tải `castle5000_person_crops.zip` từ tab Output, giải nén vào `data/person-crops` (cùng cấp với `data/index.faiss`) rồi
khởi động lại server. Log khởi động có dòng `person_crops_loaded`. Manifest phải cùng `embed_model` với `.env`.
"""),
]


def main():
    write_code_dataset()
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
        "id": KERNEL_ID, "title": "Castle5000 Person Crops", "code_file": NOTEBOOK.name,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "dataset_sources": [IMAGES_DATASET, CODE_DATASET],
        "competition_sources": [], "kernel_sources": [],
    }, indent=1), encoding="utf-8")
    print("wrote", NOTEBOOK, KERNEL_DIR, CODE_DIR)


if __name__ == "__main__":
    main()
