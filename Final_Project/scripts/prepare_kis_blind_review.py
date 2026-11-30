"""Build a local, blinded handoff for an independent human reviewer."""

import csv
from pathlib import Path
from random import Random
from string import ascii_uppercase
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont

from castle.config import load_config
from castle.index import SearchIndex, atomic_json
from scripts.benchmark_kis_gemini_verifier import reviewed_cases


def page(cfg, code, clue, records):
    image = Image.new("RGB", (1696, 2130), "white")
    draw = ImageDraw.Draw(image)
    draw.text((32, 22), f"Castle5000  |  {code}", fill="black", font=ImageFont.load_default(size=36))
    font = ImageFont.load_default(size=24)
    for row, line in enumerate(wrap(clue, width=114)):
        draw.text((32, 72 + row * 30), line, fill="black", font=font)
    for number, record in enumerate(records):
        x = 32 + (number % 2) * 824
        y = 158 + (number // 2) * 487
        draw.text((x, y), ascii_uppercase[number], font=font, fill="black")
        with Image.open(cfg.data_dir / record["path"]) as original:
            image.paste(original.convert("RGB").resize((808, 455), Image.Resampling.LANCZOS), (x, y + 29))
    return image


def main():
    cfg = load_config()
    cases = reviewed_cases(SearchIndex(cfg), Path("evaluation/kis_verifier_cases.json"))
    rng = Random(29112026)
    rng.shuffle(cases)
    folder = cfg.artifacts_dir / "kis_blind_review"
    folder.mkdir(parents=True, exist_ok=True)
    pages, mapping = [], {}
    for number, case in enumerate(cases, 1):
        code = f"R{number:02d}"
        records = case["records"].copy()
        rng.shuffle(records)
        pages.append(page(cfg, code, case["query"], records))
        mapping[code] = {"case_id": case["id"], "second": case["second"],
                         "filenames": dict(zip(ascii_uppercase, [r["filename"] for r in records]))}
    pages[0].save(folder / "anh_ung_vien.pdf", save_all=True, append_images=pages[1:], resolution=165)
    for image in pages:
        image.close()
    with (folder / "phieu_ra_nhan.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("ma_nhom", "anh_khop", "anh_chua_ro", "ly_do"))
        writer.writerows((code, "", "", "") for code in mapping)
    (folder / "CACH_CHAM.md").write_text(
        "# Rà ảnh KIS\n\n"
        "1. Mở PDF và đọc mô tả của từng nhóm. Có thể phóng to ảnh.\n"
        "2. Ghi mã ảnh khớp vào `anh_khop`, ví dụ `B;F`. Nếu không có ảnh khớp, ghi `NONE`.\n"
        "3. Ghi ảnh còn mơ hồ vào `anh_chua_ro`. Dùng `ly_do` để nêu chi tiết quyết định như vị trí, màu hoặc hành động.\n"
        "4. Trả CSV sau khi xem đủ 15 nhóm.\n", encoding="utf-8")
    atomic_json(Path(".runtime/kis_blind_review_mapping.json"), mapping)
    print(f"Prepared {len(mapping)} blinded groups")


if __name__ == "__main__":
    main()
