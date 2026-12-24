# Chạy image_retrieval

Chạy các lệnh từ thư mục repo. Cài Python và phụ thuộc trong môi trường riêng.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Đặt `IMAGES_DIR` trong `.env` trỏ tới thư mục chứa ảnh gốc. Ví dụ
`IMAGES_DIR=../data` khi bộ ảnh nằm cùng cấp với repo. Đặt cặp
`index.faiss` và `ids.json` của cùng một lần tạo vào `data/`, hoặc
đặt đường dẫn bằng `INDEX_PATH` và `IDS_PATH`. Nếu chưa có chỉ mục:

```powershell
.venv\Scripts\python.exe tools/build_index.py --images-dir ../data --out-dir data
```

Chạy hai lệnh sau trong hai terminal, rồi mở http://127.0.0.1:8000.
Đăng nhập mock bằng `student` / `student`, tìm bằng một mô tả tiếng Anh,
chọn ảnh và nhập `mock-eval` nếu được hỏi Run ID.

```powershell
.venv\Scripts\python.exe -m uvicorn tools.mock_dres:app --port 8090
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --port 8000
```

Chạy kiểm thử bằng `.venv\Scripts\python.exe -m pytest -q`.
Docker mount kho ảnh qua `IMAGES_DIR` và chỉ mục qua `./data`.

## Kaggle

```powershell
.venv\Scripts\python.exe tools/package_regionclip_input.py --images-dir ../data --kaggle-owner USERNAME
```

Tạo hoặc cập nhật dataset riêng tư từ `output/regionclip/dataset/`
và gắn dataset ảnh riêng tư tương ứng. Dùng `--image-dataset OWNER/SLUG`
nếu dataset ảnh dùng tên khác. Chạy notebook Preview trên GPU T4.
Notebook Diagnostic cần thêm một dataset riêng tư chứa
`verified_region_annotations.json`. Notebook Build dùng để tạo chỉ mục
đối chứng cho toàn kho. Có thể tạo bản dùng chiến lược chọn khung đa dạng
bằng `--proposal-selection diverse` khi đóng gói.

Xem cách kiểm tra từng thí nghiệm trong
[quy trình đánh giá](../experiments/evaluation/protocol.md).
Cấu hình Git dùng `origin` cho repo nhóm, `upstream` cho repo tham khảo.
Ảnh, chỉ mục, trọng số, log, báo cáo nhúng ảnh và thông tin đăng nhập để ở
máy hoặc kho riêng tư của nhóm.
