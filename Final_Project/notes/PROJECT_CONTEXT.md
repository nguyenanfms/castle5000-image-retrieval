# Castle Local — DS314

- Thi thử sáng 23/11/2026. Chuẩn bị vận hành cho buổi thi 01/12/2026 theo lịch người dùng cung cấp.
- Mục tiêu trước thi thử: baseline ổn định, đủ ảnh, xem khoảnh khắc nhanh, nộp đúng imageID.
- Root `D:\UIT\DS314\Final_Project`; data/Batch1, Batch2, Batch3 có 5000 JPG tổng cộng. Không đổi tên/di chuyển/sửa ảnh gốc.
- Venv đã xác minh `D:\UIT\.venvs\ml-gpu\Scripts\python.exe`; Python 3.14.3, torch 2.14.1+cu130, RTX 3050 Laptop 6 GB. CUDA tensor matmul thành công 20/11/2026; kết quả CLIP xem PROGRESS/EXPERIMENTS.
- FastAPI, web HTML/CSS/JS local, L2 + NumPy exact dot product. Web 8006 mặc định **SigLIP 2 SO400M/16-384 + BM25** từ bundle partner và dùng text tower CPU. Chọn **SigLIP 2 + BM25 theo người** khi tìm KIS cần phân biệt áo, vị trí hoặc hành động. **CLIP ViT-B/32 + BM25** còn trong bộ chọn với chỉ mục cũ. Hai encoder dùng chung metadata, khóa ảnh và bộ lọc. Lựa chọn tìm ảnh cũng áp dụng cho luồng gợi ý tùy chọn.
- Cache tại `.cache`, kết quả tại `artifacts`, interpreter/constraints tại `.runtime`, đều trên D.
- Batch là phân vùng file, không phải day. Frame không phải timestamp/giây đã xác minh. Nhiều ảnh gần giống nên cần xem lớn/neighbors.
- Có metadata mô tả do partner tạo với 5.000 tên file, trích từ `b317148` vào `.runtime/partner_metadata/b317148` và ghép đủ 4.971 ảnh trong chỉ mục. Dùng bộ này cho tìm kiếm. Quy tắc mã nộp theo PDF `DRES_HuongDan_Castle5000_QA.pdf` là `HH_frame.jpg` → `day1_Kitchen_HH_frame`. Ưu tiên imageID DRES chính thức khi có. Không đổi prefix theo Batch, mã trùng phải chặn nộp.
- DRES API `https://dres.2hbread.com/api/v2`. Cuộc thi có KIS (một `mediaItemName` và collection `castle5000`) và QA (một đáp án `text`, trọng tài chấm, thường trả `202 INDETERMINATE`). Cả hai dùng `POST /submit/{evaluation_id}?session=...` cho evaluation ACTIVE và task đang chạy. Viewer là nguồn câu hỏi và đồng hồ. `200` cần đọc `submission`. Khi timeout, kiểm tra trạng thái bài trước khi gửi lại.
- Tìm ứng viên dùng vector local và BM25. Qwen3-VL 4B Instruct qua Ollama kiểm một ảnh đang mở theo yêu cầu. KIS và QA nộp sau khi người dùng xác nhận. Có tùy chọn riêng để bật Gemini cho một ảnh. Ollama trên máy này dùng `D:\Ollama\App` và `D:\OllamaModels`. [Vận hành](../README_VI.md) · [Thực nghiệm](../EXPERIMENTS_VI.md)
- Giảng viên chiếu đề trên màn hình lớp. Người thi đọc và gõ mô tả tiếng Anh ngắn cho từng mức gợi ý vào bản chính **8006**. [Thao tác ngày thi](../README_VI.md#khi-đề-được-chiếu-trên-màn-hình-lớp)
- Không tự gọi/nộp DRES thật; người dùng chủ động dùng tài khoản được cấp. Không lưu password/SessionId. MOCK_ACCEPTED chỉ xác nhận thao tác local.
- Mock tests chỉ kiểm tra logic. Không coi kết quả mock là GPU inference hoặc chất lượng retrieval.

## Trạng thái đã xác minh cuối phiên 20/11/2026

- CLIP ảnh/text CUDA thật thành công; toàn corpus đã build. Bản cuối **4971×512 float32**, L2, không lỗi; Batch1 1824, Batch2 1767, Batch3 1380. 5000 ảnh gốc nguyên trạng, loại 29 bảng màu: 12 khớp hash + 17 path đã xem trong data/exclude.txt. Bản sao danh sách thủ công ở evaluation/calibration_exclusions.txt.
- Server đang chạy localhost:8000 với model cache trên D và HF_HUB_OFFLINE=1; search chạy được không cần gọi HuggingFace. DRES thật vẫn cần mạng khi người dùng tự kết nối.
- **26 tests pass**; Chrome desktop/mobile thực đã kiểm tra gallery, text/image search, neighbors, filters, mock confirmation/history/refresh, lỗi network/model và ứng dụng chưa có index. Không gọi DRES thật.
- Search warm HTTP 9 query: p50 32.164 ms, p95 58.2604 ms; cache query p50 10.262 ms. Nhãn nội bộ thưa: dev Hit@50 1/9, holdout 0/3; chưa đủ để tuyên bố chất lượng thi tốt. Cần mở rộng nhãn nhiều frame theo sự kiện, phân tích query thất bại.
- Doctor CLI trả exit 1 khi có lỗi; scripts doctor/setup dừng đúng. Setup giữ torch/vision/audio/numpy/Pillow đã có; phiên này không package cũ nào bị đổi phiên bản.

Đọc PROGRESS.md trước khi tiếp tục và ghi phát hiện, trạng thái kiểm chứng trước khi kết thúc phiên. [Báo cáo tổng hợp ngày 24/11/2026](BAO_CAO_DU_AN.md) mô tả cấu trúc, cách chạy, tích hợp DRES và lộ trình hai bản.
