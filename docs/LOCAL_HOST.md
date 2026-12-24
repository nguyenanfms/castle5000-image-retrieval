# Chạy Castle5000 QA trên máy, chưa kết nối cuộc thi

Cập nhật: 13/11/2026. Chế độ này chỉ chạy tại 127.0.0.1. Không cần tài khoản DRES, DRES giả lập, Run ID, Docker hoặc build frontend. Backend phục vụ giao diện web, tìm ảnh và gọi Gemini khi bạn gửi câu hỏi.

## 1. Cấu hình một lần

File `.env` nằm trong `image_retrieval`. Máy hiện đã có environment Python, ảnh, chỉ mục và Gemini key. Các trường cần giữ:

```dotenv
QA_LOCAL_MODE=true
QA_ENABLED=true
QA_RETRIEVAL_ENABLED=true
QA_PROVIDER=gemini
QA_BASE_URL=https://generativelanguage.googleapis.com/v1beta
QA_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEYS=["<key của bạn, chỉ điền trong .env>"]
QA_REQUEST_TIMEOUT_S=60
QA_MAX_OUTPUT_TOKENS=2048
```

Không thay key đang có bằng chuỗi ví dụ. Chưa cần sửa DRES_BASE_URL: chế độ QA_LOCAL_MODE chặn các thao tác cuộc thi trước khi gọi DRES. Nếu đã đặt biến QA_PROVIDER/QA_MODEL/GEMINI_API_KEYS trong terminal trước đó, mở PowerShell mới để dùng cấu hình trong `.env`.

## 2. Khởi động mỗi lần dùng

Mở PowerShell và chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\run_local_qa.ps1
```

Chờ dòng `Application startup complete`, sau đó mở http://127.0.0.1:8001. Giữ cửa sổ này mở; Ctrl+C để dừng. ExecutionPolicy chỉ áp dụng cho tiến trình lệnh này, không đổi chính sách toàn máy.

Nếu cổng 8001 đã có ứng dụng dùng:

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\run_local_qa.ps1 -Port 8002
```

Khi đó mở http://127.0.0.1:8002. Tránh mở nhầm bản cũ đang chạy ở cổng khác.

## 3. Thử hệ thống

- **Hỏi một ảnh:** tìm bằng mô tả tiếng Anh, mở ảnh, đặt câu hỏi tiếng Việt hoặc chọn hỏi tiếp trong chat.
- **Hỏi trên bộ ảnh:** mở tab QA/chat và đặt câu hỏi có ngữ cảnh, ví dụ “Người mặc áo đỏ trong bếp đang cầm gì?”. Hệ thống tìm ảnh trước khi gọi Gemini.
- Sau khi chat đã ghim một ảnh, các câu hỏi tiếp theo dùng ảnh đó. Bấm bỏ/đổi ảnh đang xét nếu muốn tìm ảnh khác.
- Giao diện chat hiện giữ lịch sử để đọc lại, nhưng request backend chưa gửi lịch sử hội thoại. Câu “Nó màu gì?” có thể thiếu tham chiếu; nên hỏi “Chiếc cốc trên bàn màu gì?” cho đến khi có xử lý hội thoại thật.

Tìm ảnh dùng CLIP trên máy; trả lời bằng Gemini vẫn cần Internet. Gemini 503 có thể là lỗi tạm thời của dịch vụ dù web localhost vẫn chạy. Không có thao tác nộp cuộc thi trong chế độ này.

## 4. Kiểm tra nhanh

- http://127.0.0.1:8001/health trả status ok.
- http://127.0.0.1:8001/api/me có role LOCAL_QA, không yêu cầu đăng nhập.
- http://127.0.0.1:8001/api/qa/status có enabled=true; ready chỉ kiểm tra cấu hình, chưa xác minh Gemini gọi thành công.
- Đổi `.env` phải dừng và chạy lại backend.

Khi đến giai đoạn tích hợp cuộc thi, dừng launcher này và dùng cấu hình QA_LOCAL_MODE=false cùng DRES thật. Không mở chế độ bỏ đăng nhập này ra mạng LAN/Internet.

## QA tổng hợp nhiều ảnh

Chat dùng chế độ auto: tìm, đọc và kiểm tra bằng chứng, tối đa 3 vòng/60 giây. Tải lại trang sau khi khởi động bản mới. Ảnh bằng chứng xuất hiện trong câu trả lời; câu sau không tự ghim vào ảnh cũ. Thiếu danh mục thứ tự ảnh đã xác minh thì chưa đếm được số lần sự kiện. Xem [QA_REASONING.md](QA_REASONING.md) để cấu hình và đánh giá.
