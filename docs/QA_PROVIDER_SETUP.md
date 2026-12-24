# Chọn mô hình cho QA

Chỉnh `.env` ở thư mục gốc dự án, rồi khởi động lại server. Chỉ khai báo một dòng `QA_PROVIDER`.

```dotenv
QA_ENABLED=true
QA_RETRIEVAL_ENABLED=true
QA_PROVIDER=ollama
QA_OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
QA_OLLAMA_MODEL=qwen2.5vl:7b
QA_MAX_OUTPUT_TOKENS=2048
QA_AUTO_TIMEOUT_S=300

# Giữ các giá trị Gemini tại đây để chuyển lại bằng QA_PROVIDER=gemini.
QA_BASE_URL=https://generativelanguage.googleapis.com/v1beta
QA_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEYS=["YOUR_API_KEY"]
```

Với Ollama, cài ứng dụng, chạy dịch vụ Ollama và tải model có khả năng nhìn ảnh bằng `ollama pull qwen2.5vl:7b`. Tên model phải khớp với `QA_OLLAMA_MODEL`. Dùng `QA_PROVIDER=gemini` để chuyển lại API; `QA_PROVIDER=openai_compatible` tiếp tục hỗ trợ cấu hình chung qua `QA_BASE_URL`, `QA_MODEL` và `QA_API_KEY`.

`SEARCH_PLAN_API_KEY` là cấu hình riêng của bộ lập kế hoạch tìm kiếm, không được thay đổi khi chọn QA provider. Nếu không muốn dùng Gemini cho bước đó, bỏ cấu hình key này.

Model chạy trên máy có thể cần nhiều RAM và mất thời gian; ngưỡng thời gian không đảm bảo xử lý xong 10 ảnh. Cần kiểm tra chất lượng nhận diện và tọa độ vùng trên dữ liệu thật trước khi dùng kết quả đếm.
