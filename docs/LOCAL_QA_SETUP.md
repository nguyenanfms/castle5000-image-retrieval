# Chạy và kiểm tra QA trên localhost — Windows PowerShell

Hướng dẫn hiện hành, chạy một lệnh và không dùng DRES: [LOCAL_HOST.md](LOCAL_HOST.md). Các mục mock DRES bên dưới chỉ giữ để tham khảo khi kiểm tra tích hợp cuộc thi.

## Thử QA trực tiếp, không dùng DRES

Đây là chế độ người dùng đang chọn. `.env` có `QA_LOCAL_MODE=true` cùng provider/key Gemini. Mở web sẽ vào thẳng tìm kiếm và hỏi đáp; không cần tài khoản hoặc DRES giả lập. Task, chọn run và nộp ảnh không gọi DRES trong chế độ này.

```powershell
# Run from the project directory
$env:HF_HOME=(Join-Path (Get-Location) '.cache/huggingface')
$env:HF_HUB_OFFLINE='1'
..\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8001
```

Mở http://127.0.0.1:8001. Tìm ảnh bằng mô tả tiếng Anh, chọn ảnh rồi nhập câu hỏi tiếng Việt ở phần hỏi đáp. Dùng cổng 8001 để không phải dừng bản cũ ở 8000. Khi muốn dùng DRES cho cuộc thi, đặt `QA_LOCAL_MODE=false` rồi restart backend. Mặc định trong code chế độ local tắt; khi bật chỉ chấp nhận truy cập dữ liệu từ loopback.

Các hướng dẫn DRES giả lập bên dưới là lựa chọn kiểm tra tích hợp cuộc thi về sau, không cần cho chế độ QA local.

Kiểm tra ngày 11/11/2026. Dự án đã có Python environment, thư viện, CLIP cache, ảnh gốc, thumbnails và FAISS index. `.env` đang bật QA với `QA_PROVIDER=mock`, model `mock-vlm-v1`, DRES trỏ đến server thật. Metadata CSV mặc định chưa tồn tại; hỏi đáp trực tiếp trên ảnh không bắt buộc có file này, nhưng câu hỏi về ngày/giờ từ metadata chưa có nguồn để trả lời.

## 1. Thử toàn luồng bằng đáp án mẫu

Mở **hai cửa sổ PowerShell**, giữ cả hai chạy. Không cần cài Docker, Node hoặc build frontend. Các biến dưới đây chỉ ghi đè cấu hình trong cửa sổ đang chạy, không sửa `.env`.

**Cửa sổ 1 — DRES giả lập**, dùng cho đăng nhập thử:

```powershell
# Run from the project directory
..\.venv\Scripts\python.exe -m uvicorn tools.mock_dres:app --host 127.0.0.1 --port 8090
```

**Cửa sổ 2 — ứng dụng web và QA mẫu**:

```powershell
# Run from the project directory
$env:DRES_BASE_URL='http://127.0.0.1:8090'
$env:DRES_EVALUATION_ID='mock-eval'
$env:SESSION_COOKIE_SECURE='false'
$env:QA_ENABLED='true'
$env:QA_RETRIEVAL_ENABLED='true'
$env:QA_PROVIDER='mock'
$env:QA_MODEL='mock-vlm-v1'
$env:HF_HOME=(Join-Path (Get-Location) '.cache/huggingface')
$env:HF_HUB_OFFLINE='1'
..\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Mở http://127.0.0.1:8000, đăng nhập `student` / `student`. Dùng nhất quán địa chỉ 127.0.0.1 để tránh cookie khác host.

Tìm `a person in a kitchen`, mở một ảnh, nhập câu hỏi vào vùng QA. Chế độ mock trả đáp án như “Đáp án mẫu cho ảnh …”; đây là kiểm tra kết nối/giao diện, không kiểm tra khả năng hiểu ảnh. Tab hỏi trên bộ ảnh dùng retrieval thật nhưng bộ trả lời vẫn là mock.

Dừng mỗi dịch vụ bằng Ctrl+C tại cửa sổ tương ứng. Không dùng `--reload` hoặc nhiều worker cho lần thử đầu.

## 2. Thử hỏi đáp ảnh thật bằng Ollama

Chỉ làm sau khi luồng mẫu hoạt động. Tại lần kiểm tra, không có Ollama trong PATH hoặc ở vị trí cài mặc định được kiểm tra, và cổng 11434 chưa trả lời. PyTorch báo CUDA unavailable; điều này chưa xác định toàn bộ khả năng tăng tốc của Ollama. Chưa đo RAM/VRAM hoặc tốc độ suy luận.

1. Cài và mở Ollama theo [hướng dẫn Windows chính thức](https://docs.ollama.com/windows). Dịch vụ mặc định ở http://localhost:11434.
2. Trong PowerShell mới, tải model vision dùng để thử:

```powershell
ollama pull qwen2.5vl:3b
ollama list
Invoke-RestMethod 'http://127.0.0.1:11434/api/tags'
```

Tag [qwen2.5vl:3b](https://ollama.com/library/qwen2.5vl:3b) có gói khoảng 3,2 GB tại lúc tra cứu; bộ nhớ chạy thực tế cần thêm và phụ thuộc ảnh/context. Đây là model thử kết nối, chưa được benchmark với Castle5000. Không cần tải model 7B trong `.env.example` chỉ để bắt đầu.

3. Dừng web bằng Ctrl+C ở cửa sổ 2. Giữ các biến local DRES/HF ở trên, đổi các biến sau rồi chạy lại web:

```powershell
$env:QA_PROVIDER='openai_compatible'
$env:QA_BASE_URL='http://127.0.0.1:11434/v1'
$env:QA_API_KEY=''
$env:QA_MODEL='qwen2.5vl:3b'
$env:QA_RETRIEVAL_ENABLED='false'
$env:QA_REQUEST_TIMEOUT_S='120'
$env:QA_CONCURRENCY='1'
..\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Backend hiện gửi ảnh base64 tới `/chat/completions`, kèm yêu cầu JSON. Ollama có [API tương thích cho chat/vision](https://docs.ollama.com/api/openai-compatibility). Không cần cài thư viện `openai` cho adapter hiện tại vì nó dùng httpx.

4. Đăng nhập lại/refresh trang, chọn một ảnh rõ và thử câu hỏi ngắn, ví dụ “Có vật gì trên bàn?”. Lần đầu cần nạp model nên có thể chậm; 120 giây là ngân sách thử, không bảo đảm đủ trên mọi máy. Khi chạy tốt mới bật `QA_RETRIEVAL_ENABLED=true` và khởi động lại web; chế độ nhiều ảnh tốn nhiều lượt suy luận hơn.

Không coi `ready=true` từ `/api/qa/status` là kiểm chứng model đang chạy: mã hiện tại chủ yếu kiểm tra cấu hình đã có URL/model. Một câu hỏi thật mới kiểm chứng kết nối và khả năng trả JSON đúng schema.

## 3. Dùng Gemini API — lựa chọn của người dùng

Cấu hình local đã được chuyển sang Gemini. Không cần Ollama cho chế độ này. Vẫn cần backend web và DRES để đăng nhập; chọn DRES giả lập theo mục 1 nếu thử offline phần đăng nhập.

Tạo/lấy key tại [Google AI Studio](https://aistudio.google.com/apikey), sau đó điền vào mảng `GEMINI_API_KEYS` trong `.env` ở thư mục `image_retrieval`. Không gửi key vào chat hoặc frontend.

```dotenv
QA_ENABLED=true
QA_PROVIDER=gemini
QA_BASE_URL=https://generativelanguage.googleapis.com/v1beta
QA_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEYS=["<điền key thật trong file .env>"]
QA_REQUEST_TIMEOUT_S=60
QA_MAX_OUTPUT_TOKENS=2048
```

Theo [tài liệu model của Google](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite), model trên có hỗ trợ ảnh và structured outputs. Quyền truy cập/quota phụ thuộc project và key. Có thể thay QA_MODEL bằng model vision phù hợp được phép dùng trong project. Ngân sách output 2048 giúp tránh giới hạn 256 token quá ngắn; vẫn cần thử thực tế vì model có thể dùng ngân sách cho thinking.

**Nếu dùng lại cửa sổ PowerShell đã chạy mock/Ollama**, các biến `$env:QA_*` sẽ ghi đè `.env`. Cách đơn giản là mở PowerShell mới. Hoặc xóa các biến cũ trong cửa sổ hiện tại trước khi khởi động:

```powershell
Get-ChildItem Env:QA_* | ForEach-Object { Remove-Item -LiteralPath ('Env:' + $_.Name) }
```

Chạy DRES giả lập ở cửa sổ 1 như mục 1. Chạy backend Gemini ở **cửa sổ PowerShell mới**:

```powershell
# Run from the project directory
$env:DRES_BASE_URL='http://127.0.0.1:8090'
$env:DRES_EVALUATION_ID='mock-eval'
$env:SESSION_COOKIE_SECURE='false'
$env:HF_HOME=(Join-Path (Get-Location) '.cache/huggingface')
$env:HF_HUB_OFFLINE='1'
$env:QA_RETRIEVAL_ENABLED='false'
..\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Nếu dùng DRES thật với tài khoản thật, bỏ hai dòng ghi đè DRES_BASE_URL/DRES_EVALUATION_ID và dùng cấu hình DRES trong `.env`. Đăng nhập student/student chỉ dùng với DRES giả lập.

Mở http://127.0.0.1:8000, đăng nhập, chọn một ảnh và hỏi câu ngắn. Khi ổn mới đặt QA_RETRIEVAL_ENABLED=true rồi restart backend để thử nhiều ảnh. Ảnh và câu hỏi sẽ được gửi tới Gemini khi người dùng bấm Hỏi. Adapter hiện dùng httpx REST trực tiếp, không cần cài thêm Google SDK.

Khi đổi `.env` phải restart backend vì Settings/client được tạo lúc khởi động. `ready=true` chỉ cho biết đã có key/model, không xác minh key hợp lệ hay model thực sự gọi được.

| Phản hồi | Việc cần kiểm tra |
|---|---|
| QA chưa ready | Đã điền key, provider đúng, không còn biến môi trường cũ ghi đè |
| Upstream HTTP 400 | Key, payload và tham số model; thông báo chi tiết phía Google nếu có |
| Upstream HTTP 403 | Quyền project/key, API restrictions và khả năng truy cập dịch vụ |
| Upstream HTTP 404 | QA_MODEL có tồn tại và được project hỗ trợ; base URL đúng v1beta |
| Upstream HTTP 429 | Quota/rate limit của Google; chờ hoặc kiểm tra quota/billing trong project |
| Output sai JSON / thiếu candidates | Output bị cắt, bị chặn hoặc không đúng schema; kiểm tra ngân sách output và câu hỏi |
| Gemini HTTP 503 | Lỗi tạm thời từ dịch vụ. Backend thử lại tối đa 2 lần (chờ khoảng 1 rồi 2 giây, có jitter), trong deadline chung; nếu vẫn lỗi, chờ rồi bấm Hỏi lại |

Các lượt thử lại chỉ áp dụng cho phản hồi server 500/502/503, không tự gửi lại sau timeout, lỗi kết nối hoặc lỗi quyền. Khi bấm Hỏi, có thể phát sinh tối đa 3 request Gemini cho cùng câu hỏi nếu dịch vụ trả lỗi tạm thời. Không tự đổi model/provider.

Lưu ý adapter hiện gộp các lỗi upstream 4xx thành HTTP 502 `qa_invalid_output` của ứng dụng; đọc mã upstream trong thông báo để phân biệt. Hướng dẫn [API key chính thức](https://ai.google.dev/gemini-api/docs/api-key).

Chưa có key để thực hiện một câu hỏi thật; việc kiểm chứng adapter trước đó dùng MockTransport, không xác nhận quota hoặc chất lượng Gemini trên bộ ảnh.

## 4. Kiểm tra lỗi thường gặp

| Triệu chứng | Kiểm tra / xử lý |
|---|---|
| Không mở được trang | Cửa sổ web phải có `Application startup complete`; xem lỗi startup, cổng 8000 có bị dùng không |
| Đăng nhập student thất bại | Mock DRES cổng 8090 đang chạy; biến DRES_BASE_URL đã ghi đè server thật trong đúng cửa sổ web |
| Đăng nhập rồi vẫn 401 | `SESSION_COOKIE_SECURE=false`, dùng cùng 127.0.0.1, đăng nhập lại sau restart |
| Không thấy QA | QA_ENABLED=true trước khi khởi động; refresh/đăng nhập lại; kiểm tra `/api/qa/status` sau đăng nhập |
| Chỉ có đáp án mẫu | QA_PROVIDER vẫn là mock; đổi cấu hình rồi restart web |
| 503 qa_unavailable | Ollama/API không trả lời, thiếu cấu hình hoặc backend lỗi khởi tạo; xem log terminal |
| 502 qa_invalid_output | Model/endpoint từ chối request hoặc output sai JSON/schema; xem thông báo backend, kiểm tra model có vision |
| 504 qa_timeout | Nạp model/inference quá chậm; thử một ảnh, tăng ngân sách đo thử hoặc chọn dịch vụ/tài nguyên phù hợp |
| 429 qa_rate_limited | Mặc định 6 câu/phút/người; đợi cửa sổ giới hạn hết |
| Không có metadata CSV | Hỏi trực tiếp nội dung ảnh vẫn thử được; câu hỏi provenance cần nguồn metadata đã kiểm chứng |
| Có index nhưng không mở ảnh | IMAGES_DIR phải trỏ tới ảnh gốc; cấu hình đang kiểm tra trỏ về `../data` |

## 5. Kiểm tra tự động

Từ thư mục `image_retrieval`:

```powershell
..\.venv\Scripts\python.exe -m pytest backend/tests/test_qa.py -q
```

Đã chạy: 20/20 test QA đạt với mock/fake inference. Chưa kiểm thử mô hình Ollama thật hoặc chất lượng đáp án. Test không yêu cầu GPU hay API key.

Trong môi trường chạy lệnh của Codex, lần chạy bị hạn chế kết nối nội bộ Windows đã kẹt tại `asyncio`/`socketpair`; chạy lại với quyền kết nối nội bộ phù hợp đã đạt. Không sửa code ứng dụng chỉ để khắc phục giới hạn của môi trường chạy lệnh.
