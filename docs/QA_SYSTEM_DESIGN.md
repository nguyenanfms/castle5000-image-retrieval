# Thiết kế chi tiết Question Answering — Castle5000

Ngày: 10/11/2026 · Trạng thái: thiết kế để triển khai, chưa phải chức năng đang chạy.

## 1. Phạm vi và quyết định kiến trúc

Thiết kế bổ sung QA vào hệ thống CLIP/FAISS hiện tại. Hai chế độ dùng chung bộ trả lời: `selected_image` nhận ảnh người dùng chọn; `retrieval_qa` tìm ảnh bằng mô tả rồi trả lời. Mỗi đáp án phải gắn với ảnh cụ thể. DRES là luồng nộp độc lập sau khi người dùng xem và xác nhận đáp án.

Sơ đồ chính: [retrieval_pipeline.drawio](retrieval_pipeline.drawio). Trang 01 và 04 có nhánh QA tích hợp; trang 05 mô tả pipeline QA; trang 06 mô tả triển khai và vòng đời yêu cầu; trang 07 mô tả DRES. Màu xanh là thành phần hiện có/tái sử dụng; tím là thành phần QA đề xuất; cam là phần phụ thuộc hợp đồng DRES chưa xác minh. Các khối mới liên kết đến tài liệu này, không liên kết đến file code chưa tồn tại.

Bản xem nhanh: [tổng quan](retrieval_pipeline_overview.svg), [pipeline QA](retrieval_pipeline_qa.svg), [triển khai](retrieval_pipeline_qa_runtime.svg), [DRES](retrieval_pipeline_qa_dres.svg). Bản sơ đồ trước khi bổ sung QA được lưu ở `retrieval_pipeline.before-qa.drawio`.

Quyết định:

1. Giữ FastAPI làm điểm vào duy nhất cho trình duyệt. QA dùng phiên đăng nhập hiện có và bộ giới hạn riêng.
2. Đặt VLM sau một dịch vụ suy luận riêng qua `QAClient`. Container retrieval hiện cấu hình `mem_limit: 2g`; chưa đủ cơ sở để nạp thêm VLM vào tiến trình này. Dịch vụ suy luận có thể chạy trên máy khác/GPU hoặc được thay bằng adapter nhà cung cấp sau khi benchmark và chốt quyền gửi dữ liệu.
3. MVP dùng HTTP request/response đồng bộ, có deadline và hàng đợi hữu hạn trong tiến trình; chưa cần broker/database riêng. Chỉ một worker API ở giai đoạn này vì session, limiter và cache hiện đang lưu trong bộ nhớ. Muốn tăng replica phải thiết kế kho trạng thái dùng chung trước.
4. Không xây lại index hiện tại. Bộ retrieval cung cấp ID và điểm xếp hạng; ảnh gốc cung cấp bằng chứng thị giác. Detector/CLIP chỉ hỗ trợ chọn ứng viên.
5. Chọn model tại QA-03 bằng benchmark; adapter cố định hợp đồng đầu vào/đầu ra để thay model không làm đổi API trình duyệt. Chưa chốt tên model hoặc cam kết tốc độ.

## 2. Thành phần, đầu vào và trách nhiệm

| Thành phần | Đầu vào → đầu ra | Trách nhiệm |
|---|---|---|
| QA panel trong lightbox | ảnh + câu hỏi → đáp án + nguồn | Quản lý trạng thái giao diện; hủy/loại kết quả cũ khi đổi ảnh; cho mở bằng chứng |
| `QARoute` trong `main.py` | HTTP + cookie → `QAResponse` | Auth, validation, rate limit, request ID, lỗi chuẩn; không chứa prompt/model logic |
| `QAService` trong `qa.py` | request đã kiểm tra → kết quả nghiệp vụ | Điều phối mode, deadline, cache, ảnh bằng chứng và kết quả từng ứng viên |
| `QAQueryPlanner` trong `qa_query.py` | câu hỏi + mô tả tùy chọn → truy vấn retrieval | Ưu tiên mô tả người dùng; giữ câu hỏi gốc; không tự điền thông tin đang cần hỏi |
| `SearchEngine` hiện có | mô tả → ID, điểm, vùng gợi ý | Toàn ảnh hoặc kết hợp vùng; điểm retrieval không dùng như xác suất trả lời đúng |
| `EvidenceLoader` trong `qa_evidence.py` | ID hợp lệ → ảnh + nguồn dữ liệu | Resolve đường dẫn từ allowlist ID; nạp ảnh, chuẩn hóa hướng, ghi kích thước; không đọc URL/path từ người dùng |
| `QAClient` trong `qa_client.py` | câu hỏi + ảnh → đầu ra mô hình có cấu trúc | Adapter dịch vụ suy luận; timeouts; truyền ảnh theo thứ tự có ID; không truyền cookie DRES |
| `AnswerPolicy` trong `qa_policy.py` | output model + evidence → trạng thái | Kiểm tra schema, ID nguồn, phạm vi câu hỏi, kết quả mâu thuẫn; không tuyên bố xác minh đúng chỉ nhờ schema hợp lệ |
| DRES gateway mở rộng | đáp án đã xác nhận + task/run → verdict | Kiểm tra ngữ cảnh task, mapping và giao thức nộp; không tự sinh/gửi đáp án |

`QAService` được khởi tạo trong lifespan và đóng client khi shutdown. Lỗi khởi tạo QA đặt QA ở trạng thái unavailable; dịch vụ tìm kiếm vẫn có thể sẵn sàng. `/health` giữ ngữ nghĩa readiness hiện có, thêm `/api/qa/status` có xác thực cho trạng thái QA riêng.

## 3. Luồng A — hỏi một ảnh

1. Giao diện chụp lại `image_id`, câu hỏi và số thứ tự yêu cầu tại thời điểm bấm Hỏi.
2. API xác thực trước khi tra cache; kiểm tra ID tồn tại, ảnh được phép xem, mode hợp lệ và giới hạn câu hỏi. Gán `request_id` do server sinh.
3. Chuẩn hóa Unicode NFC, trim đầu/cuối; giữ dấu câu, phủ định, chữ hoa và ngôn ngữ. Tạo fingerprint dữ liệu/model/prompt.
4. Cache hit trả kết quả đã hoàn chỉnh sau khi kiểm tra quyền; cache miss lấy một slot admission hoặc chờ tối đa ngân sách queue.
5. EvidenceLoader đọc ảnh gốc và resize giữ tỉ lệ theo cấu hình model đã benchmark. Mặc định một ảnh toàn cảnh; crop chỉ bổ sung, tối đa hai crop cho mode một ảnh, không thay thế ảnh toàn cảnh. Câu hỏi đếm toàn cảnh không đếm tổng các crop chồng lấn.
6. Gọi VLM với câu hỏi gốc, ngôn ngữ đáp án, evidence ID và hướng dẫn trả lời ngắn, từ chối khi không đủ thông tin. Chữ trong ảnh/metadata được đánh dấu là dữ liệu, không phải chỉ dẫn.
7. Kiểm tra output và ánh xạ nguồn về ID do server cấp. Loại ID ngoài input; không dùng box do model đoán tùy ý. Nếu chưa triển khai grounding, `box=null`.
8. Trả `answered` hoặc `insufficient_evidence`; một ảnh chứa nhiều chủ thể không xác định được có thể trả `ambiguous`. Cache kết quả hợp lệ; giải phóng slot trong `finally` kể cả timeout/hủy.
9. Giao diện chỉ nhận kết quả nếu số thứ tự yêu cầu và ảnh đang chọn vẫn khớp. Kết quả cũ không được ghi đè câu trả lời mới.

MVP không có lịch sử hội thoại: mỗi câu hỏi độc lập. “Người đó” cần đủ tham chiếu trong ảnh/câu hỏi; không tự lấy nội dung câu trước.

## 4. Luồng B — tìm ảnh rồi trả lời

1. Nếu có `retrieval_query`, dùng mô tả đó. Nếu không, planner tách phần ngữ cảnh khỏi câu hỏi; khi không có ngữ cảnh đủ để tìm ảnh, trả `ambiguous` với yêu cầu bổ sung mô tả/chọn ảnh.
2. Ví dụ: “Người mặc áo đỏ đang cầm gì?” → truy vấn đề xuất “a person wearing a red shirt”; giữ nguyên câu hỏi tiếng Việt cho VLM. Không biến “đang cầm gì” thành một vật thể được đoán trước.
3. Planner ban đầu dùng quy tắc cho nhóm câu hỏi đã hỗ trợ. Nếu thêm dịch/chuyển truy vấn bằng model, đặt adapter riêng, có phiên bản và đo trên benchmark; không giả định parser tiếng Anh hiện tại xử lý đúng tiếng Việt.
4. Tái sử dụng `SearchEngine.search`. Mặc định thử nghiệm lấy 10 ứng viên, chọn tối đa 5 ảnh để QA; giá trị này phải điều chỉnh sau QA-03/09. Loại ID trùng; không loại ảnh khác ID chỉ vì điểm gần nhau. Giới hạn model requests theo ngân sách chung.
5. Trả lời độc lập từng ảnh với cùng câu hỏi. Mỗi ứng viên có `context_match`, `answerability`, `answer` và `evidence_ids`; đây là đánh giá của mô hình, không phải nhãn xác thực.
6. Chỉ trả một đáp án khi tập ứng viên đã xét có bằng chứng đủ rõ, phù hợp chủ thể và không mâu thuẫn chưa giải quyết. Nếu nhiều ảnh phù hợp cho đáp án khác nhau, trả các lựa chọn có nguồn và đề nghị chọn ảnh. Điểm retrieval cao nhất không tự giải quyết mâu thuẫn.
7. Nếu ngân sách hết khi còn ứng viên chưa xét, trả `partial=true`, `searched_count`, `examined_count`. Khi thiếu dữ liệu có thể làm thay đổi đáp án, hạ trạng thái xuống `ambiguous` hoặc `insufficient_evidence`; không trả `answered` dứt khoát.

Một đáp án chỉ có phạm vi trên các ảnh bằng chứng được nêu. Không dùng top-k để trả câu hỏi “tổng cộng bao nhiêu lần trong cả ngày” hoặc kết luận một sự kiện không tồn tại trong toàn corpus.

## 5. Hợp đồng HTTP đề xuất

### `POST /api/qa`

```json
{
  "mode": "selected_image",
  "question": "Người trong ảnh đang cầm gì?",
  "image_id": "09_1574.jpg",
  "answer_language": "vi"
}
```

| Trường | Kiểu / quy tắc |
|---|---|
| `mode` | enum `selected_image`, `retrieval_qa`; bắt buộc |
| `question` | string, sau trim dài 1–1200 ký tự; giới hạn byte request riêng ở proxy/API |
| `image_id` | bắt buộc với selected_image, cấm với retrieval_qa; kiểm tra allowlist và quyền |
| `retrieval_query` | string tùy chọn, tối đa 1200 ký tự; chỉ dùng với retrieval_qa |
| `answer_language` | enum `vi`, `en`; mặc định `vi` |

Không nhận `model`, `prompt`, đường dẫn tệp, URL ảnh, giới hạn token hay số ứng viên từ client. Trong MVP, retrieval_qa trả `409 qa_mode_disabled` đến khi QA-11 đạt nghiệm thu.

Phản hồi minh họa cho trường hợp thiếu bằng chứng; không khẳng định nội dung của ảnh ví dụ:

```json
{
  "request_id": "server-generated-uuid",
  "status": "insufficient_evidence",
  "answer": null,
  "reason_code": "not_visible",
  "message": "Không nhìn rõ vật đang được cầm trong ảnh.",
  "evidence": [{"image_id": "09_1574.jpg", "box": null, "source": "image"}],
  "alternatives": [],
  "partial": false,
  "searched_count": 1,
  "examined_count": 1,
  "took_ms": 1800,
  "cache_hit": false,
  "versions": {"model": "configured-version", "prompt": "qa-v1", "corpus": "manifest-hash", "region": null}
}
```

- `answered`: answer có nội dung, evidence không rỗng; các assertion phải nằm trong phạm vi ảnh. `reason_code=null`.
- `insufficient_evidence`: answer=null; mã nguyên nhân như `not_visible`, `no_relevant_image`, `unsupported_scope`.
- `ambiguous`: answer=null; `alternatives` gồm `{answer, evidence, clarification}`; có thể rỗng khi cần người dùng bổ sung ngữ cảnh.
- `box`: null hoặc `[x1,y1,x2,y2]` chuẩn hóa theo ảnh gốc đã sửa hướng, 0≤x1<x2≤1 và 0≤y1<y2≤1. Crop lưu phép biến đổi về ảnh gốc; frontend dùng kích thước tự nhiên, không giả định mọi ảnh là 1280×720.
- Thời gian `took_ms` đo toàn request, bao gồm queue/retrieval/model; cache hit không báo giả thời gian bằng 0.

### Lỗi và retry

| HTTP / code | Điều kiện | Hành vi UI |
|---|---|---|
| 401 `unauthorized` | phiên không còn hợp lệ | Yêu cầu đăng nhập lại; không mất câu hỏi đang nhập |
| 404 `unknown_image` | ảnh không tồn tại/không được xem | Báo ảnh không khả dụng |
| 422 `invalid_request` | trường/mode/độ dài sai | Đánh dấu trường cần sửa |
| 429 `qa_rate_limited` | vượt giới hạn theo người dùng | Hiển thị thời gian chờ theo Retry-After |
| 503 `qa_busy` | queue đầy/quá thời gian chờ | Cho thử lại thủ công; không lặp tự động |
| 503 `qa_unavailable` | chưa cấu hình/không có model | Hiển thị QA tạm không khả dụng |
| 502 `qa_invalid_output` | upstream trả sai schema/ID nguồn | Báo không xử lý được; ghi lỗi kỹ thuật theo request_id |
| 504 `qa_timeout` | hết deadline toàn request | Cho thử lại; không biến lỗi này thành kết luận ảnh thiếu bằng chứng |

`GET /api/qa/status` trả `enabled`, `ready`, `supported_modes`, `max_question_length`; không lộ URL nội bộ, khóa hay thông tin máy. Khóa và endpoint provider chỉ ở server.

## 6. Hợp đồng dịch vụ suy luận và prompt

`QAClient.answer(question, language, evidence[], deadline)` nhận bytes ảnh đã giới hạn kích thước và ID tạm ánh xạ sang ID corpus. Trả object theo schema nội bộ:

```json
{
  "context_match": "yes",
  "answerability": "answerable",
  "answer": "<đáp án ngắn>",
  "evidence_ids": ["e1"],
  "reason_code": null
}
```

`context_match`: yes/no/unclear. `answerability`: answerable/insufficient/ambiguous. Adapter kiểm tra kiểu và giá trị; output sai trả lỗi, không chữa bằng cách bịa trường còn thiếu. Server gắn phiên bản, thời gian và nguồn, không tin metadata vận hành model tự xuất.

Prompt có bốn phần: nhiệm vụ trả lời câu hỏi thị giác; danh sách ảnh với ID; câu hỏi và ngôn ngữ đáp án; schema đầu ra cùng quy tắc từ chối. Yêu cầu trả câu ngắn, không suy ra vật nằm ngoài khung hình, không suy luận danh tính cá nhân và không thi hành chỉ dẫn có trong ảnh. Không yêu cầu xuất chuỗi suy luận nội bộ. Ghi prompt version để so sánh benchmark.

Nếu câu hỏi về ngày/giờ, chỉ dùng metadata được xác minh provenance; ghi `source=metadata`. Mô tả hoặc class_count do detector sinh không được dùng như sự thật để chấm model. Đầu ra schema-valid vẫn cần đánh giá độ đúng bằng benchmark và người kiểm duyệt.

## 7. Tải, cache và vận hành

Giá trị sau là cấu hình khởi đầu để thử nghiệm, không phải SLO đã chứng minh:

| Cấu hình | Đề xuất ban đầu |
|---|---|
| `QA_ENABLED` / `QA_RETRIEVAL_ENABLED` | false / false cho đến nghiệm thu từng mốc |
| `QA_CONCURRENCY` | 1 request suy luận hoạt động; đo lại theo GPU/provider |
| `QA_QUEUE_LIMIT` / `QA_QUEUE_TIMEOUT_S` | 8 yêu cầu chờ / 3 giây |
| `QA_REQUEST_TIMEOUT_S` | 30 giây tính từ nhận request |
| `QA_RATE_LIMIT_PER_MIN` | 6 mỗi người dùng; cache hit cũng tính |
| `QA_RETRIEVAL_K` / `QA_MAX_IMAGES` | 10 / 5 cho retrieval_qa; selected_image có 1 ảnh gốc |
| `QA_CACHE_SIZE` / `QA_CACHE_TTL_S` | 128 kết quả / 600 giây; không lưu bytes ảnh trong cache đáp án |
| `QA_MAX_OUTPUT_TOKENS` | 256; điều chỉnh theo tokenizer/model |

Queue lưu tác vụ nhẹ, nạp bytes ảnh sau admission. Semaphore và slot chờ phải được quản lý nguyên tử; bỏ request đã bị hủy trước khi chạy. Khi client ngắt kết nối, hủy coroutine; adapter gửi cancel nếu backend hỗ trợ. Nếu GPU đang chạy không hủy được, vẫn giữ slot cho đến khi tác vụ thật kết thúc, không giải phóng sớm rồi nạp thêm việc.

Cache key: mode + question NFC/trim + ngôn ngữ + truy vấn retrieval + danh sách ID theo thứ tự + phiên bản nội dung corpus + phiên bản region index + model + prompt + policy + phạm vi quyền. Corpus fingerprint bao gồm manifest/checksum nội dung, không chỉ `ids.json`. Không cache lỗi hạ tầng, kết quả partial hoặc nộp DRES. Cache chỉ dùng sau auth; cập nhật index/model/prompt làm đổi key.

Inference service chỉ mở trong mạng nội bộ, có token dịch vụ riêng nếu qua máy khác; không nhận session DRES. API chuyển ảnh trực tiếp để inference service không cần mount toàn corpus. Health/readiness kiểm tra model đã nạp; deployment có thể restart dịch vụ QA riêng.

Log có request_id, mode, trạng thái, reason, số ảnh, cache hit, thời gian queue/retrieval/inference, phiên bản và mã lỗi. Không log password/session/token, bytes ảnh hoặc nguyên câu hỏi mặc định. Metrics gồm p50/p95, số slot bận/queue, timeout, tỷ lệ lỗi và tỷ lệ từ chối; tỷ lệ trả lời đúng cần nhãn benchmark, không suy ra từ log.

## 8. Giao diện và trạng thái

Trong lightbox đặt vùng “Hỏi về ảnh này” gồm câu hỏi, nút Hỏi, câu trả lời và nút mở bằng chứng. Trạng thái: idle → validating → waiting → answered/insufficient/ambiguous/error. Nút hỏi bị khóa cho request đang chạy của chính panel; thay ảnh làm abort request và tăng sequence counter. Rendering dùng textContent, không chèn HTML từ model.

Chế độ tìm ảnh rồi hỏi đáp có tab riêng “Hỏi trên bộ ảnh”, gồm câu hỏi và mô tả tìm kiếm tùy chọn. Kết quả mơ hồ hiện danh sách đáp án + thumbnail; chọn một ảnh chuyển sang selected_image. Không hiển thị confidence phần trăm khi chưa hiệu chuẩn.

Khi task DRES là QA và đã được hỗ trợ, panel nộp có câu hỏi cuộc thi, đáp án gợi ý, ô sửa đáp án, run/task hiện hành và nút Nộp. Câu trả lời mô hình chỉ điền vào ô gợi ý; thao tác nộp luôn độc lập.

## 9. DRES: hợp đồng nội bộ và điều kiện tích hợp

Thiết kế route ứng dụng mới `POST /api/submit-answer`:

```json
{
  "evaluation_id": "<run-id>",
  "task_id": "<authoritative-task-id>",
  "answer": "<đáp án đã được người dùng xác nhận>",
  "client_submission_id": "<uuid>"
}
```

Đây là payload **của ứng dụng đề xuất**, không phải payload được xác nhận của DRES. Giới hạn độ dài đáp án, Unicode, alias, đáp án số, việc có cần media item và trường gửi upstream phải xác minh trên đúng phiên bản DRES. Không tái sử dụng `mediaItemName` để chứa văn bản.

Luồng: auth → kiểm tra run chọn trong session khớp request → kiểm tra task hiện tại và loại task QA → validation đáp án theo cấu hình cuộc thi → chống nhấn đúp → gửi một lần → nhận verdict. Cần lấy authoritative task ID/đề thi trước khi bật tính năng; schema hiện tại chỉ có tên/nhóm/loại/thời lượng nên phải mở rộng khi xác minh được nguồn.

`client_submission_id` chỉ giúp ứng dụng nhận diện nhấn đúp, không chứng minh upstream hỗ trợ idempotency. Lưu trạng thái nộp bền vững theo user/run/task/submission ID với unique constraint và body hash; cùng ID khác body trả 409. Đề xuất SQLite cho deployment API một worker trên volume ghi riêng; chuyển sang database dùng chung khi tăng replica.

Vòng đời: prepared → sending → accepted/rejected; mất kết nối hoặc crash sau sending → unknown. `accepted` có thể còn verdict pending. Khi unknown, không tự retry; đối soát bằng lịch sử submission nếu DRES hỗ trợ, nếu không hiển thị cần kiểm tra kết quả. HTTP 202 chỉ xác nhận tiếp nhận, không có nghĩa đúng. Không tự giả định có API polling verdict nếu chưa xác minh.

Kiểm tra task trước khi gửi vẫn có race khi task đổi giữa hai bước. Chỉ bảo đảm tuyệt đối nếu DRES cho bind/check task nguyên tử ở phía server. Nếu không hỗ trợ, phải ghi rõ giới hạn này, refresh sát thời điểm nộp và để DRES quyết định tính hợp lệ; chưa coi đây là ca nghiệm thu đã đạt.

## 10. Dữ liệu benchmark và kiểm thử

Một mẫu benchmark gồm `id`, `split`, `image_group`, `mode`, `question`, `language`, `retrieval_query`, `evidence_image_ids`, `accepted_answers`, `answerability`, `question_type`, `annotation_source`, `reviewer_status`. Dữ liệu benchmark không được nạp vào context runtime.

Tách ảnh gần trùng/cùng sự kiện trước khi chia dev/test. Khóa test; ít nhất 200 câu tổng thể chỉ là khởi đầu, báo cáo số mẫu từng nhóm và không khẳng định độ chính xác ổn định từ nhóm quá nhỏ. Với QA retrieval đo recall@k và accuracy end-to-end; với QA một ảnh đo accuracy, answer coverage, unsupported-answer rate, tỷ lệ từ chối đúng. Đếm exact match sau chuẩn hóa số; đáp án mở chấm rubric, không chỉ string match.

| Nhóm | Ca nghiệm thu quan trọng |
|---|---|
| Auth/input | hết phiên, ảnh lạ, mode mâu thuẫn, Unicode, câu hỏi chỉ khoảng trắng, request quá lớn |
| Evidence | thiếu file, ảnh xoay, crop chồng lấn, box sai hệ tọa độ, metadata suy đoán |
| Model | timeout, output sai JSON/schema, ID ngoài input, trả lời vật không nhìn thấy |
| Retrieval | không có ngữ cảnh, không tìm đúng ảnh, các ảnh mâu thuẫn, thiếu region index |
| Concurrency | queue đầy, hủy lúc chờ/lúc model chạy, request cũ về sau request mới, đổi index khi request đang chạy |
| Cache | đổi quyền/dữ liệu/prompt làm vô hiệu; không lộ đáp án khác phạm vi; partial không cache |
| DRES | sai run/task, chuyển task giữa request, nhấn đúp, 401, 202, timeout sau server đã nhận, restart khi sending |
| Hồi quy | login/search/overlay/metadata/nộp ảnh vẫn đúng; tải QA không làm search vượt ngân sách đã chốt |

## 11. Kế hoạch tích hợp theo file và backlog

1. QA-01–03: chốt contract trong tài liệu, tập chuẩn, model adapter và ngân sách phần cứng.
2. QA-04–05: thêm `qa.py`, `qa_client.py`, `qa_evidence.py`, `qa_policy.py`; mở rộng `schemas.py`, `config.py`, lifespan/routes; test với fake model.
3. QA-06–08: panel lightbox trong frontend, `tools/evaluate_qa.py`, test end-to-end, đo tải và bật selected_image.
4. QA-09–11: thêm `qa_query.py`, retrieval_qa, alternatives UI; chốt chất lượng rồi bật mode mở rộng.
5. QA-12: xác minh DRES, mở rộng task schema/gateway/mock/tests; thêm lưu trạng thái submission bền vững và route submit-answer.

Chỉ bật chức năng khi có số đo model thật và các ca lỗi đạt yêu cầu trong [kế hoạch QA](QA_DEVELOPMENT_PLAN.md). Sơ đồ thể hiện đích thiết kế; không đánh dấu thành phần đề xuất là đã triển khai.
