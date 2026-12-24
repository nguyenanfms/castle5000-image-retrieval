# QA tìm kiếm và tổng hợp bằng chứng

Chat mặc định gửi `mode: auto` tới `POST /api/qa`. Hai chế độ cũ vẫn được giữ để so sánh. Auto yêu cầu provider Gemini; không tự chuyển sang thuật toán cũ khi provider không hỗ trợ.

```mermaid
flowchart LR
    Q[Câu hỏi và 3 lượt hội thoại] --> P[Gemini lập kế hoạch]
    P --> R[CLIP / FAISS: tối đa 3 truy vấn]
    R --> O[Đọc tối đa 8 ảnh mới, nhóm 4 ảnh]
    O --> S[Tổng hợp nhận định gắn ID ảnh]
    S --> V[Đọc lại ảnh nguồn và kiểm tra]
    V -->|Thiếu hoặc mâu thuẫn| R
    V -->|Đủ bằng chứng| A[Trả lời ngắn và ảnh bằng chứng]
    V -->|Hết ngân sách| U[Nêu giới hạn, không xuất bản bản nháp]
```

Giới hạn: 3 vòng, 20 kết quả/truy vấn, 24 ảnh đọc, tối đa 60 giây gồm cả chờ hàng đợi. Không coi tập ảnh truy hồi là toàn bộ dữ liệu. Các bước ghi log theo request_id; không ghi câu hỏi, ảnh hay key. `/api/qa/progress/{conversation_id}` trả giai đoạn thật đang chạy. Lịch sử trong RAM gắn với phiên, tối đa 3 lượt thành công, TTL 30 phút; khởi động lại sẽ mất lịch sử. Backend một tiến trình như launcher hiện tại.

Response mở rộng: `conversation_id`, `question_type`, `examined_scope` (ảnh đã xét, phạm vi yêu cầu, exhaustive=false), `claims` (text, evidence_ids), `rounds`, `api_calls`. Evidence có caption, URL nội bộ và timestamp đã xác minh nếu có. `api_calls` đếm số bước gọi mô hình, không bao gồm retry HTTP của adapter; retry vẫn có trong qa-api.log. Lỗi dịch vụ giữ HTTP 429/502/503 và mã yêu cầu; thiếu bằng chứng trả HTTP 200 với status riêng.

Có thể giới hạn phạm vi bằng `scope: {sequence_id, start_order, end_order}`. Các trường tùy chọn; phạm vi không hợp lệ bị từ chối. Khi chỉ mục chuỗi thiếu, bộ lọc không tự suy thời gian từ tên file. Giao diện hiện dùng mặc định toàn kho; scope có thể truyền qua API.

## Thứ tự ảnh đã xác minh

Tạo `data/qa_sequences.json` hoặc đặt `QA_SEQUENCE_PATH`. Mỗi ảnh chỉ thuộc một chuỗi; cặp sequence_id/order phải duy nhất:

```json
[
  {"image_id":"example-closed.jpg","sequence_id":"verified-session-1","order":0,"verified":true,"contiguous_with_previous":false,"timestamp":null},
  {"image_id":"example-open.jpg","sequence_id":"verified-session-1","order":1,"verified":true,"contiguous_with_previous":true,"timestamp":null}
]
```

Các ID ví dụ phải thay bằng ID thật trong chỉ mục. Chỉ đặt contiguous_with_previous=true sau khi xác nhận không có khoảng thiếu giữa hai ảnh. Cấu hình sai vô hiệu hóa khả năng đếm; không lấy thứ tự tên file làm dự phòng. Kho hiện chưa có danh mục này nên câu hỏi đếm sự kiện vẫn tìm và đọc tối đa 8 ảnh trong vòng đầu, trả ảnh liên quan với `unverified_sequence`, không trả số lần. Chú thích nêu rõ đây là ảnh liên quan, chưa xác định thuộc lần xảy ra nào; không coi chúng là bằng chứng cho một tổng số.

Nhánh thời gian mở rộng ±2 vị trí quanh ảnh tìm được trong cùng chuỗi. Backend đếm closed→open chỉ giữa hai vị trí liền nhau, cùng subject_key và không có khoảng thiếu; unknown cắt chuỗi. Các ảnh open liên tiếp không tăng số lần. Kết luận luôn là số lần ít nhất quan sát được, không khẳng định tổng số. Cả hai ảnh của mỗi chuyển trạng thái được dẫn nguồn và kiểm tra lại. Nhận diện cùng đồ vật vẫn phụ thuộc thị giác của Gemini, chưa có bộ theo dõi danh tính độc lập.

## Kiểm thử và đánh giá

`backend/tests/test_qa_reasoning.py` kiểm tra luồng nhiều ảnh, tìm bổ sung, sai ID, mâu thuẫn, timeout, lỗi provider, lịch sử và đếm chuyển trạng thái. Dùng ảnh màu giả lập và client giả lập, không gọi Gemini hoặc DRES thật.

`data/qa_reasoning_benchmark.json` chứa 60 câu dự thảo (15 câu/nhóm). Chưa có nhãn ảnh thật, chưa được người kiểm duyệt phê duyệt; không dùng để công bố accuracy. Người duyệt điền image_id cho câu một ảnh, scope nếu cần, accepted_answers, required_evidence_groups (mỗi nhóm là các ID thay thế hợp lệ, mọi nhóm phải có ít nhất một ảnh), expected_status nếu cần từ chối, review_status=approved và reviewer. Câu hỏi mở cần danh sách đáp án tương đương; bộ chấm exact-match không tự chấm diễn đạt mở.

`python tools/evaluate_qa_reasoning.py` chỉ kiểm tra bộ nhãn, không gọi API; từ chối bộ chưa được duyệt. Thêm `--run` mới gửi câu hỏi qua API local và provider đã cấu hình. Chạy 60 câu trên cả baseline và auto, báo exact-match đáp án, độ đủ bằng chứng, precision dẫn nguồn, thời gian và số bước gọi. Độ đủ truy hồi của baseline không có ảnh đã đọc trong response nên để null; không suy ra từ số lượng kết quả. Báo lỗi dịch vụ riêng. Phép so sánh một ảnh dùng selected_image cho cả hai vì cùng đường xử lý.

Khởi động theo [LOCAL_HOST.md](LOCAL_HOST.md), tải lại trình duyệt để nhận tài nguyên `qa-reasoning-3`. Giữ Gemini key trong .env. Việc đánh giá ảnh thật do chủ dữ liệu chủ động chạy.

## Giao diện hai cột

Chat bên trái, ảnh truy xuất bên phải. API progress trả image_ids (ảnh tìm được) và examined_ids (đã nhận quan sát từ model); response cuối lưu examined_scope.retrieved_image_ids và image_ids để xem lại từng lượt. Ảnh trích dẫn trong kết quả answered được đánh dấu Bằng chứng; ảnh trong kết quả thiếu bằng chứng chỉ đánh dấu Liên quan. Chọn một tin nhắn hoặc nút Xem ảnh truy xuất để xem ảnh của lượt đó. Màn hình hẹp xếp cột ảnh dưới chat.
## Phục hồi đầu ra mô hình

Nếu JSON hoặc cấu trúc không hợp lệ, mỗi bước được yêu cầu sinh lại tối đa một lần với cùng ảnh, schema và deadline. Backend cung cấp đường dẫn trường và loại lỗi, không tự điền quan sát hay nới kiểm tra ID bằng chứng. Enum/tên trường giữ tiếng Anh; nội dung tự do theo ngôn ngữ người dùng. Nhật ký qa_schema_invalid ghi request_id, stage, attempt và lỗi schema đã bỏ input/context; qa_schema_recovered đánh dấu lần sửa thành công. Lỗi dịch vụ và timeout vẫn giữ cơ chế xử lý riêng. api_calls tính cả lần sửa cấu trúc.
