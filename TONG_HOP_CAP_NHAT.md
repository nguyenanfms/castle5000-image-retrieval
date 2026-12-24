# Tổng hợp các thay đổi & nâng cấp hệ thống Castle Search (KIS & QA)

## 1. Khắc phục lỗi Computer Use trên Windows (OpenAI Codex Desktop)
- **Nguyên nhân:** Các file cấu hình `.mcp.json` trong snapshot của plugin `unified-computer-use` vẫn trỏ tới UUID named pipe cũ sau khi khởi động lại ứng dụng (`os error 2`).
- **Xử lý:** Đồng bộ `SKY_CUA_NATIVE_PIPE_DIRECTORY` trên toàn bộ 20 file `.mcp.json` sang live pipe hiện hành và xác nhận kết nối pipe thành công (`IsConnected = True`), sau đó kiểm thử trực tiếp trên `http://127.0.0.1:8000/search-v2/` (tài khoản Demo `student/student`).

---

## 2. Sửa lỗi QA đếm sai (`0 người`) và chọn nhầm cảnh so với KIS
- **File liên quan:** `backend/app/qa_reasoning.py`, `backend/app/understanding.py`, `backend/app/search_plan.py`
- **Nội dung sửa:**
  - Sửa `observation_box_2d` và `detection_hints` trong `qa_reasoning.py` để đồng nhất hệ tọa độ `[top, left, bottom, right]` thang `0..1000` của Gemini, tránh chia nhầm tọa độ `0..1` cho `1000` làm mất toàn bộ bounding box dẫn tới đếm `0 người`.
  - Bổ sung quy tắc giữ nguyên vị trí phối màu trên cùng một trang phục (*"trắng ở trên và tối ở dưới"*) trong `CAPTION_RULES` (`understanding.py`), đồng thời truyền nguyên câu mô tả cảnh gốc vào `kis_finder.find(...)` ở vòng đầu cho câu hỏi 1 cảnh.
  - Cải thiện `choose_scene` đối chiếu tối đa 2 lô × 4 khung khác sự kiện và loại bỏ khung `none_match`.
- **Kết quả:** Câu hỏi mở tủ lạnh + người mặc áo xanh chọn đúng khung `09_1574.jpg` như KIS.

---

## 3. Cơ chế `Sub-queries` thông minh riêng cho QA & tối ưu đếm người toàn buổi
- **File liên quan:** `backend/app/qa_reasoning.py`, `backend/app/metadata_people.py`, `backend/app/config.py`, `backend/app/schemas.py`
- **Nội dung thực hiện:**
  - **Phân tách 2 dạng câu hỏi QA (không ảnh hưởng luồng KIS độc lập):**
    1. *Dạng 1 cảnh (KIS + tính toán/hỏi trên ảnh đó):* Giữ `sub_queries = []`, tìm đúng 1 cảnh bằng KIS rồi đếm/trả lời.
    2. *Dạng tổng hợp nhiều ảnh / toàn buổi thu:* Tách `2–6` `sub_queries` chạy song song, trộn ứng viên xen kẽ (`interleave_ranks`), không dừng sớm trước khi đọc khung đầu của mỗi nhánh và không ép gộp về 1 cảnh.
  - **Tạo `sub-queries` thông minh từ tín hiệu dữ liệu (`summarize_corpus_signals` + `subquery_planning`):** Rút trích các nhóm trang phục chưa có ở khung mốc (`uncovered_groups`), các khung giờ cao điểm (`hour_peaks`) và khu vực hoạt động (`top_zones`) để LLM sinh 6 nhánh truy vấn con kèm `Mục tiêu` (`rationale`), chọn 18 khung hình cách nhau `> 120s`.
  - **Sửa lỗi hụt người & treo timeout ở `people_roster`:**
    - Giảm mặc định `qa_roster_frames = 18`, `qa_roster_passes = 1`, giảm số lượt gọi từ `48` lượt (`~4 phút`, bị văng `roster_pending` ở `3:52`) xuống **`21` lượt (`~31 giây`)** và lưu ngay `qa-people-roster.json` (`roster-v9`) khi tác vụ nền hoàn tất.
    - Sửa lỗi đảo trục `x/y` của `box` qua bước gộp (`to_box_2d` + `RosterPerson.model_construct`) và giới hạn ảnh đính kèm bước gộp còn 4 khung đại diện kèm quy tắc bảo vệ trang phục chính khác nhau.
- **Kết quả:** Câu *"có tổng bao nhiêu người tham gia vào buổi thu dữ liệu này"* trả lời ngay trong 1 lượt (**`Khoảng 18 người khác nhau tham gia`**, `18/18 ảnh đã đọc`, `0:31`), khớp vùng ước lượng thực tế `15–18 người` của tập dữ liệu.

---

## 4. Giao diện: Phân tích Sub-queries, Cấu hình LLM & Nhật ký 2 trang riêng
- **File liên quan:** `backend/app/llm_runtime.py`, `backend/app/search_history.py`, `backend/app/search_history_route.py`, `backend/app/main.py`, `frontend/index.html`, `frontend/app.js`, `frontend/style.css`
- **Nội dung thực hiện:**
  1. **Khung `Phân tích truy vấn con` trên thẻ trả lời QA:** Tự động mở cho câu hỏi đa nhánh, hiển thị tiêu đề nhánh, `Mục tiêu` (`rationale`), câu truy vấn tiếng Anh, thumbnail các ảnh được chọn (bấm mở lightbox kèm vùng đối tượng) và kết luận từng nhánh.
  2. **Hộp thoại `Cấu hình LLM` tách riêng KIS và QA:** Cho phép chọn trực tiếp `Gemini API`, `Ollama (Local LLM)` hoặc `OpenAI-compatible API`, đổi model / Base URL / API key riêng cho KIS và QA (`GET / PUT /api/llm-config`), kèm nút **`Kiểm tra khởi tạo`** đo độ trễ phản hồi JSON thực tế (`POST /api/llm-config/test`):
     - `KIS`: `✓ Khởi tạo OK · A man opens a refrigerator in the kitchen. (1016 ms)`
     - `QA`: `✓ Khởi tạo & phản hồi JSON thành công. (1198 ms)`
  3. **Hộp thoại `Nhật ký` tách thành 2 trang độc lập:** Hiển thị dòng tổng cộng (`Tổng cộng · KIS · QA`) với chữ sáng rõ trên nền tối `#182332`, chia thành 2 trang riêng biệt:
     - **`Trang KIS · Tìm ảnh`** (kèm bộ chấm MRR / Hit@K).
     - **`Trang QA · Hỏi đáp`** (kèm đáp án ngắn, số sub-queries, ảnh bằng chứng).

---

## 5. Kiểm thử tự động
- **Pytest:** `test_search_history.py`, `test_metadata_search.py`, `test_search_plan.py`, `test_qa_kis.py`, `test_qa_reasoning.py`, `test_qa_reasoning_sync.py`, `test_qa_early_stop_rules.py` — **`109 passed`**.
- **Frontend JS test:** `node backend/tests/test_qa_side_tabs.js` — **pass**.
