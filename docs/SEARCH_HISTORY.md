# Nhật ký tìm kiếm và đối chiếu đáp án

Backend tự lưu mỗi lượt `POST /api/search` và `POST /api/qa` trả thành công vào `output/search-history.sqlite3`. Khởi động lại ứng dụng vẫn giữ các lượt đã lưu. Nếu chạy Docker Compose, dữ liệu nằm trong volume `retrieval_output`. Có thể chọn vị trí khác bằng biến môi trường `SEARCH_HISTORY_DB`.

- Tìm ảnh lưu thời điểm UTC, câu gốc nếu trình duyệt gửi kèm, truy vấn thực tế, điều kiện, chế độ, thời gian xử lý và toàn bộ ID ảnh theo thứ tự API trả về. Vị trí đầu tiên là hạng 1. Giao diện tìm ảnh có thể đổi thứ tự sau bước xác minh Gemini.
- Hỏi đáp lưu câu hỏi, câu trả lời, ID bằng chứng và thứ tự truy xuất nếu API trả về. Khi chỉ có ID bằng chứng, báo cáo để trống hạng và ghi `no_ranking`.
- Nhật ký giữ truy vấn và câu trả lời để phân tích sau khi thi. Thư mục `output/` được Git bỏ qua. Backend vẫn trả kết quả tìm kiếm nếu ghi nhật ký thất bại và ghi cảnh báo vào log hệ thống.

## Sau khi có ID ảnh đúng

Trong V2, chọn **Nhật ký** để xem các lượt của tài khoản hiện tại, rồi mở từng lượt để xem ID ảnh theo thứ hạng. Các bản ghi cũ chưa gắn tài khoản vẫn có thể xuất bằng công cụ CSV cục bộ.

1. Từ thư mục gốc repo, xuất danh sách các lượt tìm kiếm và ID đã trả.

   ```powershell
   python -m backend.app.search_history_report --output output/search-runs.csv
   ```

2. Tạo `output/answers.csv` với `history_id` lấy từ `search-runs.csv` và ID ảnh đúng do giảng viên cung cấp. Nếu một lượt có nhiều ảnh đúng, thêm một dòng cho từng ảnh. Giữ nguyên tiền tố và số 0 trong các ID, có thể bỏ đuôi `.jpg` hoặc `.jpeg`.

   ```csv
   history_id,image_id
   12,003_000142.jpg
   12,003_000151
   ```

3. Xuất bảng đối chiếu để mở bằng Excel.

   ```powershell
   python -m backend.app.search_history_report --answers output/answers.csv --output output/search-evaluation.csv
   ```

   Cột `rank` là vị trí của ảnh đúng. `not_found` nghĩa là ID vắng mặt trong danh sách đã trả. Các cột `hit_at_1`, `hit_at_5`, `hit_at_10`, `hit_at_50` cho biết ID có nằm trong từng mốc hay không.

Với Docker Compose, lấy bản sao nhất quán của cơ sở dữ liệu từ service `retrieval`, sau đó chạy các lệnh trên máy với `--db output/docker-search-history.sqlite3`.

```powershell
New-Item -ItemType Directory -Force output
docker compose exec retrieval python -c "import sqlite3; source = sqlite3.connect('file:/app/output/search-history.sqlite3?mode=ro', uri=True); target = sqlite3.connect('/tmp/search-history.sqlite3'); source.backup(target)"
docker compose cp retrieval:/tmp/search-history.sqlite3 output/docker-search-history.sqlite3
```
