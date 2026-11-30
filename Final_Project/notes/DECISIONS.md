# Quyết định kỹ thuật

## 20/11/2026

- Giữ baseline ViT-B-32 / laion2b_s34b_b79k và NumPy exact search: corpus 5000 ảnh đủ nhỏ, ưu tiên ổn định trước 23/11. Chưa có bằng chứng cần đổi model.
- Dùng venv ml-gpu đã có, bảo vệ torch 2.14.1+cu130; xác minh CUDA bằng tensor thực. Không đổi driver/torch để chạy dependency. Kiểm tra pip resolver trước cài torchvision còn thiếu.
- Giữ prefix day1_Kitchen_ theo hướng dẫn người dùng; Batch không đại diện ngày. Chưa xác minh live collection; không tạo metadata giả.
- SHA-256 chỉ nhận đúng hai bảng màu mẫu đã biết; không loại toàn bộ đầu chuỗi.
- Corpus thực có 12 filename khớp hai hash đó. Loại đúng các bản sao này, dự kiến 4988 vector, giữ nguyên file gốc.
- Cho phép Pillow >=10,<14 thay vì <13, pin bản đang có khi setup để không hạ Pillow 13.0.0 dùng chung. Resolver không thay dependency cũ; tương thích sẽ được kiểm tra bằng decode toàn corpus, unit tests và CLIP thật.
- Sau baseline 4988 ảnh, screenshot/ảnh gốc cho thấy 17 bảng màu khác hash. Chỉ loại 17 đường dẫn đã xem trong data/exclude.txt (bản sao ở evaluation/calibration_exclusions.txt), không loại theo khoảng frame. Dự kiến index cuối 4971. Giữ các generation baseline và feature cache để so sánh/khôi phục.
- Không đổi model hoặc thêm caption/reranker trong phiên này: baseline đã chạy được nhưng nhãn nội bộ hiện quá thưa để so chất lượng đáng tin. Ưu tiên sửa dữ liệu gây nhiễu rõ ràng; bước tiếp theo là gán nhãn nhiều frame theo sự kiện.

## 29/11/2026

- Chọn CLIP crop giữa + BM25 cho bản local sau phép đo 12 ca ở bốn mức. Letterbox dùng generation riêng để tái lập, và `image_resize_mode` là một phần nhận diện của cache/index khi cấu hình được đặt.
- Ẩn ảnh `test_card` khỏi kết quả qua metadata đang dùng, giữ corpus tính điểm BM25 để tiện đối chứng. Checklist KIS đưa đề xuất cho người thi xác nhận vì Qwen từng báo đạt trên ảnh sai chi tiết; QA và chế độ KIS caption tiếp tục sử dụng cơ chế nộp đã qua mock.
- Ngân sách xử lý gợi ý 20 giây áp dụng trước khi cấp ticket. Một lượt quá hạn trả 504 và gợi ý tiếp theo có thể xử lý trong phiên đang mở.
- Cập nhật sau đối chứng Paid. QA trả đáp án và ảnh để xem và chỉnh, yêu cầu người thi xác nhận nộp. Mặc định KIS checklist giữ xác nhận thủ công. Đề xuất ghi model kiểm chứng và đánh dấu khi dùng Flash-Lite dự phòng. Truy xuất hai encoder và xếp lại top 100 thuộc benchmark tại mốc 60 giây.
- Sau khi rà chi phí, cấu hình ngày thi dùng CLIP + BM25 với gợi ý EN người thi nhập. Kiểm chứng theo yêu cầu giới hạn ở một ảnh đã chọn, dùng Qwen3-VL 4B Instruct và ngữ cảnh 4.096. Người thi xác nhận KIS và QA. Gemini chỉ hiện khi bật riêng tùy chọn có phí và chỉ gọi một lần cho mỗi ảnh xác nhận.

## 30/11/2026

- Theo yêu cầu cập nhật hệ thống, web ưu tiên SigLIP 2 + BM25 từ bundle partner. Text tower chạy trên CPU để chia máy với Qwen. Chỉ mục CLIP và các lệnh benchmark dựa trên generation cũ còn dùng được. Log dùng tên chế độ và generation của ma trận thực tế.
- Sau replay hai checkpoint PE-Core trên cùng 88 gợi ý, chọn SigLIP 2 + BM25 cho web 8006. PE-Core B + BM25 vào top 24 sớm ở 10/22 so với 9/22, độ phủ qua bốn mốc là 13/22 so với 14/22. Min-rank B/SigLIP 2 đạt 14/22 và đổi một ca được lấy một ca mất. Bộ chỉ mục B và S thuộc benchmark offline. [Bảng so sánh](../EXPERIMENTS_VI.md#pe-core-offline-trên-castle5000)
- Sau đợt A/B/C và QA, đưa **SigLIP 2 + BM25 theo người** vào bộ chọn của bản thử 8008. Mặc định SigLIP 2 + BM25 vì B có tín hiệu trên 19 ca một người rà và độ phủ top 100 tại 60 giây giảm một ca trên tập 22. Giữ lưới theo gợi ý hiện tại, chỉ mục ảnh toàn cảnh, Qwen trên ảnh người thi chọn và QA A/B thủ công. [Đối chứng và số đo web](../EXPERIMENTS_VI.md#đợt-thực-nghiệm-theo-kế-hoạch-ds314)
- Chuyển tùy chọn **SigLIP 2 + BM25 theo người** lên bản chính 8006 sau lượt kiểm QA theo hai mode. B là lựa chọn tìm KIS theo áo, vị trí hoặc hành động. Mặc định dùng SigLIP 2 + BM25, Qwen đọc ảnh đã chọn và người thi xác nhận nộp. [Hướng dẫn](../README_VI.md#tìm-ảnh-theo-từng-người)
