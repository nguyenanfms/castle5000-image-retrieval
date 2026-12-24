# Kiểm chứng lỗi RegionCLIP

Chẩn đoán dùng khung đã xác nhận trên một mẫu ảnh. Đánh giá truy xuất dùng
câu hỏi có đáp án và xếp hạng trên đủ 5.000 ảnh. Mỗi phép thử thay một yếu tố.

## Chuẩn bị tập đánh giá

```powershell
python tools/audit_retrieval_corpus.py --images-dir ../data
python tools/sample_retrieval_evaluation.py --audit output/evaluation/audit/corpus.json --output experiments/evaluation/splits/candidate.json
```

Xem bảng ảnh theo tiền tố và rà các cặp giống nhau ở tập khác nhau. Cùng góc
máy làm dHash nhạy với nền bếp, nên chỉ dùng để chọn cặp cần xem bằng mắt.
Gom các ảnh trùng, gần trùng và mô tả cùng sự kiện vào chung nhóm. Chia
60 phát triển, 30 chọn ngưỡng và 60 giữ kín theo cấu hình seed 314. Tiền tố
là cụm chia tạm. Mẫu hiện có cùng góc bếp, do đó kết luận chỉ áp dụng cho
các cụm trong Castle5000. Nếu không kiểm chứng được nhóm độc lập về sự kiện,
báo theo từng cụm giữ lại và ghi rõ nguy cơ ảnh gần nhau.

Dùng ảnh gốc để đánh dấu người, vật và vùng tương tác trước khi xem
dự đoán. Chuẩn hóa tọa độ theo chiều rộng và chiều cao ảnh. Kiểm tra
độc lập ít nhất 30 ảnh bằng người thứ hai. Giải quyết bất đồng trước khi
đặt `review_status=verified`. Bổ sung các ca ít người, đông người, che
khuất và đồ vật nhỏ, ghi rõ nếu đó là mẫu ca khó chọn thêm. Giữ các
ảnh preview và ca đã dùng để sửa ở tập phát triển.

## Chạy chẩn đoán trên Kaggle

Tạo một tệp `verified_region_annotations.json` cho từng tập theo mẫu
trong `annotations/`. Gắn đúng một tệp mỗi lần chạy notebook Diagnostic.
Chốt ngưỡng bằng tập chọn ngưỡng. Chạy tập giữ kín sau khi khóa cấu hình.

- Đo IoU ≥ 0,5 cho khung gốc, 32 khung theo objectness, 32 khung đa dạng
  và khung sau ghép. Khi khung gốc thấp, kiểm tra RPN trước.
- Giữ nguyên khung chuẩn khi so câu mẫu đơn và câu mẫu chính thức.
  Giữ nguyên bộ câu mẫu đơn khi thử mở rộng 20% vùng để thêm ngữ cảnh.
  So top-1, top-3, khoảng cách điểm và cặp lớp hay nhầm.
- Đối chiếu điều kiện person đứng đầu, person trong top-3 và người
  chuẩn trên cùng khung tự động. Sau khi chọn tiêu chí, kiểm tra cả cặp
  tương tác đúng lẫn cặp thừa trước khi dùng để tạo chỉ mục.
- Với hành động nhìn được, chấm trên cùng khung người–vật chuẩn rồi
  so với khung tự động gần nhất. Đặt `answerable=false` khi ảnh tĩnh
  không đủ xác định, ví dụ thiếu chiều chuyển động cửa.

Tải `diagnostic.json` và dùng công cụ tóm tắt. Ngưỡng mặc định để
thử nhãn “chưa rõ” lấy từ tập chọn ngưỡng nhằm đạt độ đúng top-1
ít nhất 80% trên các nhãn được hiển thị và ưu tiên độ phủ cao.

```powershell
python tools/summarize_regionclip_diagnostics.py --calibration output/evaluation/calibration.json --test output/evaluation/test.json --output output/evaluation/diagnostic-summary.json
```

## Đo ảnh nào được tìm thấy

Tạo chỉ mục toàn kho riêng cho phương án gốc và phương án được chọn.
So cùng câu, điều kiện và tập đáp án. Khóa câu hỏi giữ kín trước khi chạy.
Với câu có nhiều ảnh đúng, lưu mọi ảnh đúng đã xác minh.

```powershell
python tools/evaluate_regions.py experiments/evaluation/annotations/private/queries.json --region-index output/index_baseline --region-index output/index_candidate --output output/evaluation/retrieval.json
```

Recall@10/50 là tỷ lệ ID đúng đã biết lọt top 10/50, lấy trung bình theo câu.
Báo thêm thứ hạng ảnh đúng đầu tiên, độ trễ và khoảng bất định theo nhóm.
Khi kho chưa được gán nhãn đầy đủ, ghi rõ số đo chỉ dựa trên đáp án đã biết.
Báo thí nghiệm bằng commit, mã ZIP hoặc phiên Kaggle, checksum đầu vào và
lệnh chạy. Chỉ khái quát lỗi khi thấy lặp lại qua nhiều nhóm trên tập giữ kín.

Nếu khung gốc thường thiếu, thử mô hình đề xuất khác trên cùng tập.
Nếu khung tốt mà động từ vẫn yếu, đo độ phủ top 50 của CLIP trước khi thử
xếp hạng lại bằng mô hình hiểu ảnh và văn bản. Chỉ dùng chuỗi ảnh để
xác định chiều chuyển động sau khi kiểm chứng thứ tự.
