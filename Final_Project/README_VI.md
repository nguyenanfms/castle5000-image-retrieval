# Hướng dẫn Castle Local

Castle Local tìm ảnh trong bộ Castle5000 bằng **SigLIP 2 + BM25**. SigLIP 2 tính độ tương đồng giữa mô tả và ảnh, còn BM25 bổ sung điểm khớp với metadata của từng ảnh. Với KIS, người dùng xác nhận một ảnh. Với QA, người dùng đối chiếu ảnh bằng chứng và xác nhận đáp án chữ. Qwen3-VL 4B qua Ollama hỗ trợ kiểm ảnh, xếp lại ứng viên và gợi ý đáp án.

<a id="cai-tu-github"></a>

## Cài từ GitHub trên Windows

Cần **Python 3.11 hoặc 3.12 64-bit**, **Git**, **Git LFS**, khoảng **20 GB** dung lượng trống và Internet để tải dữ liệu, thư viện và model. Tìm kiếm chạy được trên CPU. Mở PowerShell tại thư mục muốn chứa dự án và chạy khối lệnh dưới.

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone --branch ph --single-branch https://github.com/nguyenanfms/castle5000-image-retrieval.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd castle5000-image-retrieval\Final_Project
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1
```

`bootstrap.ps1` tạo môi trường `.venv`, tải 5.000 ảnh, chỉ mục SigLIP 2 và metadata, rồi chuẩn bị chỉ mục dự phòng. Giữ PowerShell mở đến khi thấy `Ready`. Trên máy kiểm tra, riêng bước tải tài nguyên và dựng chỉ mục dự phòng trên CPU mất khoảng 18 phút. Nếu lượt tải bị gián đoạn, chạy lại cùng lệnh. Nếu lệnh `python` trỏ sai phiên bản, thêm `-Python` cùng đường dẫn tới `python.exe` 3.11 hoặc 3.12 khi gọi `bootstrap.ps1`.

## Khởi động local

Chạy lệnh dưới trong thư mục `castle5000-image-retrieval\Final_Project`.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

Giữ PowerShell mở và truy cập [Castle Local trên cổng 8008](http://127.0.0.1:8008/). Nếu cổng đang được dùng, thêm `-Port` và số cổng còn trống, rồi mở địa chỉ tương ứng. Giữ cùng tab và cổng khi dùng DRES để giữ phiên kết nối.

### Kiểm tra trước giờ thi

1. Mở [trạng thái ứng dụng](http://127.0.0.1:8008/api/status). Kết quả cần có `ready: true`, `default_search_mode: siglip2_hybrid` và metadata khả dụng.
2. Tìm `an open silver laptop held close to the camera in a kitchen with a bright QR code on a dark blue screen`. Ảnh **`08_353.jpg`** đứng đầu và dòng kết quả hiện **Đã lưu log**. Lượt tìm đầu có thể mất thêm thời gian để nạp model.
3. Mở ảnh để xem ảnh lớn, mã DRES và khung hình lân cận. Kết quả tìm ảnh và các thao tác xem ảnh chạy local.

### Bật kiểm ảnh và gợi ý QA

Cài [Ollama cho Windows](https://ollama.com/download/windows), mở Ollama và chạy khối lệnh dưới.

```powershell
ollama pull qwen3-vl:4b-instruct
ollama list
```

Nếu muốn lưu model ở ổ D, đặt biến môi trường tài khoản `OLLAMA_MODELS` thành thư mục trên ổ D, chẳng hạn `D:\OllamaModels`, rồi mở lại Ollama để tải model vào thư mục đó. Khi Ollama sẵn sàng, mở ảnh `08_353.jpg`, vào **Kiểm ảnh theo yêu cầu**, chọn **QA** và hỏi **Màu nền trên màn hình laptop hiển thị mã QR là màu gì?** Bấm **Kiểm ảnh bằng Qwen local**, rồi đối chiếu gợi ý với màu xanh dương trên ảnh. Có thể tìm ảnh, xem bằng chứng và nhập QA thủ công ngay khi chưa cài Ollama.

<a id="5-luyện-local-và-nộp-kis-qa-qua-dres"></a>

## Luyện local

1. Trong mục **Chế độ**, chọn **Luyện local** và bấm **Kết nối luyện local**. Chế độ này dùng DRES mock và không cần tài khoản hay API key.
2. **KIS.** Chọn evaluation `local-practice`, chạy truy vấn laptop QR, mở `08_353.jpg`, kiểm mã `day1_Kitchen_08_353`, rồi bấm **Nộp thử local** và xác nhận.
3. **QA.** Chọn `local-practice-qa`, mở ảnh bằng chứng và điền **xanh dương** vào ô **Đáp án QA**. Nếu dùng Qwen, xem gợi ý rồi bấm **Điền đáp án QA**. Bấm **Nộp thử QA** và xác nhận.
4. Mở **Lịch sử nộp trong phiên**. `MOCK_ACCEPTED` xác nhận ứng dụng đã ghi nhận thao tác luyện tập.

## Khi đề được chiếu trên màn hình lớp

1. Chọn **DRES thật**, đăng nhập bằng tài khoản ban tổ chức cấp và chọn evaluation đang `ACTIVE`. Khi chuyển câu, bấm **Cập nhật task** và xem loại **KIS** hoặc **QA**.
2. Nhập mô tả cảnh bằng tiếng Anh vào **Tìm ảnh**. Ưu tiên người, hành động, vật thể, màu và vị trí. Khi màn hình bổ sung gợi ý, thêm chi tiết phân biệt vào truy vấn và tìm lại. Với QA, dùng mô tả cảnh để tìm bằng chứng, rồi dùng riêng câu hỏi khi kiểm ảnh.
3. Duyệt ứng viên, mở ảnh lớn và kiểm các khung lân cận cùng nguồn và giờ. Nếu cần, dùng tìm theo người hoặc Qwen như hướng dẫn bên dưới.
4. Xác nhận bài nộp theo loại task và đọc **Lịch sử nộp trong phiên**.

### Tìm ảnh theo từng người

Với mô tả cần khớp áo, vị trí và hành động vào cùng một người, chọn **SigLIP 2 + BM25 theo người** ở mục **Phương pháp tìm ảnh**. Với tìm kiếm thông thường, dùng **SigLIP 2 + BM25**. Có thể chỉnh **Số kết quả** để mở rộng lưới.

### Xếp lại ứng viên bằng Qwen local

Chọn **Số ảnh Qwen kiểm** và bấm **Xếp lại bằng Qwen**. Qwen kiểm các điều kiện trong mô tả trên từng ảnh và ưu tiên ảnh khớp nhiều điều kiện, ít mâu thuẫn. Có thể bắt đầu với 8 ảnh khi cần rà nhanh. Nhãn `Qwen · 2/2` cho biết model đánh dấu hai điều kiện phù hợp. Mở ảnh và xem lại bằng mắt trước khi chốt.

<a id="thử-checklist-kis"></a>

### Nộp KIS từ Castle Local

Mở ảnh khớp gợi ý, kiểm tra **Mã nộp DRES**, bấm **Nộp ảnh lên DRES thật** rồi xác nhận. Mỗi lượt KIS gửi mã một ảnh thuộc collection `castle5000`. Nếu cần kiểm điều kiện trên một ảnh, dùng **Kiểm ảnh theo yêu cầu**, chọn **KIS** và nhập mô tả.

### Nộp QA từ Castle Local

Mở ảnh bằng chứng. Để lấy gợi ý, chọn **QA** trong **Kiểm ảnh theo yêu cầu**, nhập câu hỏi rồi bấm **Kiểm ảnh bằng Qwen local**. Đối chiếu gợi ý với ảnh, chọn **Điền đáp án QA** hoặc tự nhập đáp án, rồi bấm **Nộp đáp án lên DRES thật** và xác nhận. Dùng ngôn ngữ của đề hoặc theo yêu cầu của ban tổ chức.

Với câu hỏi cần so hai trạng thái, dùng **Chọn làm ảnh A**, **Chọn làm ảnh B** và **Đối chiếu A/B**. Có thể ghi chú dưới mỗi ảnh rồi tự chốt đáp án.

### Đọc phản hồi nộp bài

| Phản hồi | Ý nghĩa hoặc thao tác |
|---|---|
| `CORRECT` / `WRONG` | DRES đã chấm bài. |
| `202 INDETERMINATE` | DRES đã nhận đáp án QA và đang chờ chấm. |
| `UNKNOWN` hoặc timeout | Kiểm tra lịch sử và trạng thái DRES trước khi gửi lại. |
| `400 wrong state` hoặc task đã đổi | Kiểm tra evaluation và bấm **Cập nhật task**. |

## Ghi log và đối chiếu sau thi

Khi có mã task, app ghi truy vấn, phương pháp tìm, thời điểm và danh sách ảnh theo thứ hạng vào `artifacts/search_logs/`. Nếu app báo log chưa gắn task, bấm **Cập nhật task** trước lượt tìm tiếp theo. Giữ các tệp JSONL của buổi thi để đối chiếu. Log tìm kiếm và lịch sử nộp bài dùng tệp riêng. Lượt nộp nằm trong `artifacts/submissions.jsonl`.

Lưu danh sách ảnh đúng do giảng viên cung cấp vào `artifacts/dap-an-kis.csv` theo định dạng CSV UTF-8. Mỗi dòng ghi một mã task và một ảnh đúng. Đây là một dòng đáp án cho bài luyện.

```csv
task_id,image_id
local-practice,day1_Kitchen_08_353
```

Nếu một task có nhiều ảnh đúng, ghi một dòng cho mỗi ảnh. Chạy từ thư mục `Final_Project`. Dùng `--mode mock` để đối chiếu bài luyện hoặc `--mode real` cho lượt DRES thật.

```powershell
$castleLogs = (Get-ChildItem .\artifacts\search_logs\*.jsonl).FullName
& .\.venv\Scripts\python.exe -m scripts.score_search_log --logs $castleLogs --answers .\artifacts\dap-an-kis.csv --out .\artifacts\bao-cao-xep-hang --mode mock
```

- `searches.csv` ghi hạng ảnh đúng cho từng truy vấn. `miss` nghĩa là danh sách trả về chưa có ảnh đúng.
- `tasks.csv` ghi hạng tốt nhất, lượt tìm đầu tiên thấy ảnh đúng và Hit@K cho từng task. Ô trống nghĩa là log chưa đủ thông tin để xác định Hit@K đó.

## Xử lý sự cố

- **Trang báo `ERR_CONNECTION_REFUSED`.** Chạy [lệnh khởi động](#khởi-động-local), chờ Uvicorn in địa chỉ rồi tải lại tab.
- **Ứng dụng chưa sẵn sàng hoặc chưa có SigLIP 2.** Chạy lại `bootstrap.ps1` đến khi báo `Ready`, khởi động ứng dụng và kiểm tra `/api/status`.
- **Qwen không đọc được ảnh.** Kiểm tra Ollama đã mở và `ollama list` có `qwen3-vl:4b-instruct`. Bạn vẫn có thể xem ảnh và nhập đáp án bằng tay.
- **Task đã có lượt nộp.** Mở lịch sử nộp trong phiên. Khi đề chuyển sang task khác, bấm **Cập nhật task**.
