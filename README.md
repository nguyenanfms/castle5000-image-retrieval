# Castle Local · Castle5000

Castle Local là ứng dụng truy vấn ảnh (KIS) và hỏi đáp dựa trên ảnh (QA) cho đồ án DS314.R11. **SigLIP 2 + BM25** xếp hạng ảnh từ mô tả tiếng Anh. Ứng dụng hiển thị khung hình lân cận và ghi log thứ hạng. **Qwen3-VL 4B qua Ollama** hỗ trợ kiểm ảnh và gợi ý đáp án. Người dùng xác nhận ảnh KIS hoặc đáp án chữ QA để gửi đến DRES.

## Thành viên nhóm ramdomly

| Thành viên | MSSV |
|---|---|
| Đinh Hoàng Phong | 24521330 |
| Nguyễn An | 24520053 |
| Hoàng Nguyễn Đại An | 24520045 |

Đinh Hoàng Phong phát triển Castle Local trên nhánh `ph`. Mã ứng dụng nằm trong `Final_Project/`.

## Yêu cầu môi trường

- Windows 64-bit, PowerShell, Python 3.11 hoặc 3.12 bản 64-bit, Git và Git LFS.
- Khoảng 20 GB trống trên ổ chứa dự án và kết nối Internet khi tải dữ liệu, thư viện và model. Tìm ảnh chạy được trên CPU.
- Ollama là tùy chọn để kiểm ảnh và gợi ý QA. Tìm ảnh, đánh giá log và demo DRES mock chạy local, không cần API key.

## Cài đặt và tải dữ liệu

Mở PowerShell tại thư mục muốn chứa dự án rồi chạy khối lệnh dưới.

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone --branch ph --single-branch https://github.com/nguyenanfms/castle5000-image-retrieval.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd castle5000-image-retrieval\Final_Project
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1
```

`bootstrap.ps1` tạo `.venv`, cài thư viện và tải hai gói Git LFS `runtime/castle5000-media.zip` và `runtime/castle5000-siglip2.zip`. Script đặt 5.000 ảnh Castle5000 vào `data/`, đặt vector ảnh tính sẵn, metadata, checkpoint và tokenizer SigLIP 2 vào `.runtime/`, rồi chuẩn bị chỉ mục dự phòng tại `artifacts/`.

Chờ dòng `Ready`. Nếu tải bị gián đoạn, chạy lại bootstrap. Nếu lệnh `python` trỏ sai phiên bản, thêm `-Python` kèm đường dẫn tới `python.exe` 3.11 hoặc 3.12 khi gọi bootstrap. Các lệnh bên dưới chạy từ `Final_Project/`.

## Chuẩn bị chỉ mục

Ứng dụng nạp chỉ mục SigLIP 2 từ gói dữ liệu. Bootstrap dựng chỉ mục dự phòng. Để dựng lại chỉ mục dự phòng cho cùng bộ ảnh, chạy lệnh dưới.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\build_index.ps1 -Device cpu
```

`artifacts/build_report.json` ghi số ảnh được lập chỉ mục và các lỗi nếu có. Cấu hình phát hành lập chỉ mục 4.971 ảnh trong bộ 5.000 ảnh. Trên máy kiểm tra, bước tải tài nguyên và dựng chỉ mục dự phòng trên CPU mất khoảng 18 phút.

## Chạy demo và truy vấn

Khởi động server và giữ cửa sổ PowerShell mở.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

Mở [Castle Local](http://127.0.0.1:8008/). [Trang trạng thái](http://127.0.0.1:8008/api/status) hiển thị `ready: true` và `default_search_mode: siglip2_hybrid` khi ứng dụng sẵn sàng.

**Đầu vào KIS.** Nhập mô tả dưới đây vào ô **Tìm ảnh**.

```text
an open silver laptop held close to the camera in a kitchen with a bright QR code on a dark blue screen
```

**Đầu ra KIS.** Ảnh `08_353.jpg` đứng hạng 1 trong lượt kiểm tra, với mã DRES `day1_Kitchen_08_353`. Để truy vấn qua API, mở một cửa sổ PowerShell khác.

```powershell
$query = 'an open silver laptop held close to the camera in a kitchen with a bright QR code on a dark blue screen'
$body = @{ query = $query; k = 5 } | ConvertTo-Json
$result = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8008/api/search' -ContentType 'application/json' -Body $body
$result.results[0] | Select-Object filename,item_name
```

**Demo nộp KIS và QA.** Chọn **Luyện local → Kết nối luyện local**. Với KIS, chọn `local-practice`, bấm **Cập nhật task**, tìm ảnh laptop QR, mở `08_353.jpg` và xác nhận **Nộp thử local**. Với QA, chọn `local-practice-qa`, bấm **Cập nhật task**, rồi dùng ảnh đó để trả lời câu **Màu nền trên màn hình laptop hiển thị mã QR là màu gì?** Nhập `xanh dương` và xác nhận **Nộp thử QA**. Kết quả `MOCK_ACCEPTED` xác nhận thao tác đã được ghi nhận.

Để thử gợi ý QA bằng Qwen, cài và mở [Ollama cho Windows](https://ollama.com/download/windows), rồi chạy `ollama pull qwen3-vl:4b-instruct`. Trong ảnh đang mở, chọn **Kiểm ảnh theo yêu cầu → QA**, nhập câu hỏi và bấm **Kiểm ảnh bằng Qwen local**.

## Đánh giá xếp hạng KIS

Chạy truy vấn KIS trong chế độ luyện như trên để log gắn mã task `local-practice`. Giữ server mở và chạy khối lệnh dưới từ `Final_Project/` để đối chiếu log của phiên với mã ảnh đúng.

```powershell
@'
task_id,image_id
local-practice,day1_Kitchen_08_353
'@ | Set-Content -LiteralPath .\artifacts\dap-an-kis-demo.csv -Encoding UTF8

$status = Invoke-RestMethod -Uri 'http://127.0.0.1:8008/api/status'
$castleLog = Join-Path '.\artifacts' $status.search_log
& .\.venv\Scripts\python.exe -m scripts.score_search_log --logs $castleLog --answers .\artifacts\dap-an-kis-demo.csv --out .\artifacts\bao-cao-demo --mode mock
```

`searches.csv` ghi hạng ảnh đúng cho từng truy vấn. `tasks.csv` tổng hợp hạng tốt nhất, lượt đầu thấy ảnh đúng và Hit@K theo task. Với ví dụ laptop QR, dòng `local-practice` có `best_rank=1` và `hit_at_5=1`. Để chấm lượt DRES thật, dùng danh sách ảnh đúng do giảng viên cung cấp, log tương ứng và `--mode real`.

## Thông tin xác thực

Khi kết nối DRES thật, nhập tài khoản được cấp trong giao diện. Dùng biến môi trường nếu bật tính năng cần khóa API. Giữ khóa, mật khẩu, token và tệp `.env` ngoài Git.

[Hướng dẫn vận hành và xử lý sự cố](Final_Project/README_VI.md)
