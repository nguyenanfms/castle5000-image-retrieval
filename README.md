# Tìm ảnh Castle5000

Ứng dụng tìm ảnh và hỏi đáp trên 5.000 ảnh Castle5000. SigLIP 2 lấy ảnh ứng viên, cộng thêm điểm khớp chữ với metadata từng ảnh (mô tả người, quần áo, đồ vật, trạng thái do Gemini viết sẵn một lần); chỉ mục vùng SigLIP 2 đối chiếu các đối tượng đã chọn và trả về khung trên ảnh gốc. Khi có khóa Gemini, hệ thống kiểm tra lại các ảnh đầu, chỉ ra bằng chứng cho từng yêu cầu, và trả lời câu hỏi về ảnh. Giao diện chạy tại `/search-v2/`.

Sơ đồ hoạt động: mở `docs/so-do-he-thong/index.html` (vẽ lại bằng `python docs/so-do-he-thong/ve_so_do.py`).

Nhánh `ph` có **Castle Local** trong `Final_Project/`, chạy ở `http://127.0.0.1:8006/`. Bản chính mặc định **SigLIP 2 + BM25**, có thêm **BM25 theo người** khi làm KIS và dùng **Qwen3-VL 4B qua Ollama** để kiểm ảnh hoặc gợi ý đáp án QA. Người thi xác nhận nộp KIS hoặc QA. Web có DRES mock để luyện và lưu thứ hạng từng lượt tìm. [Hướng dẫn dùng trong buổi thi](Final_Project/README_VI.md#kiểm-tra-trước-giờ-thi)

## 1. Chuẩn bị

- Cài [Python 3.13 bản 64-bit](https://www.python.org/downloads/), [Git](https://git-scm.com/install/) và [Git LFS](https://git-lfs.com/).
- Chừa khoảng 20 GB trên ổ đĩa cho dữ liệu, chỉ mục, mô hình và thư viện. Có thể chạy bằng CPU (RAM nên từ 16 GB).
- Cần Internet để clone, cài thư viện và tải mô hình SigLIP 2 (khoảng 4,3 GB, chỉ lần chạy đầu, lưu ở `.cache/huggingface`).

## 2. Clone dự án

Chỉ tải hai gói cần cho bản hiện tại (khoảng 2,1 GB) thay vì mọi tệp Git LFS (khoảng 4,5 GB, gồm cả bản cũ ViT-B/32).

**Windows (PowerShell)**

```powershell
git lfs install
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/nguyenanfms/castle5000-image-retrieval.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd castle5000-image-retrieval
git lfs pull --include="runtime/castle5000-media.zip,runtime/castle5000-siglip2.zip"
git lfs ls-files --size
```

**macOS hoặc Linux**

```sh
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/nguyenanfms/castle5000-image-retrieval.git
cd castle5000-image-retrieval
git lfs pull --include="runtime/castle5000-media.zip,runtime/castle5000-siglip2.zip"
git lfs ls-files --size
```

`git lfs ls-files --size` phải cho thấy `castle5000-media.zip` (khoảng 1,4 GB) và `castle5000-siglip2.zip` (khoảng 0,7 GB) là tệp thật (dấu `*`). Nhánh `main` chứa bản có SigLIP 2 và metadata. Muốn tải cả bản cũ thì chạy `git lfs pull` không kèm `--include`.

## 3. Cài và khởi động

Một lệnh: tự tạo `.venv`, cài thư viện (lần đầu), tạo `.env` từ mẫu nếu chưa có, giải nén dữ liệu rồi chạy.

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

**macOS hoặc Linux**

```sh
sh start.sh
```

Lần đầu mất khoảng 15–40 phút tùy mạng: cài thư viện (torch…), giải nén dữ liệu vào `runtime-data/`, tải SigLIP 2 (khoảng 4,3 GB) và Grounding DINO (khoảng 660 MB) vào `.cache/huggingface`. Các lần sau khoảng 1–2 phút. Giữ terminal mở và đợi dòng `Open http://127.0.0.1:8000/search-v2/`, rồi mở [trang tìm ảnh](http://127.0.0.1:8000/search-v2/), chọn **Demo** và đăng nhập **student** / **student**. Bấm Ctrl+C để dừng.

Tìm ảnh chạy ngay không cần khóa. Để có hỏi đáp (QA), Gemini phân tích câu và Gemini kiểm ảnh, mở `.env` và điền `QA_API_KEY` (cùng `SEARCH_PLAN_API_KEY`, có thể dùng chung khóa), rồi chạy lại lệnh trên. Khóa lấy miễn phí tại [Google AI Studio](https://aistudio.google.com/apikey).

Cài tay (nếu không dùng script): tạo `.venv` bằng Python 3.13, `pip install -r requirements.txt`, rồi chạy `python tools/start_local.py` bằng Python trong `.venv`.

Bạn có thể mở [trang trạng thái](http://127.0.0.1:8000/health) để kiểm tra web đã nạp đủ ảnh và chỉ mục vùng.

```json
{"status":"ok","images":5000,"region_ready":true}
```

## 4. Tìm ảnh lần đầu

1. Nhập mô tả ảnh bằng tiếng Việt hoặc tiếng Anh rồi bấm **Tìm kiếm**. Dải **Quá trình suy nghĩ** hiện 5 bước, mỗi bước có thời gian và một dòng kết quả: **Hiểu câu → Tìm → Lọc điều kiện → Gemini kiểm → Phóng to**.
2. Bấm vào bước **Hiểu câu** để xem cụm đối tượng và điều kiện Gemini tách ra. Bỏ chọn mục không cần rồi bấm **Tìm lại**.
3. Ảnh có nhãn **Khớp**, **Một phần** hoặc **Không khớp** là ảnh đã được Gemini kiểm. Ảnh khớp được xếp lên đầu, ảnh không khớp xuống cuối, ảnh chưa kiểm giữ thứ tự tìm kiếm. Muốn kiểm tiếp, bấm **Kiểm thêm 4 ảnh** trong bước Gemini kiểm.
4. Mở một ảnh để xem lý do, trạng thái từng yêu cầu và vùng bằng chứng. Dải **Khung lân cận cùng giờ** (hoặc phím ← →) giúp xác nhận đúng sự kiện trước khi nộp.
5. Không có Gemini thì chọn **Nhập điều kiện thủ công**. Ví dụ: nhập `A man in a striped sweater opens a refrigerator` vào **Mô tả toàn cảnh bằng tiếng Anh**, bấm **Thêm cụm** hai lần để nhập `man in a striped sweater` và `refrigerator`, rồi bấm **Áp dụng thay đổi** và **Tìm lại**.

Một sự kiện trên DRES thường gồm nhiều khung hình liên tiếp, và nộp một khung bất kỳ trong đó là được tính đúng. Với điều kiện "không có người", ảnh có vùng người trong chỉ mục vùng bị loại; các ảnh còn lại hiện **Chưa kiểm tra** vì chỉ mục vùng không đủ để khẳng định không có ai. Các điều kiện đếm khác hiện **Chưa kiểm tra** trừ khi bật `SEARCH_DETECTION_ENABLED`.

Mặc định chương trình dùng DRES demo tại cổng 8090. Khi thử nút gửi ảnh, dùng Run ID `00000000-0000-4000-8000-000000005000`. Phản hồi đến từ máy chủ demo.

## Cấu hình tùy chọn

**Gemini.** Chế độ tìm thủ công nhận mô tả tiếng Anh và điều kiện do bạn nhập. Để Gemini tự phân tích câu tiếng Việt hoặc tiếng Anh, tạo `.env` từ mẫu nếu chưa có.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Trên macOS hoặc Linux, dùng `test -f .env || cp .env.example .env`. Mở `.env`, điền `SEARCH_PLAN_API_KEY` bằng khóa của bạn rồi khởi động lại web. Có thể đặt `SEARCH_PLAN_MODEL` theo model mà khóa truy cập được. Nếu Gemini lỗi, dùng **Nhập điều kiện thủ công**.

**Gemini dự phòng.** Đặt thêm `QA_API_KEY_BACKUP` và tùy ý `QA_API_KEY_BACKUP1` … `QA_API_KEY_BACKUP9` (và `SEARCH_PLAN_API_KEY_BACKUP` nếu dùng khóa riêng cho phần tìm ảnh). Khi khóa đang dùng hết quota (429) hoặc quá tải (503), hệ thống lần lượt gọi lại bằng các khóa dự phòng với **cùng model**. Khóa hết quota được nghỉ 10 phút. Mỗi khóa nên thuộc một project khác nhau, vì các khóa cùng project dùng chung quota.

**Quota Gemini mỗi thao tác**

| Thao tác | Số lượt gọi |
|---|---|
| Một lần tìm ảnh | tối đa 4: phân tích câu, xếp ứng viên theo metadata (chỉ chữ), kiểm 4 ảnh đầu, phóng to bằng chứng |
| Tìm lại đúng câu cũ | 0, lấy từ bộ nhớ tạm |
| **Kiểm thêm 4 ảnh** | 1–2 |
| Một câu hỏi đáp | tùy câu; dừng sớm khi đã đủ bằng chứng |

Tắt công tắc **Gemini kiểm 4 ảnh đầu** dưới ô tìm để mỗi lần tìm chỉ tốn 1 lượt.

**QA.** Đặt `QA_ENABLED=true` trong `.env` và cấu hình nhà cung cấp theo các biến `QA_*` trong `.env.example`.

**Hỏi đáp.** Tab **Hỏi đáp** hiện các bước đang chạy, thời gian, số ảnh đã đọc, và có nút **Dừng**. Grounding DINO dò người và vật trên CPU bằng tối đa 8 luồng, chạy song song với Gemini. Câu đếm người hoặc vật khác nhau có thanh kéo **ngưỡng cosine t** (`QA_DISTINCT_SIMILARITY_THRESHOLD`; 0,86 cho SigLIP 2, 0,76 cho bản cũ ViT-B-32, hiệu chỉnh lại khi đổi mô hình bằng `tools/calibrate_distinct_threshold.py`): kéo đến đâu, câu trả lời và các nhóm được tính lại đến đó, không gọi thêm Gemini. Nếu Gemini lỗi giữa chừng, câu trả lời dựa trên các ảnh đã đọc và có ghi chú giới hạn. Câu đếm người khác nhau chọn ảnh có người *chưa gặp* (theo vector vùng người) thay vì các ảnh giống câu hỏi nhất. Để bỏ hẳn bước dò DINO lúc hỏi, tính sẵn khung người và vector crop vào `data/person-crops` (`PERSON_CROPS_DIR`) bằng `tools/build_person_crops.py`, hoặc trên GPU Kaggle bằng `tools/make_person_crops_notebook.py`.

**Nộp đáp án QA.** Trong tab **Hỏi đáp**, mở **Nộp đáp án QA**, nhập Run ID hoặc đường dẫn Viewer rồi bấm **Chọn**. Nhập đáp án ngắn gọn và bấm **Nộp đáp án**. Nút **Dùng làm đáp án** ở mỗi câu trả lời giúp đưa nội dung vào ô để chỉnh sửa trước khi nộp. Hệ thống kiểm tra task hiện tại là QA (tên loại task chứa “question”, “answer”, “QA” hoặc “Q&A”) và gửi một trường `text`. Đáp án QA do giáo viên **chấm tay**: nộp xong chỉ hiện **ĐÃ NỘP** kèm giờ nộp, không có kết quả đúng/sai. Danh sách đáp án đã nộp cho task hiện tại hiện ngay dưới ô nộp; nộp lại cùng đáp án hoặc nộp thêm sẽ có cảnh báo. Khi task đang chạy là QA, nút nộp ảnh bị tắt.

**Đáp án ngắn.** Mỗi câu trả lời QA có thêm đáp án ngắn để nộp (ví dụ `4 người`, `màu nâu`); nút **Dùng làm đáp án** điền đáp án ngắn này.

**Nộp ảnh (KIS).** Ảnh được nộp với tên `day1_Kitchen_<tên file không đuôi>` trong collection `castle5000`. DRES trả kết quả ngay: **ĐÚNG** (đã có điểm, không cần nộp thêm), **SAI** (bị trừ điểm, có thể nộp ảnh khác), **ĐANG CHỜ CHẤM**. Các lỗi 400/404/412 hiện kèm cách xử lý theo hướng dẫn DRES (chưa có task, sai tên ảnh, sai Run ID, đã nộp ảnh này rồi).

Để kiểm thử trên DRES demo, dùng Run ID `00000000-0000-4000-8000-000000005001` cho task QA. Đây là môi trường giả lập cục bộ. Để dùng DRES cuộc thi, chạy cấu hình DRES thật ở mục bên dưới và đăng nhập bằng tài khoản do ban tổ chức cấp.

Trong chế độ hỏi tự động, QA tách điều kiện chọn cảnh khỏi phép xử lý, sau đó kiểm tra từng điều kiện trên ảnh. Khi trả lời số đếm, bấm ảnh bằng chứng để xem các vùng được tính. Câu hỏi tổng số người áp dụng cho người nhìn thấy trong phạm vi ảnh. Nếu danh mục phát hiện có sẵn, QA rà danh mục để chọn ảnh đối chiếu và ghi rõ mức bao phủ. Kết quả tự động có thể báo số tối thiểu dựa trên một ảnh có nhiều người xuất hiện đồng thời.

Để trả tổng số người khác nhau trên một phạm vi đã kiểm duyệt, dùng `QA_PEOPLE_CATALOG_PATH` trỏ tới một tệp JSON cục bộ. Tệp cần có một mục cho **mọi ảnh trong phạm vi**, kể cả ảnh không có người. Dùng cùng mã ẩn danh cho cùng một người qua các ảnh, với tọa độ `[x1, y1, x2, y2]` trong khoảng 0 đến 1 trên ảnh gốc. Ví dụ định dạng:

```json
{
  "images": {
    "08_1002.jpg": [{"label": "P1", "box": [0.1, 0.2, 0.4, 0.9]}],
    "08_1010.jpg": []
  }
}
```

Danh mục này cần được rà thủ công trước khi sử dụng. Khởi động lại ứng dụng sau khi cập nhật tệp. Hai bản ghi trong ví dụ chỉ minh họa định dạng.

**DRES thật.** Đặt `DRES_BASE_URL`, `DRES_EVALUATION_ID` và `SESSION_SECRET` trong `.env`, rồi thêm `--real-dres` vào lệnh chạy. Dùng tài khoản DRES được cấp. Giữ khóa và cấu hình riêng trong `.env`.

**Tinh chỉnh**

| Biến trong `.env` | Mặc định | Ý nghĩa |
|---|---|---|
| `SEARCH_VERIFY_IMAGES` | 4 | Số ảnh đầu Gemini tự kiểm sau mỗi lần tìm |
| `SEARCH_DETECTION_ENABLED` | false | Chạy Grounding DINO cho điều kiện đếm khi tìm ảnh (chậm trên CPU) |
| `SEARCH_PLAN_TIMEOUT_S` | 20 | Thời gian chờ Gemini phân tích câu |
| `QA_CONCURRENCY` | 1 | Số câu hỏi đáp chạy cùng lúc; 2 phù hợp máy 8 nhân |
| `QA_AUTO_TIMEOUT_S` | 180 | Thời gian tối đa cho một câu hỏi đáp (tối đa 300) |
| `QA_EARLY_STOP` | true | Dừng đọc ảnh khi đã đủ bằng chứng |
| `QA_DISTINCT_SIMILARITY_THRESHOLD` | 0,86 (SigLIP 2) | Ngưỡng ghép cùng một người hoặc vật giữa các ảnh |
| `SEARCH_METADATA_WEIGHT` | 0,5 | Trọng số điểm khớp metadata cộng vào điểm SigLIP; 0 để tắt |
| `IMAGE_METADATA_DIR` | `data/image-metadata` | Thư mục metadata; thiếu thì tìm bằng SigLIP như cũ |
| `SEARCH_ONE_PER_EVENT` | true | Mỗi sự kiện (các khung cùng giờ cách nhau ≤ `SEARCH_EVENT_WINDOW_S` giây, mặc định 14) chỉ hiện khung tốt nhất; khung còn lại xem ở dải **Khung lân cận** |
| `SEARCH_METADATA_RERANK` | true | Trước khi Gemini nhìn 4 ảnh đầu, một lượt gọi chỉ bằng chữ xếp lại tối đa 50 ứng viên theo metadata |
| `QA_METADATA_RERANK` | true | Câu hỏi về một cảnh lấy 50 ứng viên, xếp lại theo metadata rồi mới đọc ảnh |
| `QA_USE_KIS_SEARCH` | true | QA tìm cảnh bằng chính bộ tìm ảnh (hiểu câu, tìm theo vùng có điều kiện và metadata, xếp lại bằng metadata) rồi mới đọc ảnh để đếm hoặc trả lời |
| `QA_KIS_VERIFY` | false | Chạy thêm bước Gemini kiểm ảnh và phóng to của tìm ảnh bên trong QA (chậm hơn, QA vốn tự đọc ảnh) |
| `QA_PEOPLE_ROSTER` | true | Câu "bao nhiêu người khác nhau tham gia": lấy khung đông người nhất làm mốc, so từng khung khác với mốc rồi gộp người mới; khung được chọn từ metadata toàn bộ ảnh |
| `QA_ROSTER_FRAMES` | 24 | Số khung dùng cho phép điểm danh trên (mỗi khung thêm một lượt gọi chạy song song) |
| `DETECTION_THREADS` | 0 | Số luồng CPU cho Grounding DINO; 0 là số nhân thật, tối đa 8 |

## Dữ liệu đi kèm

| Tệp trong `runtime/` | Nội dung |
|---|---|
| `castle5000-media.zip` | 5.000 ảnh gốc và 5.000 ảnh thu nhỏ có cùng tên với ảnh gốc |
| `castle5000-siglip2.zip` | Bản hiện tại: chỉ mục SigLIP 2 toàn ảnh, chỉ mục vùng SigLIP 2 và metadata từng ảnh |
| `castle5000-indexes.zip`, `open_clip_model.safetensors` | Bản cũ (CLIP ViT-B/32 + RegionCLIP), chỉ dùng khi thiếu `castle5000-siglip2.zip` |

Trình chạy tự chọn bản hiện tại khi có `castle5000-siglip2.zip` (dòng `Release: siglip2` trong terminal). Sau khi xây lại chỉ mục hoặc gộp metadata mới, chạy `python tools/package_release.py` để đóng gói lại. Bạn có thể chạy `tools/start_local.py --prepare` với Python để chỉ giải nén. Thư mục `runtime-data/` được tạo tự động.

`docker-compose.yml` dành cho môi trường đã có DRES và proxy HTTPS trên cùng mạng Docker. Giải nén bằng `--prepare` và đặt cấu hình DRES trước khi khởi động dịch vụ. Proxy chuyển tiếp đến cổng 5000 của container.

GitHub tính lượt tải các tệp trên vào hạn mức Git LFS của chủ repo. [Cách GitHub tính dung lượng Git LFS](https://docs.github.com/en/billing/concepts/product-billing/git-lfs)

## Khi gặp lỗi

- **Thiếu tệp Git LFS hoặc ZIP quá nhỏ**. Chạy `git lfs install` rồi lệnh `git lfs pull --include=...` ở mục 2 trong thư mục clone.
- **Cổng đang được dùng**. Thêm `--port 8005 --dres-port 8095` vào lệnh chạy rồi mở [trang ở cổng 8005](http://127.0.0.1:8005/search-v2/).
- **Chỉ mục chưa sẵn sàng**. Đọc thông báo trong terminal và kiểm tra [trạng thái nạp chỉ mục](http://127.0.0.1:8000/health). Cấu hình chạy này cần thấy `images: 5000` và `region_ready: true` trước khi tìm.
- **Gemini báo lỗi cấu hình**. Kiểm tra `SEARCH_PLAN_API_KEY` và `SEARCH_PLAN_MODEL` hoặc dùng phần chỉnh mô tả tiếng Anh.
- **Gemini 503 (quá tải) hoặc 429 (hết quota)**. 503 thường tự hết sau ít giây; bấm **Kiểm lại** hoặc hỏi lại. Với 429, thêm `QA_API_KEY_BACKUP` hoặc tắt công tắc kiểm tra bằng Gemini. Phần tìm ảnh bằng SigLIP 2 và metadata vẫn chạy khi Gemini lỗi.

Phần tích hợp DRES kế thừa từ [castle5000_contest](https://github.com/linh222/castle5000_contest). Mô hình tìm kiếm: [SigLIP 2 SO400M/16 384](https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-384) (bản cũ dùng [LAION OpenCLIP ViT-B/32](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K)). Metadata ảnh do Gemini 3.1 Flash-Lite viết.
