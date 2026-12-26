# Castle Local cho đồ án DS314

<a id="cai-tu-github"></a>

## Cài từ GitHub trên Windows

Cần 64-bit Python 3.11 hoặc 3.12 có lệnh `python`, Git và Git LFS. Chừa khoảng 20 GB trên ổ chứa project và có Internet trong lần cài đầu. Có thể chạy trên CPU. Lệnh `bootstrap.ps1` tạo `.venv` trong project, tải hai gói dữ liệu Git LFS và model SigLIP 2, chuẩn bị metadata và xây chỉ mục CLIP dự phòng. Trên máy kiểm tra, riêng bước xây chỉ mục dự phòng trên CPU, gồm tải model CLIP, mất khoảng 18 phút. Giữ PowerShell mở đến khi có dòng `Ready`. Chạy lại cùng lệnh nếu quá trình tải bị gián đoạn.

```powershell
$env:GIT_LFS_SKIP_SMUDGE = '1'
git clone --branch ph --single-branch https://github.com/nguyenanfms/castle5000-image-retrieval.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd castle5000-image-retrieval\Final_Project
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\bootstrap.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

Nếu `python` đang trỏ đến bản khác, truyền `-Python` kèm đường dẫn tới `python.exe` 3.11 hoặc 3.12 khi chạy `bootstrap.ps1`.

Mở `http://127.0.0.1:8008/`. Thử truy vấn `an open silver laptop held close to the camera in a kitchen with a bright QR code on a dark blue screen`. Kết quả kiểm tra đưa `08_353.jpg` lên đầu. Lượt tìm đầu tải bộ mã hóa vào bộ nhớ và có thể chậm hơn các lượt sau. Trang `/api/status` hiển thị `ready: true`, `default_search_mode: siglip2_hybrid` và tình trạng metadata. Dữ liệu công bố có bố cục phẳng, giữ nguyên tên và mã ảnh. Nếu đã có đầy đủ ảnh gốc trong các thư mục Batch, công cụ giữ lại bố cục đó.

Để dùng nút kiểm ảnh và gợi ý QA, cài Ollama, mở Ollama rồi chạy `ollama pull qwen3-vl:4b-instruct`. Tìm ảnh, xem ảnh lân cận và nhập đáp án bằng tay vẫn hoạt động khi chưa có Ollama. Chế độ luyện local dùng DRES mock và không cần tài khoản hoặc API key. DRES thật cần tài khoản của ban tổ chức.

[Mở Castle Local bản chính](http://127.0.0.1:8008/)

## Kiểm tra trước giờ thi

1. Trên máy đã chuẩn bị dữ liệu ở ổ D, mở **8008**. Nếu trang báo từ chối kết nối, chạy [lệnh khởi động](#khởi-động-local) rồi giữ PowerShell mở.
2. Chọn **SigLIP 2 + BM25** và tìm `an open silver laptop held close to the camera in a kitchen with a bright QR code on a dark blue screen`. Bản đã kiểm đưa `08_353.jpg` lên đầu. Dòng kết quả hiện **Đã lưu log**.
3. Mở ảnh đó, chọn **QA** trong **Kiểm ảnh theo yêu cầu** và hỏi **Màu nền trên màn hình laptop hiển thị mã QR là màu gì?** Qwen local trả **Xanh dương** trên bài kiểm. Làm lượt này trước giờ thi để nạp cả hai model.
4. Khi vào buổi thi, mở tab **8008** và theo [các bước làm KIS và QA](#khi-đề-được-chiếu-trên-màn-hình-lớp).

| Khâu | Cấu hình chính |
|---|---|
| Tìm ảnh KIS và QA | Mặc định **SigLIP 2 + BM25** local. Có **BM25 theo người** cho KIS và **CLIP + BM25** để đối chiếu. |
| Kiểm một ảnh đã chọn | **Qwen3-VL 4B qua Ollama**. |
| QA cần hai ảnh | Chọn ảnh A và B rồi dùng **Đối chiếu A/B**. |
| Nộp bài | Người thi xác nhận gửi ID ảnh KIS hoặc đáp án chữ QA. |
| Ghi kết quả tìm kiếm | Lưu truy vấn, mã task và thứ hạng vào `artifacts/search_logs/`. |

[Đối chứng và lý do chọn cấu hình chính](EXPERIMENTS_VI.md#chọn-cấu-hình-chính-sau-đối-chứng) · [Đối chứng PE-Core offline](EXPERIMENTS_VI.md#pe-core-offline-trên-castle5000) · [Kiến trúc, cài đặt và số liệu thực nghiệm](EXPERIMENTS_VI.md) · [Tiến độ](notes/PROGRESS.md)

## Khởi động local

Trên máy đã có chỉ mục, chạy các lệnh dưới rồi giữ cửa sổ PowerShell mở.

```powershell
cd D:\UIT\DS314\Final_Project
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

Lệnh mặc định mở **`http://127.0.0.1:8008/`**. Nếu bản chính đang chạy, mở lại địa chỉ này. Để mở phiên thử riêng, truyền một cổng trống bằng `-Port`. Giữ tab cùng cổng sau khi đăng nhập DRES vì mỗi tiến trình giữ phiên riêng. `/api/status` hiển thị `model`, `default_search_mode`, `frame_review.ollama` và `search_log` của bản đang chạy.

### SigLIP 2 trên ổ D

Bản local cuối dùng bundle metadata ".runtime/partner_metadata/reviewed-holding-20261201". Khi có bundle hiệu chỉnh, trỏ "image_metadata_dir" vào thư mục đó trong "config.json". Checkout GitHub giữ cấu hình cho bundle gốc "b317148" và cần dữ liệu, index và trọng số local để chạy.

Đường dẫn `siglip2_dir` trong `config.json` trỏ tới `.runtime/siglip2-eval`. Thư mục chứa `ids.json`, `index.faiss`, `siglip2-so400m-384-text.safetensors`, `gemma_tokenizer.model` và `text_parity.json`. `start.ps1` thêm thư mục này vào `PYTHONPATH` để dùng FAISS và SentencePiece đã chuẩn bị trên máy. Khi chỉ có backend mặc định, Castle Local vẫn mở được bằng CLIP và hiện lỗi cấu hình SigLIP 2 dưới bộ chọn phương pháp.

Text tower SigLIP 2 chạy trên **CPU**, đọc checkpoint bằng ánh xạ chỉ đọc trên ổ D. Trên 88 lượt thử, p50/p95 sau nạp là **1,10/1,48 giây**. Lần đầu đọc từ trạng thái nguội mất khoảng **44 giây**, gồm kiểm tra vector tham chiếu. Hãy tìm thử một câu trước giờ thi để nạp model. Khi cần quay về phương pháp cũ, chọn **CLIP + BM25** trong mục **Phương pháp tìm ảnh**. Lượt chuyển có thể mất thêm thời gian đọc checkpoint cho câu chưa có trong cache. [Đối chứng hai encoder](EXPERIMENTS_VI.md#replay-lưới-kis-qua-bốn-mức-gợi-ý)

### Ollama trên ổ D

Máy này đặt chương trình tại `D:\Ollama\App` và model tại `D:\OllamaModels`. Đường dẫn Ollama cũ trên C là junction sang D để giữ lệnh `ollama` và shortcut Windows hoạt động. `start.ps1` sẽ thử khởi động Ollama trên `127.0.0.1:11434` và nạp Qwen trong nền. Có thể dùng `.\scripts\warm_review.ps1` trước khi luyện nếu model đã rời GPU. Trong lúc nạp Qwen, **Tìm ảnh** vẫn dùng được. Máy này bật Flash Attention, dùng KV cache `q8_0` và giới hạn cache prompt ở 256 MiB.

Trên máy Windows khác, có thể chạy `OllamaSetup.exe /DIR="D:\Ollama\App"`. Đặt `OLLAMA_MODELS` trong biến môi trường tài khoản thành kho trên ổ D, mở lại Ollama, rồi chạy `ollama pull qwen3-vl:4b-instruct`. Dùng `ollama list` để kiểm model đã tải và `ollama ps` để kiểm mức dùng GPU sau lần đọc ảnh đầu. [Cài và đổi thư mục Ollama trên Windows](https://docs.ollama.com/windows)

<a id="thử-gemini-4-hydrogen-trên-cổng-8001"></a>
<a id="thử-gemini-trên-cổng-8001"></a>
<a id="khởi-động-với-khóa-gemini"></a>

### Bật Gemini theo yêu cầu khi cần

Mặc định chỉ có nút Qwen local. Để hiện thêm nút Gemini có phí, nhập khóa ẩn và khởi động như dưới. Mỗi lần bạn xác nhận nút Gemini, app gửi riêng ảnh đang mở với đề và thực hiện một request Hydrogen `LOW`.

```powershell
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'Gemini API key' -AsSecureString)).Password
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1 -Port 8007 -EnablePaidReview
```

<a id="2-cài-bằng-venv-ml-gpu-có-sẵn"></a>

### Cài thủ công với tài nguyên đã chuẩn bị

Trong bản clone nhánh `ph`, mở thư mục `Final_Project/`. `partner_repo_dir` trỏ tới thư mục cha chứa `backend/app`. Với bản đặt riêng, trỏ cấu hình này tới thư mục repo partner.

1. Đặt `data/Batch1`, `data/Batch2`, `data/Batch3` cạnh `config.json`, giữ tên và thư mục ảnh. Chép `evaluation/calibration_exclusions.txt` thành `data/exclude.txt` để dùng danh sách loại ảnh đã rà.
2. Chạy `.\scripts\setup.ps1` bằng venv `ml-gpu`, rồi chạy `.\scripts\build_index.ps1`. Chỉ mục đã xác minh có **4.971 ảnh**.
3. Đặt bộ asset SigLIP 2 đã xác minh vào `.runtime/siglip2-eval`, gồm năm file nêu ở phần trên và dependency FAISS, SentencePiece trong venv hoặc thư mục đó. Đặt thư mục metadata `image-metadata` từ bản SigLIP 2 của partner ở đường dẫn `image_metadata_dir`. Bản clone chứa mã chạy và cấu hình. Ảnh, metadata, chỉ mục, model và cache cần được chuẩn bị trên máy chạy.
4. Chuẩn bị Qwen theo mục Ollama trên ổ D. Sau khi mở 8008, kiểm `default_search_mode=siglip2_hybrid` ở `/api/status`, tìm thử một ảnh và kiểm ảnh bằng Qwen.

[Cài venv](EXPERIMENTS_VI.md#2-cài-bằng-venv-ml-gpu-có-sẵn) · [Tạo và kiểm tra chỉ mục](EXPERIMENTS_VI.md#3-tạo-chỉ-mục)

### Tìm ảnh theo từng người

Trên [bản chính 8008](http://127.0.0.1:8008/), chọn **SigLIP 2 + BM25 theo người** trong **Phương pháp tìm ảnh** khi đề KIS cần phân biệt ai mặc áo gì, đứng ở đâu hoặc làm gì. Cách này ghép chi tiết vào cùng một người rồi cộng điểm metadata vào điểm SigLIP 2. Lượt tìm được ghi với mode `siglip2_people`. Trên 19 ca mới đã rà, số ca từng có ảnh đúng trong top 24 tăng từ 5 lên 9.

Mặc định là **SigLIP 2 + BM25**. Khi tìm ảnh bằng chứng cho QA, chọn chế độ mặc định, mở ảnh phù hợp rồi dùng Qwen để gợi ý đáp án. Có thể chọn lưới 20, 24 hoặc 48 ảnh. [Đối chứng theo kế hoạch DS314](EXPERIMENTS_VI.md#đợt-thực-nghiệm-theo-kế-hoạch-ds314)

<a id="5-luyện-local-và-nộp-kis-qa-qua-dres"></a>
<a id="tự-nộp-kis-và-qa"></a>

## Khi đề được chiếu trên màn hình lớp

1. Mở Castle Local, chọn **DRES thật**, đăng nhập bằng tài khoản BTC cấp và chọn đúng buổi thi đang `ACTIVE`. Khi chuyển câu, bấm **Cập nhật task** và xem loại KIS hoặc QA.
2. Đọc phần đề đã chiếu. Nhập một cụm tiếng Anh ngắn vào **Tìm ảnh**, ưu tiên hành động, vật thể, màu và vị trí. Mỗi khi có gợi ý mới, giữ các chi tiết còn đúng, thêm chi tiết phân biệt rồi tìm lại. Lặp lại theo bốn hoặc năm mức thầy chiếu.
3. Với KIS cần phân biệt nhiều người theo áo, vị trí hoặc hành động, thử **SigLIP 2 + BM25 theo người**. Với QA, dùng **SigLIP 2 + BM25** để tìm ảnh bằng chứng. Mở ảnh lớn và xem frame lân cận. Khi cần, mở **Kiểm ảnh theo yêu cầu**, nhập đề hiện tại và bấm **Kiểm ảnh bằng Qwen local**.
4. Khi chốt, bấm nút nộp theo loại task, xác nhận và đọc **Lịch sử nộp trong phiên** trước khi thao tác tiếp.

### Xếp lại ứng viên bằng Qwen local

Mở [Castle Local 8008](http://127.0.0.1:8008/), tìm ảnh bằng mô tả cảnh, chọn **Số ảnh Qwen kiểm** rồi bấm **Xếp lại bằng Qwen**. Qwen tách mô tả thành các điều kiện và kiểm từng ảnh. Ảnh ít mâu thuẫn và khớp nhiều điều kiện được đưa lên trước. Nhãn `Qwen · 2/2` cho biết model đánh dấu hai điều kiện phù hợp. Mở ảnh lớn để đối chiếu bằng mắt trước khi chốt.

Chọn **8 ảnh** khi cần kiểm nhanh. Ba lượt trên máy này mất 18–19 giây. Chọn **32 ảnh** khi nghi ảnh đích ở sâu hơn và có khoảng một phút để rà. Với câu tiếng Anh đầy đủ của QA02, kiểm 32 ảnh đưa `17_1001.jpg` từ hạng 27 lên 8 trong 55,3 giây. Lưới vẫn dùng được trong lúc Qwen chạy. Log JSONL ghi thứ tự mới và liên kết với lượt tìm trước đó. Với QA, sau khi chọn ảnh, mở **Kiểm ảnh theo yêu cầu** và nhập câu hỏi để Qwen đề xuất đáp án riêng.

### Nộp KIS từ Castle Local

Chọn ảnh từ danh sách. So người, hành động, vật, màu và vị trí với các gợi ý. Kiểm tra **Mã nộp DRES**, bấm **Nộp ảnh lên DRES thật** rồi xác nhận. Mỗi bài KIS gửi mã một ảnh trong collection `castle5000`, ví dụ `08_269.jpg` có mã `day1_Kitchen_08_269`.

### Nộp QA từ Castle Local

Khi model đưa ra đáp án, xem câu trả lời và bằng chứng rồi bấm **Điền đáp án QA** nếu muốn dùng gợi ý. Bạn có thể nhập trực tiếp hoặc sửa đáp án trước khi bấm **Nộp đáp án lên DRES thật** và xác nhận. DRES nhận câu trả lời chữ qua trường `text`. Dùng ngôn ngữ của đề hoặc theo yêu cầu của BTC. [Payload và cách gửi bằng API](EXPERIMENTS_VI.md#phương-án-nộp-qa-qua-api)

Với câu hỏi so hai trạng thái, mở ảnh thứ nhất và bấm **Chọn làm ảnh A**. Tìm hoặc mở ảnh thứ hai, bấm **Chọn làm ảnh B**, rồi mở **Đối chiếu A/B**. Có thể ghi chú bằng chứng dưới mỗi ảnh, đóng cửa sổ, tìm tiếp rồi quay lại. Ghi chú nằm trong tab đang mở. Khi chuyển task, app tự dọn hai ảnh và ghi chú. Người thi tự đối chiếu và nhập đáp án QA. [Kết quả thử 24 câu QA](EXPERIMENTS_VI.md#đối-chứng-qa-một-ảnh-và-hai-ảnh)

### Đọc phản hồi nộp bài

| Phản hồi | Thao tác |
|---|---|
| `MOCK_ACCEPTED` | Chế độ luyện đã ghi nhận thao tác. |
| `CORRECT` / `WRONG` | DRES đã chấm bài. Bài sai có thể bị trừ điểm. |
| `202 INDETERMINATE` | DRES đã nhận đáp án QA và đang chờ trọng tài chấm. |
| `UNKNOWN` hoặc timeout khi nộp | Kiểm tra lịch sử và trạng thái DRES trước khi cân nhắc gửi lại. |
| `400 wrong state` hoặc task đã đổi | Kiểm tra buổi thi và task đang chạy, rồi bấm **Cập nhật task**. |

## Luyện local trước giờ thi

Chọn **Luyện local → Kết nối luyện local**, rồi chọn `local-practice` cho KIS hoặc `local-practice-qa` cho QA. Khi xác nhận nộp, app ghi kết quả mock trong phiên. [Bài KIS theo bốn mốc kèm ảnh đích](EXPERIMENTS_VI.md#một-bài-luyện-theo-bốn-mốc)

QA luyện nhanh có thể dùng **Các chụp đèn treo phía trên đảo bếp có màu gì?**. Tìm `pendant lamps above the kitchen island`, mở một ảnh thấy rõ đèn, chọn QA trong **Kiểm ảnh theo yêu cầu** và nhập câu hỏi. Xem bằng chứng, điền hoặc sửa đáp án, rồi bấm **Nộp thử QA**.

<a id="thử-checklist-kis"></a>

### Thử kiểm một ảnh KIS

Mở ảnh rồi nhập gợi ý chi tiết. Qwen trả chi tiết có vẻ khớp, có mâu thuẫn hoặc chưa đủ bằng chứng. Trong bộ thử, Qwen đánh dấu nhầm 22/78 ảnh âm, nên xem lại ảnh lớn hoặc khung lân cận trước khi nộp. Luồng nhiều lượt gọi cũ có thể mở riêng bằng `-EnableHintPipeline` khi tái lập benchmark. [Kết quả kiểm ảnh local](EXPERIMENTS_VI.md#kiểm-một-ảnh-qua-ollama)

### So SigLIP 2 và CLIP trên web

Chọn **SigLIP 2 + BM25** hoặc **CLIP + BM25** ở thanh bên và chạy lại cùng câu. Cả hai dùng cùng metadata partner, cùng bộ lọc Batch/giờ và cùng danh sách ẩn `test_card`. Dòng kết quả và log cho biết phương pháp thực sự đã chạy. **Tìm ảnh tương tự** dùng vector ảnh của encoder đang chọn. Có thể tìm bằng cụm tiếng Anh trước khi đăng nhập DRES. [Đối chứng SigLIP 2 và giữ ảnh qua các mốc](EXPERIMENTS_VI.md#replay-lưới-kis-qua-bốn-mức-gợi-ý) · [Thử metadata theo từng người](EXPERIMENTS_VI.md#metadata-theo-trường-và-theo-từng-người) · [Pilot vùng ảnh](EXPERIMENTS_VI.md#pilot-vùng-ảnh-của-partner)

## Ghi log và đối chiếu sau thi

**Trong lúc thi**, bấm **Cập nhật task** khi màn hình lớp chuyển câu rồi tìm theo từng gợi ý. Dòng kết quả hiện **Đã lưu log**. Nếu app báo log chưa gắn task, cập nhật task trước lượt tiếp theo. Thông báo **Chưa ghi được log** cho biết app vẫn trả ảnh và cần kiểm tra quyền ghi hoặc dung lượng ổ chứa `artifacts`.

Mỗi lần khởi động tạo một tên file riêng trong `artifacts/search_logs/`. Lượt tìm đầu tiên ghi file. Sao lưu mọi file JSONL của buổi thi, kể cả khi đổi cổng hoặc khởi động lại. Log giữ nguyên câu truy vấn, mã task đã cập nhật, Batch/giờ, phương pháp, thời điểm UTC và danh sách ảnh API trả về theo thứ tự hạng, kèm ID và điểm. Tìm theo ảnh cũng có log. Mở trang và duyệt trống không tạo lượt tìm. Log không lưu thông tin đăng nhập.

**Sau khi thầy cung cấp đáp án**, lưu `artifacts/dap-an-kis.csv` ở định dạng CSV UTF-8. Mỗi dòng ghi một ảnh đúng và một mã đối chiếu. Ưu tiên `task_id` lấy từ log và ID ảnh DRES. Ví dụ dưới dùng bài luyện.

```csv
task_id,image_id
local-practice,day1_Kitchen_08_353
```

Lặp lại `task_id` nếu thầy cho nhiều ảnh đúng. Có thể dùng cột `task_name` hoặc `task_ref` thay cho `task_id`. Nếu trùng mã task giữa hai buổi, thêm cột `evaluation`. Với lượt chưa gắn task, dùng `search_id` của lượt đó. Dùng `image_id` cho mã DRES hoặc tên file, ví dụ `08_353.jpg`.

Chạy từ thư mục dự án. Lệnh chọn các lượt có chế độ **DRES thật**. Khi luyện với đáp án ví dụ, dùng `--mode mock`.

```powershell
$castleLogs = (Get-ChildItem .\artifacts\search_logs\*.jsonl).FullName
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m scripts.score_search_log --logs $castleLogs --answers .\artifacts\dap-an-kis.csv --out .\artifacts\bao-cao-xep-hang --mode real
```

- **`searches.csv`** cho biết mỗi truy vấn trả bao nhiêu ảnh, mã ảnh đúng tìm thấy đầu tiên và hạng của ảnh đó. `miss` nghĩa là ảnh đúng nằm ngoài danh sách đã trả về. `unmapped` nghĩa là chưa có đáp án ghép với lượt đó. `error` ghi lượt tìm gặp lỗi.
- **`tasks.csv`** ghi hạng tốt nhất, lượt đầu tiên thấy ảnh đúng, thời gian tính từ lượt tìm đầu tiên đã ghi của task, và các cột Hit@K. Hit@K tính ảnh đúng xuất hiện ít nhất một lần qua các lượt của task. Ô trống nghĩa là log chưa đủ để xác định. Ví dụ, nếu chỉ tìm 60 ảnh và chưa thấy ảnh đúng, Hit@100 để trống.

Hạng phản ánh danh sách tìm mà hệ thống trả về. Ảnh ở trang kết quả có thể chưa được người thi cuộn tới. Kết quả nộp bài vẫn nằm trong `artifacts/submissions.jsonl`.

## Xử lý sự cố tại chỗ

- **`ERR_CONNECTION_REFUSED`**. Chạy [lệnh khởi động](#khởi-động-local), chờ Uvicorn in cổng 8008 rồi tải lại tab.
- **Ollama thiếu model**. Kiểm tra `ollama list` có `qwen3-vl:4b-instruct` và tiến trình Ollama đọc kho `D:\OllamaModels`. Khi đã thấy model, chạy `.\scripts\warm_review.ps1` để nạp. Bạn vẫn có thể tìm ảnh, mở bằng chứng và nhập đáp án QA bằng tay.
- **Gemini HTTP 401 hoặc 403**. Kiểm tra khóa và tùy chọn `-EnablePaidReview` nếu đang thử nút trả phí.
- **Hết ngân sách 20 giây**. Tiếp tục duyệt ảnh đang mở hoặc dùng **Tìm ảnh** với mô tả EN ở mốc mới.
- **`Task này đã có lượt nộp`**. Xem lịch sử phiên. Khi màn hình lớp chuyển task, bấm **Cập nhật task** rồi nhập đề mới.

[Nhật ký thực nghiệm, cách chạy benchmark và kết quả](EXPERIMENTS_VI.md) · [Mã nguồn nhánh ph](https://github.com/nguyenanfms/castle5000-image-retrieval/tree/ph/Final_Project)
