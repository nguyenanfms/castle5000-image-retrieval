# Tiến độ — 20/11/2026 (Asia/Saigon)

## Kế hoạch và tiêu chí hoàn thành

1. **Môi trường/dữ liệu — hoàn thành:** xác minh interpreter, GPU inference cơ bản, dependency; thống kê/đọc ảnh, trùng filename/imageID và metadata; doctor và unit tests thành công. Không đổi torch/driver hiện có.
2. **Baseline thật — hoàn thành:** CLIP CUDA thật, full build, matrix/mapping và rebuild cache toàn corpus đã pass.
3. **Ứng dụng — hoàn thành:** Chrome đã pass lại trên bản cuối, các luồng chính, mock và phục hồi; cả trường hợp app chưa có index.
4. **Đánh giá/bàn giao — hoàn thành:** đo dev/holdout trước/sau, giữ baseline, loại 17 bảng màu đã xem, xác minh index/UI cuối và latency cô lập; tài liệu/notes/lệnh mở lại đã cập nhật.

## Kiểm tra ban đầu

- Project root đúng: `D:\UIT\DS314\Final_Project`; code nằm ngang hàng data. Không có Git, AGENTS.md hay notes trước phiên này.
- Đã đọc yêu cầu đính kèm UTF-8, README_VI.md, VALIDATION.md, toàn bộ Python và scripts; đọc frontend/tests. VALIDATION cũ chỉ là kết quả workspace Linux, không phải máy này.
- PowerShell đếm đệ quy: Batch1 **1853**, Batch2 **1767**, Batch3 **1380**, tổng **5000 JPG**, không có subdirectory trong Batch. Chưa kết luận ảnh đều đọc được.
- `rg --files -g '*.csv' -g '*.json' -g '*.pdf' ...` trong DS314: không thấy metadata hoặc PDF hướng dẫn DRES; chỉ config của project và PDF bài lab. Mapping theo hướng dẫn người dùng, chưa đối chiếu collection thật.
- Interpreter thật: `D:\UIT\.venvs\ml-gpu\Scripts\python.exe`, Python **3.14.3**. Đường dẫn dự phòng không tồn tại.
- torch **2.14.1+cu130**, NumPy **2.5.4**, Pillow **13.0.0**, httpx **0.28.1**. Thiếu torchvision, torchaudio, OpenCLIP, FastAPI, uvicorn.
- `nvidia-smi`: RTX 3050 Laptop **6144 MiB**, driver 581.86. `torch.cuda.is_available()` True; tensor matmul CUDA thực sự thành công. Chưa chạy CLIP.
- `python -m pip check`: No broken requirements found. D còn khoảng 229 GiB trống; C khoảng 23 GiB. Giữ cache/model trên D.

## Phát hiện và điều chỉnh kế hoạch

- requirements hiện yêu cầu Pillow <13 trong khi môi trường có 13.0.0; cần kiểm tra tương thích và tránh hạ package dùng chung nếu không cần.
- Thiếu torchvision: cần xem resolver và phiên bản tương thích trước khi cài; không cho pip thay torch để đáp ứng OpenCLIP.

### Kiểm tra corpus và resolver

- Audit dùng `castle.catalog.scan` + Pillow `Image.load()` trên toàn bộ ảnh: **5000/5000 đọc được**, đều 1280×720; không trùng filename hoặc imageID, không có ID chưa nhận dạng. Báo cáo `artifacts/data_audit.json`; khoảng 89.85 giây.
- Có **12 file** khớp đúng hai SHA-256 bảng màu đã biết (nhiều bản sao với tên khác), không chỉ hai filename mẫu. Dự kiến index **4988** ảnh. Không mở rộng quy tắc loại ảnh.
- Pip dry-run có constraints hoàn tất, chỉ bổ sung package mới; không thay package đã có. Plan lưu `.runtime/dependency_plan.json`. Đang chạy setup bằng interpreter đã xác minh.
- Điều chỉnh `requirements.txt` cho phép Pillow 13 (`<14`) và constraints bảo vệ Pillow hiện có. Cần xác nhận bằng tests/build trên bản này.

### Giai đoạn 1 hoàn thành

- `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup.ps1`: thành công. torchvision 0.29.2, OpenCLIP 3.3.0, FastAPI 0.165.0, uvicorn 0.54.0; torch/torchvision/open_clip import OK, CUDA True. torch/NumPy/Pillow giữ nguyên bản trước cài.
- `python -m unittest discover -s tests -v`: **21/21 pass**, 1.844 giây; đây là test logic bằng fake encoder, không phải đo retrieval.
- `python -m pip check`: không có dependency lỗi. Snapshot `.runtime/environment_initial.txt`, `environment_before.txt`, `environment_after.txt`.
- Bổ sung `scripts/smoke_clip.py` kiểm tra ảnh/text thật, shape, finite/L2 và GPU memory trước build. Chuẩn bị Playwright trong `.runtime/browser-tools` riêng (không cài vào venv dùng chung), dùng Chrome sẵn có, không tải browser mới.

### Giai đoạn 2: CLIP thật đã qua kiểm tra nhỏ

- `python -u scripts/smoke_clip.py`: **pass CUDA thật**, 3 ảnh từ 3 Batch, output (3,512), text (512,), finite và L2 đúng. Tải/nạp lần đầu 153.172 giây, mã hóa 3 ảnh + 1 query 0.894 giây, peak allocated 596.2 MiB. Không diễn giải cosine thành chất lượng retrieval.
- Checkpoint lưu `.cache/open_clip` trên D. HuggingFace cảnh báo thiếu symlink trên Windows nhưng tải/cache/inference thành công; không cần quyền admin.
- Đang chạy `powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build_index.ps1`, batch 16, device auto → CUDA, log `artifacts/build.log`.
- Playwright 1.65.2 được cài riêng vào `.runtime/browser-tools`; sẽ chạy Chrome sẵn có. Script `scripts/smoke_browser.py` chặn request ngoài localhost và chỉ nộp MOCK_ACCEPTED.
- Chrome **158.0.8127.36** headless thực sự khởi chạy được. Thêm hai regression tests cho lỗi khởi tạo encoder và lỗi mã hóa: vẫn browse/image search được và query tiếp có thể thành công. **23/23 tests pass**, 1.381 giây.
- Đã trực tiếp xem ảnh mẫu của 13 giờ và 08_262/266/269; chuẩn bị `evaluation/dev.jsonl` (9 query), `holdout.jsonl` (3 query), nhãn nội bộ từng ảnh đã xem. Query chỉnh camera khớp 08_269; 08_266 thực tế chưa thể hiện thao tác chỉnh nên không dùng nhãn ví dụ trong README cũ.

### Giai đoạn 2 hoàn thành

- Build CUDA batch 16: **218.63 giây**, **4988×512 float32**, 5000 scanned − 12 known calibration = 4988 indexed, **0 errors**, không OOM. GPU memory quan sát khi build ~787 MiB (không phải peak profiler).
- Kiểm tra index: finite, L2 norm, 4988 key/ID duy nhất, mọi source còn tồn tại, mapping filename đúng, không ambiguous/excluded lọt vào index. Batch1 indexed 1841; Batch2 1767; Batch3 1380. Báo cáo `artifacts/index_validation.json`.
- Đối chiếu snapshot pip freeze trước/sau: **không package đã có nào đổi phiên bản**. Torch/driver giữ nguyên.

### Giai đoạn 3 và phát hiện mới

- `python -u scripts/smoke_browser.py`: **pass Chrome thật**. Text search CLIP thật, filters, thumb/full 1280px, neighbors, image-to-image, empty state, lỗi model/network có chủ đích và phục hồi, mock login/select/cancel/confirm/history/refresh/logout, mobile 390px không tràn ngang. Không pageerror, không request browser ngoài localhost; mock gateway không gọi DRES.
- Server `http://127.0.0.1:8000`, start bằng Python venv và `Start-Process -WindowStyle Hidden`; PID launcher trong `.runtime/server_pid.txt`, log server trong artifacts.
- Xem screenshot baseline phát hiện bảng màu chưa khớp hai hash. Contact sheet từ ảnh gốc `artifacts/calibration_review.jpg` xác nhận **17 file bổ sung**: 08_12/17/35/55/90/99/102/104/122/124/149/155/182/195/209/232/250. 08_262/266/269 và các ảnh bếp tiếp theo được giữ. Không loại dựa trên khoảng frame.
- Thêm 17 path cụ thể vào `data/exclude.txt`; bản sao có thể version-control ở `evaluation/calibration_exclusions.txt` vì data/ gitignored. Dự kiến cuối: 5000 − 12 hash − 17 manual = **4971**.
- Baseline 4988 ảnh đã lưu dev/holdout trước sửa. Dev 9 query: Hit@1/5/10 = 0, Hit@50 = 1/9, MRR@200 = 0.00652135; holdout 3 query Hit@K/MRR = 0. Nhãn thưa (đa số chỉ một frame), chưa thể coi mọi kết quả phía trên là sai; cần mở rộng nhãn sự kiện trước so model.
- Bổ sung tiến độ thumbnail/source mỗi 1000 ảnh và flush log vì bản cũ im lặng lâu khi redirect trên PowerShell; không đổi embedding/retrieval.
- Rebuild không đổi dữ liệu **4988 vector**, device `cache`, **140.23 giây**, không cần nạp CLIP/mã hóa lại, 0 lỗi. Sau đó mới bắt đầu build curated 4971 để tránh hai build ghi CURRENT cùng lúc.
- `python -m unittest discover -s tests -v` sau thay đổi: **23/23 pass**, 1.762 giây.
- Build curated hoàn tất: **4971×512**, 29 excluded (12 hash + 17 manual), 0 errors; **4971 cache reused, pending 0**, **44.13 giây**. Generation baseline được giữ nguyên trong artifacts/indexes.
- Phát hiện doctor cũ chỉ in lỗi rồi trả exit 0, setup vẫn báo thành công. Đã sửa CLI doctor trả exit 1 khi thiếu package/import/data hoặc mapping lỗi; PowerShell doctor/setup dừng theo mã lỗi. CPU fallback không bị coi là lỗi. Ba regression tests mới xác minh các trường hợp này: **26/26 tests pass**, 1.521 giây. Doctor thật sau sửa cũng pass, CUDA True, exclusions 29, IDs lỗi/trùng 0.
- Đã khởi động lại server của phiên này để nạp generation 4971; đặt `HF_HUB_OFFLINE=1` cho process server nhằm xác minh nạp model từ cache không cần HF khi search.

## Bàn giao — 17:24 ngày 20/11/2026, Asia/Saigon

- Server **đang chạy** `http://127.0.0.1:8000`, actual server PID **3272** (launcher 20484), CUDA, **4971 ảnh**, chưa đăng nhập DRES. Kiểm tra HTTP cuối ready=true, text search/thumbnail 200, không lỗi server. Lưu PID launcher `.runtime/server_pid.txt`; có thể xem listener bằng `Get-NetTCPConnection -LocalPort 8000 -State Listen`.
- Index cuối **4971×512**, 5000 nguồn, loại 29 bảng màu, 0 ảnh hỏng, 0 ID trùng/chưa biết. Batch1 1824 / Batch2 1767 / Batch3 1380. `artifacts/final_validation.json` đối chiếu scan, paths, exclusions, norm và các ảnh bếp 08_262/266/269 được giữ.
- Chrome final `python scripts\smoke_browser.py --expected-count 4971`: pass; gồm no-index app riêng, desktop/mobile, search thật và mock. Reports/screenshots `artifacts/browser/`. Lỗi model/network là injection có chủ đích; không trình bày như lỗi GPU thật.
- **26/26 unit tests pass**; `compileall -q castle scripts tests` pass; `pip check` sạch. Pip snapshot xác nhận không package ban đầu nào đổi phiên bản.
- Dev/holdout trước và sau curate **không đổi**: dev Hit@50 1/9, MRR@200 0.00652135; holdout 0/3. Không tuyên bố cải thiện retrieval từ dọn bảng màu. Nhãn thưa nên cần mở rộng relevance theo sự kiện. Warm HTTP k=200, 9 query không cache: p50 **32.164 ms**, p95 **58.2604 ms**; query cache p50 **10.262 ms**, không gồm cold load/rendering. Không có build/evaluate/browser đồng thời trong phép đo cuối.
- Đã cập nhật README_VI.md, VALIDATION.md, PROJECT_CONTEXT.md, DECISIONS.md, EXPERIMENTS.md; thêm AGENTS.md cho phiên sau.

### Giới hạn và ưu tiên tiếp theo

1. Chưa login/nộp DRES thật hoặc đối chiếu collection qua tài khoản BTC. Không tự động thực hiện; người dùng mở UI, chọn DRES thật và chủ động kiểm tra evaluation/task/imageID. Không lưu credentials vào notes.
2. Mở rộng nhãn từ 12 query thưa thành nhiều frame phù hợp theo sự kiện; xem top kết quả của các query thất bại, giữ tập kiểm tra riêng. Baseline hoạt động không chứng minh chất lượng đủ thi.
3. Không bảo đảm phát hiện mọi bảng màu khác; chỉ 29 file cụ thể đã xác định. Mọi bổ sung phải có bằng chứng ảnh thật.
4. Chưa thêm model, caption, reranker, fine-tune hoặc đổi GPU stack. Tiếp tục dùng baseline hiện có trước khi thử cải tiến retrieval.

### Mở lại và kiểm tra

Server đang chạy thì mở URL trực tiếp. Sau khi dừng hoặc reboot:

```powershell
cd D:\UIT\DS314\Final_Project
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

Không chạy thêm server cùng cổng khi server hiện tại còn hoạt động. Có thể dừng process của phiên này bằng `Stop-Process -Id 3272` sau khi xác nhận PID vẫn là listener của Castle; khi khởi động lại PID sẽ đổi.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\doctor.ps1
& D:\UIT\.venvs\ml-gpu\Scripts\python.exe -m unittest discover -s tests -v
& D:\UIT\.venvs\ml-gpu\Scripts\python.exe scripts\smoke_browser.py --expected-count 4971
```

Model/cache đã có trên D. Khi cần ép search chạy từ cache: `$env:HF_HUB_OFFLINE='1'` trước start; không dùng trước lần tải model đầu tiên trên máy khác. Thay dữ liệu/config/exclude thì build lại, rồi khởi động lại server để nạp generation mới.

- Kiểm tra lại khi hướng dẫn thử hệ thống ngày 20/11/2026. `/api/status` báo ready, 4971 ảnh, CUDA. `/api/search` với `a man in a gray sweater adjusting the head camera of a man in black`, lọc 08:00, `k=60` trả `08_269.jpg` ở hạng 3, mã `day1_Kitchen_08_269`.

## Đối chiếu repo bạn cùng nhóm — 20/11/2026

- Clone tại `D:\UIT\DS314\castle5000-image-retrieval`, nhánh `main`, commit `ca9f06d733a3540be7576d2b09df95b959c53daf`. `git status --short --branch` sạch. Mã nguồn có đủ. Đã phục hồi trọng số CLIP 605 MB từ cache local sau khi xác nhận cùng SHA-256 với con trỏ LFS `ac4f8c4b88...` và kiểm tra lại SHA-256 sau checkout. Hai ZIP LFS tổng ~3,2 GB tải rất chậm qua hai lượt thử nên dừng. `py -3.14 tools/start_local.py --prepare` xác nhận thiếu media ZIP, exit 1. Máy có Python 3.14 và 3.11, README của repo khuyến nghị 3.13. Chưa cài dependencies hoặc benchmark toàn app của repo bạn.
- Kiểm tra cú pháp 25 file Python và CLI `tools/start_local.py --help` thành công. Kiểm tra `tools.mock_dres` riêng bằng FastAPI TestClient trên máy, login demo và payload `day1_Kitchen_08_269` trả HTTP 200 / `CORRECT`. Demo trả `CORRECT` mặc định cho ID thông thường. Không dùng verdict demo làm nhãn retrieval.
- Hai bản dùng ViT-B/32 cùng checkpoint LAION. Bản bạn dùng FAISS `IndexFlatIP` để lấy ứng viên chính xác, RegionCLIP-RN50/ONNX CPU để so vùng trong top 100 mặc định và Grounding DINO detections đóng gói để kiểm tra một số điều kiện. Có overlay khung, so rank CLIP, điều kiện chỉnh tay, query planner Gemini tùy chọn và QA tắt mặc định. Điều kiện hành động được trả `unknown` trong code. Builder công khai chỉ build CLIP toàn ảnh từ thư mục phẳng. Launcher yêu cầu 5000 ID khớp manifest vùng. File `backend/app/search.py` chọn MPS/CPU cho text lúc serve, `tools/build_index.py` hỗ trợ CUDA.
- Final_Project dùng NumPy exact cosine, CUDA đã chạy thật, đọc đệ quy ba Batch, loại bảng màu có bằng chứng, cache theo ảnh, báo cáo lỗi và generation nguyên tử. Giao diện có lọc Batch/giờ, frame lân cận và image-to-image trước khi đăng nhập. DRES ưu tiên metadata nếu cấu hình, chặn mã trùng/chưa nhận dạng, xác nhận nộp, kiểm tra evaluation/task và ghi lịch sử; chưa đối chiếu live. Bản bạn có mock HTTP riêng, chọn/dán Run ID, và tạo ID bằng prefix + stem.
- Đề xuất đối chiếu filename/hash để xác định tập giao với 4971 ảnh hợp lệ của Final_Project, mở rộng nhãn nhiều frame theo sự kiện và so ba chế độ trên cùng query: Final_Project CLIP, repo bạn CLIP, repo bạn CLIP + vùng với cụm chi tiết chuẩn bị sẵn. Đo query có relevant trong top ứng viên, Hit@K/MRR, latency riêng cold/warm và thời gian người dùng chọn frame. Tập dev hiện chỉ có 1/9 query thấy ảnh đã gán nhãn trong top 100 của Final_Project. Đây là số liệu nhãn thưa của bản mình, không phải số của partner. Rerank cùng tập ứng viên không thể tìm ảnh nằm ngoài tập đó, nên cần kiểm tra recall trước khi chốt ngưỡng 100.
- Ưu tiên dùng Final_Project làm baseline vận hành. Bổ sung trước trải nghiệm chọn ảnh (phím trái/phải khi xem frame và ghim ứng viên để so sánh). Thử RegionCLIP/khung bằng chứng như chế độ tùy chọn nếu tăng chất lượng có đo. Chia việc: bạn cùng nhóm phụ trách vùng và điều kiện, bên mình phụ trách dữ liệu/ID, workflow nộp và đánh giá chung. Tạm hoãn Gemini/QA để tập trung luồng thi thử. Chưa merge hai codebase.

Để tải tiếp hai gói còn thiếu trong clone, chạy `git lfs pull --include="runtime/*.zip"` khi mạng phù hợp. Khi đã có runtime và venv riêng theo README, chạy `tools/start_local.py --port 8005 --dres-port 8095` để dùng mock và tránh trùng cổng 8000 của Final_Project.

- Làm rõ phạm vi QA. Thư mục DS314 chưa có rubric đồ án. README và [hướng dẫn sinh viên công khai](https://github.com/linh222/castle5000_contest/blob/main/docs/STUDENT_GUIDE.md) mô tả tìm ảnh và nộp mã ảnh qua DRES. Yêu cầu QA của đồ án và định dạng nộp QA vẫn cần xác nhận từ đề bài. Repo bạn cùng nhóm có `/api/qa`, hỗ trợ hỏi ảnh đã chọn. Hỏi trên cả bộ ảnh cần bật thêm `QA_RETRIEVAL_ENABLED`. Cả hai cần cấu hình nhà cung cấp model và chưa được chạy thật trên máy này. Luồng submit của repo đó hiện gửi `mediaItemName` cho bài tìm ảnh. Nếu QA bắt buộc, ưu tiên kiểm thử module chung trên ảnh đã chọn và kiểm tra câu trả lời có dẫn ảnh, rồi đánh giá retrieval QA nếu đề yêu cầu tìm bằng chứng trong cả bộ.

## So sánh kỹ thuật truy vấn — 20/11/2026

- Đọc mã cả hai pipeline, xác minh `/search-v2/` dùng shortlist rerank có điều kiện, API `legacy` có nhánh RRF khác. `IndexFlatIP` và NumPy dot-product trên vector L2 đều là tìm chính xác. Cùng đầu vào vector cho cùng thứ tự về mặt toán học, có thể lệch do tie hoặc sai số. Chất lượng tăng hay giảm do corpus, embedding, query và xếp hạng lại, không suy trực tiếp từ FAISS.
- Chạy CLIP CUDA offline trên 9 query dev và đủ 4971 ảnh. Số query có frame đã gán nhãn tại K=100/200/300/500/1000/2000 lần lượt 1/2/3/5/6/9. MRR@200 khớp trước. Xem trực tiếp montage cho thấy top 3 của query bếp vắng người phù hợp dù nhãn thiếu. Không sửa nhãn hoặc chạm holdout.
- Lưu report và ví dụ trong `artifacts/retrieval_shortlist_dev.json` và `artifacts/retrieval_shortlist_examples.jpg`. Chi tiết tại `notes/EXPERIMENTS.md`. Repo bạn vẫn thiếu hai ZIP LFS, chưa đo latency hoặc chất lượng của RegionCLIP. Baseline đang ready trên CUDA.

## Kiểm tra trước thi thử — 22/11/2026

- Server đã dừng lúc kiểm tra đầu phiên. Khởi động lại bằng `D:\UIT\.venvs\ml-gpu\Scripts\python.exe -m castle serve --port 8000` và để app chạy. `/api/status` ready, 4971 ảnh. Smoke qua HTTP xác nhận CLIP thật dùng CUDA, query chỉnh camera lọc 08:00 đưa `08_269.jpg` lên hạng 3 với `day1_Kitchen_08_269`. Thumbnail/ảnh lớn là JPEG, trả 9 frame lân cận và tìm ảnh tương tự dùng được.
- Luyện local pass login, chọn `local-practice`, chặn nộp khi chưa xác nhận, trả `MOCK_ACCEPTED` khi đã xác nhận, có lịch sử và đăng xuất được. DRES thật chưa được kiểm thử.
- QA chưa sẵn sàng trên laptop này. `Final_Project` chỉ có retrieval. Clone của bạn cùng nhóm có code QA nhưng vẫn thiếu hai ZIP LFS, chưa có venv hoặc `.env`. Ollama localhost trả danh sách model rỗng. Để thử QA thật, ưu tiên module trên máy bạn cùng nhóm nếu đã chạy, hỏi trên ảnh biết đáp án trước rồi thử hỏi không chọn ảnh nếu đề yêu cầu tìm bằng chứng toàn bộ corpus. Yêu cầu và định dạng nộp QA vẫn cần đối chiếu đề bài.

## Cập nhật hướng dẫn DRES KIS và QA — 22/11/2026

- Đọc PDF `DRES_HuongDan_Castle5000_QA.pdf` do người dùng cung cấp, đủ 9 trang. PDF xác nhận cả KIS và QA trong cuộc thi, cùng endpoint nộp bài. KIS gửi mã ảnh và collection, QA chỉ gửi `text`, thường nhận `202 INDETERMINATE` rồi chờ trọng tài. Cập nhật các thông tin trước đó còn bỏ ngỏ về loại task và payload QA.
- Cập nhật `README_VI.md` với cách luyện KIS, phân biệt task bằng Viewer hoặc `taskType`, cách nộp QA thủ công qua Postman, ví dụ hai JSON và bảng đọc phản hồi. Đồng bộ `PROJECT_CONTEXT.md`. Phạm vi là tài liệu, không triển khai sinh hoặc nộp QA trong app, không thử submit DRES thật.

## Tích hợp nộp QA — 22/11/2026

- Thêm **QA · Luyện nộp đáp án chữ** (`local-practice-qa`) và form **Đáp án QA**. Thành viên dùng tìm kiếm ảnh để lấy bằng chứng rồi tự nhập câu trả lời. Luồng nộp ảnh KIS vẫn dùng `local-practice` khi luyện.
- Thêm `/api/dres/submit-text` dùng chung kiểm tra evaluation `ACTIVE`, task hiện tại, xác nhận, chặn trùng và ghi lịch sử với KIS. Payload DRES QA chỉ có `text` đã trim. UI đọc loại task từ `/api/dres/task`, có nút **Cập nhật task** và kiểm tra lại trước khi nộp. Backend đối chiếu mã task lúc xác nhận và lúc gửi để chặn bài cũ. QA 202 hiển thị `INDETERMINATE`, mock hiển thị `MOCK_ACCEPTED`. Timeout giữ `UNKNOWN` và chặn gửi lại y hệt trong task hiện tại.
- `python -m unittest discover -s tests -v` pass **30/30**. TestClient kiểm tra QA mock dù chưa có index, bắt buộc xác nhận, trim, lịch sử, chặn trùng. `httpx.MockTransport` kiểm tra body QA, 202, sai loại, task đổi và timeout. Không gọi DRES thật.
- Khởi động lại server tại `http://127.0.0.1:8000` với `HF_HUB_OFFLINE=1`, PID 22792 lúc bàn giao. `python scripts/smoke_browser.py --expected-count 4971` pass với Chrome thật. Xác nhận CLIP dùng CUDA sau khi tìm, KIS mock và QA mock đều qua thao tác hủy/xác nhận, QA khóa nộp ảnh, lịch sử còn sau tải lại trang. Không page error hoặc request browser ngoài localhost. Báo cáo `artifacts/browser/report.json`.
- Cập nhật `README_VI.md` và `PROJECT_CONTEXT.md` theo luồng mới. Chưa kiểm thử với tài khoản/task DRES thật. QA trong bản này là nộp đáp án do thành viên nhập.

## Mở app trong buổi test — 23/11/2026

- Cổng 8000 ban đầu không có server. Mở lại Castle Local với `HF_HUB_OFFLINE=1`, PID 14596. Index 4.971 ảnh sẵn sàng. Lần tìm đầu vượt timeout 30 giây của phép kiểm tra khi model chưa nạp. Lần tiếp theo hoàn tất trên CUDA, query chỉnh camera lọc 08:00 vẫn đưa `08_269.jpg` vào top 3. Không gửi DRES thật trong kiểm tra này.
- Với mô tả người đàn ông rửa tay ở bồn rửa đảo bếp, thử ba cách diễn đạt qua `/api/search` local và xem ảnh toàn cảnh, crop, frame lân cận. Query `a man washing his hands at the sink in the kitchen island` lọc 09:00 đưa `09_2635.jpg` lên đầu. Đây là ứng viên cần người dùng kiểm tra vì các frame gần đó có rửa dụng cụ. Chưa có nhãn chính thức và không gửi bài.

## Báo cáo hiện trạng — 24/11/2026

- Tạo `notes/BAO_CAO_DU_AN.md` với cây thư mục local, luồng build và truy vấn ảnh, cấu trúc FastAPI và web, cách chạy bằng PowerShell, payload KIS và QA, kết quả kiểm chứng, so sánh hai codebase và phần phát triển tiếp theo.
- Kiểm kê lại 5.000 ảnh nguồn và nạp được ma trận index `4971 × 512` `float32`, chuẩn L2, 4.971 mã ảnh duy nhất. `doctor` thấy CUDA True, `pip check` sạch, **30/30 tests pass**. Bản clone vẫn ở `c1953e5` và thiếu hai ZIP Git LFS. Cổng 8000 không có server khi kiểm kê, lệnh mở lại nằm trong báo cáo.

## Khôi phục web local — 24/11/2026

- Cốc Cốc báo `ERR_CONNECTION_REFUSED` tại `127.0.0.1:8000`. Kiểm tra xác nhận cổng 8000 không có tiến trình lắng nghe. Khởi động Castle Local ở chế độ nền với `HF_HUB_OFFLINE=1`, Uvicorn PID 7832. Trang chủ và trạng thái index trả HTTP 200, 4.971 ảnh. Kiểm tra truy vấn thật qua CUDA trả HTTP 200, có `08_269.jpg` trong top 3 ở bộ lọc 08:00. Để server chạy cho người dùng. Sau khi server dừng hoặc máy khởi động lại, mở bằng `scripts/start.ps1` và giữ terminal mở.

## Kế hoạch thi với gợi ý tăng dần — 24/11/2026

- Lập [kế hoạch thực hiện đồ án](KE_HOACH_THUC_HIEN.md), liên kết từ báo cáo. Các pha có người phụ trách, phụ thuộc, ngưỡng thử local, lựa chọn khi trượt ngưỡng và điều kiện đưa vào bản thi. Mốc 30 giây và số mức 4–5 lấy từ thể thức người dùng quan sát. Ngày thi và quyền dùng dịch vụ ngoài máy chờ BTC xác nhận.
- Đối chiếu PDF Castle5000, mục 1, 3.3, 6.2, 8.4, với schema client DRES v2.0.5. `currentTask` có thông tin nhận diện và thời lượng, schema không có nội dung hint. Đề xuất paste VI trước, OCR vùng đang hiện sau, chỉ thêm adapter API lấy chữ khi có nguồn cho đội thi. Dịch local bằng VinAI và QA bằng Qwen2.5-VL hoặc Gemini là các phương án cần thử. Ollama local có 0 model, hai ZIP LFS của partner vẫn là con trỏ 135 byte.
- Kiểm tra lại bằng `scripts/doctor.ps1`, `python -m unittest discover -s tests -q` và `python scripts/smoke_browser.py --expected-count 4971` trong venv ml-gpu. Doctor đạt, CUDA hoạt động, web có index 4.971 ảnh, 30/30 test đạt. Chrome tìm ảnh thật và chạy KIS/QA mock, không có lỗi trang hoặc yêu cầu mạng ngoài localhost.
- Trên generation `5abe8458b4f54ed982c399f023fbf72c`, gọi `POST /api/search` bốn lần với bốn mức EN tự soạn, `k=200`, bỏ lọc giờ/Batch. Hạng của frame dev `day1_Kitchen_08_269` lần lượt ngoài top 200, 155, 15, 19. RRF trọng số đều, hằng số 60, gộp dần danh sách đã thấy ra vắng, 239, 66, 33. Câu đầu vào và cách tính được ghi trong kế hoạch để tái hiện. Đây là một sự kiện kiểm tra thiết kế, chưa đo OCR, chất lượng dịch hoặc khả năng giải đề thi.
- Bước triển khai kế tiếp là bộ đề KIS/QA phát lại theo đồng hồ local và bộ nhãn theo sự kiện. Sau đó tích hợp ô dán VI, hiển thị bản dịch EN và tìm lại toàn kho ở mỗi mức.

## Đối chiếu phương pháp với GitHub của nhóm — 24/11/2026

- `git rev-parse HEAD` cho bản clone `c1953e5`. `git ls-remote origin refs/heads/main` xác nhận GitHub ở `b317148`, đã thêm 23 commit. Đọc README, `backend/app/search.py`, `backend/app/metadata_search.py` và nhật ký QA/KIS qua `git show origin/main:<đường dẫn>`. Bản clone đang dùng và index Castle Local vẫn ở phiên bản đã kiểm tra.
- Cập nhật pha 3 trong [kế hoạch](KE_HOACH_THUC_HIEN.md) để thử SigLIP 2 có/không có điểm BM25 từ metadata trên cùng câu hỏi lũy tiến. Kết quả R@5 0,10 lên 0,41 là số do repo partner báo trên tập riêng. Lượt đối chiếu này chỉ đọc mã nguồn và tài liệu.

## Thiết kế tự nộp KIS và QA — 25/11/2026

- Đọc hai route nộp trong `castle/app.py` và luồng kiểm tra task trong `castle/dres.py`. Cả KIS và QA hiện yêu cầu `confirmed` từ giao diện. Gateway đã có kiểm tra task, loại bài và chặn gửi trùng đáp án.
- Cập nhật [kế hoạch](KE_HOACH_THUC_HIEN.md) với chế độ bật một lần cho evaluation, quyết định tự nộp riêng cho KIS và QA, kiểm tra phiên bản gợi ý/task, test mock và phép so với nút xác nhận. Bước này cập nhật thiết kế. Code tự chọn và tự gửi còn phải triển khai.

## Bản thử tự nộp trên Castle Local — 25/11/2026

- Thêm nút **Bật tự nộp** theo từng evaluation. Người dùng dán các gợi ý đã hiện và bấm **Xử lý gợi ý**. App tạo truy vấn EN, tìm trên index CLIP và cho VLM đối chiếu tối đa tám ảnh đánh số. KIS kiểm tra lại ở tập ảnh nhỏ khi cần, sau đó đối chiếu đề với mô tả độc lập của riêng frame. QA trả lời ngắn từ một ảnh đã tìm. Khi có quyết định, giao diện gọi gửi tự động. Bản nộp tay và lịch sử cùng dùng gateway.
- Backend giữ quyết định một lần trong phiên, kiểm tra task và trạng thái tự nộp trước khi gửi. Đã kiểm tra chống gửi lại, nộp tay đồng thời, gợi ý mới, task đổi, tắt chế độ, QA chờ chấm và timeout bằng TestClient và HTTP giả lập. **35/35 test đạt**, `compileall` đạt, `pip check` sạch. Chrome smoke tìm kiếm thật, gửi KIS/QA bằng nút và bật/tắt tự nộp đạt.
- Cài `qwen3-vl:2b` qua Ollama trên ổ D. Tag này dùng renderer thinking. Dùng assistant prefill để nhận JSON trực tiếp và nâng ngữ cảnh lên 12.288 vì một lượt tám ảnh thực tế vượt 4.096 token. Gemini là tùy chọn cấu hình. Lượt thử xác thực khóa Gemini có sẵn trả 401 nên kiểm chứng thực tế dùng Ollama.
- Chrome với CLIP CUDA, Ollama và ảnh thật tự gửi QA **trắng** cho câu về chụp đèn trên đảo bếp, ảnh bằng chứng `15_1459.jpg` và verdict `MOCK_ACCEPTED`. Lần chạy cuối mất 9,49 giây.
- KIS đã qua kiểm thử chọn và gửi tự động với phản hồi model giả lập. Trên ảnh thật, bản đầu đã chọn nhầm ảnh cho câu về người đưa tay về camera và nhầm động tác cầm thớt. Bản hiện tại giữ kết quả ở trạng thái thiếu bằng chứng với các ca kiểm tra đó. Lần phát lại Chrome cuối dừng ở cả ba câu KIS tự soạn, từ 15 đến 27 giây mỗi câu. Chưa có đủ bằng chứng về độ chính xác tự nộp KIS qua VLM trên kho thật. Các case mock được tính là kiểm thử đường gửi, không dùng để đánh giá retrieval.
- Mở app bản mới tại `http://127.0.0.1:8000`, dùng index hiện có 4.971 ảnh. Mọi lượt gửi trong phiên phát triển dùng mock hoặc HTTP giả lập. [Cách thử](../README_VI.md#tự-nộp-kis-và-qa) và [kế hoạch](KE_HOACH_THUC_HIEN.md#tự-nộp-kis-và-qa) đã cập nhật.

## Chọn hướng tích hợp hai bản — 25/11/2026

- `git ls-remote origin refs/heads/main` xác nhận partner vẫn ở `b317148`. Đối chiếu README, nhật ký và `tools/package_release.py` tại commit này. Gói SigLIP 2 chứa `image-metadata/metadata.jsonl` cùng các manifest. Bản clone local vẫn ở `c1953e5`, hai ZIP đang có chỉ là con trỏ LFS. Chưa có kết quả chạy đối chứng của bản mới trên laptop.
- Đề xuất dùng Castle Local làm nền và thử thêm metadata + BM25 của partner trên cùng 4.971 ID, giữ CLIP làm mốc. Đo ảnh đúng trong top 5/20 ở từng gợi ý và thời gian tới kết quả. Kiểm tra `/api/status` cho thấy app đang sẵn sàng, CUDA, 4.971 ảnh và Ollama. Model tự nộp KIS mới kiểm chứng đường gửi bằng giả lập. KIS khi làm bài thật ưu tiên người chọn ảnh đến khi có số đo đủ tin cậy. QA local đã gửi mock từ ảnh thật một câu. So QA nhiều frame của partner trên cùng bộ câu và theo thời gian trước khi chọn làm mặc định.

## Đề luyện local cho KIS và QA — 25/11/2026

- Xác nhận cổng 8000 sẵn sàng, CUDA, 4.971 ảnh và Ollama có `qwen3-vl:2b`. Qua `POST /api/search`, tìm KIS chỉnh camera với bốn mức EN trong top 60. Ảnh mục tiêu `08_269.jpg` lần lượt nằm ngoài top 60, ngoài top 60, hạng 15 và hạng 3. Mức cuối dùng lọc 08:00. Mở ảnh trả HTTP 200 và gửi đúng mã `day1_Kitchen_08_269` trong mock, nhận `MOCK_ACCEPTED`.
- QA tự nộp với câu “Các chụp đèn treo phía trên đảo bếp có màu gì?” qua `/api/dres/auto/prepare` và `/api/dres/auto/commit`. Trả lời **trắng**, ảnh bằng chứng `day1_Kitchen_15_1459`, `MOCK_ACCEPTED`, 15,27 giây. Hai bài dùng evaluation luyện local và đề mô phỏng.

## Tách chất lượng tìm ảnh và kiểm chứng KIS — 25/11/2026

- Kiểm tra ảnh gốc và thấy cả `08_269` lẫn `08_272` đều khớp câu chỉnh camera trước đó. Tạo đề tìm đúng một frame với ground truth `day1_Kitchen_20_3449` chọn trước khi viết bốn mức. Xem trực tiếp 42 ảnh khác nhau trong hợp frame lân cận, ảnh gần nhất theo embedding và top 20 của gợi ý cuối. Chỉ frame đích thỏa trọn bố cục trong nhóm đã xem. Ghi VI/EN và ảnh đối chiếu trong [evaluation/README.md](../evaluation/README.md#đề-kis-tìm-đúng-một-frame).
- Gọi `POST /api/search` với `k=200`, toàn kho 4.971 ảnh. Bốn mức hạng ngoài top 200, 88, 1, 1. Tái lập đúng thông báo trong ảnh người dùng với gợi ý “a man in a gray sweater next to a man in black in a kitchen”. Ở mức cuối của đề mới, `/api/dres/auto/prepare` vẫn trả ảnh đích hạng 1 nhưng `preview=null` sau 13,24 giây. Lượt này dùng mock để kiểm chứng, không có lần gửi.
- Đối chiếu GitHub partner `b317148`. Ưu tiên giữ gợi ý gốc và kiểm chứng từng chi tiết của top ứng viên trong Castle Local. Thử BM25 metadata hoặc tầng thị giác của partner trên cùng nhãn để đo riêng ảnh đích có được tìm thấy và được chọn để nộp hay không.

## Đề KIS laptop có mã QR — 25/11/2026

- Chọn ảnh gốc `Batch1/08_353.jpg` làm ground truth trước khi viết mô tả. Xem 24 ảnh khác nhau trong nhóm lân cận và ảnh gần nhất theo embedding, cùng top 20 của bản mô tả chi tiết ban đầu. `08_358.jpg` và `13_341.jpg` có laptop với bố cục khác. [Bốn mức truy vấn](../evaluation/README.md#đề-kis-laptop-có-mã-qr)
- Gọi `POST /api/search` trên cả 4.971 ảnh với `k=200`. Ảnh đích lần lượt ngoài top 200, hạng 30, hạng 1 và hạng 1. Câu VI cuối qua `/api/dres/auto/prepare` cũng đưa ảnh đích lên hạng 1 và trả `preview=null` sau 12,52 giây. LLM viết lại “áo ca rô đỏ” thành “red robe”. Lượt thử dùng phiên mock, dừng sau bước chuẩn bị.

## Kiểm tra lại quyết định tự nộp ảnh laptop — 25/11/2026

- Tái lập câu EN đang hiện trên ảnh giao diện qua `AutoAnswer.search_query`, `POST /api/search` và `AutoAnswer.verify`. `08_353.jpg` đứng đầu (0,371), ảnh thứ hai 0,270. Qwen chọn đúng ảnh 1 khi xem tám ứng viên. Ở bước mô tả độc lập một ảnh, model ghi nhận laptop bạc và mã QR xanh nhưng bỏ vị trí sát ống kính và nền xanh đậm của màn hình. Kết quả so khớp là `matches=false`, do đó quyết định tự nộp rỗng. Lượt này chỉ đọc kết quả model.

## Kiểm tra tùy chọn Gemini — 25/11/2026

- `GET http://127.0.0.1:8000/api/status` xác nhận app đang dùng `ollama`. Kiểm tra danh mục model Gemini qua `GET /v1beta/models/{model}` với header API key từ môi trường. Cả `gemini-2.5-flash-lite` và `gemini-3.5-flash-lite` trả HTTP 401. Lượt kiểm tra chỉ gọi metadata model. Castle Local đã đọc được `CASTLE_AUTO_PROVIDER` và `CASTLE_GEMINI_MODEL` ở lúc mở server, hỗ trợ chạy thêm bản thử bằng `scripts/start.ps1 -Port 8001` sau khi có khóa xác thực được.

## Cập nhật clone, trích metadata và luồng nhập từ TV — 25/11/2026

- Fast-forward `D:\UIT\DS314\castle5000-image-retrieval` từ `c1953e5` lên `b317148`, sạch và bằng `origin/main`. Nhánh từ xa `improve-qa-and-search-verification` đã có trong lịch sử main. Giữ các gói lớn ở dạng LFS.
- Đọc từng khoảng byte của ZIP SigLIP 2 ghim theo commit. Trích và kiểm tra CRC ba tệp metadata với khoảng 657 KB tải xuống từ ZIP 729 MB. Lưu tại `.runtime/partner_metadata/b317148`. Có 5.000 dòng hợp lệ, 5.000 tên JPG trùng dữ liệu gốc và 4.971/4.971 ảnh trong chỉ mục có metadata. Metadata `08_353` nhắc laptop có QR ở tiền cảnh và người áo ca rô cạnh bếp. `08_358` và `13_341` cũng có laptop và QR.
- Chạy `MetadataStore` và `MetadataMatcher.bonus` từ clone, ghép theo `filename`, cộng điểm BM25 vào cosine CLIP với trọng số partner `0,5`. Lượt laptop ở mức 30 giây lên hạng 1 từ 30. Lượt sát camera lên hạng 4 từ 88. Cảnh chỉnh camera có hai frame hợp lệ, hạng tốt nhất từ 15 lên 2. Tổng hit top 5 từ 4/9 lên 7/9. Đây là 9 lượt gợi ý từ ba ca nội bộ trên CUDA. Bản web hiện tại chưa nạp metadata. [Báo cáo thử nghiệm](../artifacts/partner_metadata_probe_b317148.json)
- Trường `frame_type` còn đánh dấu 21 `test_card` trong 4.971 ảnh chỉ mục. Xem contact sheet và xác nhận cả 21 là bảng màu. Khởi động lại web cổng 8000 sau khi thấy cổng trống. Truy vấn “a silver laptop with a QR code held close to the camera” trả `08_353` hạng 1, hai bảng màu `20_3453` và `20_3584` hạng 2 và 3. Đây là các ứng viên có thể lọc ở tầng tìm kiếm. [Ảnh kiểm chứng](../artifacts/partner_metadata_test_cards.jpg)
- Theo thông tin đề chỉ chiếu trên TV, sửa [kế hoạch](KE_HOACH_THUC_HIEN.md) sang đọc và nhập từng gợi ý VI, giữ câu hỏi QA đầy đủ và đo thời gian từ TV đến lưới. LLM dịch/tách chi tiết và kiểm tra ảnh ứng viên hoặc trả lời QA. CLIP + BM25 tìm local, mã gửi qua gateway DRES. Ưu tiên thử Gemini 3.5 Flash-Lite với shortlist khi có khóa hợp lệ và được phép gửi dữ liệu. Kiểm tra hiện tại với khóa trong môi trường vẫn trả 401. OpenAI GPT-5.4 mini là đối chứng cần adapter.

## Tích hợp metadata vào web Castle Local — 25/11/2026

- Giữ app Castle Local làm giao diện và gateway. Thêm `castle/partner_metadata.py` để tải trực tiếp `MetadataStore` và `MetadataMatcher` từ clone `b317148` theo cấu hình. Đọc metadata theo tên file. Lượt khởi tạo thực nạp 4.971/4.971 bản ghi trong khoảng 3,5 giây. Nếu repo hoặc metadata thiếu, tìm ảnh rơi về CLIP và web báo trạng thái.
- Web có **Phương pháp tìm ảnh** với **CLIP** và **CLIP + BM25**. Dùng lựa chọn đó cho tìm văn bản và lấy ứng viên ở bước **Xử lý gợi ý**. API thiếu tham số `mode` dùng CLIP, giúp chạy lại đối chứng cũ. Với thử nghiệm A/B, hai mode dùng cùng index 4.971 ảnh và hệ số metadata 0,5.
- `python -m unittest discover -s tests -q` qua 37/37 test. `compileall -q castle tests` đạt. Chrome đổi CLIP + BM25 → CLIP → CLIP + BM25 trên truy vấn laptop và nhận hạng ảnh đích 1 → 30 → 1. Mã `day1_Kitchen_08_353` gửi mock trả `MOCK_ACCEPTED`. Smoke Chrome tổng thể đạt ở cổng 8000, gồm lọc Batch/giờ, ảnh tương tự, KIS/QA mock và giao diện mobile.
- Thử `/api/dres/auto/prepare` với `mode=hybrid` và phiên mock. Lượt đầu trả 503. Lượt chạy lại trả HTTP 200, dùng hybrid, `08_353.jpg` hạng 1. Qwen trả `preview=null` sau 37,51 giây nên không có bài trong lịch sử. Unit test cũng xác nhận ảnh dùng làm bằng chứng lấy từ kết quả hybrid khi model giả lập chọn ảnh.
- Mở bản tích hợp ở `http://127.0.0.1:8000`. [Hướng dẫn thử trên web](../README_VI.md#so-clip-và-clip--bm25-trên-web) và [phương án ghép hai bản](KE_HOACH_THUC_HIEN.md#phương-pháp-tham-khảo-từ-github-của-nhóm) đã cập nhật.

## Chuẩn bị thử Gemini 4 Hydrogen — 27/11/2026

- Xác minh tài liệu Google cho ID `gemini-4-hydrogen`, ảnh đầu vào, JSON có schema và REST `generateContent`. Adapter chọn `thinkingLevel=LOW` riêng cho Hydrogen, bỏ `temperature` và giới hạn 512 token để tránh cắt phần trả lời do token suy luận được tính vào cùng ngân sách. Các giai đoạn gọi model là chuẩn hóa truy vấn trước tìm kiếm và đọc ảnh ứng viên sau tìm kiếm.
- Chạy `python -m unittest discover -s tests -q` đạt 38/38, gồm HTTP giả lập cho request văn bản và ảnh qua adapter Hydrogen. `python -m compileall -q castle tests` đạt. Kiểm tra danh mục Gemini và metadata model Hydrogen bằng khóa đang có đều trả 401. Suy luận thật chờ khóa xác thực được.
- Mở lại bản local cổng 8000. `/api/status` báo sẵn sàng, Ollama và metadata 4.971 ảnh. Thêm [hướng dẫn chạy Hydrogen riêng ở cổng 8001](../README_VI.md#thử-gemini-4-hydrogen-trên-cổng-8001).

## Hydrogen High và kiểm tra kết nối web local — 27/11/2026

- Đổi request `gemini-4-hydrogen` sang `thinkingLevel=HIGH`, cập nhật hướng dẫn và assertion của test HTTP giả lập. `python -m unittest discover -s tests -q` đạt 38/38, `compileall -q castle tests` đạt. `GET /v1beta/models/gemini-4-hydrogen` với khóa hiện có trả 401. Cổng 8001 chưa có tiến trình lắng nghe.
- Kiểm tra ảnh báo `ERR_CONNECTION_REFUSED`. Tại thời điểm kiểm tra, Uvicorn PID 23160 đã lắng nghe `127.0.0.1:8000` và log startup hoàn tất. Chrome mới mở trang trả HTTP 200, tải lưới ảnh và tìm laptop bằng CLIP + BM25 trả HTTP 200 trên CUDA. `08_353.jpg` đứng đầu, metadata 4.971 ảnh, không có lỗi JavaScript. Không tái lập lỗi kết nối ở thời điểm kiểm tra.

## Xác minh server Gemini do người dùng mở — 27/11/2026

- `GET /` và `GET /api/status` ở cổng 8001 đều trả 200. API báo sẵn sàng, provider `gemini`, 4.971 ảnh chỉ mục và 4.971 metadata. Cổng 8000 cũng trả 200 với Ollama.
- PID 23248 khởi động trước mốc cập nhật cuối của `castle/auto_answer.py`. Để chắc chắn tiến trình dùng `thinkingLevel=HIGH`, chạy lại lệnh start trong chính cửa sổ PowerShell đã khai báo biến môi trường. Ở bước này chỉ kiểm tra startup và trạng thái provider. Khóa trong server 8001 sẽ được kiểm tra khi người dùng gửi truy vấn Gemini.

## Thử QA tiếng Anh trên Gemini — 27/11/2026

- Dùng phiên mock mới ở cổng 8001, provider Gemini, metadata 4.971 ảnh, hỏi “What color are the pendant lights above the kitchen island?” qua `/api/dres/auto/prepare` với `mode=hybrid`. Lượt đầu báo upstream 503 sau 6,97 giây. Lượt thử lại trả lỗi model không phản hồi sau 151,98 giây tính từ đầu yêu cầu. Cổng 8001 báo CUDA sau lượt thứ hai. Hai lượt không có đáp án để commit.
- Đối chứng qua `POST /api/search` ở cổng 8000 với “pendant lights above the kitchen island” và hybrid. Ảnh đầu là `Batch2/16_622.jpg`, 51 ms theo phản hồi server. Xem ảnh xác nhận chụp đèn trắng. Dùng `white` làm đáp án mẫu tiếng Anh cho ca này.

## Chuẩn bị bàn giao qua nhánh `ph` · 28/11/2026

- Baseline local qua 38/38 unit test. Nhánh `ph` được tạo từ `origin/main` tại `b317148` trong worktree `D:\UIT\DS314\castle5000-ph`. Đặt Castle Local dưới `Final_Project/` và dùng mã BM25 từ thư mục cha của cùng checkout. Cấu hình trên nhánh đọc metadata từ `runtime-data/image-metadata`.
- Bản ở worktree qua 38/38 unit test và `compileall -q castle tests scripts`. Lượt kiểm tra API ban đầu thiếu cache OpenCLIP trong worktree. Chạy lại với cache, index và ảnh sẵn có ở bản local, đồng thời vẫn dùng phần tải BM25 và đường dẫn metadata của nhánh mới. Web trả HTTP 200, nạp 4.971 metadata, tìm trên CUDA và đưa `08_353.jpg` lên hạng 30 với CLIP, hạng 1 với CLIP + BM25. Các bài nộp trong unit test dùng mock hoặc HTTP giả lập.
- Commit bàn giao gồm source, cấu hình, hướng dẫn, test và nhãn đánh giá đã dùng để tái hiện. Ảnh, cache, index, metadata runtime, nhật ký nộp và thông tin xác thực được giữ ngoài commit.
- Đã push [nhánh `ph`](https://github.com/nguyenanfms/castle5000-image-retrieval/tree/ph). `git ls-remote --heads origin refs/heads/main refs/heads/ph` xác nhận đầu nhánh `ph` khớp commit local `10f6535e1f3fbdf413235954d5be6eed556288ca` và `main` vẫn ở `b317148d59fc27790f76c072b8e154554e0e6f0b`. Worktree `ph` sạch và theo dõi `origin/ph`.

## Báo cáo tổng quan đề bài và hệ thống · 28/11/2026

- Đọc đủ 9 trang hướng dẫn DRES và đối chiếu mã app bản local với `ph` tại `10f6535`. Viết [tổng quan Castle5000](TONG_QUAN_DS314_CASTLE5000.md) gồm đề KIS/QA, gợi ý theo thời gian, luồng xử lý, công nghệ, dữ liệu, BM25, VLM, API DRES, cây thư mục, vận hành và kết quả thử nghiệm.
- Chạy `python -m unittest discover -s tests -q` đạt 38/38. FastAPI TestClient nạp index và metadata đủ 4.971 ảnh, tải JPEG và tìm thật trên CUDA. `08_353.jpg` hạng 30 bằng CLIP, hạng 1 bằng CLIP + BM25. Tại lúc kiểm tra cổng 8000 và 8001 không phục vụ, phép thử dùng app trong tiến trình.
- Xác minh 36 liên kết file nội bộ, hai ví dụ JSON nộp bài và bốn hàng truy vấn KIS trùng số đo trong artifact. Bổ sung tài liệu vào pha bàn giao. Phạm vi kiểm chứng nộp bài vẫn là mock và HTTP giả lập.

## Cân nhắc cải tiến truy vấn và kiểm chứng · 28/11/2026

- Nạp checkpoint `ViT-B-32/laion2b_s34b_b79k` từ cache bằng OpenCLIP, đọc transform và chạy hai bước đầu trên `Batch1/08_353.jpg`. Ảnh qua `1280×720 → 398×224 → 224×224` với `Resize` cạnh ngắn và `CenterCrop`, mất khoảng 44% chiều ngang. `get_tokenizer()` báo context 77. Cả chín câu trong `artifacts/partner_metadata_probe_b317148.json` nằm trong giới hạn. Hai câu mức 90 giây dùng 55 token cho laptop, 46 token cho người sát camera, đã tính token mở/đóng.
- `open_clip.get_model_config('ViT-SO400M-16-SigLIP2-384')` báo context 64 và cỡ ảnh 384. `get_pretrained_cfg(..., 'webli')` dùng `resize_mode=squash`. Đó là checkpoint trong `tools/start_local.py` của partner. ZIP SigLIP 2 trên clone local còn là pointer LFS. Các gói trọng số và index có thể dùng để đo khi khớp cùng checkpoint/preprocess. Phiên này chỉ đọc cấu hình, chưa chạy SigLIP 2 hoặc đo VRAM cùng Qwen.
- Tái lập chín lượt từ artifact bằng `SearchIndex.search(k=100, mode='clip'|'hybrid')` trên CUDA. Đối chiếu các dòng `metadata.frame_type='test_card'` với danh sách tên ảnh trong index, tìm được 21 ảnh và thử bỏ chúng sau xếp hạng. Hit@5 giữ 4/9 với CLIP và 7/9 với hybrid. Lượt này đo lọc khi hiển thị hoặc chọn ứng viên, với IDF và generation hiện có.
- Cập nhật kế hoạch để ưu tiên bộ nhãn theo sự kiện, đối chứng crop và encoder, rồi thử truy vấn theo điều kiện và kiểm chứng gắn với từng chi tiết. Tập nhỏ hiện tại và tỷ lệ rộng 4/9 → 7/9 là tín hiệu thăm dò. Đề xuất thử theo nhóm 12–20 sự kiện, ghi Hit@5/24 theo mốc và đo cả thời gian. Ghi kết quả crop và số token vào báo cáo tổng quan.

## Triển khai và kiểm chứng ngày 29/11/2026

- Baseline qua 38/38 bài kiểm thử trước khi sửa. Xem contact sheet ảnh mốc và hai frame trước/sau từng mốc, tạo `evaluation/kis_staged.jsonl` với 12 ca KIS, 48 câu, chia 8 dev và 4 holdout, xác minh mã ảnh nằm trong index. Các ca KIS đã dùng trong thử nghiệm trước nằm ở dev.
- Dựng thử letterbox bằng `python -m scripts.benchmark_kis --build-letterbox` trên CUDA. Generation `fd9b22fdabcd421cb1691c26c9d8fce7` có 4.971 vector và 0 lỗi. Chấm lại bằng `python -m scripts.benchmark_kis --explore-shortlist` sau khi khóa nhóm ca. Hit@24 ở 60 giây là 6/8 dev và 2/4 holdout với crop giữa + BM25, letterbox + BM25 đạt 4/8 và 1/4. Giữ crop giữa + BM25 ở cấu hình chạy. Thử cụm metadata ở 60 giây nhích Hit@5 dev 5/8 → 6/8, holdout giữ 1/4. Chọn đa dạng tám ảnh giữ Hit@8 ở cả hai tập. [Bảng đầy đủ](EXPERIMENTS.md#so-sánh-crop-letterbox-và-shortlist-ngày-29112026)
- Thử tải SigLIP 2 bằng Hugging Face Hub, thử lại qua HTTP sau lỗi Xet. Luồng HTTP báo đóng kết nối khi mới nhận 78.003.354 byte trên 4.544.235.176 byte. Đọc các đoạn ZIP qua HTTP Range cũng bị ngắt hoặc timeout, và Git LFS fetch kết thúc với `i/o timeout`. `faiss-cpu` và `sentencepiece` đã cài riêng dưới `.runtime/siglip2-eval`. Chưa có kết quả inference SigLIP 2 để đưa vào bảng.
- Cấu hình local ẩn 21 `test_card` khi tìm và duyệt. Thêm checklist có ba trạng thái và hạn 20 giây cho cả lượt xử lý gợi ý. Qwen trong lần đầu xác nhận sai ca màu đỏ và một ảnh laptop lân cận. Sau chỉnh prompt, phép thử một ảnh nhận đúng `08_353.jpg`, từ chối `08_358.jpg` và truy vấn đòi màn hình đỏ. Giữ checklist là chế độ đề xuất. Smoke TestClient với CUDA và Ollama đọc đúng `08_353.jpg`, trả đề xuất sau 14,23 giây với ticket rỗng. Bấm xác nhận qua API mock nhận `MOCK_ACCEPTED`. Trace đơn ảnh trong `artifacts/kis_checklist_ollama_2911*.json`.
- `python -m unittest discover -s tests -q` đạt 41/41, `compileall -q castle tests scripts` đạt và `pip check` sạch. Chrome smoke trên cổng 8000 qua tìm kiếm, gallery, ảnh tương tự, ảnh lân cận, giao diện mobile, lỗi mạng và nộp KIS/QA mock. Lượt API thật trên localhost tìm được laptop hạng 1. Qwen chuẩn bị QA “Các chụp đèn treo phía trên đảo bếp có màu gì?” sau 9,05 giây, trả **trắng** với `day1_Kitchen_15_1446`, nộp mock nhận `MOCK_ACCEPTED`. DRES trong kiểm thử chạy bằng mock hoặc HTTP giả lập.
- Chạy Chrome trên cổng 8002 với `CASTLE_KIS_VERIFY=checklist`. Nút **Bật xử lý gợi ý** hiện đúng, đề xuất `08_353.jpg`, mở ảnh bằng chứng và gửi KIS mock sau xác nhận. Kiểm tra trình duyệt chỉ gọi submit thủ công trong lượt này. Cả cổng 8000 và 8002 báo ready, CUDA và 21 bảng màu đã ẩn. Công cụ SigLIP đã qua kiểm tra khớp ID với index FAISS nhỏ giả lập.

## Hoàn tất đối chứng SigLIP 2 ngày 29/11/2026

- Đọc các đoạn ZIP của partner `b317148` và xác minh CRC của `ids.json`, `index.faiss` và `regions-siglip2/text_parity.json`. Chỉ mục FAISS có 5.000 mã và 1.152 chiều, lấy đúng 4.971 ảnh của bản CLIP để so. Lưu tệp ở `.runtime/siglip2-eval`.
- Dùng byte range ghim theo commit `fec784dabb3081a5f101fc74eefaf9d1ed08237b`, đối chiếu ba đoạn nguồn của phần tải dở và ghép phần text tower. Nạp đủ 330 tensor đúng shape trong OpenCLIP và lấy tokenizer Gemma từ Big Vision. Kiểm tra sáu vector tham chiếu của partner với cosine nhỏ nhất `1.000000` ở độ chính xác in sáu chữ số. Biến thể text-only chạy với `faiss-cpu` và `sentencepiece` trong `.runtime/siglip2-eval`.
- Chạy `python -m scripts.benchmark_kis --siglip-index-dir .runtime/siglip2-eval --siglip-text-weights .runtime/siglip2-eval/siglip2-so400m-384-text.safetensors --siglip-tokenizer .runtime/siglip2-eval/gemma_tokenizer.model --siglip-device cuda`. Báo cáo có sáu cấu hình, mỗi cấu hình 48 hạng. Ở 60 giây, SigLIP 2 + BM25 Hit@24 **5/8 dev, 3/4 holdout**, còn CLIP + BM25 **6/8, 2/4**. Dùng CLIP + BM25 cho web luyện hiện tại.
- `unittest discover -s tests -q` đạt 41/41, `compileall` đạt và `pip check` sạch. Gộp cách chạy, kiến trúc, thi KIS/QA và kết quả vào [README tiếng Việt](../README_VI.md). GitHub `ph` vẫn là mốc bàn giao `10f6535` của phiên trước.
- So tokenizer SentencePiece với `HFTokenizer` của OpenCLIP trên snapshot đã ghim. Token ID trùng cho toàn bộ 48 gợi ý. Đối chiếu 12 dòng bảng điểm trong README với JSON kết quả, ba ví dụ JSON và 11 liên kết local. Web cổng 8000 và 8002 báo ready trên CUDA, truy vấn laptop vẫn trả `08_353.jpg` đầu tiên ở bản web hybrid.

## Rà kết quả KIS và đo checklist ngày 29/11/2026

- Kiểm tra lại số đếm gộp của 12 ca và xem ảnh mốc, bốn ứng viên đầu mỗi cấu hình ở sáu ca trượt. Sửa nhận định về cốc trong ảnh `12_2670.jpg` và `12_2669.jpg`. Xác nhận `13_311.jpg` khớp đề cầm thớt và bị bỏ sót trong bộ nhãn cũ. Ghi các phát hiện và giữ nguyên file nhãn retrieval gốc để tái lập bảng cũ. Đếm đủ 48 gợi ý theo tokenizer thật, không có câu bị cắt. Độ dài tối đa lần lượt là 38/77 và 36/64. [Bảng phân tích](../EXPERIMENTS_VI.md#rà-ca-trượt-và-đo-xếp-hạng-hợp-nhất) · [Kiểm đếm token](../artifacts/kis_token_audit.json)
- Chạy CUDA RRF ba kênh với `k=60` và hai crop chồng lấn trên 4.971 ảnh. Cả hai đạt Hit@24 7/12 ở 60 giây, so với 8/12 của cả hai hybrid. Khóa thêm 10 ca có ảnh mốc trước khi chấm. Ở 90 giây, SigLIP 2 + BM25 lên hạng ở 7/10 ca và có 3/10 ảnh mốc vào top 24. CLIP + BM25 có 2/10. RRF và hai crop mỗi phương án có 1/10. Giữ CLIP + BM25 trên web và dùng các cấu hình thử trong benchmark. [CSV 88 dòng so theo cặp](../artifacts/kis_paired_ranks.csv)
- Dùng cùng logic checklist của app để kiểm tra Qwen3-VL 2B trên 90 cặp đã rà, bỏ sáu cặp chưa đủ rõ. TPR 4/12, FPR 1/78, 0 lỗi gọi model. Ollama trả cả hai token `Yes` và `No` với phần mở đầu lượt trả lời như trong app. Điểm điều kiện `Yes` vẫn khoảng 91% khi đề yêu cầu màn hình đỏ trên ảnh màn hình xanh. Giữ checklist đề xuất và yêu cầu xác nhận. Phép đo chỉ gọi model local. [Kết quả checklist](../artifacts/kis_checklist_review.json) · [Thử logprob](../artifacts/kis_checklist_logprob_probe.json)
- Chạy lại 41/41 unit test, `compileall`, `pip check` và kiểm tra 39 liên kết README. Smoke Chrome trên cổng 8000 qua 11 mục, gồm nộp KIS/QA mock, với 0 lỗi trang và 0 request ra ngoài. Lượt đầu báo lỗi cấp phát OpenBLAS, lượt thử lại thành công khi giới hạn `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` và `MKL_NUM_THREADS` về `1` trong tiến trình kiểm thử. README phân biệt hai lượt QA đèn treo theo ảnh, ngày và phạm vi đo độ trễ. README ghi rõ commit `10f6535` là mốc bàn giao trước và các số mới thuộc bản local đã kiểm chứng ngày 29/11.

## Đo gợi ý lũy tiến, min-rank và Rocchio ngày 29/11/2026

- Trước khi sửa, 41/41 unit test qua. Cổng 8000 và 8002 báo sẵn sàng trên CUDA. Xem 130 cặp ca–ảnh từ các cửa sổ quanh ảnh mốc, giữ 24 cặp phù hợp cho 12 ca gốc và 26 cho 10 ca mở rộng. Ca cầm cốc được thay câu theo ảnh gốc đã xem. Người áo trắng cầm điện thoại, người áo tối cầm cốc, một cốc sáng khác nằm ở mép đảo. Bản benchmark mới dùng bốn ảnh hợp lệ đã rà. Bộ lịch sử giữ câu và nhãn tại thời điểm đo để tái lập. [Nhãn mới](../evaluation/kis_neighborhoods.json) · [Danh sách cửa sổ](../evaluation/kis_neighborhood_candidates.json)
- Kiểm tra nhãn checklist và đối chiếu với log Qwen. Có 12 cặp dương tính thuộc 11 ca, gồm hai ảnh của `board-carried` và 0 ảnh đúng cho câu cầm cốc cũ. TPR 4/12 và FPR 1/78 có khoảng Wilson 95% tương ứng 13,8–60,9% và 0,23–6,91%. README ghi giả định độc lập khi ngoại suy sang bảy ảnh sai. KIS checklist tiếp tục đề xuất để người dùng xác nhận.
- Chạy `scripts.benchmark_kis_sequences` trên CUDA với text tower SigLIP 2, tokenizer Gemma và index partner. Kiểm tra parity cosine 1,000000. Đối chiếu chính xác hạng CLIP và SigLIP 2 với benchmark cũ trên các ca có đúng một nhãn và câu giữ nguyên. Chạy bootstrap percentile 20.000 lần theo ca trên 88 cặp lịch sử và 88 cặp nhãn mới. Ở 90 giây, cộng z-score từng dòng nâng ca điện thoại từ hạng 2.644 lên 175. Min-rank hai encoder thêm một ca top 24 ở mỗi tập tại 90 giây. Khoảng tin cậy cho chênh lệch Hit@24 qua bốn mốc chạm hoặc chứa 0 ở cả hai tập.
- Rocchio dùng `q + 0,25 × v_ảnh` và BM25 của câu gốc. Với ảnh gần đích nhất trong top 24 hoặc ảnh hạng 1, cả hai phép thử đều đưa ca điện thoại vào hạng 13 ở 60 giây và cứu thêm một ca bộ mở rộng. Ở 90 giây, 0/13 ca trượt vào top 24 sau feedback. Phép chọn ảnh gần đích dùng nhãn khi mô phỏng. Giữ các cách mới trong benchmark. [Kết quả và lệnh chạy](../EXPERIMENTS_VI.md#giữ-tín-hiệu-qua-các-mốc-gợi-ý) · [Hạng từng ca và bootstrap](../artifacts/kis_sequences_benchmark.json)
- Kiểm tra lại 41/41 unit test, `compileall`, `pip check`, 46 liên kết README, các phép tính min-rank/z-score/bootstrap và số đếm kết quả. Web local trên cổng 8000 báo 4.971 ảnh, trả `08_353.jpg` hạng 1 cho truy vấn laptop ở chế độ hybrid. Phép thử không gọi DRES.

## Chuyển provider sang Gemini ngày 29/11/2026

- Kiểm tra trước khi đổi. Cổng 8000 và 8002 chạy Ollama, cổng 8001 chưa mở. Baseline qua 41 unit test. `GET /v1beta/models/gemini-4-hydrogen` trả 401 với khóa đang có.
- Đổi mặc định trong `AutoAnswer` sang Gemini 4 Hydrogen High cho tạo truy vấn EN, xác minh KIS caption và checklist, chọn ảnh và trả lời QA. `/api/status` hiển thị provider và model. Báo lỗi xác thực với gợi ý kiểm tra `GEMINI_API_KEY`. Phép đo checklist Gemini dùng tên file kết quả riêng để giữ kết quả Qwen lịch sử.
- Chạy lại 41/41 unit test và `compileall`. HTTP giả lập kiểm tra payload Gemini với văn bản, JPEG, JSON schema, mức High, KIS caption, checklist, QA và nộp mock. Kiểm tra 49 liên kết README. Khởi động lại 8000 và 8002, cả hai báo `gemini-4-hydrogen` và 4.971 ảnh. Chạy Chrome trên 8000 qua 11 mục, gồm tìm ảnh thật và nộp KIS/QA mock, 0 lỗi trang và 0 request ngoài localhost.
- Gọi bước tạo truy vấn với một câu tổng hợp qua Gemini API thật. Google trả 401 và adapter hiển thị thông báo kiểm tra khóa. Chưa có kết quả suy luận Gemini thật trên KIS/QA. [Nhập khóa và chạy thử](../README_VI.md#thử-gemini-4-hydrogen-trên-cổng-8001)

## Rà phương án Gemini và khay ứng viên ngày 29/11/2026

- Đọc `artifacts/kis_sequences_benchmark.json`. Với CLIP + BM25 và nhãn cửa sổ, hợp top 12 qua bốn mốc bao phủ 7/12 ca gốc và 1/10 ca mở rộng. Snapshot top 12 ở 90 giây là 5/12 và 1/10. Trong 12 ca gốc, năm ca vào top 12 lần đầu ở 30 giây và hai ca ở 60 giây. Ca chỉnh camera hạng 2 ở 60 giây. Ca bồn rửa chỉ đạt hạng 17 nên lọt hợp top 24, ngoài hợp top 12. Hợp top 24 bao phủ 9/12 và 3/10, so với snapshot 7/12 và 2/10. Kết quả dùng gợi ý EN viết sẵn theo mốc.
- Xem hai ảnh gốc `15_1248.jpg` và `11_925.jpg` cạnh nhau. Hai ảnh đều có người xám cạnh bồn rửa. Ở `11_925.jpg`, người ca rô đứng phía sau, gần giữa ảnh. Ở `15_1248.jpg`, người ca rô bị cắt ở mép trái. Giữ `11_925.jpg` là ảnh âm khó cho đề gốc. Log Qwen có p50 2,97 và p95 4,38 giây trên 90 lượt một ảnh. Checklist hiện đã dùng schema JSON và giới hạn bằng chứng từng điều kiện.
- Google AI Studio xác nhận Flash-Lite 3.5 hỗ trợ `minimal`, Flash 3.8 và Hydrogen hỗ trợ `low`. Giá Standard USD mỗi triệu token vào/ra ở ngày rà lần lượt là 0,30/2,50, 0,75/3,75 và 1,50/7,50. Flash 3.8 đổi sang 1,50/7,50 từ 01/01/2027. GET metadata Hydrogen vẫn trả 401. Chưa có kết quả so Gemini trên ảnh Castle5000. Khi có khóa hợp lệ và xác nhận của BTC về việc gửi ảnh, so sánh kiểu gọi một ảnh song song và một request chứa tám ảnh, đo deadline theo task và đo QA trên bộ đáp án riêng. [Thinking của Gemini](https://aistudio.google.com/docs/thinking#thinking-levels) · [Bảng giá Standard](https://aistudio.google.com/docs/pricing)

## Thử khóa Gemini người dùng nhập ngày 29/11/2026

- Người dùng nhập khóa ẩn trong PowerShell của phiên thử cổng 8001. Chạy `generateContent` với dữ liệu tổng hợp. Flash-Lite 3.5 `MINIMAL` dịch đúng quan hệ trái/phải, HTTP 200 sau 0,95 giây. Flash 3.8 `LOW` xác nhận hình vuông đỏ bên trái và trả màu hình tròn `blue`, HTTP 200 sau 4,23 giây. Hydrogen `LOW` trả HTTP 503 sau 9,48 giây với cùng ảnh và schema. Mỗi cấu hình có một request. Kết quả xác nhận khóa hoạt động và chưa đủ để chọn verifier. [Kết quả lượt thử](../.runtime/gemini-key-probe-status.json)
- Cổng 8001 chạy Gemini theo cấu hình checklist hiện có của app và nạp 4.971 ảnh. Chrome qua 11 mục gồm tìm ảnh thật và nộp KIS/QA mock, 0 lỗi trang và 0 request ngoài localhost. Truy vấn laptop qua HTTP bị timeout khi chạy đồng thời với lần mở model của Chrome. Chạy lại sau khi model đã nạp trả `08_353.jpg` hạng 1 sau 82 ms. Phép thử API Gemini chỉ dùng ảnh tổng hợp. Hai cổng 8000/8002 giữ phiên chạy riêng.

## Flash dự phòng và độ phủ KIS ngày 29/11/2026

- Baseline 41/41 bài kiểm thử. Đổi mặc định từ Hydrogen sang Flash 3.8 `LOW` và dự phòng Flash-Lite 3.5 `MINIMAL`. Mỗi bước đổi model tối đa một lần với lỗi mạng, timeout, 408, 429 và 5xx nếu tổng ngân sách 20 giây còn đủ. HTTP 401 không gọi thêm model. Khi kiểm chứng lỗi hoặc hết hạn sau truy xuất, app trả danh sách ứng viên và không cấp ticket. Hai cổng 8000 và 8002 xác nhận model chính, model dự phòng và 4.971 ảnh.
- Đọc 88 hạng theo nhãn cửa sổ và tái lập tất cả trên CUDA trước khi đo bỏ phiếu. Tại mốc 60 giây, CLIP + BM25 có Hit@100/200/300 là 14/16/16 trên 22 ca. Độ phủ ở bất kỳ mốc nào là 16/18/19. Cả phiếu theo giờ lẫn Batch/giờ chọn đúng nhóm ở 7/22 và 6/22 ca tại 60 và 90 giây. Khi đưa nhóm thắng lên trước, Hit@24 giảm từ 11 xuống 5 ở 60 giây và từ 9 xuống 4 ở 90 giây. Kết quả chỉ dùng trong benchmark. [Báo cáo hạng và bỏ phiếu](../artifacts/kis_coverage_and_hour_vote.json)
- Kiểm tra schema và mẫu chuỗi credential của `.runtime/gemini-key-probe-status.json`. Báo cáo cũ không có trường khóa hoặc chuỗi giống khóa. `git check-ignore -v --no-index` trong worktree `castle5000-ph` xác nhận `Final_Project/.runtime/` bị ignore bởi `Final_Project/.gitignore`. Phiên chứa khóa trước đó đã tắt, khóa kế thừa hiện trả 401. Mở PowerShell nhập ẩn cho đợt đo tổng hợp. Kịch bản đã qua HTTP giả lập gồm 20 request song song. Benchmark ảnh Castle5000 và thí nghiệm xếp tầng qua API chờ xác nhận của BTC hoặc giảng viên.
- Bản cuối qua 42/42 unit test và `compileall`. Chrome trên cổng 8000 qua 11 mục, gồm CLIP thật và nộp KIS/QA mock, 0 lỗi trang và 0 request từ trình duyệt ra ngoài localhost. Người dùng nhập lại khóa trong tiến trình benchmark, preflight thành công. Báo cáo đo ảnh tổng hợp ghi trạng thái và từng kết quả vào `artifacts/gemini_synthetic_benchmark.json`.
- Dừng đợt Free theo yêu cầu chờ nâng tier. Báo cáo giữ 56 lượt tuần tự đã ghi, gồm Flash 3.8 19 lượt (11 HTTP 503, 6 timeout, 2 HTTP 429), Flash-Lite 19 lượt và Hydrogen 18 lượt. Đợt gọi song song chưa chạy. Đợt sau dùng báo cáo riêng để so theo tier. [Số liệu Free](../artifacts/gemini_synthetic_benchmark.json)

## So Flash 3.8 và Hydrogen sau khi nâng tier ngày 29/11/2026

- Chạy hai đợt đối chứng qua Gemini API thật sau khi người dùng nâng tier. Mỗi đợt có 20 cặp cùng đầu vào, tối đa bốn request đồng thời và khoảng nghỉ 30 giây giữa hai đợt. Giữ `LOW` cho cả hai, deadline 15 giây, chấm đúng nếu cả màu áo người cầm điện thoại và quan hệ trái/phải đều đúng. Hai đợt lặp cùng 20 input, với chín bố cục tổng hợp khác nhau. Không dùng ảnh Castle5000. [Kết quả từng request](../artifacts/gemini_paid_comparison.json)
- Flash 3.8 và Hydrogen đều **40/40 đúng, 80 HTTP 200**, không có 429, 503 hoặc timeout. Flash p50/p95 lần lượt **4,23/8,30 giây** ở đợt 1 và **4,20/10,96 giây** ở đợt 2. Hydrogen lần lượt **3,07/5,70 giây** và **2,93/4,14 giây**. Gộp hai đợt, Flash **4,20/9,47 giây**, Hydrogen **2,97/5,20 giây**. Hydrogen nhanh hơn 32/40 cặp, Flash nhanh hơn 7 cặp, một cặp bằng nhau ở độ chính xác mili giây. Chỉ kết luận về tốc độ trên bộ tổng hợp.
- Script đối chứng đã qua HTTP giả lập, xác minh ghép đúng ảnh và tối đa bốn request đồng thời. Unit test đạt 42/42 và `compileall` đạt. Đối chiếu đủ 80 hàng báo cáo, tách riêng 56 hàng Free và kiểm tra báo cáo Paid không có mẫu khóa API.

## Kiểm tra độ chính xác tìm ảnh trên web local ngày 29/11/2026

- Gọi `/api/search` trên cổng 8000 với mode hybrid, 22 ca nhãn cửa sổ và bốn mức gợi ý. Đối chiếu đủ 88 phản hồi với nhãn; index có 4.971 ảnh và web ẩn 21 `test_card`. Hit@8 qua các mốc 0/30/60/90 giây là **0/5/8/6 ca**, Hit@24 là **0/5/11/9**, Hit@100 là **1/10/14/10**. Kiểm tra top 24 và lưu tám ứng viên hợp lệ đúng quy tắc gửi ảnh của app ở mỗi mốc. Độ phủ của tập tám ảnh trùng Hit@8 ở cả bốn mốc.
- Ảnh laptop `08_353.jpg` hạng 1 từ mốc 30 giây. Với ca điện thoại sát mép, ảnh phù hợp đứng hạng 56 ở 30 giây, hạng 61 ở 60 giây và ngoài top 200 ở 90 giây. Đây là phép đo CLIP + BM25 qua HTTP local. Danh sách mã ứng viên đã lưu để đối chiếu Hydrogen và Flash khi có xác nhận cho gửi dữ liệu Castle5000. [Kết quả từng truy vấn](../artifacts/kis_live_retrieval_accuracy.json)

## So model chọn ảnh KIS trên Castle5000 ngày 29/11/2026

- Người dùng xác nhận BTC/giảng viên cho phép gửi ảnh tới Gemini API. Rà trực tiếp các nhóm top 8 của web local và chốt 15 nhóm gồm 7 nhóm có ảnh đúng và 8 nhóm thiếu ảnh đúng. Giữ hai frame gần đúng của ca khăn hồng ở nhãn chưa rõ. Cả hai model dùng `LOW`, cùng đề và đúng thứ tự tám ảnh đã đánh số theo đường xử lý của app. Đo một lần gọi chọn ảnh mỗi nhóm với deadline danh nghĩa 15 giây, tối đa bốn request đồng thời, tắt fallback trong phép đo. [Nhãn đã rà](../evaluation/kis_verifier_cases.json) · [Kết quả từng request](../artifacts/kis_gemini_verifier_comparison.json)
- Hydrogen chọn đúng **7/7** nhóm có đích. Trên 8 nhóm thiếu đích, model từ chối 7 và chọn nhầm 1 (`11_925.jpg`, người ca rô sai vị trí). Flash 3.8 chọn đúng **6/7** với 1 timeout. Trên 8 nhóm thiếu đích, model từ chối 1, chọn nhầm 4 và timeout 3. Không model nào chọn hai frame nhãn chưa rõ. p50/p95 trên các lần có kết quả là **7,80/9,31 giây** với Hydrogen và **8,33/12,52 giây** với Flash 3.8. Kết quả ủng hộ dùng Hydrogen cho bước chọn ảnh KIS ở chế độ xác nhận tay. Bài test đo một lượt nhìn tám ảnh, chưa đo QA hoặc toàn bộ thời gian một lượt xử lý gợi ý.
- `--dry-run` xác minh đủ 15 nhóm, `compileall` và 42 bài unit test qua. HTTP giả lập kiểm tra tám JPEG trong một request và cách chấm đúng, sai, không chọn. Đối chiếu kết quả live đủ 30 hàng, cùng thứ tự ảnh và cùng nhãn cho cả hai model. Không gọi DRES trong benchmark.

## Chốt cấu hình Hydrogen và thao tác trên lớp ngày 29/11/2026

- Đổi mặc định sang Gemini 4 Hydrogen `LOW`. Giữ Flash-Lite dành cho lỗi tạm thời và đặt KIS `checklist` để chỉ trả đề xuất cho người dùng xác nhận. Thêm `auto_thinking` vào `/api/status`. Có 43/43 unit test sau khi thêm kiểm tra KIS mặc định trả ảnh đề xuất và giữ trường ticket rỗng. `compileall` đạt.
- Khởi động lại tiến trình Castle Local ở 8000 và 8002. Cả hai báo `gemini-4-hydrogen`, `LOW`, `checklist` và 4.971 ảnh. Cổng 8001 đang trống. Khóa kế thừa vào tiến trình hiện tại trả HTTP 401 khi gọi metadata Hydrogen. Hướng dẫn nhập khóa Paid trong đúng cửa sổ PowerShell trong README.
- Giảng viên chiếu đề trên màn hình lớp. Đưa quy trình nhập tay theo từng mốc, dùng một cổng đã đăng nhập DRES, xác nhận ảnh KIS và thao tác QA bằng tay vào [README](../README_VI.md#khi-đề-được-chiếu-trên-màn-hình-lớp).
- Chrome trên cổng 8000 qua 11 mục, gồm tìm ảnh thật và nộp KIS/QA mock, 0 lỗi trang và 0 request ngoài localhost. Đối chiếu 57 liên kết README.

- Bổ sung [bảng độ phủ top 8/16/20/24](../EXPERIMENTS_VI.md#có-nên-cho-gemini-xem-20-hay-24-ảnh) từ 88 phản hồi tìm kiếm local. Ghi rõ top 20 và top 24 có cùng độ phủ trên bốn mốc, cách chấm đối chứng và ngân sách 20 giây. Thay đổi thuộc tài liệu.

## Đo toàn trình, top 100 và rà nhãn ngày 29/11/2026

1. Chuẩn hóa cấu hình và baseline. Điều kiện hoàn thành là 43 test qua và đủ 88 lượt KIS trên bốn mốc, cộng 8 lượt chủ động kích hoạt đường dự phòng bằng HTTP 503 giả lập. Khóa Paid tra model HTTP 200. Dùng DRES mock khi đo route chuẩn bị.
2. Tái lập độ phủ mốc 60 giây trước khi gọi nhiều ảnh. Đã xác minh cosine tham chiếu SigLIP 2 bằng 1,000000. Cùng 22 ca và lọc `test_card`, CLIP + BM25 đạt top 8 và top 100 là 8/22 và 14/22. Min-rank hai encoder đạt 7/22 và 18/22. Đo thêm độ phủ sau Flash-Lite tại top 8/12/20 và một lần Hydrogen chọn trong tám ảnh. Lưu lỗi, p50/p95 và lượng request đã quan sát.
3. Đo checklist Hydrogen `LOW` trên 96 cặp, tách sáu cặp chưa rõ khỏi TPR/FPR. QA hiện đề xuất có ảnh và model kiểm chứng, app chỉ gửi sau khi người thi xác nhận. Đã qua 43 unit/API test và Chrome mock cho nhãn dự phòng, mở ảnh, giữ đáp án đã chỉnh và nộp tay.
4. Chuẩn bị 15 nhóm ẩn nhãn cũ, tên ảnh và lựa chọn model. Phiếu rà độc lập đang chờ người thứ hai xem. [Ảnh ứng viên](../artifacts/kis_blind_review/anh_ung_vien.pdf) · [Phiếu rà nhãn](../artifacts/kis_blind_review/phieu_ra_nhan.csv)
5. Đã tách [hướng dẫn ngày thi](../README_VI.md) và [thực nghiệm](../EXPERIMENTS_VI.md). Công bố số sau khi từng phép chạy hoàn tất.

Baseline Paid hoàn tất. Bốn lượt song song cho p50/p95 **20,024/20,047 giây** trên 88 lượt. Cả 88 lượt trả ứng viên và 75 lượt hết ngân sách trong kiểm chứng. Trên 13 lượt không lỗi, p50/p95 là **16,517/18,351 giây**. Dự phòng gọi trong 16 lượt tự nhiên. Tám lượt 503 giả lập đều gọi được Flash-Lite và ba lượt hết hạn ở bước sau. [Báo cáo toàn trình](../artifacts/kis_gemini_pipeline.json)

Xếp tầng mốc 60 giây hoàn tất. Flash-Lite trả HTTP 200 ở 2.200/2.200 request, p95 2,883 giây mỗi ảnh và 17,152 giây mỗi nhóm 100. Sau xếp lại, top 8/12/20 giữ đích ở 11/12/14 trên 22 ca. Hydrogen chọn ảnh thuộc nhãn ở 10/22 ca. p95 hai tầng cộng lại là 26,050 giây trước khi tính viết lại và truy xuất. Giữ xếp tầng trong benchmark và giữ cấu hình web hiện tại. [Báo cáo xếp tầng](../artifacts/kis_gemini_top100_cascade.json)

Checklist Hydrogen đã chạy đủ 96 cặp. 87 lượt có kết quả, sáu lỗi phản hồi model và ba timeout. TPR 9/12, FPR 0/70 trên các cặp chấm được. Wilson 95% lần lượt là 46,8–91,1% và 0–5,2%. `11_925.jpg` bị từ chối ở cả hai ca checklist có ảnh này. Giữ nguyên nhãn trong khi chờ phiếu rà độc lập. Ba báo cáo ở trạng thái `complete` và đã kiểm số dòng. [Checklist Hydrogen](../artifacts/kis_checklist_hydrogen.json)

## Phương án giảm chi phí API ngày 29/11/2026

- Kiểm tra lại `/api/search` trên cổng 8000 bằng mô tả tiếng Anh của ca laptop QR. CLIP + BM25 trả `08_353.jpg` hạng 1 và server ghi 5 ms cho lượt kiểm tra này. Luồng tìm trực tiếp chạy bằng chỉ mục local.
- Tính lại từ 22 ca mốc 60 giây đã lưu. CLIP + BM25 đạt Hit@1/3/8 là 4/6/8 ca. Flash-Lite xếp lại top 100 đạt 6/8/11 ca. Giới hạn tập đầu vào ở top 50, tái sử dụng điểm cũ, vẫn đạt 6/8/11 ca trên bộ này. Độ phủ trước xếp lại giảm từ 18/22 xuống 15/22. Kết quả chưa được đối chứng ở các mốc khác. [Dữ liệu xếp hạng](../artifacts/kis_gemini_top100_cascade.json)
- Đề xuất dùng tìm local ở mọi mốc, giữ người thi xác nhận KIS/QA, thử `qwen3-vl:4b-instruct` trước trên một ảnh đã mở và đo cùng bộ nhãn. Ollama hiện chỉ có Qwen3-VL 2B. Nếu cần cloud, phương án dự phòng là một lượt kiểm tra theo yêu cầu trên 1–2 ảnh đã khoanh vùng. Phiên đánh giá chi phí dùng dữ liệu đã lưu và lệnh local, không phát sinh lượt Gemini.

## Triển khai kiểm ảnh local trên ổ D

1. Kiểm tra Ollama và dung lượng, chuyển bộ cài và gom kho model về ổ D. Hoàn thành khi API `11434` nhận đúng model cũ, model 4B nằm trên D và executable khởi động được sau di chuyển.
2. Đặt tìm ảnh local là luồng mặc định. Thêm kiểm KIS hoặc đề xuất QA trên đúng ảnh đang mở. Hoàn thành khi backend chỉ gửi ảnh đã chọn đến Ollama local và người thi vẫn xác nhận khi nộp.
3. Chạy API test, Chrome mock và phép đo giống bộ checklist đã có. Ghi p50/p95, độ chính xác và kết quả duyệt thật trên RTX 3050 6 GB. Cập nhật hướng dẫn và mở bản verified trên cổng phù hợp.

- Ollama 0.40.19 chuyển bộ cài sang `D:\Ollama\App`. Đã kiểm SHA-256 của 991 file. Đường dẫn cũ trên C là junction. Bản lưu của bộ cài cũng được chuyển sang D, giải phóng 3,31 GiB file bộ cài trên C. Sau khi gom kho từ các thư mục ở gốc D vào `D:\OllamaModels`, Ollama chạy trực tiếp từ D và nhận cả 2B và 4B qua API `11434`. Hai blob chính của `qwen3-vl:4b-instruct` đã kiểm SHA-256 theo manifest Ollama.
- Castle Local 8001 đã nạp 4.971 ảnh. Ô **Tìm ảnh** dùng chỉ mục local. Route kiểm ảnh nhận một mã ảnh, đọc đúng frame đang mở và chỉ gọi một model. Gemini mặc định tắt. Nếu mở riêng tùy chọn có phí, người thi xác nhận và app thực hiện một lượt Hydrogen trên một ảnh. QA chỉ điền đáp án khi người thi chọn nút và vẫn xác nhận trước khi nộp.
- Đã qua 45 test và 12 mục Chrome mock, gồm kiểm một ảnh, điền đáp án và giữ lịch sử rỗng trước khi xác nhận bài QA. Chrome có 0 lỗi trang và 0 request ngoài localhost. Kiểm tra thực với 2B trên ba lượt trả đủ JSON và nạp 100% GPU với ngữ cảnh 4.096. Model bỏ qua câu QA đèn và phân loại sai ở một ca KIS laptop. Sẽ đo 4B trên bộ 96 cặp sau khi model sẵn sàng. [Cách mở bản local](../README_VI.md#khởi-động-local)
- Đối chứng thêm 2B cùng route một ảnh trên 96 cặp. 95 lượt có kết quả, p50/p95 2,183/3,852 giây. Model trả `contradicted` cho cả 12 cặp dương. Tạm dừng 2B sau đối chứng để dành VRAM cho 4B. [Báo cáo 2B](../artifacts/kis_ollama_2b_frame_review.json)
- 4B mặc định gặp timeout 20 giây khi nạp nguội và khi gặp frame mới. Đã thêm bước nạp trong nền, bật `OLLAMA_FLASH_ATTENTION=1` và `OLLAMA_KV_CACHE_TYPE=q8_0`. Lần nạp sau chỉnh ghi 11,0 giây. `ollama ps` báo 3,3 GB, 100% GPU, ngữ cảnh 4.096. Probe sau chỉnh nhận đúng ảnh laptop QR trong 2,773 giây và trả lời **Trắng** trên một frame khác sau 2,428 giây.
- Lượt 96 cặp với cache prompt ban đầu có 14 lỗi. Log ghi prompt cache lên 7.508 MiB trước `std::bad_alloc` ở bộ mã hóa ảnh. Đặt `LLAMA_ARG_CACHE_RAM=256`, lưu cùng Flash Attention và KV `q8_0` trong cấu hình người dùng và launcher của dự án. [Lượt trước khi giới hạn cache](../artifacts/kis_ollama_frame_review_unbounded_cache.json)
- Lượt cuối trên cổng 8001 có **96/96 phản hồi**, **0 lỗi**, p50/p95 **3,048/3,474 giây** sau nạp. Model chấp nhận **12/12 ảnh dương** và **22/78 ảnh âm**, đồng thời chấp nhận 4/6 ảnh chưa rõ. VRAM toàn GPU tối đa quan sát giữa các nhóm là 4.914 MiB. Người thi vẫn đối chiếu ảnh trước khi nộp. Warmup cuối ghi 9,0 giây. QA đèn trả **Trắng** trên `15_1446.jpg`. [Báo cáo 4B](../artifacts/kis_ollama_frame_review.json)
- Chrome với Ollama 4B thật tìm `08_353.jpg`, kiểm KIS, hỏi màu màn hình laptop, điền đáp án QA vào form và xác nhận một lượt `MOCK_ACCEPTED`. Luồng chạy qua localhost và dùng 0 lượt Gemini.

## Đối chứng Qwen 4B và Hydrogen trên cùng checklist

1. Xác minh Ollama, RTX 3050 6 GB, báo cáo Hydrogen `complete` và bộ 96 cặp. Đã nạp Qwen 4B cục bộ. Giữ điều kiện checklist, ảnh đã đánh số và schema từ lượt Hydrogen.
2. Đo tuần tự Qwen trên 96 cặp. Lượt Hydrogen lấy số đã lưu. Hoàn thành khi có p50/p95, số lỗi, tỷ lệ chấp nhận theo nhãn và bảng cặp có kết quả từ cả hai. Không phát sinh lượt Gemini.

- Hoàn tất 96/96 lượt Qwen, 0 lỗi. Lượt Hydrogen có 87/96 kết quả. Trên 87 cặp chung, p50/p95 Qwen là 4,221/5,969 giây và Hydrogen là 6,211/9,035 giây. Qwen chấp nhận 11/12 ảnh dương và 14/70 ảnh âm chung. Hydrogen chấp nhận 9/12 ảnh dương và 0/70 ảnh âm chung. Kết quả áp dụng cho bước kiểm một ảnh với điều kiện đã tách. Nút kiểm ảnh local trên web tiếp tục dùng luồng một lần gọi đã đo riêng. [Báo cáo theo cặp](../artifacts/kis_ollama_hydrogen_paired.json)

## Ghi log tìm kiếm để đối chiếu sau thi

1. Kiểm tra baseline và luồng DRES. Hoàn thành khi xác minh chỉ mục 4.971 ảnh trên local, hành vi tìm kiếm và nơi app lưu lịch sử. Baseline ngày 29/11/2026 qua 45 test. App đã lưu lượt nộp, chưa lưu thứ hạng của các lượt tìm.
2. Lưu truy vấn, ngữ cảnh task và danh sách có hạng. Kiểm tra hạng trong log trùng phản hồi API, việc chuyển task và khả năng tìm ảnh khi ổ lưu log gặp lỗi.
3. Tạo lệnh đối chiếu ID của giảng viên và tài liệu vận hành. Hoàn thành khi lấy kết quả từ một bài chạy trên dữ liệu thật với DRES mock, chấm được hạng và xuất CSV theo truy vấn và theo task.

- Đã hoàn thành ghi log cho **Tìm ảnh**, **Ảnh tương tự** và danh sách ứng viên từ luồng gợi ý tùy chọn. Mỗi tiến trình dùng một JSONL trong `artifacts/search_logs/`. Log lưu đúng thứ tự API trả về, mã DRES, tên ảnh, điểm, giới hạn, Batch/giờ, truy vấn và thông tin task đã cập nhật. Browser gửi ref task đang hiển thị, backend ghép với task đã đọc của phiên. Lỗi ghi file hiện trên web, API vẫn trả ảnh.
- Ngày 29/11/2026, `python -m pytest -q` qua **47 test**. Chrome qua **13 mục** trên `http://127.0.0.1:8004/`, gồm xác nhận log thuộc đúng task mock. Có 0 lỗi trang và 0 request ngoài localhost. Cổng 8004 chạy bản mới với 4.971 ảnh và metadata.
- DRES mock và retrieval thật chạy bốn gợi ý laptop QR, lấy 60 ảnh mỗi lượt. Log trùng thứ tự, điểm và mã ảnh của cả bốn phản hồi API. Với đáp án luyện `day1_Kitchen_08_353`, CSV ghi lần đầu ngoài top 60, ba lượt tiếp theo ở hạng 1. `tasks.csv` ghi hạng tốt nhất 1, lần đầu xuất hiện ở lượt 2. Cũng đã kiểm trường hợp thiếu đáp án, truyền trùng file log và ô Hit@100 để trống khi chỉ có một lượt không tìm thấy trong top 60.
- Lệnh đối chiếu là `python -m scripts.score_search_log --logs <jsonl> --answers <csv> --out <thư mục> --mode real`. Dùng `--mode mock` cho bài luyện. Mẫu đã chạy giữ tại `.runtime/search-log-smoke/`. Hạng cao nhất đo được phụ thuộc số ảnh thực trả về và bộ lọc. [Hướng dẫn ghi log và đối chiếu](../README_VI.md#ghi-log-và-đối-chiếu-sau-thi)
- Đối chiếu trực tiếp bản trước ở cổng 8001 và bản có log ở 8004. Cả hai dùng cùng thế hệ chỉ mục 4.971 ảnh và CLIP + BM25. Với bốn câu laptop QR, toàn bộ 60 ID theo thứ tự và điểm số ở mỗi lượt trùng khớp. Hạng ảnh đích theo bốn mốc là ngoài top 60, 1, 1, 1 ở cả hai bản.

## A · Đối chứng xếp hạng và lưới qua các mức gợi ý

1. Tái tạo 88 hạng lịch sử trên 22 ca nhãn cửa sổ và kiểm độ sâu, ID, cách phá hòa, cờ `test_card`. Hoàn thành khi xác minh hạng lịch sử trước lọc và dùng chung corpus đã lọc trong các phép so mới.
2. Xuất điểm theo ID. Đo baseline hai encoder, min-rank và fusion trộn đều hai điểm ảnh đã chuẩn hóa rồi cộng BM25 một lần. Cố định CLIP + BM25 làm xếp hạng gốc cho đối chứng lịch sử. So lưới hiện tại, hợp các top 200 rồi cắt, và quota 6 ảnh cũ trên lưới 24 hoặc 12 trên lưới 48. Chỉ xem gợi ý đã hiện.
3. Đo Hit@24 từng mốc, số ca từng xuất hiện, ảnh xem lặp và khoảng bootstrap theo ca. Chọn dùng thử trên web khi có cả lợi ích trong ngân sách lưới và xác nhận trên ca mới. Việc ghim và thời gian người thật cần lượt thử tương tác.

- Baseline qua **47 test**. Tái tạo đúng 88 hạng lịch sử mỗi cấu hình CLIP + BM25, SigLIP 2 + BM25 và min-rank. Phiên mới dùng chung 4.950 ảnh, 21 `test_card` đã ẩn và các đích trong nhãn cửa sổ vẫn có trong corpus. Sau lọc, 88 hạng CLIP trùng báo cáo truy xuất web trước. Cosine tham chiếu tối thiểu của SigLIP 2 là 1,000000 khi làm tròn sáu chữ số.
- A1, mốc 60 giây. CLIP đạt **11/22 ở top 24 và 14/22 ở top 100**. Min-rank đạt **11/22 và 18/22**. SigLIP 2 đạt **10/22 và 16/22**. Fusion điểm đạt **10/22 và 17/22**. Hợp top 200 của hai kênh có 19/22 ca. Qua 88 lượt, khoảng bootstrap 95% cho chênh Hit@24 của SigLIP 2 và min-rank với CLIP lần lượt chứa và chạm 0.
- A2, lưới 24 ô với CLIP. Quota 6 cũ + 18 hiện tại đưa ca chỉnh camera trở lại ở 90 giây, tăng snapshot từ 9 lên 10/22. Độ phủ từng xuất hiện qua cả bốn lưới cùng 12/22 và cùng 8/22 trong mô phỏng tổng 24 ảnh khác nhau. Hợp lịch sử rồi cắt giảm độ phủ qua bốn lưới còn 8/22. Giữ cách hiện lưới theo mốc hiện tại trên web. Với SigLIP 2, quota tăng snapshot 90 giây từ 11 lên 13/22, còn độ phủ từng xuất hiện cùng 14/22. Chưa xác nhận trên ca mới hoặc với cách duyệt, ghim thật của người thi.
- Export dùng `python -m scripts.benchmark_kis_replay --siglip-assets .runtime/siglip2-eval --out artifacts/kis_replay_20261129`. Đã chạy lại CPU bằng `--scores artifacts/kis_replay_20261129 --out artifacts/kis_replay_20261129/replay`. Xác minh đủ 88 dòng danh sách top 200 cho mỗi kênh, không có ID bị lọc và đủ 132 lượt replay theo encoder, số ô và ca. Bộ test sau thay đổi qua **50 test**. Không dùng Gemini, DRES hoặc ảnh tải mới. [Phương pháp, bảng và lệnh chạy lại](../EXPERIMENTS_VI.md#replay-lưới-kis-qua-bốn-mức-gợi-ý)

## B · Thử metadata theo trường và theo từng người

1. Kiểm khóa nối và dữ liệu đối chiếu. Hoàn thành khi tất cả 4.971 hàng khớp metadata, kiểm tra cờ ẩn, trường người/vật/chữ và khả năng biểu diễn quan hệ.
2. Dùng điểm ảnh đã xuất ở A để chạy CPU trên hợp top 200 hai encoder cố định. So CLIP + BM25 phẳng, BM25 theo trường, thêm ghép cùng người rồi thêm bằng chứng vật cầm. Khóa trọng số trước khi đo, giữ bonus mềm và cho người không có chứng cứ nhận điểm 0.
3. Thêm ứng viên lexical từ toàn kho. Báo Hit@24/100/200, ca được/mất theo cặp, p95 scorer và RSS. Kiểm tra ràng buộc ghép khác người và sở hữu vật bằng phản ví dụ. Chỉ đưa lên web sau khi có lợi ích xác nhận trên nhãn mới.

- Ngày 30/11/2026, xác minh metadata partner khớp 4.971/4.971 filename. Có 13.266 bản ghi người, 13.249 vị trí, 1.866 trường vật đang cầm có giá trị và 420 ảnh có `visible_text`. Không có trường quan hệ định danh giữa hai người. Phiên hiện tại của `/api/search` gửi cả câu vào `matcher.bonus`, chưa dùng tham số `details` của partner.
- Đối chứng B trên CPU giữ nguyên điểm ảnh và hợp top 200 của A. So khớp cả 88 vector điểm BM25 và hạng baseline, khóa trọng số, kiểm tra bằng phản ví dụ đổi người cầm, đổi đối tượng, ràng buộc hai vai khác nhau, và cách cắt cụm ở câu chỉnh camera. Lượt cuối có 55/88 câu tách được cụm người và 12/88 có cụm vật cầm. Cài đặt hiện tại lưu trong script benchmark.
- Ghép theo người tăng Hit@24 ở 30 giây từ **5 lên 9/22**, ở 60 và 90 giây lần lượt cùng **11/22** và **9/22** với baseline. Hit@100 ở 60 giây tăng **14→16/22**. Mở rộng lexical nâng trần pool ở 30 giây **15→18/22**, ở 90 giây **16→18/22**, nhưng top 24 không tăng. Giữ cấu hình thi hiện tại. Ba ca 60 giây còn ngoài pool để rà cho C là `seated-island`, `ext-dark-shirt-at-stove` và `ext-right-doorway`. Ba ZIP trong clone partner hiện là con trỏ LFS, chưa xác minh được manifest box thực tế.
- Chạy `python -m scripts.benchmark_kis_metadata --scores artifacts/kis_replay_20261129 --out artifacts/kis_metadata_20261130_final.json`, xây chỉ mục CPU khoảng 2,6 giây, RSS tăng quan sát khoảng 6,7 MiB, scorer p50/p95 5,0/30,2 ms. `pytest -q` qua **54 test**. Cả A và B dùng dữ liệu/model sẵn trên ổ D và 0 lượt API. [Bảng đối chứng và cách tái lập](../EXPERIMENTS_VI.md#metadata-theo-trường-và-theo-từng-người)

## C và D · Thử vùng ảnh và QA có bằng chứng

File kế hoạch đặt tên A/B/C và để QA ở mục riêng. Dưới đây dùng D để chỉ thực nghiệm QA.

1. Với C, kiểm gói region của partner và rà các ca còn ngoài pool. Chạy pilot có cùng encoder, cùng tập ảnh và cả ba nhánh toàn ảnh, ô chồng lấn, ROI. Đo hạng theo ca và kiểm xem lợi ích có còn khi chạy toàn tập. Ưu tiên dùng box/cache sẵn có. Chỉ cân nhắc đổi web nếu cải thiện và có đường lui.
2. Với D, dựng 24 câu có đáp án và ID ảnh từ Castle5000 theo nhóm trong file. So Qwen local với ảnh đúng cho sẵn và với ảnh đầu do CLIP + BM25 truy xuất. Chấm đúng, sai, bỏ qua, timeout theo nhóm. Đối chiếu các câu hai ảnh và câu thiếu chứng cứ với ngân sách 20 giây. Giữ xác nhận người thi.
3. Ghi bảng, giới hạn và quyết định vào README, nhật ký. Chạy test và kiểm tra Castle Local sau benchmark.

- Ngày 30/11/2026, trích manifest và box từ ZIP SigLIP 2 của partner tại `b317148` bằng khoảng byte, kiểm CRC và SHA-256, lưu 25 MB nén cùng 226 MB giải nén trên D. Gói có 160.000 box và khớp đủ 5.000 tên ảnh gốc. Trong 4.971 ảnh chỉ mục, 1.649 ảnh có box gắn nhãn người. Pilot dùng 100 ảnh gồm đích đã biết và ảnh nhiễu, 400 crop CLIP và cache ô chồng lấn sẵn. Tại 60 giây, Hit@24 theo thứ tự toàn ảnh / hai ô / box partner là **19/18/16 trên 22** trong pilot. Ba ca mục tiêu đều có hạng thấp hơn với ROI so với toàn ảnh. Sáu trong bảy ảnh đích thiếu box người. Không mở rộng build và giữ xếp hạng web hiện tại. [Phương pháp và kết quả C](../EXPERIMENTS_VI.md#pilot-vùng-ảnh-của-partner)
- D dùng `evaluation/qa_castle24.jsonl`, sáu nhóm bốn câu với ảnh và đáp án nội bộ. Trong 16 câu một ảnh có đáp án, Qwen 4B đạt **14 đúng / 0 sai / 2 bỏ qua** nếu được cho ảnh đúng và **8 đúng / 3 sai / 5 bỏ qua** với ảnh top 1. Hai cách gửi ảnh đôi cùng bỏ qua 4/4 câu cần trả lời, và cả hai nhận thiếu bằng chứng ở câu hỏi thứ tự thời gian. Không có timeout, không dùng API ngoài. [Kết quả QA và giao thức](../EXPERIMENTS_VI.md#đối-chứng-qa-một-ảnh-và-hai-ảnh)
- Thêm **Đối chiếu A/B** trên web với hai ảnh khác ID và ghi chú riêng. Chuyển task dọn ngữ cảnh A/B. QA một ảnh trả `unclear` nếu model viết lời từ chối hoặc đáp án phỏng đoán. Năm câu rõ ràng cần hai ảnh đều trả hướng dẫn dùng A/B trên app mới trong 6–26 ms. Mở bản kiểm ở **8005** với CLIP chạy CPU để chừa VRAM cho Ollama và phiên cũ đang hoạt động. `pytest -q` qua **56 test**. `scripts/smoke_browser.py --url http://127.0.0.1:8005 --expected-count 4971` qua **14 mục**, gồm hiển thị đúng hai ảnh, ghi chú giữ khi đóng/mở, dọn khi chuyển task và không có POST trong lúc đối chiếu. Chrome có 0 lỗi trang, 0 request ngoài local. [Hướng dẫn chọn ảnh A/B](../README_VI.md#nộp-qa-từ-castle-local)

## Xác minh encoder ở Castle Local và nhánh partner

- Ngày 30/11/2026, `/api/status` ở các cổng 8000, 8001, 8002, 8004 và 8005 đều trả checkpoint `ViT-B-32/laion2b_s34b_b79k`, cùng generation 4.971 ảnh và có metadata. Bản 8005 chạy text encoder CPU. Nhánh `ph` trên GitHub ở `10f6535` cũng lưu cấu hình đó.
- GitHub `main` ở `b317148`. Profile SigLIP 2 của partner nạp `ViT-SO400M-16-SigLIP2-384/webli` bằng thư viện `open_clip` khi bundle SigLIP 2 đã được tải đầy đủ. ZIP trong clone local vẫn là pointer LFS, nên launcher của clone chọn profile legacy. Toàn ảnh SigLIP 2 đã được thử bằng bộ benchmark riêng. [Cấu hình launcher partner](https://github.com/nguyenanfms/castle5000-image-retrieval/blob/b317148d59fc27790f76c072b8e154554e0e6f0b/tools/start_local.py#L198-L211) · [Đối chứng hai encoder](../EXPERIMENTS_VI.md#replay-lưới-kis-qua-bốn-mức-gợi-ý)

## Bật SigLIP 2 trên Castle Local

1. Xác minh baseline và tài nguyên local. Chốt bộ vector ảnh, tokenizer và checkpoint text theo cùng nguồn, đo text tower CPU để dành VRAM cho Qwen. Baseline qua 56 test, cả năm cổng đang trả CLIP ViT-B/32.
2. Dùng chung encoder SigLIP 2 với script benchmark và phục vụ SigLIP 2 + BM25 mặc định trên web. Giữ hai lựa chọn CLIP trong cùng app và dùng chung khóa ảnh để nộp. Kiểm tra file thiếu, khóa ảnh, bộ lọc, tìm ảnh tương tự và log tên phương pháp thực tế.
3. Chạy API và Chrome trên chỉ mục thật ở cổng riêng, đối chiếu với bộ 88 câu EN của benchmark và kiểm tra Qwen đang chạy. Ghi độ trễ, tài nguyên, cách chọn CLIP và cách khởi động vào README.

- Cấu hình `siglip2_dir` dùng vector partner, tokenizer Gemma và text tower `ViT-SO400M-16-SigLIP2-384/webli` có sẵn trên ổ D. `start.ps1` thêm thư mục dependency của bundle. Xác minh đủ 4.971 khóa ảnh, ẩn 21 ảnh `test_card` và cosine thấp nhất với vector text tham chiếu bằng **1,000000** khi làm tròn. Giữ CLIP + BM25 trong bộ chọn và báo chính xác tên mode cùng generation trong JSONL truy vấn.
- Lượt nạp text tower ban đầu lỗi Windows 1455 vì ánh xạ mặc định cần bộ nhớ ảo bổ sung. Dùng ánh xạ file chỉ đọc để nạp SigLIP 2. Sau 88 lượt SigLIP 2, OpenCLIP nạp toàn bộ checkpoint CLIP khi chuyển mode gây lỗi native ở `torch_cpu.dll`. Bản cuối đọc riêng text tower CLIP từ cache, giải phóng text tower còn lại khi truy vấn mới cần đổi mode, giữ cache vector câu hỏi và chỉ mục ảnh. Đã đổi qua lại hai encoder trên cùng tiến trình, kiểm tra tìm ảnh tương tự và kiểm QA thật. Qwen đang chạy trên GPU, trả **Xanh dương** cho ảnh laptop.
- 88 câu EN trả **88/88 danh sách top 24 đúng thứ tự** với benchmark và cùng hạng tốt nhất. Hit@24 ở 0/30/60/90 giây lần lượt `1/8/10/11` trên 22 ca. Lượt đầu nguội **43,76 giây**, p50/p95 sau nạp **1,095/1,480 giây**. Kết quả chuyển mode và QA ghi cùng báo cáo. Bản kiểm chạy bằng `scripts/start.ps1 -Port 8006`. [Hướng dẫn SigLIP 2](../README_VI.md#siglip-2-trên-ổ-d) · [Đối chiếu API local](../artifacts/siglip2_local_20261130.json)
- `pytest -q` đạt **58 test**. `python scripts/smoke_browser.py --url http://127.0.0.1:8006 --expected-count 4971` qua **15 mục**, gồm lựa chọn SigLIP 2 khi tải trang, chuyển CLIP, bộ lọc, log, A/B và nộp KIS/QA mock. Có 0 lỗi trang và 0 request ngoài localhost trong Chrome.

## Chốt encoder, model kiểm ảnh và cách đối chiếu A/B

1. KIS ưu tiên số ca từng thấy ảnh đúng trong top 24 và số ca thấy sớm qua các mốc. Đọc hạng của hai encoder trên cùng 88 câu, tính ca được/mất và bootstrap ghép cặp theo 22 ca. Kiểm tra độ trễ local.
2. QA chạy hai encoder trên cùng 16 câu một ảnh, dùng cùng Qwen và so riêng ID bằng chứng với đáp án. Qwen và Hydrogen dùng số checklist chung đã lưu. Giữ Qwen local ưu tiên khi đạt yêu cầu chi phí và quy trình xác nhận ảnh.
3. Rà nguồn ảnh A/B, thử hỏi từng vế trên đúng một ảnh rồi ghép bằng quy tắc đơn giản. Chỉ xem đây là thử nghiệm trên bốn cặp có đáp án và một cặp thiếu chứng cứ. Cập nhật quyết định dùng chính và cách đối chiếu vào tài liệu.

- Trên cùng 22 ca KIS, tính lần đầu thấy ảnh đúng trong top 24 cho CLIP và SigLIP 2. Đến 30 giây là **5/22 và 9/22**, qua cả bốn mốc **12/22 và 14/22**. SigLIP 2 thêm 4 ca, mất 2. CI ghép cặp theo ca cho chênh lệch qua bốn mốc là **−13,64 đến +31,82 điểm phần trăm**. Chốt SigLIP 2 + BM25 làm mặc định của bản 8006 và giữ CLIP + BM25 trong bộ chọn. [Hạng theo ca](../artifacts/encoder_selection_20261130.json)
- Chạy lại 16 câu QA một ảnh, cùng Qwen và từng encoder. Đúng ID bằng chứng trong top 24 là **6/16 với CLIP và 8/16 với SigLIP 2**. Điểm đáp án chữ với top 1 cùng **8 đúng / 3 sai / 5 bỏ qua**. Rà ảnh có trường hợp trùng đáp án chữ dù sai cảnh, như CLIP chọn `14_3132.jpg` cho Q06. Ảnh `08_527.jpg` do SigLIP 2 chọn có hành động được hỏi và bốn người, Qwen đếm ba.
- Đối chiếu checklist cũ trên 87 cặp chung. Qwen báo nhầm **14/70** ảnh âm, Hydrogen **0/70**. Qwen nhận được 11/12 ảnh dương, Hydrogen 9/12. p95 5,97 và 9,04 giây. Giữ Qwen local kiểm ảnh đã chọn. Gemini Hydrogen vẫn là tùy chọn có phí để gọi riêng. Chưa chạy QA 24 câu với Hydrogen.
- Mở trực tiếp 7 ảnh dùng cho các câu A/B và hai ảnh dễ lẫn của ca bồn rửa. Thử từng vế trên đúng một ảnh bằng Qwen rồi ghép theo quy tắc, đúng **3/4** trong 4,2–4,7 giây/cặp. Q20 bỏ qua và Q24 thiếu căn cứ thời gian. Bản thi giữ xác nhận của người thi và đối chiếu A/B thủ công. Kết quả lưu sau khi chạy `python .runtime/compare_qa_modes.py`, 0 lượt Gemini. [Kết luận và giới hạn](../EXPERIMENTS_VI.md#chọn-cấu-hình-chính-sau-đối-chứng) · [Báo cáo chạy local](../artifacts/qa_retrieval_and_pairs_20261130.json)
- Chốt cổng mặc định **8006** trong `scripts/start.ps1` và `python -m castle serve`. README mở đầu bằng địa chỉ và cấu hình chính. Gemini và luồng xử lý gợi ý cũ cần tùy chọn bật riêng khi khởi động. Kiểm tra cú pháp và đối số mặc định cho hai lệnh, **58 test** qua. Trên cổng chính, SigLIP 2 tìm được `day1_Kitchen_08_353`, Qwen local trả **Xanh dương** và mã lượt tìm có trong JSONL.

## Kế hoạch thử PE-Core offline ngày 30/11/2026

PE-Core là encoder truy vấn chữ–ảnh của Meta. Thử **PE-Core-B16-224** với ảnh toàn khung và quy trình tiền xử lý chính thức. Bản này xuất vector 1.024 chiều và text tower có ngữ cảnh 32 token. Sau khi tải model, cả dựng chỉ mục ảnh, mã hóa gợi ý và xếp hạng đều chạy trên máy. [Model card và mã mẫu của Meta](https://huggingface.co/facebook/PE-Core-B16-224)

Đã kiểm `/api/status` trên cổng 8006, `ready=true`, mặc định `siglip2_hybrid`, 4.971 ảnh. Đọc lại báo cáo replay có đủ 88 gợi ý và 4.950 ảnh đủ điều kiện sau khi ẩn 21 `test_card`. D còn khoảng 220 GiB, RAM rảnh khoảng 1,45 GiB và GPU RTX 3050 6 GB còn 323 MiB tại thời điểm kiểm tra. Đây là số đo tức thời. Dựng chỉ mục ở tiến trình riêng và chọn CPU/GPU sau khi đo lại tài nguyên. [Replay baseline](../artifacts/kis_replay_20261129/replay/report.json)

1. **Chạy pilot và khóa thiết lập.** Đặt checkpoint, tokenizer, dependency của pilot và cache trên D. Ghim phiên bản checkpoint và code tiền xử lý. Dùng ảnh thử thuộc các ca có nhóm người, vật nhỏ và vật sát mép. Kiểm tra mã hóa ảnh và câu đều thành công, vector hữu hạn và chuẩn L2, ghi peak RAM/VRAM và thời gian. Đếm token trước khi cắt trên 88 gợi ý, xác nhận cách tokenizer tính token đặc biệt. Nếu có câu vượt ngữ cảnh, giữ kết quả câu gốc và đo riêng biến thể câu rút gọn có giữ người, vật và vị trí. Hoàn thành khi pilot chạy lại được với cache và tắt mạng.
2. **Dựng chỉ mục PE theo manifest hiện có.** Mã hóa 4.971 ảnh một lần, nối hàng theo `key` và kiểm tra `item_name` trước khi xuất. Lưu ma trận L2 float32 ở `.runtime/pe-eval/` trên D, cùng manifest gồm checkpoint, generation nguồn, tiền xử lý và thứ tự khóa. Ma trận `4971 × 1024` chiếm khoảng 19,4 MiB, tính riêng vector. Hoàn thành khi đủ khóa duy nhất, không vector lỗi, không lệch ID và áp cùng danh sách 21 `test_card` khi xếp hạng.
3. **Replay bốn mốc 0/30/60/90 giây.** Mỗi gợi ý EN mã hóa một lần bằng text tower PE, lấy tích vô hướng với ma trận PE. Dùng cùng `hybrid()` và `bm25_match` đã lưu để đo PE + BM25. So PE, PE + BM25, SigLIP 2 + BM25, min-rank CLIP/SigLIP 2 hiện có và min-rank SigLIP 2/PE. Chỉ thử thêm ba encoder như một đối chứng. Min-rank lấy thứ hạng tốt nhất mỗi ảnh, phá hòa theo các hạng tiếp theo và thứ tự manifest. So tại cùng giới hạn K ứng viên, ghi riêng ca được và mất, Hit@24/48/100/200, lần đầu vào top 24, p50/p95 và bootstrap theo ca. Baseline ở 60 giây là **10/22 top 24, 16/22 top 100** với SigLIP 2 + BM25 và **11/22, 18/22** với min-rank CLIP/SigLIP 2. Ở 90 giây, top 100 lần lượt **14/22 và 12/22**. Hoàn thành khi chấm đủ 88 lượt, tái lập baseline từ điểm lưu và giải thích các ca có hạng đổi nhiều.
4. **Thử trên web cổng riêng nếu replay cho thấy lợi ích.** Thêm tùy chọn xếp hạng PE được chọn rõ ràng. Dùng text tower local, ưu tiên CPU để GPU phục vụ Qwen. Khi người thi nhập gợi ý mới, trả lưới theo mode đang chọn và ghi model, generation, query, task và từng hạng thực tế vào JSONL. Qwen kiểm một ảnh đã mở theo yêu cầu, người thi xác nhận nộp. Kiểm tra thêm gợi ý thứ năm, bộ lọc, QA, A/B, thiếu chỉ mục PE và nộp mock. Mục tiêu thử nghiệm là p95 tìm kiếm sau warmup khoảng 3 giây hoặc thấp hơn khi Ollama đang nạp Qwen. Xác nhận trên các sự kiện mới trước khi cân nhắc đổi mặc định. Nếu chỉ cải thiện độ phủ top 100, dùng kết quả cho nghiên cứu pool ứng viên.

Khi lập kế hoạch, đã xác minh baseline qua API cùng báo cáo đã lưu. Câu lệnh đọc baseline là `Invoke-RestMethod http://127.0.0.1:8006/api/status`.

### Triển khai PE-Core

1. **Baseline.** Cổng 8006 chưa có listener đầu phiên. Đã chạy lại bằng venv trên D, xác minh `ready=true`, SigLIP 2 + BM25 và 4.971 ảnh. `python -m pytest -q` qua 58 test.
2. **Tải model và pilot.** Code Meta ở commit `3e352cca660658d4b5c90f42a7808b11469e4c66`, checkpoint B16-224 ở revision `a16450b46fef32363459920c2685a1b4ef13dcd9`. Tải qua từng dải byte sau khi luồng tải đơn chậm. `einops==0.8.1` chỉ thêm trong `.runtime/pe-eval/deps`. Hoàn thành bước này khi SHA-256 đúng và pilot cho vector ảnh/chữ hợp lệ với mạng tắt ở Hugging Face.
3. **Lập chỉ mục và so sánh.** Lệnh `python -m scripts.benchmark_kis_pe` có ba bước `pilot`, `build`, `replay`. Hoàn thành khi 4.971 vector đối chiếu đúng khóa ảnh và replay đủ 88 gợi ý, tái lập mọi hạng baseline tới top 200. Chọn cấu hình theo lần đầu vào top 24, xem cả phần ca đạt và mất cùng chi phí phục vụ local.

- Cập nhật trong lúc tải. Checkpoint B16-224 là 1,79 GB, từng dải tải vượt timeout và bản tải qua HF Xet chưa ghi dữ liệu. Tạm dừng lượt B, ưu tiên checkpoint chính thức **S16-384** 348,85 MB, đầu vào 384 px, vector 512 chiều và cùng ngữ cảnh 32 token. Ghim revision `aabf3b990573d8114ae6e501b4697106beac8f19`. [Các cấu hình PE-Core](https://github.com/facebookresearch/perception_models/blob/main/apps/pe/README.md#perception-encoder-core)
- Tokenizer chính thức cắt **16/88** gợi ý, đều tại 90 giây. Câu dài nhất có 40 token tính cả hai token đặc biệt. Đã kiểm 16 bản rút thử đều dài 23–30 token. Khi replay các câu rút, chỉ đổi câu vào PE, dùng lại nguyên điểm BM25 và SigLIP 2 từ câu gốc. [Gợi ý rút gọn](../evaluation/kis_pe_short_hints.json)
- Đã xác minh baseline qua HTTP với truy vấn laptop QR, `day1_Kitchen_08_353` hạng 1. Lượt nguội đầu vượt timeout 75 giây trong lúc tải, lượt gọi lại thành công sau khi nạp. Đã kiểm mã replay tái lập hạng baseline của cả 88 câu tới top 200 với dữ liệu PE tổng hợp chỉ để kiểm logic.
- **Pilot S16-384 hoàn tất.** Checkpoint khớp SHA-256 chính thức. Lần đầu gặp lỗi tensor `meta` ở tần số tọa độ RoPE do cấu trúc vision khởi tạo ngoài state dict. Khởi tạo vision trên CPU trước khi nạp trọng số và chuyển CUDA đã xử lý lỗi. Lượt offline sau sửa trả 3 × 512 vector ảnh có chuẩn L2 và điểm ảnh–chữ hữu hạn. Text CPU p95 **0,077 giây** trên 88 gợi ý sau lần đầu. Sau khi chạy được pilot S, tiếp tục tải B theo dải có lưu phần đã nhận. [Pilot S](../artifacts/kis_pe-core-s16-384_20261130/pilot.json)
- **Chỉ mục và replay S16-384 hoàn tất.** Dựng đủ 4.971 × 512 vector trong 355,7 giây, CUDA peak allocated 302,08 MiB. Replay 88/88 lượt, xác minh hạng ba baseline đến top 200. SigLIP 2 + BM25 từng vào top 24 ở **14/22** ca, PE-Core S + BM25 và min-rank SigLIP 2/S đều **13/22**. Min-rank đẩy sớm ca điện thoại từ 60 xuống 30 giây và ca nhóm cạnh bếp từ 90 xuống 60 giây, nhưng đẩy ảnh đúng của ca ba vị trí từ hạng 14 xuống 26 tại 0 giây và mất ca này qua cả bốn mốc. Câu rút ở 90 giây nâng PE-Core S + BM25 từ 10 lên 11 ca tại mốc đó và giữ độ phủ bốn mốc 13/22. [Replay S](../artifacts/kis_pe-core-s16-384_20261130/report.json)
- Kiểm tra một ảnh và hai câu bằng `pe.CLIP` chính thức trên cùng máy. Cosine của bộ nạp theo tower và bộ nạp chính thức đều đạt 1,000000 khi làm tròn sáu chữ số. [Đối chiếu vector S](../artifacts/kis_pe-core-s16-384_20261130/parity.json)
- Kiểm tra QA của cổng 8006 trong lúc tải B gặp `model 'qwen3-vl:4b-instruct' not found`. Tiến trình Ollama do app khởi động trước đó đọc kho `D:\` và trả danh sách model rỗng. Kho `D:\OllamaModels` vẫn có manifest Qwen 2B và 4B và là giá trị của `OLLAMA_MODELS` tài khoản hiện tại. Công cụ duyệt lệnh đã chặn khởi động lại tiến trình đang chạy và khởi chạy Ollama ở cổng riêng. Kết quả dò tìm SigLIP 2 qua HTTP và replay encoder đã xác minh riêng.
- **B16-224 hoàn tất cả ba bước.** SHA-256 checkpoint khớp Meta. Pilot 3 ảnh và 88 gợi ý thành công. Build đủ 4.971 × 1.024 vector trong 188,8 giây, CUDA peak allocated 491,36 MiB. Replay 88/88 lượt, baseline trùng tới top 200. B + BM25 vào top 24 đến 30 giây ở **10/22** so với **9/22** và từng vào top 24 ở **13/22** so với **14/22** của SigLIP 2. B ghép SigLIP 2 đạt **14/22**, thêm ca sofa và mất ca ba vị trí. Text CPU p95 của lượt replay là **0,468 giây**. [Pilot B](../artifacts/kis_pe-core-b16-224_20261130/pilot.json) · [Replay B](../artifacts/kis_pe-core-b16-224_20261130/report.json)
- **Quyết định.** Giữ SigLIP 2 + BM25 cho 8006, lưu hai chỉ mục PE trên D và lệnh replay để đối chứng. Bổ sung README và bảng đánh giá. `python -m pytest -q` qua **58 test** sau khi sửa code. Cả hai lượt PE dùng 0 Gemini và 0 DRES thật. [Thực nghiệm](../EXPERIMENTS_VI.md#pe-core-offline-trên-castle5000)

## Khôi phục Qwen trên cổng 8006 ngày 30/11/2026

1. **Xác minh lỗi và kho model.** Ollama 0.40.19 ở cổng 11434 trả `models: []` và `404` cho `qwen3-vl:4b-instruct`. Tiến trình đang chạy nhận `D:\` từ môi trường cũ. Biến môi trường tài khoản đã trỏ tới `D:\OllamaModels`, nơi manifest và sáu blob của 4B đều đủ kích thước.
2. **Khôi phục dịch vụ đang chạy.** Thử junction cho hai thư mục trống ở gốc D. Ollama báo `bad manifest` dù PowerShell đọc được file qua junction. Hoàn nguyên junction, dùng manifest riêng và sáu hard link NTFS tới các blob tương ứng trong `D:\OllamaModels`. `fsutil hardlink list` xác minh cả hai đường dẫn dùng chung blob, tổng khoảng 3,34 GB dữ liệu trọng số được tái sử dụng. `/api/tags` và `/api/show` nhận model 4B. Kho mặc định của tài khoản vẫn là `D:\OllamaModels`. [Lỗi junction của Ollama trên Windows](https://github.com/ollama/ollama/issues/18921)
3. **Kiểm chứng trên dữ liệu thật.** `scripts/warm_review.ps1` nạp Qwen sau 15,2 giây, Ollama báo 100% GPU và ngữ cảnh 4.096. `/api/search` trên 8006 chọn đúng `day1_Kitchen_08_353` hạng 1 và ghi log. `/api/image/review` trả **Blue** trong 3,905 giây, **Xanh dương** trong 2,444 giây và `supported` trong 1,775 giây cho kiểm KIS cùng ảnh. Kiểm lại đáp án QA qua client JSON xác nhận tiếng Việt UTF-8. Cả 58 test dự án qua trong 18,93 giây. Không gọi Gemini hay DRES thật.

## Đồng bộ bản chính lên nhánh ph ngày 30/11/2026

1. Xác minh thư mục nguồn `D:\UIT\DS314\Final_Project` và checkout `castle5000-ph`. Checkout sạch, `origin/ph` ở `10f6535` trước khi đồng bộ.
2. Đưa source, giao diện, script, bộ ca nội bộ và tài liệu đủ điều kiện vào `Final_Project/` của nhánh `ph`. Bản clone trỏ `partner_repo_dir` tới thư mục cha, nơi repo đã có code BM25 của partner. Data, khóa, model, chỉ mục và cache nằm local.
3. Soát diff, chạy test trong checkout đã đồng bộ và kiểm luồng SigLIP 2 + BM25, Qwen trên dữ liệu thật với asset trên D. Sau khi push, đối chiếu commit local với ref `refs/heads/ph` trên GitHub.

- Đã kiểm checkout đã đồng bộ bằng `python -m pytest -q`, **58 test qua**. Khởi chạy app từ checkout trong tiến trình kiểm thử riêng với dữ liệu và model sẵn trên D. App nạp đủ 4.971 ảnh, dùng SigLIP 2 + BM25 và trả `day1_Kitchen_08_353` hạng 1, ghi lượt tìm vào JSONL và Qwen trả **Xanh dương**. Không gọi Gemini hoặc DRES thật. Đã soát danh sách file xuất bản và kiểm quy tắc ignore trước khi commit.
- Đã push commit `47bc843aae4ff523b0e86426062c80ec3d93ebd9` lên `origin/ph`. `git ls-remote` xác nhận GitHub trỏ đúng commit và checkout sạch. [Bản đã push](https://github.com/nguyenanfms/castle5000-image-retrieval/commit/47bc843aae4ff523b0e86426062c80ec3d93ebd9)

## Chạy trọn đợt thực nghiệm A, B, C và QA

1. **Khóa baseline và nhãn.** Kiểm cổng 8006, model local, kết quả test, generation, tập ảnh được phép hiện và phiên bản nhãn. Replay lại 88 lượt để khớp thứ hạng đã lưu trước khi so biến thể.
2. **A và B.** So lưới 20/24/48 dưới hai ngân sách trong file kế hoạch, đo thêm thời gian hiện thumbnail và viewport bằng trình duyệt local. Dùng cùng câu, pool, trọng số và BM25 để so B trên cả CLIP và SigLIP 2. Báo ca được/mất tại top 24/100/200, chi phí scorer và độ phủ qua các mốc.
3. **C và QA.** Đối chứng toàn ảnh, ô chồng lấn và box đã có, xem riêng ca còn thiếu đích sau B. Đo lại QA local theo từng nhóm với ảnh cho sẵn và ảnh do SigLIP 2 truy xuất, ghi đúng/sai/bỏ qua và thời gian. Kiểm hai ảnh và xác nhận DRES mock.
4. **Kiểm tra khả năng áp dụng.** So trên các ca mới được mô tả từ ảnh trước khi xem hạng. Đánh dấu rõ dữ liệu nhãn đã kiểm và mẫu sinh nháp. Chọn mặc định theo chất lượng cùng chi phí, ghi rõ các tiêu chí cần người dùng thật hoặc người gán nhãn thứ hai.

- Baseline qua **58 test**, API báo SigLIP 2 + BM25, Qwen 4B, 4.971 ảnh và 21 `test_card` ẩn. Replay A tái lập đúng SHA-256 của báo cáo đã lưu. B trên CLIP cũng tái lập 88 hạng phương pháp cũ. Trên SigLIP 2, B trùng baseline và có tín hiệu thăm dò tốt tại 30/60 giây.
- Khóa 19 cửa sổ mới sau khi xem ảnh mốc và láng giềng, trước khi mở báo cáo hạng. Chỉ cân nhắc đưa biến thể lên web nếu cải thiện lặp lại trên ca mới, giữ độ phủ ở các mốc và đáp ứng ngân sách. Nhãn mới do một người rà, nên các kết quả nhỏ vẫn cần người xác nhận độc lập. [Ca và nhãn mới](../evaluation/kis_new_windows_20261130.jsonl)
- **A.** Lưới 24 với tổng 24 ảnh phân biệt cho cùng kết quả khi dùng quota và lưới hiện tại trên cả hai tập, lần lượt 12/22 và 3/19. Chrome đo 36 lượt theo lưới 20/24/48, với p95 từ gửi câu đến thumbnail đầu khoảng 546 ms trên 12 lượt của lưới 24. Thử nghiệm này quan sát viewport bằng script. Đã thêm lựa chọn lưới 20/24/48 lên web.
- **B.** Trên 22 ca, SigLIP 2 cộng điểm theo người tăng Hit@24 tại 30/60 giây từ **8/10** lên **10/13**, tổng từng vào top 24 qua bốn mốc vẫn 14/22. Trên 19 ca mới, tăng từ **5 lên 9/19**, 4 ca thêm và 0 ca mất theo nhãn đã rà. Chọn triển khai làm mode `siglip2_people` trên bản thử **8008**. Python **58 test qua**, live **76/76 top 24** đúng thứ tự benchmark, cold 14,95 giây và p95 HTTP sau nạp **0,402 giây**. Chrome 16 mục, 0 lỗi trang và 0 request ngoài localhost. SigLIP 2 + BM25 là mặc định.
- **C.** Trong pilot 100 ảnh có chứa ảnh mốc, SigLIP 2 toàn ảnh và ghép thêm box CLIP cùng 21/22 top 24 tại 60 giây. Trong 3 ca B còn thiếu đích, toàn ảnh 3/3 và có box 2/3. Chọn kênh toàn ảnh.
- **QA.** Chạy lại 24 câu với SigLIP 2 và Qwen. Cho đúng ảnh, Qwen trả đúng 14/16, còn lấy top 1 đúng 8/16. Câu hai ảnh cùng lượt đúng 0/4, tách hai vế đã soạn đúng 3/4. Trên web 8008 Qwen trả đúng màu màn hình laptop, A/B và xác nhận QA qua DRES mock.
- Đã chuẩn bị 240 cửa sổ nháp để rà. Bộ đã thử gồm 22 ca cũ và 19 ca mới. Đo tương tác với người thi, ghim thủ công và đối chiếu nhãn độc lập còn là phần cần người tham gia. [Bảng đầy đủ và báo cáo từng lượt](../EXPERIMENTS_VI.md#đợt-thực-nghiệm-theo-kế-hoạch-ds314)
- **Rà trước khi đưa B vào kiến trúc chính.** So H@5 và H@100 trên cả hai tập. B không giảm số ca top 5 ở các mốc đã đo, nhưng một ca bếp trống hai thớt tụt từ hạng 68 xuống 115 tại 60 giây trên bộ cũ. Chạy 16 câu QA một ảnh qua hai mode trên 8008 với cùng Qwen, tái sử dụng lời đáp đã đo nếu ảnh đầu giống nhau. Có 5 ca đổi ảnh top 1. B nâng số ảnh đúng ID trong top 24 từ 8 lên 9, nhưng kết quả đáp án đổi từ **8 đúng / 3 sai / 5 bỏ qua** thành **8 đúng / 4 sai / 4 bỏ qua**. Đủ bằng chứng cho tùy chọn B khi tìm KIS. Chuyển mặc định cần rà độc lập ca tăng/mất và kiểm thêm trên đề của người thi. [QA đối chứng hai mode](../artifacts/kis_experiment_plan_20261130/qa_base_vs_people.json)

## Đưa chế độ theo người vào bản chính 8006

1. Kiểm tra cổng sau khi mở máy. Cổng 8006 trống và Ollama 11434 nhận Qwen3-VL 4B. Khởi động qua `scripts/start.ps1` với asset trên D.
2. Xác minh cổng 8006 nhận **4.971 ảnh**, ẩn **21 test card**, mặc định `siglip2_hybrid` và có lựa chọn `siglip2_people`. Thử cùng câu trên hai mode, ảnh `12_1222.jpg` từ hạng **36** lên **24**. JSONL ghi đúng mode và hạng.
3. Qwen nạp sau **14,3 giây** và trả **Xanh dương** cho QA trên ảnh laptop QR thật. Chrome qua **16 mục**, có bộ chọn theo người, A/B và xác nhận KIS/QA mock. Có 0 lỗi trang và 0 request ngoài localhost. `python -m pytest -q` qua **58 test**. [API trên 8006](../artifacts/kis_experiment_plan_20261130/release_8006_validation.json) · [Chrome trên 8006](../artifacts/kis_experiment_plan_20261130/release_8006_browser.json) · [Cách chọn chế độ](../README_VI.md#tìm-ảnh-theo-từng-người)

## Đồng bộ bản thi có tìm theo người lên nhánh ph

1. Kiểm tra bản chính 8006 nạp 4.971 ảnh, có tùy chọn theo người và Qwen local. Xác minh nhánh `ph` đang ở `47bc843` trước khi đồng bộ.
2. Đồng bộ source, các ca kiểm thử nội bộ, benchmark và tài liệu ngày thi. Giữ cấu hình repo partner tương đối theo thư mục checkout.
3. Soát diff và test trong checkout, đối chiếu thật một truy vấn KIS và một câu QA. Push nhánh `ph` và xác nhận ref GitHub.

- Checkout đã đồng bộ qua **58 test**. Chạy app thử từ checkout bằng asset trên D, xác minh 4.971 ảnh, 21 test card ẩn, mặc định SigLIP 2 + BM25 và có lựa chọn theo người. Thử KIS `12_1222.jpg` từ hạng **36 lên 24** và QA laptop QR trả **Xanh dương**. Soát 21 file nguồn và tài liệu thay đổi trước commit. [Checklist trước giờ thi](../README_VI.md#kiểm-tra-trước-giờ-thi)
- Push thành công commit `1cb1541299d2c92a9cdd2214bf0d09c708c053ec` lên `origin/ph`. GitHub trỏ đúng commit, checkout sạch. Bản chính 8006 đang báo sẵn sàng, có chế độ theo người và QA bằng Qwen local. [Bản đã push](https://github.com/nguyenanfms/castle5000-image-retrieval/commit/1cb1541299d2c92a9cdd2214bf0d09c708c053ec)

## 01/12/2026 · Kết nối buổi test trước giờ thi

- Khởi động bản chính bằng `scripts/start.ps1` trên cổng 8006. `/api/status` xác nhận 4.971 ảnh, `siglip2_hybrid`, metadata theo người và Qwen3-VL 4B qua Ollama. Chế độ tự nộp tắt.
- Gọi `/api/search` với mô tả laptop hiện mã QR trong bếp. `day1_Kitchen_08_353` đứng hạng 1. Lượt đầu mất 109,43 giây sau khi khởi động. Sau khi nạp model, câu diễn đạt khác cũng đưa ảnh đích lên hạng 1 trong 452 ms. Đã kiểm tra bản ghi truy vấn và hạng trong JSONL. `/api/image/review` trả **Xanh dương** sau 3,42 giây.
- Kết nối HTTPS tới máy chủ DRES thành công. Endpoint liệt kê buổi thi trả HTTP 401 khi gọi chưa có phiên. Người dùng đăng nhập ngay trên Castle Local, chọn buổi test đang `ACTIVE` rồi bấm **Cập nhật task**.
- Rà ca QA02 trên local. Dán nguyên đề tiếng Việt vào `/api/search` với `siglip2_hybrid`, `k=200` không thấy hai ảnh đối chiếu `17_1001.jpg` và `16_3161.jpg`. Mô tả `a man in a blue jersey holds up a red cutting board, cream and navy horizontal striped sweater seen from behind` đưa `17_1001.jpg` lên hạng 1. Cả hai ảnh có người áo xanh đeo camera cầm thớt đỏ, người áo sọc ngang quay lưng và tổng cộng 4 người. Qwen3-VL cũng trả 4 trên `17_1001.jpg`. Chưa đối chiếu với nhãn chính thức của buổi test.
- Kiểm tra riêng cách diễn đạt QA02 qua `/api/search` trên 8006, `k=200`, không lọc. Câu tiếng Anh đầy đủ của người dùng xếp `17_1001.jpg` hạng 27 với SigLIP 2 + BM25, hạng 33 với chế độ theo người và ngoài top 200 với SigLIP 2 thuần. Bỏ riêng `and a head-mounted camera` lên 4. Thêm màu áo sọc vào câu gốc lên 3. Rút gọn giữ mọi chi tiết lên 18. Câu đã tối ưu đạt hạng 1 với BM25 và hạng 26 nếu chỉ dùng SigLIP 2. Câu gốc dùng 38/64 token, tính cả EOS. Kết quả từng biến thể lưu tại `.runtime/qa02-1201/query-ablation.json`.

## Xếp lại ứng viên bằng Qwen local

1. Xác minh 8006 và tái chạy QA02. Hoàn thành khi thấy lại ảnh `17_1001.jpg` hạng 27 với câu tiếng Anh đầy đủ và xác định độ sâu cần kiểm.
2. Đo Qwen trên nhóm ảnh có cả ảnh khớp và ảnh dễ nhầm. Hoàn thành khi biết nhóm ảnh xử lý được trong ngân sách và đầu ra ánh xạ đúng về ứng viên.
3. Tích hợp nút xếp lại theo yêu cầu, giữ lưới tìm kiếm dùng được khi Qwen bận hoặc gặp lỗi. Hoàn thành khi API, trạng thái giao diện và log kiểm thử qua.
4. Mở bản thử trên 8007, chạy câu QA02 và các ca ảnh thật, đo hạng trước/sau và thời gian. Giữ phiên 8006 đang chạy để người dùng tiếp tục buổi test.

- Baseline QA02 được tái lập ở hạng 27. Thử tám ảnh trên một lưới cho thấy Qwen báo khớp sai và đánh giá ảnh `17_1001.jpg` chỉ khớp một phần. Kiểm từng ảnh với danh sách điều kiện tránh nhầm đó trên nhóm thử. Chọn ba độ sâu 8, 16 và 32. Endpoint `/api/search/rerank` dùng cùng shortlist, lưu hạng cũ và mới vào JSONL, và chạy song song với việc người dùng duyệt lưới.
- Lượt Chrome đầu tiên bắt được lỗi Qwen trả sai số nhãn. Sửa JSON schema để buộc đúng số mục theo danh sách điều kiện. `python -m pytest -q` đạt 59 test sau khi sửa, có fixture kiểm số ảnh mỗi request, giới hạn độ sâu và liên kết log.
- Chạy Chrome trên 8007 sau khi sửa với ba ca KIS đã gán nhãn nội bộ, cùng câu ở mốc thứ ba. Kiểm tám ảnh đưa ca chỉnh camera từ hạng 4 lên 1 trong 18,10 giây và ca điện thoại sát mép từ 7 lên 1 trong 18,74 giây. Ca laptop QR giữ hạng 1 trong 17,69 giây. Ba ca dùng để kiểm luồng và định thời, chưa đủ để đo mức cải thiện chung.
- QA02 trên Chrome sau khi sửa, cổng 8007. Qwen kiểm 32 ảnh trong 55,31 giây, đưa ảnh đối chiếu `17_1001.jpg` từ 27 lên 8. Một số ảnh ở vị trí cao vẫn được model báo khớp dù chi tiết lệch. JSONL khớp đúng thứ tự lưới và mã lượt tìm gốc. Khi mô phỏng lỗi 504, lưới giữ nguyên, nút có thể dùng lại và khi sửa truy vấn thì nút của lượt cũ được ẩn. Cổng 8006 tiếp tục phục vụ phiên trước. [Hướng dẫn sử dụng](../README_VI.md#xếp-lại-ứng-viên-bằng-qwen-local)
- QA02 với câu viết chỉ từ đề, không thêm màu áo ngoài đề. Gọi `/api/search` trên 8007 với `k=200`, không lọc. Cụm `facing away from the camera` cho `17_1001.jpg` hạng 19 với `siglip2_hybrid`, hạng 13 với chế độ theo người và ngoài top 200 với SigLIP 2 thuần. Chỉ đổi cụm đó thành `seen from behind` lên hạng 6. Câu ngắn hơn giữ quan hệ áo xanh cầm thớt và áo sọc nhìn từ sau lên hạng 5. Kiểm ảnh top 1 `15_1501.jpg`, người áo xanh cầm khăn và người áo xám cầm thớt. Metadata của ảnh `17_1001.jpg` mô tả người áo xanh cắt trên thớt dù ảnh thấy anh đang nâng thớt.

## Rà soát metadata Castle5000

1. Đối chiếu mọi ảnh với JSONL gốc. Hoàn thành khi có thống kê ánh xạ, schema và các trường cần rà theo từng ảnh.
2. Xem ảnh gốc của nhóm QA02, các frame gần và ảnh đứng cao dễ nhầm. Chỉ sửa những trường có bằng chứng nhìn thấy, lưu các sửa đổi theo mã ảnh và tạo bundle riêng.
3. Nạp bundle bằng bộ đọc đang dùng, kiểm giữ số ảnh và tập test card, rồi so cùng truy vấn QA02 và bộ KIS độc lập trên cả hai bundle. Giữ phiên đang chạy trong lúc thực nghiệm.

- Đã giải mã đủ 5.000 ảnh, khớp 5.000 dòng với schema của partner, không thiếu, trùng hay lệch mã. Kiểm bằng ảnh xác nhận đủ 50 test card đã gắn nhãn. Đối chiếu pixel của toàn bộ 4.950 ảnh scene với 50 test card không tìm thêm ảnh nghi là test card cùng mẫu. Kiểm tra các trường phát hiện 131 ảnh có `holding` trong mô tả hành động nhưng danh sách vật cầm trống. Đây là các trường cần xem ảnh. [Audit theo từng ảnh](../artifacts/metadata_audit_20261201/audit.json)
- Rà nhóm 35 ảnh của QA02 gồm ảnh xếp cao và frame lân cận. Sửa 9 bản ghi đã đối chiếu ảnh gốc, gồm 7 frame có người áo xanh thật sự nâng thớt và 2 frame dễ nhầm. Lưu giá trị trước/sau và hash ảnh ở `artifacts/metadata_audit_20261201/reviewed-changes.json`. Bundle `.runtime/partner_metadata/reviewed-20261201` nạp được 4.971 ảnh chỉ mục và giữ đúng 21 test card ẩn. Metadata nguồn giữ nguyên SHA-256. Việc đối chiếu người, vật và hành động bằng mắt mới thực hiện theo nhóm ưu tiên.
- So `SearchIndex` dùng chung ma trận SigLIP 2 trên hai bundle. Với SigLIP 2 + BM25, câu tiếng Anh đầy đủ của QA02 đưa `17_1001.jpg` từ hạng 27 lên 1. Câu viết lại chỉ dựa vào đề đưa frame khớp sớm nhất từ 19 lên 1, và `17_1001.jpg` từ 19 lên 2. Replay 88 lượt gợi ý KIS trên 22 ca giữ Hit@24 **30/88** và Hit@100 **44/88**. Hit@5 đổi **20 → 19**, ca điện thoại đi qua ở mốc cuối từ 5 xuống 6. Chế độ theo người giữ Hit@5 **24/88** và Hit@24 **36/88**. Bản sửa là bundle thử nghiệm, cổng 8006 và 8007 tiếp tục phục vụ cấu hình gốc. [Đối chứng trước/sau](../artifacts/metadata_audit_20261201/rank-comparison.json)

## Đối chiếu 131 ảnh có hành động cầm đồ

1. Khóa danh sách 131 mã ảnh từ audit và xác định từng người có hành động `holding` nhưng thiếu vật cầm. Hoàn thành khi mỗi trường cần kiểm có ảnh và bản ghi tương ứng.
2. Xem từng ảnh, phóng to khi cần. Hoàn thành khi mỗi trường có kết luận và căn cứ, bổ sung tên vật nếu nhìn rõ hoặc sửa mô tả hành động nếu đó là tư thế tay.
3. Ghép các sửa đổi đã xác nhận vào bundle có 9 sửa đổi QA02. Hoàn thành khi bộ đọc nạp đủ 5.000 mã ảnh, so diff đúng phạm vi và chạy lại 88 lượt KIS cùng truy vấn QA02.

- Đối chiếu đủ **131 ảnh và 150 trường theo người**. Bổ sung vật cầm cho **131 trường trên 116 ảnh**, sửa **14 mô tả hành động** và chuyển **5 mô tả chưa đủ bằng chứng** về tư thế quan sát được, giữ `holding` trống. Lượt Qwen đối chiếu bổ sung trả đúng chỉ số người ở 70/131 ảnh. Giá trị cuối lấy từ việc xem từng ảnh và vùng phóng to. [Kết luận theo ảnh và người](../artifacts/metadata_audit_20261201/holding-review/visual-review.json)
- Bundle `.runtime/partner_metadata/reviewed-holding-20261201` nạp đủ 5.000 mã ảnh theo schema partner và giữ các sửa đổi QA02. So diff với bundle QA02 xác nhận đúng 131 ảnh đã sửa. So với nguồn có tổng 140 bản ghi thay đổi. Giữ nguyên hash hai bundle trước, 4.971 ảnh chỉ mục và 21 test card ẩn. Rà lại quy tắc `holding` trong mô tả với danh sách vật cầm rỗng cho 0 bản ghi. [Diff từng trường](../artifacts/metadata_audit_20261201/holding-review/changes.json)
- `python -m pytest -q` đạt **59 test**. QA02 tiếng Anh đầy đủ giữ `17_1001.jpg` hạng 1 với SigLIP 2 + BM25. So với bundle có 9 sửa đổi QA02, replay 88 lượt KIS giữ Hit@5/24/100 của chế độ mặc định **19/30/44**. Chế độ theo người giữ Hit@5/24 **24/36**, giảm Hit@100 **48 → 47** vì ca `camera-edge` ở mốc đầu từ 95 xuống 107. Bundle hiệu chỉnh được lưu riêng và phiên trên 8006/8007 vẫn chạy với cấu hình trước. [Đối chứng ba bundle](../artifacts/metadata_audit_20261201/holding-review/rank-comparison.json)

## Bản local dùng metadata đã hiệu chỉnh

- Mở [Castle Local 8008](http://127.0.0.1:8008/) với `.runtime/serve_reviewed_holding_8008.py`, đọc bundle `reviewed-holding-20261201`. Khi khởi động, 8006 và 8007 không lắng nghe. `/api/status` xác nhận 4.971 ảnh có metadata, 21 test card ẩn, SigLIP 2 + BM25 mặc định và nút xếp lại bằng Qwen local. Qwen nạp sau 11,3 giây.
- Kiểm tra `/api/search` trên 8008. Câu tiếng Anh đầy đủ của QA02 xếp `17_1001.jpg` hạng 1 sau lượt nạp SigLIP 2 đầu tiên trong 87,1 giây. Thử bản rút gọn riêng sau khi nạp cũng đưa ảnh hạng 1 trong 1,4 giây. API ảnh và ghi log đều hoạt động.

## Dọn bản thử sau buổi thi · 02/12/2026

1. Chốt bundle metadata đã hiệu chỉnh trong cấu hình chính và kiểm tra index nạp được.
2. Dọn các launcher, asset và ảnh chẩn đoán chỉ dùng cho bản thử. Giữ mã nguồn, ảnh gốc, index, log thi và kết quả đã dùng trong báo cáo.
3. Xử lý Ollama theo cấu hình người dùng chọn và chạy lại bản cuối trên cổng 8008.

## Lệnh tiếp tục

```powershell
cd D:\UIT\DS314\Final_Project
& D:\UIT\.venvs\ml-gpu\Scripts\python.exe -m pip check
.\scripts\doctor.ps1
& D:\UIT\.venvs\ml-gpu\Scripts\python.exe -m unittest discover -s tests -v
```

## 26/12/2026 · Kiểm tra bàn giao nhánh ph

- `scripts/bootstrap.ps1` chuẩn bị venv CPU trong checkout mới, tải hai gói ảnh và chỉ mục từ Git LFS, giải nén bằng `scripts.prepare_release`, cài dependency và tạo chỉ mục CLIP dự phòng. Có đường tải qua GitHub khi Git LFS gián đoạn. Gói SigLIP 2 dùng checkpoint và tokenizer công bố, xác minh SHA-256 khi tải. README ở root dẫn đến hướng dẫn Castle Local trên cổng 8008.
- Đã tải đủ hai gói LFS chính thức, kiểm SHA-256 và đối chiếu CRC 5.000 ảnh nguồn cùng sáu tệp cần trích từ gói SigLIP 2. Đã tải checkpoint công bố đủ 4.544.235.176 byte và tokenizer, cả hai khớp SHA-256. Tải checkpoint nối tiếp được sau khi đường truyền gián đoạn.
- Venv mới Python 3.12.16 với PyTorch 2.16.0 CPU, OpenCLIP 3.3.0, Faiss và SentencePiece cài thành công. `pip check` đạt. `setup.ps1` và doctor đọc được đủ 5.000 ảnh, loại 29 ảnh và không có mã DRES trùng hoặc chưa nhận dạng.
- Đã clone lại `ph` từ GitHub, chạy bootstrap với gói LFS chính thức và chỉ mục dự phòng đã có, rồi chạy `start.ps1` với checkpoint vừa tải. HTTP báo `siglip2_hybrid` với metadata đủ 4.971 ảnh và 21 test card được ẩn. Cosine nhỏ nhất của phép đối chiếu text encoder là `1.000000`, câu laptop QR trả `day1_Kitchen_08_353` hạng 1. Đã kiểm ảnh thu nhỏ, ảnh lân cận, log JSONL, nộp KIS và QA thủ công qua DRES mock. 59 test đạt. Kiểm ảnh và QA bằng Qwen cần cài Ollama và tải model riêng.
- Đã dựng chỉ mục CLIP từ đầu, không dùng vector đã tính, trên CPU bằng model ViT-B/32 công bố. Dựng đủ 4.971 ảnh với 0 lỗi trong 1.058,32 giây, gồm bước tải model. Tìm thử bằng CLIP + BM25 trên chỉ mục vừa dựng cũng trả `day1_Kitchen_08_353` hạng 1.

## 26/12/2026 · Hướng dẫn Castle Local cho người nhận

- README ở gốc và hướng dẫn tiếng Việt trình bày một cấu hình Castle Local trên nhánh `ph`. Các mục vận hành gồm cài trên Windows, mở cổng 8008, luyện KIS và QA, gửi DRES, bật Qwen và đối chiếu hạng từ log.
- Đã kiểm tra đường dẫn, liên kết mục, tên nút trên giao diện và đối số lệnh chấm log. Lệnh chấm log dùng `.venv` trong thư mục clone. `git diff --check` đạt.

## 28/12/2026 · README theo yêu cầu nộp đồ án

- README ở gốc ghi thành viên theo bìa báo cáo, yêu cầu môi trường, bootstrap và nguồn dữ liệu, lệnh dựng chỉ mục, truy vấn, demo KIS và QA, lệnh chấm log và ví dụ đầu ra.
- Kiểm cú pháp 5 khối PowerShell. Chạy ứng dụng từ mã nhánh `ph` với dữ liệu và chỉ mục local, xác nhận `08_353.jpg` hạng 1, hai lượt nộp KIS và QA được DRES mock ghi nhận, và lệnh chấm log trả `best_rank=1`, `hit_at_5=1`. Rà mẫu khóa API phổ biến trong tệp Git theo dõi, kiểm tra Git bỏ qua `.env` ở gốc và trong `Final_Project`.
