# Thực nghiệm Castle5000 cho DS314

[Hướng dẫn vận hành ngày thi](README_VI.md) · [Nhật ký giả thuyết](notes/EXPERIMENTS.md) · [Tiến độ](notes/PROGRESS.md)

Các phép đo dưới đây thuộc bản local ngày **29/11/2026**. Mốc bàn giao GitHub ngày 28/11 là nhánh `ph`, commit `10f6535`. Số đo trên ảnh tổng hợp, chọn trong nhóm ứng viên và checklist theo từng ảnh dùng các giao thức riêng. [Mốc bàn giao](https://github.com/nguyenanfms/castle5000-image-retrieval/tree/10f6535/Final_Project)

## Độ trễ toàn trình với Hydrogen

Đo `POST /api/dres/auto/prepare` qua FastAPI với DRES mock và API Gemini thật. CLIP đã nạp. Dùng CLIP + BM25, Hydrogen `LOW`, checklist, ngân sách 20 giây và tối đa bốn lượt song song. Đưa các dòng gợi ý tích lũy vào route ở bốn mốc `0/30/60/90` cho 22 ca. Lượt kết thúc sau hạn vẫn được tính trong độ trễ. Báo cáo JSON lưu số request, mã HTTP và lỗi theo từng lượt. [Dữ liệu 88 lượt và 8 lượt 503](artifacts/kis_gemini_pipeline.json)

| Kịch bản | Lượt | p50 / p95 | Hết hạn kiểm chứng | Có đề xuất |
|---|---:|---:|---:|---:|
| Cấu hình hiện tại | 88 | 20,024 / 20,047 giây | 75 | 2 |
| 503 giả lập ở lượt chọn trong tám ảnh | 8 | 19,203 / 20,027 giây | 3 | 2 |

Toàn bộ 88 lượt có kết quả truy xuất. Trong 13 lượt kiểm chứng kết thúc trong hạn, p50/p95 là **16,517/18,351 giây**. Dự phòng được gọi ở **16/88** lượt tự nhiên và **8/8** lượt 503 giả lập. Trong nhóm giả lập, cả tám request Flash-Lite đều trả HTTP 200. Các lượt thật chạy song song trên một máy. p95 sát 20 giây cho thấy nhiều lượt dừng ở giới hạn thời gian, và kết quả này không ước lượng độ trễ của một người thi gửi tuần tự.

| Mốc | Đích trong top 24 theo nhãn cửa sổ | Hết hạn kiểm chứng |
|---|---:|---:|
| 0 giây | 0/22 | 12/22 |
| 30 giây | 7/22 | 22/22 |
| 60 giây | 8/22 | 20/22 |
| 90 giây | 8/22 | 21/22 |

Bước tạo truy vấn Hydrogen trả HTTP 200 lần đầu có p50/p95 **3,170/10,023 giây**. Trong 75 lượt hết hạn, request cuối đang chọn từ tám ảnh ở 28 lượt, đối chiếu hai ảnh ở 4 lượt, tách điều kiện ở 19 lượt và kiểm checklist trên một ảnh ở 24 lượt. Việc trả ứng viên ngay sau truy xuất và thử Flash-Lite cho bước viết lại là hai hướng cần đo riêng. Ở bản hiện tại, khi web chờ kiểm chứng, vẫn có thể tìm trực tiếp bằng mô tả EN.

```powershell
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m scripts.benchmark_kis_pipeline --live --pipeline-only
```

## Xếp lại top 100 ở mốc 60 giây

Dùng một mô tả EN cố định cho mỗi ca. Truy xuất theo min-rank của CLIP + BM25 và SigLIP 2 + BM25. Lọc `test_card` và các ảnh thiếu mã hoặc trùng mã, rồi lấy 100 ứng viên. Flash-Lite `MINIMAL` chấm mỗi ảnh từ 0 đến 3. Các ảnh đồng điểm giữ thứ tự truy xuất. Hydrogen `LOW` gọi một lần trên tám ảnh đầu sau xếp lại. Cả hai model được đo riêng và chạy với schema JSON. Phần chọn của Hydrogen dùng tám ảnh, còn top 12 và top 20 được dùng để đo độ phủ. Benchmark giữ tối đa 16 request Flash-Lite cùng lúc.

```powershell
$env:HF_HUB_OFFLINE = '1'
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m scripts.benchmark_kis_cascade --stage shortlist
# Chi phi Paid. 22 ca x 100 request Flash-Lite va toi da 22 request Hydrogen.
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m scripts.benchmark_kis_cascade --stage cascade
```

Các lệnh dùng assets SigLIP 2 và mô tả BM25 đã tải. Lượt shortlist chỉ chạy local. Lượt Paid cần `GEMINI_API_KEY` và quyền đã xác nhận để gửi ảnh. [Cấu hình và cách tái lập SigLIP 2](#đối-chứng-siglip-2-của-partner)

| Cấu hình ở 60 giây | Hit@8 | Hit@12 | Hit@20 | Hit@100 |
|---|---:|---:|---:|---:|
| CLIP + BM25 | 8/22 | 8/22 | 11/22 | 14/22 |
| Min-rank hai encoder trước Flash-Lite | 7/22 | 9/22 | 9/22 | 18/22 |
| Min-rank sau Flash-Lite | 11/22 | 12/22 | 14/22 | 18/22 |

So theo cặp với CLIP + BM25 ở top 8, xếp tầng thêm ba ca và giữ tám ca baseline đã tìm được. 11 ca trượt ở cả hai cấu hình. Sign test hai phía cho ba cặp bất đồng có `p = 0,25`. Hydrogen chọn ảnh thuộc nhãn cửa sổ ở **10/22** ca, chọn ảnh ngoài nhãn ở **8/22** ca và bỏ qua **4/22**. Nhãn cửa sổ bao phủ phần đã rà của kho ảnh. [Hạng từng ca, điểm và phản hồi](artifacts/kis_gemini_top100_cascade.json)

Flash-Lite trả HTTP 200 ở cả **2.200/2.200 request**. p50/p95 mỗi request là **1,914/2,883 giây**. Trong cửa sổ 60 giây bận nhất, ghi nhận **326 request** và **392.664 token đầu vào** theo metadata API. Đợt này giới hạn 16 request đồng thời. Độ trễ p50/p95 cho nhóm 100 ảnh là **13,369/17,152 giây**. Cộng với lần Hydrogen chọn, p50/p95 theo ca là **21,340/26,050 giây**. Số này chưa gồm viết lại và truy xuất. Web giữ CLIP + BM25, checklist Hydrogen và tối đa tám ảnh ở bước chọn.

Trong phần giao giữa top 100 với hai nhóm mốc 60 giây đã rà kỹ, Flash-Lite cho điểm tối đa ở **2/3** ảnh dương và **3/13** ảnh âm. FPR của mẫu con ở ngưỡng `score = 3` là **23,1%**, Wilson 95% **8,2–50,3%**. Cần rà thêm ảnh âm ngoài nhóm này để ước lượng FPR trên toàn top 100.

## Đo riêng checklist Hydrogen

Một lượt Hydrogen `LOW` tách điều kiện từ đề 90 giây cho mỗi ca. Sau đó chạy checklist của web trên từng frame đã rà, tắt fallback để quy kết kết quả cho đúng model. Bộ có 12 cặp dương, 78 cặp âm và 6 cặp chưa rõ. Các cặp chưa rõ được chấm để phục vụ rà lỗi. TPR/FPR dùng cặp dương và âm đã chấm được, còn lỗi API được báo riêng.

```powershell
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m scripts.benchmark_kis_cascade --stage checklist
```

| Nhãn | Đã thử | Có kết quả | Checklist chấp nhận | Tỷ lệ và Wilson 95% |
|---|---:|---:|---:|---|
| Dương | 12 | 12 | 9 | TPR 75,0% · 46,8–91,1% |
| Âm | 78 | 70 | 0 | FPR 0,0% · 0–5,2% |
| Chưa rõ | 6 | 5 | 0 | Rà riêng |

Tách điều kiện thành công cho 12/12 ca. Trong 96 lượt kiểm ảnh, có sáu phản hồi model không đọc được theo schema và ba timeout. p50/p95 kiểm một ảnh là **6,211/9,035 giây** trên 87 lượt có kết quả, chưa gồm bước chọn ảnh và tách điều kiện. Qwen từng chấp nhận 4/12 cặp dương và 1/78 cặp âm với giao thức cũ. Hydrogen từ chối `11_925.jpg` trong hai lượt checklist dùng hai đề khác nhau. Lựa chọn ảnh trước đây cho ca `island-sink` vẫn được lưu để người thứ hai rà độc lập. [Báo cáo checklist](artifacts/kis_checklist_hydrogen.json) · [Ảnh rà độc lập](artifacts/kis_blind_review/anh_ung_vien.pdf) · [Phiếu chấm](artifacts/kis_blind_review/phieu_ra_nhan.csv)

## Kiểm một ảnh qua Ollama

Bản local cho phép kiểm ảnh đang mở trong gallery. Route `/api/image/review` gửi riêng ảnh được chọn tới Ollama và dùng đầu ra JSON để hiện kết quả KIS hoặc gợi ý QA. Người thi vẫn chọn và xác nhận bài. Thử nghiệm dùng cùng 96 cặp ảnh đã rà và câu KIS mốc 90 giây. Ollama kiểm mô tả trong một lượt thay vì tách điều kiện thành một lượt riêng như checklist Hydrogen.

```powershell
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m scripts.benchmark_frame_review --url http://127.0.0.1:8001
```

Với Qwen3-VL 2B trên luồng một ảnh, có phản hồi ở 95/96 lượt và p50/p95 **2,183/3,852 giây**. Model trả `contradicted` cho mọi ảnh chấm được, gồm cả 12 ảnh dương. Luồng này không phù hợp dùng 2B để quyết định ảnh KIS. [Đối chứng 2B theo luồng một ảnh](artifacts/kis_ollama_2b_frame_review.json)

Với **Qwen3-VL 4B Instruct**, lượt cuối dùng Ollama 0.40.19, Flash Attention, KV `q8_0`, cache prompt 256 MiB và ngữ cảnh 4.096. Cả **96/96 lượt** trả kết quả. p50/p95 là **3,048/3,474 giây** sau nạp. Máy dùng RTX 3050 Laptop 6 GB và Ollama báo 100% GPU. VRAM toàn GPU cao nhất trong các lần lấy mẫu là 4.914 MiB. [Báo cáo 4B](artifacts/kis_ollama_frame_review.json)

| Nhãn | Số cặp | Qwen 4B báo khớp | Tỷ lệ và Wilson 95% |
|---|---:|---:|---|
| Dương | 12 | 12 | TPR 100% · 75,8–100% |
| Âm | 78 | 22 | FPR 28,2% · 19,4–39,0% |
| Chưa rõ | 6 | 4 | Rà riêng |

Lượt trước khi giới hạn cache có 14 lỗi. Prompt cache đạt khoảng 7.508 MiB và log ghi `std::bad_alloc` khi mã hóa ảnh. Sau khi giới hạn cache, model vẫn chạy đủ bộ và cho gợi ý có độ trễ ngắn. Tỷ lệ đánh dấu nhầm ảnh âm cho thấy cần xem bằng chứng và xác nhận KIS bằng tay. Ca QA đèn trả **Trắng** trên `15_1446.jpg`. [Báo cáo trước khi giới hạn cache](artifacts/kis_ollama_frame_review_unbounded_cache.json) · [Tham số cache của llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#server-specific-params)

### So Qwen 4B và Hydrogen trên cùng checklist

Phép đối chứng dùng 96 cặp từ lượt Hydrogen đã lưu, cùng các mệnh đề đã tách, ảnh được đánh số và schema checklist. Qwen chạy tuần tự qua Ollama với ngữ cảnh 4.096 và đã nạp model. Hydrogen là kết quả Paid trước đó, chạy nhiều request song song. Độ trễ đo phần kiểm một ảnh sau khi đã có điều kiện. Thống kê theo cặp chỉ dùng những ảnh cả hai model trả kết quả. [Báo cáo đối chứng từng ảnh](artifacts/kis_ollama_hydrogen_paired.json)

```powershell
.\scripts\warm_review.ps1
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m scripts.compare_kis_checklist
```

| Chỉ số | Qwen 4B local | Gemini 4 Hydrogen |
|---|---:|---:|
| Có kết quả trên 96 lượt | 96/96 | 87/96 |
| p50 / p95 trên 87 cặp cả hai có kết quả | 4,221 / 5,969 giây | 6,211 / 9,035 giây |
| Ảnh đúng được chấp nhận trên cùng cặp | 11/12 | 9/12 |
| Ảnh sai bị chấp nhận trên cùng cặp | 14/70 | 0/70 |

Qwen chấm đủ 78 ảnh âm và chấp nhận nhầm 16 ảnh, gồm hai ảnh trong nhóm Hydrogen gặp lỗi. Trên 12 ảnh dương, cả hai cùng chấp nhận tám ảnh. Qwen nhận thêm ba ảnh Hydrogen bỏ qua và bỏ qua một ảnh Hydrogen nhận. Qwen có p50 thấp hơn 32% trên các lượt có kết quả từ cả hai. Bộ đo xác nhận ích lợi của Qwen cho đối chiếu nhanh. Khi chốt KIS, người thi vẫn xem ảnh vì 20% ảnh âm chung được Qwen báo khớp. Phiên đối chứng dùng 0 lượt Gemini. [Dữ liệu từng cặp](artifacts/kis_ollama_hydrogen_paired.json)

## 7. Đánh giá nhanh trước thi

### Một bài luyện theo bốn mốc

Dùng ô **Tìm ảnh**, bỏ lọc giờ và Batch. Cứ sau 30 giây thay bằng câu ở mốc mới. Ảnh đích là `Batch1/08_353.jpg`, mã `day1_Kitchen_08_353`.

| Mốc | Truy vấn luyện |
|---:|---|
| 0 giây | several people in a kitchen |
| 30 giây | a person holding an open silver laptop in a kitchen |
| 60 giây | an open silver laptop held close to the camera with a bright QR code on a dark blue screen |
| 90 giây | a silver laptop held directly in front of the camera with a bright QR code on the dark blue screen and the keyboard visible in the foreground |

Với câu ở mốc 30 giây, kiểm tra đã ghi ảnh đích hạng 30 bằng CLIP và hạng 1 bằng CLIP + BM25. Thử QA bằng câu **Các chụp đèn treo phía trên đảo bếp có màu gì?**. Hai lượt Qwen đều trả **trắng** và nhận `MOCK_ACCEPTED`. Lượt 25/11 chọn `15_1459.jpg` và ghi 15,27 giây cho lượt thử. Lượt 29/11 chọn `15_1446.jpg` và ghi 9,05 giây ở riêng bước chuẩn bị. [Nhật ký hai lượt chạy](notes/PROGRESS.md)

### Chạy bộ 48 gợi ý

Bộ lịch sử có **12 ca KIS** với bốn mức EN, tám ca dev và bốn ca holdout. Hit@K đếm ca có ít nhất một ảnh đã gán nhãn trong top K. Bộ nhãn lần đầu giữ để tái lập bảng cũ. Để dùng câu cầm cốc đã sửa và bộ nhãn mở rộng theo cửa sổ, xem mục đo gợi ý lũy tiến. [Bộ đề lịch sử](evaluation/kis_staged.jsonl) · [Bộ đề và nhãn đã rà](#giữ-tín-hiệu-qua-các-mốc-gợi-ý)

```powershell
cd D:\UIT\DS314\Final_Project
$env:HF_HUB_OFFLINE = '1'
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m scripts.benchmark_kis --explore-shortlist
```

Thêm `--build-letterbox` để dựng index giữ đủ khung lần đầu. Index này lưu ở `artifacts/benchmark_kis_letterbox/`. Dùng cùng 4.971 ảnh và cấu hình BM25 trong các lượt so encoder. Kết quả ghi hạng, Hit@1/5/10/24 theo mốc và p95 sau nạp model trong `artifacts/kis_staged_benchmark.json`.

### Đối chứng SigLIP 2 của partner

Index toàn ảnh của partner được đóng gói trong `runtime/castle5000-siglip2.zip` tại commit `b317148`. Dữ liệu chính gồm `ids.json` và `index.faiss`. Công cụ đánh giá đọc 5.000 vector gốc có 1.152 chiều và ghép theo tên file để lấy đúng 4.971 ảnh của CLIP. Cả SigLIP 2 và SigLIP 2 + BM25 dùng cùng text encoder `ViT-SO400M-16-SigLIP2-384/webli`. Phép đo sử dụng điểm toàn ảnh và cùng metadata. [Bản partner](https://github.com/nguyenanfms/castle5000-image-retrieval/tree/b317148) · [Mã benchmark](scripts/benchmark_kis.py)

Để chạy lại với dữ liệu đã chuẩn bị trên máy này, cài FAISS và SentencePiece vào thư mục tùy chọn. Các lệnh dùng trong PowerShell riêng và nạp thư viện từ `.runtime/siglip2-eval`.

```powershell
$python = 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe'
& $python -m pip install --target .runtime\siglip2-eval --no-deps faiss-cpu sentencepiece
$env:PYTHONPATH = (Resolve-Path .runtime\siglip2-eval).Path
$env:HF_HUB_OFFLINE = '1'
& $python -m scripts.benchmark_kis `
  --siglip-index-dir .runtime\siglip2-eval `
  --siglip-text-weights .runtime\siglip2-eval\siglip2-so400m-384-text.safetensors `
  --siglip-tokenizer .runtime\siglip2-eval\gemma_tokenizer.model `
  --siglip-device cuda
```

Lệnh trên dùng 330 tensor của text tower, khoảng **2,83 GB** trên đĩa, tokenizer Gemma của Big Vision và vector ảnh của partner. Khi thư mục chỉ mục có `text_parity.json`, công cụ đối chiếu vector câu mẫu với bản partner trước khi chấm bộ gợi ý. Đổi `--siglip-device cpu` nếu GPU đang chạy model thị giác hoặc không đủ VRAM.

Trên máy có checkpoint đầy đủ, tải runtime của partner bằng Git LFS và dùng Python `zipfile` trích `ids.json` và `index.faiss` vào cùng thư mục đánh giá. Công cụ cũng nạp được cả checkpoint thông qua OpenCLIP. Chế độ đó cần cài thêm Transformers và dependency tokenizer tương thích trong thư mục thư viện đánh giá. Đặt `HF_HUB_OFFLINE=0` khi tải lần đầu. [Tệp checkpoint và tokenizer](https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-384/tree/fec784dabb3081a5f101fc74eefaf9d1ed08237b)

```powershell
& $python -m scripts.benchmark_kis --siglip-index-dir .runtime\siglip2-eval --siglip-device cpu
```

Khi so độ trễ, ghi thiết bị, số lượng ảnh và trạng thái cache của mỗi lượt.

### Kết quả trên cùng bộ gợi ý

Ngày 29/11/2026, chạy cả sáu cấu hình dưới đây trên RTX 3050 Laptop 6 GB với 4.971 tên ảnh trùng nhau. SentencePiece và tokenizer OpenCLIP mặc định của checkpoint cho cùng token ID ở cả 48 gợi ý. Khi đối chiếu sáu vector tham chiếu trong `text_parity.json` của partner, cosine nhỏ nhất in ra **1,000000** khi làm tròn đến sáu chữ số. Mỗi ô trong bảng là **số ca có ảnh đúng trong top 5 / số ca có ảnh đúng trong top 24**.

| Cấu hình | Tập | 0 giây | 30 giây | 60 giây | 90 giây |
|---|---|---:|---:|---:|---:|
| CLIP crop giữa | Dev (8) | 0 / 0 | 0 / 2 | 2 / 4 | 2 / 3 |
| CLIP crop giữa + BM25 | Dev (8) | 0 / 0 | 2 / 3 | 5 / 6 | 3 / 4 |
| CLIP letterbox | Dev (8) | 0 / 0 | 1 / 2 | 2 / 2 | 2 / 2 |
| CLIP letterbox + BM25 | Dev (8) | 0 / 0 | 2 / 3 | 3 / 4 | 2 / 3 |
| SigLIP 2 | Dev (8) | 0 / 0 | 2 / 2 | 3 / 4 | 3 / 4 |
| SigLIP 2 + BM25 | Dev (8) | 0 / 0 | 2 / 3 | 5 / 5 | 4 / 4 |
| CLIP crop giữa | Holdout (4) | 0 / 0 | 1 / 1 | 1 / 1 | 1 / 1 |
| CLIP crop giữa + BM25 | Holdout (4) | 0 / 0 | 1 / 1 | 1 / 2 | 1 / 2 |
| CLIP letterbox | Holdout (4) | 0 / 0 | 0 / 1 | 1 / 1 | 0 / 1 |
| CLIP letterbox + BM25 | Holdout (4) | 0 / 0 | 1 / 1 | 1 / 1 | 1 / 1 |
| SigLIP 2 | Holdout (4) | 0 / 0 | 1 / 1 | 1 / 1 | 2 / 3 |
| SigLIP 2 + BM25 | Holdout (4) | 0 / 0 | 1 / 2 | 1 / 3 | 1 / 3 |

So với CLIP + BM25, SigLIP 2 + BM25 đưa ca **điện thoại sát mép** từ hạng 59 lên 7 ở 30 giây và từ 61 lên 7 ở 60 giây. Ca **ba người đứng gần bếp nấu** từ hạng 100 lên 8 ở 90 giây. Ca dev **người cạnh bồn rửa** giảm từ hạng 17 xuống 262 ở 60 giây. Trên bốn ca holdout, SigLIP 2 + BM25 có thêm một ca trong top 24 ở mỗi mốc 30, 60 và 90 giây. Với tám ca dev, CLIP + BM25 có thêm một ca trong top 24 ở 60 giây. Web luyện tiếp tục dùng CLIP + BM25. SigLIP 2 hiện chạy trong công cụ đối chứng và phép đo này dùng chỉ mục toàn ảnh. [Báo cáo có hạng từng câu](artifacts/kis_staged_benchmark.json)

Lượt đo ghi p95 dev **43,84 ms** cho CLIP thuần và **27,54 ms** cho SigLIP 2 thuần sau khi nạp model. Hai đường xếp hạng trả cấu trúc kết quả khác nhau. Các cấu hình BM25 còn dùng lại vector chữ đã cache. Dùng bảng trên để so chất lượng truy xuất và dùng log p95 để tái lập từng cấu hình.

Thử nghiệm riêng ở mốc 60 giây cho thấy thêm cụm `details` vào BM25 giúp Hit@5 dev từ **5/8 lên 6/8**. Holdout giữ **1/4**. Chọn tám ảnh đa dạng từ top 100 cho cùng Hit@8 **5/8 dev** và **1/4 holdout**. Hai phép thử giữ trong công cụ đánh giá. [Báo cáo cụm truy vấn và shortlist](artifacts/kis_staged_shortlist.json)

### Rà ca trượt và đo xếp hạng hợp nhất

Gộp **12 ca** để xem độ lớn chênh lệch trên bộ cũ. Mỗi ô lần lượt là số ca có ảnh gán nhãn vào top 5 và top 24. Dùng chính các hạng cũ để giữ mốc so sánh, đồng thời ghi riêng những ảnh xác minh lại qua rà lỗi.

| Cấu hình | 30 giây | 60 giây | 90 giây |
|---|---:|---:|---:|
| CLIP crop giữa | 1 / 3 | 3 / 5 | 3 / 4 |
| CLIP crop giữa + BM25 | 3 / 4 | 6 / 8 | 4 / 6 |
| CLIP letterbox + BM25 | 3 / 4 | 4 / 5 | 3 / 4 |
| SigLIP 2 | 3 / 3 | 4 / 5 | 5 / 7 |
| SigLIP 2 + BM25 | 3 / 5 | 6 / 8 | 5 / 7 |
| RRF ba kênh | 3 / 5 | 5 / 7 | 5 / 7 |
| CLIP hai crop chồng lấn + BM25 | 1 / 3 | 6 / 7 | 4 / 5 |

RRF cộng điểm `1/(60 + hạng)` từ CLIP, SigLIP 2 và BM25, mỗi kênh một lần và cùng trọng số. Các ảnh đồng điểm BM25 dùng chung hạng. BM25 chỉ góp điểm khi có từ khớp. Hai crop vuông lấy các khoảng ngang `[0, 720)` và `[560, 1280)` trên ảnh 1.280 × 720. Điểm ảnh lấy max của hai crop trước khi cộng BM25. Chỉ mục thử có 9.942 vector. Cả hai phương án đạt 7/12 vào top 24 ở 60 giây, thấp hơn 8/12 của hai cấu hình hybrid ban đầu. Để tái lập, thêm `--ensemble --review-top 8 --output artifacts/kis_rank_review.json` vào lệnh SigLIP 2 ở trên. [Bài báo RRF](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) · [Kết quả RRF](artifacts/kis_rank_review.json) · [Kết quả crop](artifacts/kis_overlap_benchmark.json)

```powershell
& $python -m scripts.benchmark_kis --build-overlap-crops --output artifacts/kis_overlap_benchmark.json
```

Ở 90 giây có năm ca nằm ngoài top 24 với cả hai cấu hình hybrid, và thêm một ca chỉ trượt ở CLIP. Các nhận xét dưới đây dựa trên ảnh mốc và bốn ứng viên đầu mỗi cấu hình. Bộ gợi ý cố định có **0/48 câu bị cắt**, dài nhất 38/77 token với CLIP và 36/64 với SigLIP 2, đã tính token đặc biệt. [Kiểm đếm token](artifacts/kis_token_audit.json) · [Ảnh đối chiếu ca điện thoại](artifacts/kis_review/phone-edge-comparison.jpg)

| Ca | Hạng CLIP / SigLIP hybrid ở 90 giây | Vấn đề thấy khi xem ảnh |
|---|---:|---|
| Chỉnh camera | 136 / 61 | Hai hệ thống tìm thấy người đeo camera. Các ảnh đầu thiếu động tác đưa hai tay chỉnh camera của người đối diện. |
| Hai người cầm cốc | 242 / 118 | Nhãn có lỗi. `12_2670` và `12_2669` cho thấy người áo trắng cầm điện thoại, còn cốc đặt trên đảo. `12_2648` có bố cục gần giống và cũng có cốc trên bàn. [Ảnh đối chiếu](artifacts/kis_review/cups-comparison.jpg) |
| Nhóm cạnh bếp nấu | 100 / 8 | Các ảnh đầu có đúng màu áo nhưng tráo vị trí và hướng người. SigLIP đưa một ảnh gán nhãn vào top 8. |
| Bồn rửa ở đảo | 176 / 229 | Các ảnh đầu có đồ vật và hoạt động ở đảo, thiếu tổ hợp người áo xám ở bồn, người áo xanh phía sau và người áo ca rô ló mép trái. |
| Điện thoại ở mép trái | 2644 / 574 | `15_2827` đứng đầu SigLIP và có màn hình xanh ở góc trái, nhưng thiếu người đang ở bếp và người đứng bên phải. Ảnh đúng là hạng 7 ở 60 giây, rồi tụt khi thêm các quan hệ ở câu 90 giây. |
| Người ngồi cạnh đảo | 518 / 90 | `17_2573` có người ngồi cạnh đảo dưới góc tương tự, còn người áo sáng đứng trước đảo, khác vị trí quay về bếp trong ảnh mốc. |

Ca `board-carried` cũng có ảnh `13_311.jpg` phù hợp mô tả cầm thớt đỏ đi ngang người áo ca rô. Ảnh này được ghi là dương tính cho phép đo checklist theo nội dung câu, còn báo cáo retrieval giữ nhãn gốc để tái lập số đo. Với các nhãn đã rà, phạm vi của kết luận là những ảnh đã xem. Pipeline lấy tối đa 24 ứng viên và đưa tối đa tám ảnh hợp lệ cho VLM.

### Mười ca mở rộng và so hạng theo cặp

Đã chọn thêm mười ảnh mốc theo nhóm giờ từ tập ảnh, xem ảnh và viết bốn mức mô tả trước khi chấm. Phép đo dùng một ảnh tham chiếu mỗi ca. Trong cột **Lên / bằng / xuống**, mỗi ca được so hạng với CLIP + BM25 trên cùng câu ở 90 giây. Các ảnh phù hợp ngoài ảnh mốc vẫn có thể nằm trong kết quả.

| Cấu hình | Top 24 ở 60 giây | Top 24 ở 90 giây | Lên / bằng / xuống ở 90 giây | Hạng trung vị ở 90 giây |
|---|---:|---:|---:|---:|
| CLIP crop giữa + BM25 | 2/10 | 2/10 | Mốc | 502,5 |
| SigLIP 2 + BM25 | 1/10 | 3/10 | 7 / 0 / 3 | 283,5 |
| RRF ba kênh | 2/10 | 1/10 | 5 / 0 / 5 | 547,5 |
| CLIP hai crop + BM25 | 2/10 | 1/10 | 4 / 0 / 6 | 576,5 |

Trên nhãn mốc của bộ mở rộng, kiểm định dấu hai phía cho 7 ca lên hạng và 3 ca xuống hạng cho `p = 0,344`. RRF và hai crop chưa có lợi nhất quán ở vùng hạng dùng cho thi. Cấu hình chạy web là **CLIP + BM25**. Để tái lập bộ mở rộng theo nhãn cũ, thêm `--cases evaluation/kis_staged_extension.jsonl --ensemble --overlap-crops --output artifacts/kis_extension_benchmark.json` vào lệnh SigLIP 2 sau khi dựng chỉ mục hai crop. [Bộ đề mở rộng](evaluation/kis_staged_extension.jsonl) · [Kết quả mở rộng](artifacts/kis_extension_benchmark.json) · [CSV đối chiếu 88 cặp ca–mốc](artifacts/kis_paired_ranks.csv)

### Giữ tín hiệu qua các mốc gợi ý

Luồng **Xử lý gợi ý** hiện nhờ model tạo một mô tả EN từ các dòng người dùng nhập. Benchmark cũ dùng bốn mô tả EN viết sẵn theo từng mốc. Ở ca điện thoại sát mép, thêm chi tiết từ 60 lên 90 giây làm CLIP + BM25 tụt từ 61 xuống 2.644 và SigLIP 2 + BM25 từ 7 xuống 574. Phép đo mới thử giữ tín hiệu của các dòng đã hiện. [Cách app tạo truy vấn](castle/auto_answer.py) · [Benchmark gốc](artifacts/kis_staged_benchmark.json)

Đã rà **130 cặp ca–ảnh và giữ 50 cặp phù hợp cho 22 ca**. Mỗi cửa sổ lấy hai ảnh trước và hai ảnh sau ở cùng nguồn và giờ theo thứ tự frame đã có trong index. Ca cầm cốc được xem rộng hơn, tới bảy ảnh mỗi phía. Chỉ giữ những ảnh nhìn thấy bằng chứng cần thiết. Mô tả sửa của ca này là người áo trắng cầm điện thoại, người áo tối cầm cốc hoa văn và một cốc sáng đặt ở mép đảo. Bốn ảnh `12_2639`, `12_2648`, `12_2669`, `12_2670` khớp mô tả sửa. Các cấu hình mới dùng chung bộ nhãn này trên 4.971 ảnh. [Cửa sổ đã rà](evaluation/kis_neighborhood_candidates.json) · [Nhãn và các dòng gợi ý mới](evaluation/kis_neighborhoods.json)

- **Cộng z-score** chuẩn hóa điểm CLIP + BM25 trên toàn kho cho từng truy vấn rồi cộng dồn. Thử với các mô tả đầy đủ từ đầu đến mốc hiện tại, và với bốn dòng gợi ý viết riêng chứa các chi tiết lần lượt xuất hiện. Kết quả đo trên câu EN soạn sẵn.
- **Min-rank** xếp theo hạng tốt nhất của mỗi ảnh trong các danh sách đầu vào. Khi đồng hạng, dùng hạng tốt kế tiếp. Thử trên các mốc đã hiện của CLIP + BM25, và thử trên hai danh sách CLIP + BM25 cùng SigLIP 2 + BM25 ở mốc hiện tại.
- **Rocchio** chỉ chạy khi ảnh đúng nằm ngoài top 24 của CLIP + BM25. Thử `normalize(q + 0,25 × v_ảnh)` rồi tính lại điểm ảnh và cộng BM25 của câu gốc. Một cách giả lập chọn ảnh top 24 có cosine CLIP gần ảnh đúng nhất. Cách này biết ảnh đúng khi chọn, nên đo tiềm năng chứ chưa phản ánh khả năng người thi chọn. Cách đối chứng lấy ảnh hạng 1. [Công thức Rocchio](https://nlp.stanford.edu/IR-book/html/htmledition/the-rocchio-algorithm-for-relevance-feedback-1.html)

Mỗi ô dưới đây ghi **số ca trong top 5 / số ca trong top 24** theo nhãn đã rà. Đọc chênh lệch giữa các cấu hình trong cùng một tập.

| Cấu hình | 12 ca ở 60 giây | 12 ca ở 90 giây | 10 ca mở rộng ở 60 giây | 10 ca mở rộng ở 90 giây |
|---|---:|---:|---:|---:|
| CLIP + BM25 | 6 / 9 | 5 / 7 | 1 / 2 | 1 / 2 |
| SigLIP 2 + BM25 | 6 / 9 | 6 / 8 | 1 / 1 | 1 / 3 |
| Cộng z-score mô tả theo mốc | 5 / 8 | 6 / 8 | 0 / 1 | 1 / 2 |
| Cộng z-score từng dòng gợi ý | 5 / 8 | 6 / 7 | 0 / 1 | 1 / 2 |
| Min-rank qua các mốc | 6 / 7 | 5 / 7 | 1 / 1 | 1 / 1 |
| Min-rank hai encoder | 5 / 9 | 5 / 8 | 1 / 2 | 1 / 3 |
| Rocchio với ảnh gần đích nhất trong top 24 | 6 / 10 | 5 / 7 | 2 / 3 | 1 / 2 |
| Rocchio với ảnh hạng 1 | 6 / 10 | 5 / 7 | 1 / 3 | 1 / 2 |

Ở ca điện thoại, hai cách cộng z-score cải thiện hạng CLIP tại 90 giây từ `2644` lên `159` và `175`. Ở 60 giây, Rocchio đưa ca này từ `61` lên `13`. Rocchio cũng đưa thêm một ca mở rộng vào top 24 ở mốc 60 giây. Cả hai cách chọn ảnh cho Rocchio cứu **2/11 ca trượt ở 60 giây** và **0/13 ca trượt ở 90 giây**.

Trong bộ gốc đã rà, CLIP + BM25 có 7/12 ca trong top 24 ở 90 giây và **9/12 từng có ảnh đúng trong top 24** từ 0 đến 90 giây. Hai ca biến mất sau mốc 60 là chỉnh camera và bồn rửa. Min-rank hai encoder giữ Hit@24 ngang CLIP ở 60 giây và thêm một ca ở 90 giây trên mỗi bộ. Ở 30 giây, top 24 là **6/12** và **2/10**, so với **5/12** và **0/10** của CLIP + BM25. Min-rank hai encoder vẫn bỏ lỡ ảnh điện thoại ở 90 giây. Trong buổi luyện có thể ghim ảnh đã thấy ở mốc trước để quay lại đối chiếu.

Bootstrap percentile 95% dùng **20.000 lần lấy mẫu theo ca** trong từng tập. Mỗi lần giữ bốn mốc và các cấu hình của ca cùng nhau. Dưới đây là chênh lệch Hit@24 trung bình qua bốn mốc trên **CSV 88 cặp ca–mốc lịch sử**, tính theo điểm phần trăm so với CLIP + BM25.

| Cấu hình | 12 ca gốc | 10 ca mở rộng |
|---|---:|---:|
| SigLIP 2 + BM25 | +4,2 [−4,2; +14,6] | +7,5 [−5,0; +20,0] |
| RRF ba kênh | +2,1 [−6,3; +12,5] | +2,5 [−5,0; +10,0] |
| CLIP hai crop + BM25 | −6,3 [−14,6; +2,1] | −2,5 [−10,0; +5,0] |

Trên nhãn đã rà, min-rank hai encoder có chênh lệch trung bình **+4,2 điểm** [−4,2; +14,6] và **+10,0 điểm** [0,0; +22,5] ở hai bộ. Cả hai khoảng chạm hoặc chứa 0. Bootstrap này phản ánh biến động trong số ca đã gán nhãn. Độ bao phủ ngoài cửa sổ và chất lượng dịch đề tiếng Việt trong luồng thi chưa được đo trong benchmark này. Giữ CLIP + BM25 cho web. [Hạng từng ca và các khoảng tin cậy](artifacts/kis_sequences_benchmark.json)

Để tái lập, chạy bằng cùng tài nguyên SigLIP 2 đã chuẩn bị ở mục trên. CSV hạng gốc trong `artifacts/` dùng cho phép bootstrap lịch sử.

```powershell
$python = 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONPATH = (Resolve-Path .runtime\siglip2-eval).Path
& $python -m scripts.benchmark_kis_sequences `
  --siglip-index-dir .runtime\siglip2-eval `
  --siglip-text-weights .runtime\siglip2-eval\siglip2-so400m-384-text.safetensors `
  --siglip-tokenizer .runtime\siglip2-eval\gemma_tokenizer.model `
  --siglip-device cuda
```

### Độ phủ top 100 đến top 300 và bỏ phiếu theo giờ

Trên 22 ca với nhãn cửa sổ, đọc 88 hạng từ báo cáo đã có. Mỗi ô lần lượt là **Hit@100 / Hit@200 / Hit@300**. Hàng **Bất kỳ mốc** đếm ca có ảnh đúng trong top K ở ít nhất một trong bốn mốc. Đây là trần độ phủ cho tầng kiểm chứng khi nó xem đủ các ứng viên được tính.

| Mốc | CLIP + BM25 | SigLIP 2 + BM25 | Min-rank hai encoder |
|---|---:|---:|---:|
| 0 giây | 1 / 5 / 6 | 3 / 7 / 10 | 1 / 6 / 9 |
| 30 giây | 10 / 12 / 15 | 11 / 13 / 16 | 11 / 14 / 15 |
| 60 giây | 14 / 16 / 16 | 16 / 17 / 18 | 18 / 19 / 19 |
| 90 giây | 10 / 13 / 14 | 14 / 15 / 16 | 12 / 14 / 15 |
| Bất kỳ mốc | 16 / 18 / 19 | 17 / 19 / 21 | 18 / 20 / 20 |

Tính riêng 10 ca mở rộng, CLIP + BM25 có ảnh đúng ở bất kỳ mốc nào trong top 100/200/300 lần lượt **5/10, 7/10, 8/10**. Ở 60 giây, tăng shortlist từ 100 lên 200 thêm hai ca trên cả 22 ca, còn 300 cho cùng số ca như 200. Có thể bắt đầu phép thử xếp hạng lại với top 100 và dùng top 200 làm đối chứng.

Đối chứng bỏ phiếu dùng điểm CLIP + BM25 của top 100, cộng theo giờ hoặc theo Batch và giờ. Nhóm thắng được đẩy lên trước, với thứ tự ảnh ban đầu giữ trong mỗi nhóm. Tái lập đủ 88 hạng baseline trên CUDA trước khi so. Cả hai cách chọn đúng nhóm **7/22** ở 60 giây và **6/22** ở 90 giây. Hit@24 giảm từ **11/22 xuống 5/22** ở 60 giây, và từ **9/22 xuống 4/22** ở 90 giây. Giữ phép thử trong benchmark, duyệt hoặc lọc giờ trên web theo người thi. [Bảng phủ và nhóm thắng từng ca](artifacts/kis_coverage_and_hour_vote.json)

### Đo checklist KIS trên ảnh đã rà nhãn

Trên 12 đề gốc ở mốc 90 giây, Qwen3-VL 2B trên Ollama kiểm tra từng ảnh riêng và tái sử dụng các điều kiện đã tách một lần cho mỗi đề. Có **12 cặp đề–ảnh dương tính thuộc 11 ca**. Ca `board-carried` có hai ảnh đúng `13_324.jpg` và `13_311.jpg`, còn câu cầm cốc phiên bản cũ có 0 ảnh đúng trong nhóm đã rà. Trong 96 cặp có 78 cặp âm tính và 6 cặp chưa rõ được bỏ khỏi mẫu số. Có 0 lỗi gọi model. [Nhãn của phép đo](evaluation/kis_checklist_review.json) · [Kết quả theo cặp](artifacts/kis_checklist_review.json)

| Nhãn ảnh | Được checklist chấp nhận | Tỷ lệ trong mẫu | Wilson 95% |
|---|---:|---:|---:|
| Đúng theo đề | 4/12 | TPR 33,3% | 13,8–60,9% |
| Sai theo đề | 1/78 | FPR 1,3% | 0,23–6,91% |

Ảnh `11_925.jpg` bị chấp nhận nhầm ở ca bồn rửa. Nếu giả sử bảy ảnh sai độc lập và cùng FPR, xác suất có ít nhất một ảnh sai được chấp nhận xấp xỉ **8,6%** với ước lượng điểm và **39,4%** tại đầu trên của khoảng Wilson. Ảnh lân cận có thể gây lỗi cùng nhau và tỷ lệ ảnh đúng `12/90` do cách chọn mẫu quyết định, nên rủi ro nộp nhầm theo task phải đo riêng. Web giữ checklist ở chế độ đề xuất và để người dùng xác nhận KIS.

Thử riêng logprob với ba cặp đề–ảnh laptop. Sau khi dùng phần mở đầu lượt trả lời giống app, Ollama trả logprob của cả `Yes` và `No` ở cùng vị trí. Chuẩn hóa giữa hai token cho điểm `Yes` khoảng **99%** với ảnh đích và đề màn hình xanh, **35%** với ảnh lân cận, **91%** khi đề đòi màn hình đỏ trên chính ảnh màn hình xanh. Điểm này mới đo trên ba cặp, trong đó model có thể sai với điểm cao. Chưa chọn ngưỡng tự nộp. [Thử logprob](artifacts/kis_checklist_logprob_probe.json) · [API Ollama](https://docs.ollama.com/api/chat)

```powershell
$env:CASTLE_AUTO_PROVIDER = 'ollama'
$env:CASTLE_OLLAMA_MODEL = 'qwen3-vl:2b'
& $python -m scripts.benchmark_kis_checklist
```

Lệnh trên tái lập lượt đo lịch sử với Qwen. Chạy benchmark với provider Gemini sẽ ghi vào `artifacts/kis_checklist_review_gemini.json`.

### Đối chứng chọn ảnh KIS bằng Gemini

Sau khi BTC/giảng viên cho phép gửi ảnh qua API, so Flash 3.8 và Hydrogen ở mức `LOW` trên 15 nhóm đã rà. Hai model xem cùng tám ảnh theo thứ tự của web, cùng đề, một lần gọi mỗi nhóm. Đặt deadline danh nghĩa 15 giây cho mỗi lần gọi và tắt dự phòng khi đo để ghi đúng kết quả từng model.

| Model | Chọn đúng khi có đích | Chọn nhầm khi thiếu đích | Không chọn khi thiếu đích | Timeout | p95 lần có kết quả |
|---|---:|---:|---:|---:|---:|
| Flash 3.8 | 6/7 | 4/8 | 1/8 | 4/15 | 12,52 giây |
| Hydrogen | 7/7 | 1/8 | 7/8 | 0/15 | 9,31 giây |

Hydrogen chọn nhầm `11_925.jpg` ở ca vị trí người áo ca rô. Kết quả ủng hộ dùng Hydrogen để đề xuất ảnh KIS cho người thi xác nhận. Mẫu gồm 15 nhóm, chỉ đo bước chọn ảnh trên tám ứng viên. [Nhãn đã rà](evaluation/kis_verifier_cases.json) · [Kết quả từng request](artifacts/kis_gemini_verifier_comparison.json)

### Có nên cho Gemini xem 20 hay 24 ảnh?

Trên 22 ca KIS chạy qua web local, mỗi ô đếm số ca có ít nhất một ảnh đúng theo nhãn nội bộ trong nhóm đầu của CLIP + BM25. Hàng cuối đếm mỗi ca một lần nếu ảnh đúng xuất hiện ở ít nhất một trong bốn mốc. Bảng đo độ phủ của tập ứng viên trước khi Gemini chọn ảnh.

| Mốc gợi ý | Top 8 | Top 16 | Top 20 | Top 24 |
|---|---:|---:|---:|---:|
| 0 giây | 0/22 | 0/22 | 0/22 | 0/22 |
| 30 giây | 5/22 | 5/22 | 5/22 | 5/22 |
| 60 giây | 8/22 | 10/22 | **11/22** | 11/22 |
| 90 giây | 6/22 | 9/22 | **9/22** | 9/22 |
| Có ảnh đúng ở ít nhất một mốc | 8/22 | 11/22 | **12/22** | 12/22 |

**Ưu tiên thử 20 ảnh.** Ở mốc 60 giây, top 20 đưa thêm ba ca có ảnh đúng so với top 8. Top 24 có cùng độ phủ với top 20 ở cả bốn mốc trên bộ này. Ví dụ, ảnh bồn rửa `15_1248.jpg` lên hạng 17 ở 60 giây, rồi tụt xuống 176 ở 90 giây. Top 20 cho Gemini cơ hội thấy ảnh ở 60 giây. Việc ghim ảnh đã thấy vẫn hữu ích khi có thêm gợi ý. [Kết quả từng ca](artifacts/kis_live_retrieval_accuracy.json)

**Cấu hình hiện tại.** Backend tìm top 24, lấy tối đa tám ảnh có mã nộp hợp lệ để gửi vào lượt chọn ảnh. Schema `ImageVerdict.image` nhận số từ 0 đến 8, với 0 là không chọn ảnh. Khi thử tăng số ảnh, cập nhật cả giới hạn danh sách gửi và phạm vi schema. Gemini hỗ trợ nhiều ảnh trong một request. Thêm ảnh làm tăng lượng dữ liệu và token đầu vào. [Giới hạn danh sách](castle/app.py) · [Schema trả về](castle/auto_answer.py) · [Tài liệu Gemini](https://aistudio.google.com/docs/image-understanding#multiple-images)

**Tiêu chí chọn cấu hình.** So Hydrogen `LOW` trên top 8 và top 20, giữ cùng tập ca và gợi ý theo từng mốc. Rà nhãn các ảnh ở hạng 9–20 trước khi chấm. Ghi tỷ lệ chọn đúng khi có đích, chọn nhầm khi thiếu đích, số timeout và p95 từ lúc bấm **Xử lý gợi ý** tới khi thấy đề xuất hoặc kết quả tìm ảnh. p95 **9,31 giây** hiện chỉ đo một lượt Hydrogen chọn trong tám ảnh. Ngân sách cho cả lượt xử lý là **20 giây**. Kết quả 20 và 24 ảnh trong bảng là độ phủ truy xuất, còn tốc độ và độ chính xác của Gemini khi xem nhiều ảnh cần một lượt đo riêng. [Benchmark Hydrogen với tám ảnh](artifacts/kis_gemini_verifier_comparison.json)

### Thử bộ câu hỏi tự tạo

Tạo file queries.jsonl, mỗi dòng một JSON. Chọn ảnh và tự viết truy vấn; relevant là danh sách imageID được chấp nhận. Không coi ví dụ dưới đây là nhãn thật đã được BTC xác nhận:

```json
{"query":"a person adjusting another person's head camera","relevant":["day1_Kitchen_08_269"]}
```

Chạy bằng Python của ml-gpu:

```powershell
& "D:\UIT\.venvs\ml-gpu\Scripts\python.exe" -m castle evaluate queries.jsonl
```

Kết quả là Hit@1/5/10/50 và MRR@200, ghi artifacts/evaluation_report.json. Hit@K nghĩa là ít nhất một ảnh đúng vào top K, không gọi nhầm là recall khi một query có nhiều ảnh đúng. Nên tự chuẩn bị khoảng 15–30 mô tả khác nhau, giữ lại một phần để kiểm tra sau khi cải tiến.

Đã tạo bộ nhãn nội bộ ban đầu trong `evaluation/` (9 dev + 3 holdout); nhãn còn thưa và kết quả thấp, chưa đại diện chất lượng cuộc thi. Chi tiết và latency thật xem `notes/EXPERIMENTS.md`. Lưu report riêng theo split vì CLI ghi đè evaluation_report.json mỗi lần.

## Replay lưới KIS qua bốn mức gợi ý

Phương án A dùng 22 ca KIS và nhãn cửa sổ đã rà, với 88 câu EN ở 0, 30, 60 và 90 giây. Đã tái tạo đúng hạng lịch sử của CLIP + BM25, SigLIP 2 + BM25 và min-rank trước khi lọc. Phép so mới dùng cùng 4.950 ảnh đủ điều kiện sau khi ẩn 21 `test_card` từ chỉ mục 4.971 ảnh. Cả 88 hạng CLIP + BM25 sau lọc trùng lượt web lưu trước đó. SigLIP 2 đạt cosine tham chiếu tối thiểu 1,000000 khi làm tròn sáu chữ số.

### A1 · So xếp hạng ở cùng một mốc

Mỗi ô ghi **Hit@24 / Hit@100** trên 22 ca.

| Phương pháp | 0 giây | 30 giây | 60 giây | 90 giây |
|---|---:|---:|---:|---:|
| CLIP + BM25 | 0 / 1 | 5 / 10 | 11 / 14 | 9 / 10 |
| SigLIP 2 + BM25 | 1 / 3 | 8 / 11 | 10 / 16 | 11 / 14 |
| Min-rank hai kênh | 1 / 1 | 8 / 11 | 11 / 18 | 11 / 12 |
| Trộn điểm hai encoder + BM25 | 0 / 3 | 8 / 12 | 10 / 17 | 9 / 12 |

Fusion chuẩn hóa z-score của hai kênh ảnh, trộn đều 0,5/0,5 rồi cộng BM25 một lần với trọng số 0,5. Fusion xếp lại hợp top 200 của hai kênh. Min-rank phá hòa theo hạng tốt thứ hai rồi thứ tự manifest. Hợp top 200 có ảnh đúng đã gán ở **19/22** ca tại 60 giây, min-rank đạt **18/22** ở top 100 và **11/22** ở top 24. Qua bốn mốc, Hit@24 của SigLIP 2 chênh **+5,68 điểm phần trăm** so với CLIP, khoảng bootstrap 95% **−1,14 đến +13,64**. Min-rank chênh **+6,82 điểm**, khoảng **0 đến +14,77**. Mẫu này chưa xác nhận lợi ích trên ca mới.

### A2 · Giữ ứng viên khi chuyển gợi ý

Cố định bộ xếp hạng của từng encoder trong mỗi nhóm. Hợp lịch sử giữ hạng tốt nhất trong các top 200 đã có, ưu tiên hạng hiện tại khi hòa rồi theo manifest. Quota 24 ô lấy 18 ảnh từ hạng hiện tại và 6 ảnh đầu từ lưới trước, loại trùng ID. Ảnh giữ lại nằm cuối lưới. Mô phỏng tổng 24 ảnh khác nhau xem từ đầu lưới, mở tối đa 6 ảnh mới mỗi mốc và cộng chỗ chưa dùng vào mốc sau.

| Encoder và cách hiện lưới 24 ô | Ca đúng 0 / 30 / 60 / 90 giây | Từng thấy trong bốn lưới | Với tổng 24 ảnh khác nhau | Số ảnh khác nhau trung bình qua bốn lưới |
|---|---:|---:|---:|---:|
| CLIP + BM25, chỉ mốc hiện tại | 0 / 5 / 11 / 9 | 12/22 | 8/22 | 80,77 |
| CLIP + BM25, hợp lịch sử rồi cắt | 0 / 5 / 8 / 8 | 8/22 | 8/22 | 47,14 |
| CLIP + BM25, quota 6 cũ + 18 hiện tại | 0 / 5 / 11 / 10 | 12/22 | 8/22 | 70,23 |
| SigLIP 2 + BM25, chỉ mốc hiện tại | 1 / 8 / 10 / 11 | 14/22 | 12/22 | 79,86 |
| SigLIP 2 + BM25, hợp lịch sử rồi cắt | 1 / 7 / 11 / 12 | 13/22 | 12/22 | 47,27 |
| SigLIP 2 + BM25, quota 6 cũ + 18 hiện tại | 1 / 8 / 11 / 13 | 14/22 | 12/22 | 69,23 |

Với CLIP, quota giữ được ca chỉnh camera ở 90 giây nhưng không thêm ca nào từng thấy ảnh đúng. Hợp lịch sử đưa ca chỉnh camera trở lại ở 90 giây và đẩy ca bồn rửa và cặp người cạnh đảo ra. Với SigLIP 2, quota giữ được ca chỉnh camera và điện thoại sát mép ở mốc cuối, tổng số ca từng thấy vẫn là 14. Ở lưới 48 với CLIP, current-only và quota cùng đạt 13/22 qua bốn mốc, cùng 9/22 khi giới hạn tổng 48 ảnh. JSON có thêm lưới 20 ô, số ca xuất hiện lần đầu theo mốc, danh sách ca được/mất và khoảng tin cậy bootstrap 10.000 lần theo ca.

**Quyết định ở lượt đo này.** Khi chạy A ban đầu, web dùng CLIP + BM25 và kết quả theo gợi ý hiện tại. Cấu hình SigLIP 2 được chọn ở lượt đối chứng tiếp theo. Kết quả replay đo ảnh xuất hiện trong lưới và mô phỏng thứ tự duyệt. Phép thử ghim thủ công và hành vi duyệt cần người dùng thật. Nhãn có sẵn bao phủ khoảng 2,7–3,0% ô top 24 qua các mốc theo danh sách cửa sổ đã rà. [Đợt đo mới](#đợt-thực-nghiệm-theo-kế-hoạch-ds314)

### Chạy lại

```powershell
$python = 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONPATH = (Resolve-Path .runtime\siglip2-eval).Path
& $python -m scripts.benchmark_kis_replay --siglip-assets .runtime\siglip2-eval --out artifacts\kis_replay_moi
```

Để dùng lại điểm đã xuất, chạy CPU với `--scores artifacts/kis_replay_20261129 --out <thư mục mới>`. Export lưu `manifest.json` và `scores.npz`. Replay xuất `top200.jsonl` kèm ID và điểm mỗi kênh, cùng `report.json` kèm lưới từng mốc, hạng và nguồn gợi ý. [Báo cáo JSON](artifacts/kis_replay_20261129/replay/report.json) · [Danh sách top 200](artifacts/kis_replay_20261129/replay/top200.jsonl)

## Metadata theo trường và theo từng người

Phương án B dùng lại điểm ảnh của 88 lượt ở A. Kiểm tra khóa nối theo filename cho thấy **4.971/4.971 ảnh** có metadata. Trong **13.266 bản ghi người**, 13.249 có vị trí và 1.866 có vật đang cầm. Có 420 ảnh có nội dung trong `visible_text`. Bộ metadata ghi hành động, trang phục, vị trí và vật cầm cho từng người. Quan hệ có hướng giữa hai người như “đang chỉnh camera của người kia” chưa có trường riêng. **Tìm ảnh** trên web hiện gửi mô tả cả câu tới BM25. Partner có nhánh `details` cho từng cụm, còn Castle Local chưa truyền danh sách cụm đó.

Benchmark dùng chung hợp top 200 CLIP + BM25 và top 200 SigLIP 2 + BM25 đã lọc. Tất cả biến thể giữ điểm ảnh CLIP. Điểm BM25 theo trường tách caption/hoạt động, người, đồ vật và chữ. OCR được thêm điểm khi truy vấn có dấu hiệu như `QR` hoặc `label`. Điểm theo người tách các cụm người rõ trong câu EN, đối chiếu áo, vị trí và hành động trên một bản ghi, rồi gán các vai khác nhau cho các bản ghi khác nhau. Điểm vật cầm chỉ dựa trên trường `holding` của người được ghép. Cuối cùng, biến thể mở pool thêm 200 ứng viên lexical từ toàn corpus và xếp lại bằng cùng công thức. Quy tắc tách nhận biết cụm người ở **55/88** lượt, trong đó 32 lượt có từ hai cụm và 12 lượt có mô tả vật cầm được tách.

Mỗi ô ghi **Hit@24 / Hit@100 / Hit@200** trên 22 ca.

| Cách xếp hạng | 0 giây | 30 giây | 60 giây | 90 giây |
|---|---:|---:|---:|---:|
| CLIP + BM25 hiện tại | 0 / 1 / 5 | 5 / 10 / 12 | 11 / 14 / 16 | 9 / 10 / 13 |
| BM25 theo trường | 0 / 1 / 5 | 7 / 12 / 14 | 10 / 16 / 18 | 10 / 11 / 13 |
| Thêm ghép cùng người | 0 / 1 / 5 | 9 / 12 / 15 | 11 / 16 / 18 | 9 / 11 / 14 |
| Thêm bằng chứng vật cầm | 0 / 1 / 5 | 9 / 12 / 15 | 11 / 16 / 18 | 9 / 11 / 14 |
| Thêm ứng viên lexical từ toàn kho | 0 / 1 / 6 | 9 / 12 / 14 | 11 / 16 / 18 | 9 / 12 / 14 |

- **30 giây.** Ghép cùng người cải thiện top 24 cho bốn ca so với CLIP. Ca chỉnh camera đi từ hạng 83 đến 24. Ca khăn hồng cạnh bồn rửa đi từ 58 đến 23. Trong nhóm dev là 4→5/8 và nhóm holdout đã xem từ trước là 1→4/14. Khoảng bootstrap thăm dò cho chênh lệch top 24 so với CLIP là **+4,55 đến +36,36 điểm phần trăm**.
- **60 giây.** Tăng từ 14 lên 16 ca ở top 100. Top 24 giữ 11 ca vì thêm ca nhóm cạnh bếp nấu và điện thoại sát mép, đồng thời mất ca cúi ở bồn rửa và hai thớt trong bếp trống. Min-rank của A vẫn có độ phủ top 100 cao hơn ở mốc này (**18/22**).
- **Mở pool.** Ảnh đúng đã gán có trong pool ở 30 giây tăng **15→18/22**, ở 90 giây tăng **16→18/22**. Top 24 giữ nguyên và ở 30 giây top 200 giảm một ca so với dùng pool cố định. Tại 60 giây vẫn thiếu ca ngồi cạnh đảo, người áo tối ở bếp nấu và nhóm cạnh cửa bên phải. Cần xem ảnh trước khi kết luận các ca đó cứu được bằng vùng cắt.
- **Chi phí.** Xây chỉ mục field trên CPU mất khoảng 2,6 giây. RSS đo quanh bước xây tăng khoảng 6,7 MiB. Scorer có p50/p95 **5,0/30,2 ms** trên 88 lượt, tính riêng phần metadata. Benchmark dùng checkpoint và dữ liệu sẵn có, chi phí API bằng 0.

Lượt B này dùng điểm ảnh CLIP. Các phản ví dụ trong test kiểm tra ràng buộc của thuật toán. Đối chứng B với SigLIP 2 và các ca mới nằm ở [đợt đo theo kế hoạch](#đợt-thực-nghiệm-theo-kế-hoạch-ds314).

```powershell
$python = 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe'
& $python -m scripts.benchmark_kis_metadata --scores artifacts\kis_replay_20261129 --out artifacts\kis_metadata_moi.json
```

[Báo cáo chi tiết theo ca và mốc](artifacts/kis_metadata_20261130_final.json)

## Pilot vùng ảnh của partner

Phương án C đọc manifest `siglip-regions-v1` và kiểm SHA-256 của `regions.json` từ ZIP partner tại `b317148`. Gói có **160.000 đề xuất vùng** cho 5.000 ảnh. Các box là `x1,y1,x2,y2` chuẩn hóa, đối chiếu với ảnh gốc 1280×720. Trong 4.971 ảnh của chỉ mục, **1.649 ảnh** có ít nhất một box gắn nhãn người. Nhãn vùng là gợi ý của nguồn tạo đề xuất, nên quan hệ cầm đồ và vai trò của từng người cần bằng chứng hình ảnh riêng.

Pilot 100 ảnh gồm các ảnh đích đã rà và các ảnh nhiễu lấy ở một số hạng của CLIP + BM25 tại 60 giây. Mỗi ảnh được mã hóa lại tối đa bốn box đã gộp trùng, ưu tiên hai vùng người khi có, mở biên 20% và đệm vuông. Cả ba nhánh dùng cùng CLIP ViT-B/32 và cùng tập ảnh. Hai nhánh vùng trộn 35% điểm vùng chuẩn hóa với 65% điểm toàn cảnh chuẩn hóa rồi cộng BM25. Số pilot chỉ đo xếp hạng trong 100 ảnh đã chọn, có đưa ảnh đích vào mẫu.

| Cách xếp hạng | Hit@24 ở 0 giây | 30 giây | 60 giây | 90 giây |
|---|---:|---:|---:|---:|
| Toàn ảnh + BM25 | 11/22 | 16/22 | 19/22 | 18/22 |
| Toàn ảnh + hai ô chồng lấn + BM25 | 11/22 | 16/22 | 18/22 | 17/22 |
| Toàn ảnh + box partner + BM25 | 13/22 | 15/22 | 16/22 | 16/22 |

Ba ca còn ngoài pool ở 60 giây sau A/B có hạng toàn ảnh / ô chồng lấn / box partner lần lượt `57/51/71`, `28/31/50`, `23/29/25` trong pilot. Sáu trong bảy ảnh đích của ba ca này thiếu box gắn nhãn người. Pilot mã hóa **400 crop**, p50/p95 **63,7/100,1 ms** mỗi frame cho riêng bước encode sau nạp. VRAM toàn GPU cao nhất lấy mẫu khoảng **2.270 MiB** trong lượt đó. Kết quả ưu tiên chỉ mục toàn ảnh cho bản thi. [Báo cáo pilot theo ca](artifacts/kis_regions_pilot_20261130/report.json)

```powershell
$python = 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
& $python -m scripts.benchmark_kis_regions --scores artifacts\kis_replay_20261129 --regions .runtime\partner_regions\b317148 --metadata-report artifacts\kis_metadata_20261130_final.json --out artifacts\kis_regions_pilot_moi
```

## Đối chứng QA một ảnh và hai ảnh

File kế hoạch gọi A/B/C và đặt QA ở mục riêng. Trong lần triển khai này, **D** chỉ phần QA. Bộ [24 câu QA nội bộ](evaluation/qa_castle24.jsonl) có ảnh bằng chứng, đáp án chấp nhận được và ghi chú dựa trên ảnh thật. Có bốn câu mỗi nhóm màu, đếm, vật thể, vị trí, hai ảnh và thiếu chứng cứ. Một số câu dùng chung sự kiện nên kết quả dùng để dò lỗi sản phẩm. Bộ này chưa qua hai người gán nhãn độc lập.

Qwen3-VL 4B chạy bằng Ollama local. Lượt một ảnh dùng route QA của Castle Local. Cột ảnh đầu dùng CLIP + BM25 với mô tả EN đã viết, lấy kết quả đầu rồi kiểm như với ảnh được chọn tay. Hai cách cho sẵn hai ảnh là gửi hai ảnh đánh số trong cùng request và ghép hai ô có nhãn vào một ảnh. Các cách dùng cùng ngân sách 20 giây. Nếu một kết quả tìm trùng ảnh đã cho sẵn thì dùng lại kết quả nhận dạng. Chuẩn hóa cách viết đáp án ngắn, gồm số, mạo từ và từ đồng nghĩa đã ghi trong bộ nhãn.

| Điều kiện | Ca có đáp án | Đúng | Sai | Bỏ qua | p95 nhận dạng |
|---|---:|---:|---:|---:|---:|
| Cho sẵn một ảnh bằng chứng | 16 | 14 | 0 | 2 | 3,00 giây |
| Dùng ảnh top 1 của CLIP + BM25 | 16 | 8 | 3 | 5 | 3,02 giây |
| Cho sẵn hai ảnh riêng trong cùng request | 4 | 0 | 0 | 4 | 5,03 giây |
| Cho sẵn hai ảnh dưới dạng hai ô cạnh nhau | 4 | 0 | 0 | 4 | 3,91 giây |

p95 của hai dòng một ảnh đo trên 24 lượt mỗi cách, gồm cả đối chứng. p95 của hai dòng hai ảnh tính trong nhóm bốn câu có đáp án. Cả hai kiểu một ảnh bỏ qua đúng 4/4 câu thiếu chứng cứ. Hai kiểu hai ảnh đều bỏ qua câu so thứ tự thời gian khi ảnh không có dấu mốc. Lượt này có 0 timeout và 0 lỗi. Hạng top 24 chứa đúng **6/16 ảnh bằng chứng đã gán** trong nhóm một ảnh. Các ảnh đúng tương đương có thể có ID khác, nên kết quả so câu trả lời tính riêng với kết quả đối chiếu ID. Lượt chạy bảng dùng bộ lọc đáp án phỏng đoán. Quy tắc nhận biết câu cần A/B đã được kiểm riêng sau đó, nên các câu so sánh chạy qua route một ảnh hiện trả hướng dẫn thao tác ngay.

**Đưa vào web.** Giữ Qwen gợi ý đáp án cho một ảnh người thi đã chọn. Khi model viết “không thể xác định” hoặc nêu giả thuyết trong trường đáp án, app hiển thị **Chưa đủ bằng chứng**. Các câu so sánh có nhắc rõ cả ảnh A và B chuyển sang đối chiếu thủ công. Người thi chọn hai ảnh, xem cạnh nhau và ghi chú dưới từng ảnh. Luồng xác nhận nộp QA giữ ở form đáp án chữ. [Cách thao tác](README_VI.md#nộp-qa-từ-castle-local)

```powershell
$python = 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe'
& $python -m scripts.benchmark_qa_evidence --url http://127.0.0.1:8005 --out artifacts\qa_castle24_moi.json
```

[Báo cáo đầu ra theo từng câu](artifacts/qa_castle24_20261130_final.json)

## Chọn cấu hình chính sau đối chứng

Bản chính trên cổng **8006** dùng **SigLIP 2 + BM25** để tìm ảnh và **Qwen3-VL 4B local** để kiểm ảnh người thi chọn. CLIP + BM25 có trong bộ chọn. Gemini 4 Hydrogen ở chế độ kiểm ảnh có phí theo yêu cầu. [Cách chạy](README_VI.md)

### Tìm kiếm KIS và tìm ảnh cho QA

| Chỉ số với cùng metadata và bộ lọc | CLIP + BM25 | SigLIP 2 + BM25 |
|---|---:|---:|
| Ảnh đúng từng vào top 24 đến hết 30 giây | 5/22 | 9/22 |
| Ảnh đúng từng vào top 24 qua cả bốn mốc | 12/22 | 14/22 |
| Ảnh đúng trong top 24 riêng ở 60 giây | 11/22 | 10/22 |
| Ảnh đúng trong top 24 riêng ở 90 giây | 9/22 | 11/22 |
| Ảnh bằng chứng đúng ID trong top 24 của 16 câu QA | 6/16 | 8/16 |
| Đáp án chữ khớp chuẩn khi Qwen xem ảnh top 1 | 8/16 | 8/16 |
| p95 tìm ảnh sau lượt đầu với 16 câu QA trên máy | 0,049 giây | 0,389 giây |

SigLIP 2 thêm bốn ca và mất hai ca nếu tính ảnh từng vào top 24. Chênh lệch là +9,1 điểm phần trăm, khoảng bootstrap theo ca 95% **−13,64 đến +31,82 điểm**. Quyết định ưu tiên thấy ứng viên sớm khi đề chiếu theo mốc, trên mẫu 22 ca đã dùng để chẩn đoán. Độ trễ lượt QA đo trên hai text tower CPU cùng máy. Lượt KIS trước đó đo p95 SigLIP 2 là 1,48 giây sau nạp. [Hạng và ca được/mất](artifacts/encoder_selection_20261130.json) · [QA từng ca](artifacts/qa_retrieval_and_pairs_20261130.json)

Rà trực tiếp cho thấy ở Q06, SigLIP 2 chọn `08_527.jpg` có đúng hành động chỉnh thiết bị và bốn người. Qwen chỉ đếm ba. CLIP chọn `14_3132.jpg` và Qwen trả số bốn, nhưng frame không có người đang chỉnh thiết bị trên đầu người kia. Điểm khớp đáp án chữ được báo riêng vì có thể trùng đáp án ngay cả khi model xem sai cảnh. [Nhãn và chứng cứ Q06](evaluation/qa_castle24.jsonl)

### Chọn Qwen hay Gemini

So theo từng ảnh trên **87 cặp có kết quả từ cả hai** theo cùng giao thức checklist KIS.

| Chỉ số | Qwen 4B local | Gemini 4 Hydrogen |
|---|---:|---:|
| Ảnh dương được báo khớp | 11/12 | 9/12 |
| Ảnh âm bị báo khớp | 14/70 | 0/70 |
| p50 / p95 kiểm ảnh | 4,22 / 5,97 giây | 6,21 / 9,04 giây |
| Hoàn tất trên toàn lượt 96 cặp | 96/96 | 87/96 |

Qwen phù hợp để kiểm nhanh khi người thi đã chọn ảnh. Hydrogen thận trọng hơn với ảnh sai trong mẫu này và có thể gọi riêng lúc cần kiểm chi tiết. Cả hai có thể bỏ sót ảnh đúng. Số liệu bảng này đo checklist KIS. Bộ 16 câu QA ở trên chưa chạy đối chứng với Hydrogen. [Báo cáo chung hai model](artifacts/kis_ollama_hydrogen_paired.json)

### Rà ảnh A/B và ghép từng vế

Đã mở trực tiếp bốn cặp ảnh gốc. Kết quả lần lượt là **cùng màu xám**, **A nhiều hơn B ba người**, **A là laptop và B là điện thoại**, và **cửa tủ lạnh mở về camera ở B**. Riêng Q24, hai khung hình thiếu căn cứ trực quan để so thứ tự thời gian.

Gửi cả hai ảnh cho Qwen trong một lượt trước đó giải được **0/4**. Tách câu hỏi thành hai câu đơn cho đúng ảnh, rồi ghép kết quả có đủ chứng cứ bằng quy tắc, giải được **3/4** trong khoảng **4,2–4,7 giây mỗi cặp**. Q20 được bỏ qua vì model thấy cửa mở ở B và trả `unclear` ở A. Các câu đơn được viết tay từ đề gốc. Bản thi giữ thao tác **Đối chiếu A/B** để người thi chọn ảnh và xác nhận. [Ảnh, đầu ra, và lời giải từng vế](artifacts/qa_retrieval_and_pairs_20261130.json)

Ở ca KIS `island-sink`, ảnh `11_925.jpg` có người áo ca-rô ở phía sau đảo giữa một nhóm đông. Ảnh đích `15_1248.jpg` có người áo ca-rô bị cắt ở sát mép trái, cùng người áo xám và áo xanh cạnh bồn. Rà ảnh gốc giữ `11_925.jpg` là ảnh âm cho mô tả ở mốc cuối. [Nhãn KIS theo cửa sổ](evaluation/kis_neighborhoods.json)

## Kiểm thử Gemini sau khi nâng tier

Để đo độ trễ API với ảnh tổng hợp, chạy lệnh dưới trong PowerShell đã nhập khóa. Đợt đầu chạy 20 lượt tuần tự mỗi model và 20 request Flash 3.8 cùng lúc. Hai đợt sau cách nhau hai giờ, mỗi đợt bổ sung 5 lượt mỗi model. [Hướng dẫn về khóa](https://aistudio.google.com/docs/api-key) · [Giới hạn API](https://aistudio.google.com/docs/rate-limits)

```powershell
& 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe' -m scripts.benchmark_gemini_synthetic --followups 2 --gap-minutes 120
```

Ở hai đợt đối chứng sau khi nâng tier ngày 29/11, Flash 3.8 và Hydrogen chạy `LOW`, cùng đạt **40/40** trên ảnh tổng hợp. p50/p95 gộp hai đợt là **4,20/9,47 giây** cho Flash và **2,97/5,20 giây** cho Hydrogen. Mỗi đợt dùng cùng 20 yêu cầu với chín bố cục ảnh khác nhau, bốn request đồng thời. Kết quả này đo tốc độ và khả năng đọc chi tiết tổng hợp. [Nhật ký Paid](notes/PROGRESS.md#so-flash-38-và-hydrogen-sau-khi-nâng-tier-ngày-29112026) · [Báo cáo Paid](artifacts/gemini_paid_comparison.json)

## 8. Kiểm thử và giới hạn

```powershell
& "D:\UIT\.venvs\ml-gpu\Scripts\python.exe" -m unittest discover -s tests -v
```

Tests dùng encoder giả lập để kiểm tra số học xếp hạng, bộ lọc, thứ tự frame, cache, OOM, index nhất quán, API và DRES mock; không đo chất lượng CLIP trên Castle5000. Gói không kèm 5.000 ảnh hay model weights. Cần kiểm tra inference CUDA, thời gian build và chất lượng truy vấn trên máy thật. Tài liệu VALIDATION.md ghi kết quả kiểm tra bản đóng gói.

Lượt 28/11 ghi **38/38 bài kiểm thử**. Sau khi thêm các ca kiểm tra checklist, deadline và lọc bảng màu, lượt 29/11 ghi **41/41**, cùng build 4.971 ảnh, tìm ảnh CUDA và nộp KIS/QA bằng Chrome trong chế độ luyện. Kiểm tra trình duyệt lại với server đang chạy:

```powershell
# Nếu chuyển máy: cài Playwright vào thư mục công cụ riêng, dùng Chrome đã có.
& "D:\UIT\.venvs\ml-gpu\Scripts\python.exe" -m pip install --target .runtime\browser-tools playwright
& "D:\UIT\.venvs\ml-gpu\Scripts\python.exe" scripts\smoke_browser.py --expected-count 4971
```

Smoke browser chặn request ngoài localhost và chỉ nộp mock. Khi checkpoint đã tải, có thể đặt `$env:HF_HUB_OFFLINE="1"` trước start để nạp từ cache; không đặt biến này trước lần tải model đầu tiên. Không cần đặt HF token cho baseline công khai.

Bản Qwen checklist đã qua lượt Chrome với ảnh `08_353.jpg` trên cổng 8002. Khi người thi xác nhận, DRES mock trả `MOCK_ACCEPTED`. Checklist cần người kiểm tra bằng chứng vì đã có ca model ghi màn hình xanh nhưng vẫn đánh dấu đạt điều kiện màn hình đỏ. Các phép thử DRES thuộc chế độ luyện hoặc HTTP giả lập. Xem README cho thao tác nộp hiện tại. [Tiến độ và bằng chứng kiểm thử](notes/PROGRESS.md)

## Nguồn tham khảo

- Hệ thống mẫu của giảng viên tại commit `fe88a016`. [Repo Castle5000 Contest](https://github.com/linh222/castle5000_contest/tree/fe88a0164ccc13504997ec83efe06ef1d841d5f2)
- Mô hình, tokenizer và API huấn luyện sẵn. [OpenCLIP](https://github.com/mlfoundations/open_clip) · [Bài báo SigLIP 2](https://arxiv.org/abs/2502.14786)
- Web API và đánh giá. [FastAPI](https://fastapi.tiangolo.com/) · [DRES](https://github.com/dres-dev/DRES)
- Hướng dẫn cuộc thi `DRES_HuongDan_Castle5000_QA.pdf`, mục 7–10 cho định dạng bài nộp và phản hồi.

## Kiến trúc và tái lập môi trường

## Đề bài và kiến trúc

Castle5000 có **5.000 ảnh `1280 × 720`** từ camera tĩnh trong bếp. KIS yêu cầu tìm một ảnh đúng của mô tả hoặc sự kiện. QA yêu cầu một đáp án chữ, ví dụ màu sắc hoặc số lượng, có thể dùng ảnh tìm được để kiểm tra. Trong buổi thi của nhóm, người thi đọc TV và nhập phần đề đã hiện. Khi diễn tập, dùng các mốc `0s`, `30s`, `60s`, `90s`, thêm `120s` nếu bài có năm mức. Ảnh gốc giữ theo Batch và phần số frame dùng để duyệt lân cận. [Kiểm kê dữ liệu](artifacts/data_audit.json) · [Bộ đề diễn tập](evaluation/kis_staged.jsonl)

```mermaid
flowchart LR
    P[Ảnh gốc] --> I[Chỉ mục vector đã chuẩn hóa]
    M[Metadata partner] --> B[BM25]
    TV[Gợi ý trên TV] --> UI[Người thi nhập vào web]
    UI --> API[FastAPI local]
    API --> S[Truy xuất và xếp hạng]
    API --> V[Gemini viết câu tìm và đọc ảnh]
    V -->|Câu tìm tiếng Anh| S
    I --> S
    B --> S
    S -->|Ảnh ứng viên| UI
    S -->|Tối đa tám ảnh| V
    UI --> G[Gateway gửi mã KIS hoặc chữ QA]
    G --> D[DRES mock hoặc DRES của BTC]
```

| Khâu | Cách hệ thống xử lý |
|---|---|
| Build offline | OpenCLIP ViT-B/32 với `laion2b_s34b_b79k`, PyTorch trên CUDA hoặc CPU, Pillow đọc ảnh và tạo thumbnail. Index local đã kiểm chứng có **4.971 × 512** số `float32`, chuẩn hóa L2. |
| Truy xuất | NumPy tính điểm cosine chính xác trên toàn bộ vector. Nếu có metadata, app cộng `0.5 × std(điểm ảnh) × điểm khớp metadata`. Metadata mô tả 5.000 ảnh từ bản partner `b317148`, ghép đủ 4.971 ảnh đã lập chỉ mục theo tên file. |
| Gợi ý và bằng chứng | Khi bấm **Xử lý gợi ý**, model tạo một câu tìm EN. Backend truy xuất 24 ảnh, đưa tối đa tám ứng viên có mã hợp lệ cho model đọc. QA hiện lấy bằng chứng từ một frame. Checklist KIS đưa đề xuất để người thi xác nhận. |
| Giao diện và gửi bài | HTML, CSS và JavaScript chạy trên FastAPI/Uvicorn. Gateway kiểm tra phiên, loại task và mã ảnh, rồi gửi payload qua HTTPX. |
| Đối chứng encoder | Chỉ mục letterbox và phép đo SigLIP 2 được quản lý riêng. Thông số và bảng đo ở mục 7. |

CLIP hiện resize cạnh ngắn về 224 rồi crop giữa `224 × 224`. Một ảnh `1280 × 720` trở thành `398 × 224` trước khi cắt khoảng 44% chiều ngang. Letterbox giữ đủ khung với chiều cao nội dung khoảng 126 pixel. SigLIP 2 của partner dùng **So400m/16 ở 384 px**, resize thành ảnh vuông và có **64 vị trí token**. CLIP có 77 vị trí. Hai encoder dùng hai không gian vector riêng. [Mã encoder](castle/model.py) · [Mã BM25 của partner](https://github.com/nguyenanfms/castle5000-image-retrieval/blob/b317148/backend/app/metadata_search.py) · [Checkpoint SigLIP 2](https://huggingface.co/timm/ViT-SO400M-16-SigLIP2-384)

## 1. Đặt code đúng chỗ

Giải nén **nội dung** gói này vào `D:\UIT\DS314\Final_Project`. File `config.json` và thư mục `castle`, `web`, `scripts` phải nằm ngang hàng với `data` đang có. Không đặt code vào `data`.

```text
D:\UIT\DS314\
├── castle5000-image-retrieval/    Module BM25 và bản SigLIP 2 của partner
└── Final_Project/
    ├── config.json, requirements.txt
    ├── castle/                   FastAPI, encoder, catalog, xếp hạng và DRES
    ├── web/                      Giao diện HTML, CSS và JavaScript
    ├── scripts/                  Setup, build, start, benchmark và smoke test
    ├── tests/                    Unit/API test
    ├── evaluation/               Ảnh đã gán nhãn và các gợi ý theo mốc
    ├── data/                     Batch1, Batch2, Batch3
    ├── artifacts/                Chỉ mục, thumbnail, báo cáo và lịch sử nộp
    ├── .runtime/                 Metadata và công cụ tùy chọn
    ├── .cache/                   Checkpoint đã tải
    └── notes/                    Tiến độ và nhật ký thực nghiệm
```

Trên nhánh `ph`, `Final_Project/` là thư mục con trong repo nhóm. Cấu hình nhánh tìm module BM25 ở thư mục cha và metadata tại `../runtime-data/image-metadata`. Đặt thư mục ảnh đã được cấp bằng `data_dir`. App chỉ đọc ảnh gốc và lưu dữ liệu được sinh ra dưới `artifacts/`, `.cache/` và `.runtime/`.

## 2. Cài bằng venv ml-gpu có sẵn

Mở PowerShell trong VS Code:

```powershell
cd D:\UIT\DS314\Final_Project
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup.ps1
```

Script tìm `D:\UIT\.venvs\ml-gpu\Scripts\python.exe`, sau đó `D:\UIT\ml-gpu\Scripts\python.exe`. Nếu venv nằm nơi khác, truyền đường dẫn thật:

```powershell
.\scripts\setup.ps1 -Python "D:\UIT\DUONG_DAN_THAT\ml-gpu\Scripts\python.exe"
```

Script lưu pip freeze trước khi cài ở `.runtime/environment_before.txt`, dùng constraints giữ nguyên các bản torch/torchvision/torchaudio/numpy đã có. Không dùng `--upgrade`, không tự cài lại CUDA/driver, không tạo venv mới. Nếu resolver báo xung đột thì dừng và gửi nguyên lỗi; không tự hạ torch. Lưu ý: cài thêm open_clip vẫn có thể bổ sung/thay phiên bản các dependency khác; nếu venv đang dùng cho công việc quan trọng, cân nhắc venv riêng sau buổi thi thử.

Constraints cũng giữ Pillow hiện có; requirements cho phép Pillow 13 đã kiểm chứng trên máy này. Doctor trả mã lỗi nếu dependency/import/data/mapping không hợp lệ và setup dừng theo mã đó; CPU fallback vẫn được cho phép.

`doctor` hiển thị Python thật, import torch/vision/open_clip, CUDA, GPU, số ảnh mỗi Batch, số mã DRES trùng/chưa nhận dạng. CUDA False vẫn cho chạy CPU. Chỉ kết luận máy chạy GPU sau khi doctor in CUDA True.

## 3. Tạo chỉ mục

```powershell
.\scripts\build_index.ps1
```

Lần đầu cần internet để tải checkpoint ViT-B-32 / laion2b_s34b_b79k. Tải xong, dữ liệu và model nằm trên máy, truy vấn không gọi dịch vụ AI trả phí. Máy chủ DRES vẫn cần internet khi thi.

RTX 3050 Laptop 6 GB: bắt đầu batch 16, không mở thêm model lớn cùng lúc. Nếu OOM, script giảm batch và thử lại; nếu batch 1 vẫn không đủ, dừng ứng dụng GPU khác hoặc dùng CPU:

```powershell
.\scripts\build_index.ps1 -BatchSize 8
.\scripts\build_index.ps1 -Device cpu -BatchSize 4
```

Embedding từng ảnh được cache; ngắt build có thể chạy lại. Index cũ chỉ được thay sau khi thế hệ index mới hoàn tất. Ảnh hỏng được ghi trong `artifacts/build_report.json`; số ảnh lập index có thể thấp hơn số file, cần xem báo cáo. Hai ảnh bảng màu mẫu được loại theo SHA-256 chính xác. Các bảng màu khác không được đảm bảo tự nhận diện: thêm filename hoặc relative path vào `data/exclude.txt`, mỗi dòng một ảnh, rồi build lại. Không xóa ảnh gốc.

Máy local ngày 20/11/2026 có 5000 ảnh đọc được, 12 file trùng hai hash đã biết và 17 bảng màu khác đã xem trực tiếp. Bản index cuối có **4971 ảnh**, 0 lỗi. Danh sách 17 path cụ thể nằm trong `data/exclude.txt`; bản sao ở `evaluation/calibration_exclusions.txt` để khôi phục khi chuyển máy. Không loại theo khoảng frame và không khẳng định đã nhận diện mọi bảng màu khác.

Trước build đầu tiên có thể chạy kiểm tra nhỏ bằng CLIP thật:

```powershell
& "D:\UIT\.venvs\ml-gpu\Scripts\python.exe" scripts\smoke_clip.py
```

Nếu đổi model, pretrained hoặc item_prefix trong config.json, chạy build lại rồi khởi động lại server. Đổi model sẽ tạo cache riêng, không trộn embedding các model.

## 6. Nếu nhóm có metadata CSV

File CSV không nằm trong các tệp đã cung cấp, nên gói không tự giả định đã có caption.

Trong config.json, đặt `metadata_csv` là đường dẫn CSV tương đối với dự án hoặc đường dẫn tuyệt đối. Cột `imageID` được dùng nguyên giá trị để nộp. Khóa nối ưu tiên `relative_path`, rồi `filename`; nếu chỉ có hour/frame thì dựng tên HH_frame.jpg.

```csv
relative_path,imageID,description
Batch1/08_262.jpg,day1_Kitchen_08_262,People in a kitchen
```

Nếu các Batch có file trùng tên nhưng thuộc ngày/nguồn khác nhau, metadata cần relative_path và imageID đúng cho từng file. Không coi Batch1/2/3 là day1/2/3. Nếu không có metadata, mặc định item_prefix theo tài liệu thầy là day1_Kitchen_; đối chiếu collection thực tế trước khi thi.

Cột `description` trong CSV phục vụ danh mục ảnh. Bộ mô tả dùng cho BM25 đọc từ JSONL của partner qua `image_metadata_dir`. Hai nguồn có khóa nối và mục đích riêng.

### Phương án nộp QA qua API

Trong Postman, chọn **POST**, thay các giá trị giữ chỗ trong URL dưới đây và chọn **Body → raw → JSON** (`Content-Type: application/json`). Kiểm tra lại Viewer đang ở đúng task QA trước khi bấm **Send**. Cả hai loại bài dùng endpoint này và DRES tự gắn bài vào task đang chạy, nên không gửi `taskId`.

```text
https://dres.2hbread.com/api/v2/submit/<EVALUATION_ID>?session=<SESSION_ID>
```

Body QA chỉ có trường `text` trong đối tượng đáp án. Số `3` chỉ minh họa cú pháp.

```json
{"answerSets":[{"answers":[{"text":"3"}]}]}
```

## PE-Core offline trên Castle5000

Replay dùng **22 ca, 88 gợi ý tiếng Anh** ở 0/30/60/90 giây, nhãn theo cửa sổ đã rà và cùng 4.950 ảnh đủ điều kiện. Mã hóa ảnh PE một lần trên RTX 3050 6 GB bằng tiền xử lý toàn khung của Meta. Mã hóa câu trên CPU và xếp hạng bằng NumPy. Mọi phép gộp min-rank dùng cùng số ảnh đầu ra và ghép qua khóa ảnh của manifest. Đã tái lập hạng của CLIP + BM25, SigLIP 2 + BM25 và min-rank CLIP/SigLIP 2 tới top 200 ở cả 88 lượt. Không phát sinh lượt Gemini. [Tài liệu PE-Core của Meta](https://github.com/facebookresearch/perception_models/blob/main/apps/pe/README.md#perception-encoder-core)

| Phương pháp | Hit@24 ở 0 / 30 / 60 / 90 giây | Vào top 24 đến 30 giây | Từng vào top 24 | Hit@100 ở 60 giây |
| --- | --- | ---: | ---: | ---: |
| CLIP + BM25 | 0 / 5 / 11 / 9 | 5/22 | 12/22 | 14/22 |
| **SigLIP 2 + BM25** | **1 / 8 / 10 / 11** | **9/22** | **14/22** | **16/22** |
| Min-rank CLIP/SigLIP 2 | 1 / 8 / 11 / 11 | 9/22 | 15/22 | 18/22 |
| PE-Core S16-384 | 0 / 3 / 6 / 5 | 3/22 | 8/22 | 10/22 |
| PE-Core S16-384 + BM25 | 0 / 6 / 11 / 10 | 6/22 | 13/22 | 15/22 |
| Min-rank SigLIP 2/PE-Core S | 0 / 9 / 11 / 11 | 9/22 | 13/22 | 17/22 |
| Min-rank CLIP/SigLIP 2/PE-Core S | 0 / 8 / 10 / 11 | 8/22 | 13/22 | 18/22 |
| PE-Core B16-224 | 1 / 2 / 5 / 7 | 3/22 | 8/22 | 7/22 |
| PE-Core B16-224 + BM25 | 2 / 9 / 11 / 10 | 10/22 | 13/22 | 15/22 |
| Min-rank SigLIP 2/PE-Core B | 1 / 9 / 10 / 11 | 9/22 | 14/22 | 17/22 |
| Min-rank CLIP/SigLIP 2/PE-Core B | 1 / 9 / 10 / 11 | 9/22 | 14/22 | 19/22 |

Với PE-Core S, BM25 nâng độ phủ qua bốn mốc từ **8 lên 13 ca**. Khi ghép S với SigLIP 2, ca điện thoại di chuyển vào top 24 sớm 30 giây và ca nhóm cạnh bếp sớm 30 giây. Ở ca ba người ở ba vị trí, SigLIP 2 đưa ảnh đúng lên hạng 14 ở gợi ý đầu, min-rank đưa xuống hạng 26 và mất ca này qua bốn mốc. Chênh lệch độ phủ qua bốn mốc của min-rank so với SigLIP 2 là **−1 ca**, khoảng bootstrap theo ca từ **−13,6 đến 0 điểm phần trăm**.

PE-Core B + BM25 thêm ca màn hình ở sofa từ hạng 648 lên hạng 4 tại 30 giây, và đưa ca nhóm cạnh bếp vào top 24 ngay ở gợi ý đầu từ hạng 115 xuống 21. Trong bốn mốc, B bỏ lỡ hai ca SigLIP 2 tìm được. Ghép B với SigLIP 2 cứu lại ca cạnh bồn rửa ở 90 giây, đổi ca ba vị trí lấy ca sofa, tổng **14/22**. Khoảng bootstrap ghép cặp của biến thể ghép là **−13,6 đến +13,6 điểm phần trăm** so với SigLIP 2. [Kết quả B theo từng ca](artifacts/kis_pe-core-b16-224_20261130/report.json)

PE-Core dùng ngữ cảnh **32 token**, tính cả hai token đặc biệt. **16/88** câu bị cắt ở 90 giây. Với 16 câu rút gọn soạn trước khi chạy, điểm SigLIP 2 và BM25 vẫn dùng câu gốc. Riêng tại 90 giây, cả S và B + BM25 tăng từ 10 lên 11 ca top 24. B ghép SigLIP 2 tăng từ 11 lên 12. Độ phủ tính qua bốn mốc giữ ở 13 ca cho mỗi model PE riêng và 14 ca cho bản ghép B. [Câu rút gọn](evaluation/kis_pe_short_hints.json) · [Kết quả S theo từng ca](artifacts/kis_pe-core-s16-384_20261130/report.json)

| Checkpoint | Thời gian dựng 4.971 vector | CUDA peak allocated | Dung lượng vector | Text CPU p50 / p95 sau lượt đầu |
| --- | ---: | ---: | ---: | ---: |
| S16-384 | 355,7 s | 302 MiB | 9,7 MiB | 0,067 / 0,088 s |
| B16-224 | 188,8 s | 491 MiB | 19,4 MiB | 0,192 / 0,468 s |

Độ trễ trong bảng chỉ tính mã hóa câu. **Giữ SigLIP 2 + BM25 làm mặc định 8006.** B đơn lẻ thêm một ca sớm và có ít ca vào top 24 hơn khi tính cả bốn mốc. B ghép giữ 14/22 với chi phí của hai text tower. Min-rank CLIP/SigLIP 2 đạt 15/22 qua bốn mốc và cùng 9/22 đến 30 giây, trong khi Hit@5 ở 30/60/90 giây là 5/6/6 so với **6/7/7** của SigLIP 2. PE-Core dùng để đối chứng offline trên bộ này. Mẫu 22 ca giới hạn mức khái quát của quyết định.

Đã đối chiếu cách nạp từng tower với `pe.CLIP` của Meta trên một ảnh Castle5000 và hai câu. Cosine giữa các vector đạt **1,000000** khi làm tròn sáu chữ số. Rà ba nhóm ảnh đổi thời điểm xuất hiện cho thấy gợi ý đầu của ca ba vị trí chỉ nêu có ba người đàn ông trong bếp, nên nhiều frame cùng khớp câu ngắn. Chỉ số replay chấm khả năng thấy đúng sự kiện đã gán nhãn. [Đối chiếu vector S](artifacts/kis_pe-core-s16-384_20261130/parity.json)

Chạy lại từ thư mục dự án với checkpoint và mã Meta đã lưu trong `.runtime/pe-eval/` trên D. Chọn `PE-Core-B16-224` hoặc `PE-Core-S16-384`.

```powershell
$pePython = 'D:\UIT\.venvs\ml-gpu\Scripts\python.exe'
$peModel = 'PE-Core-B16-224'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '1'
& $pePython -m scripts.benchmark_kis_pe pilot --model $peModel --batch 8
& $pePython -m scripts.benchmark_kis_pe build --model $peModel --batch 24
& $pePython -m scripts.benchmark_kis_pe replay --model $peModel
```

## Đợt thực nghiệm theo kế hoạch DS314

Ngày 30/11/2026, chạy theo `DS314_Castle5000_ke_hoach_thuc_nghiem.md` với 4.971 ảnh chỉ mục, 21 ảnh `test_card` ẩn và 4.950 ảnh đủ điều kiện. Bản chuẩn là SigLIP 2 + BM25, Qwen3-VL 4B local. Replay A trên 22 ca và 88 gợi ý tái lập SHA-256 báo cáo cũ. Kết quả B với CLIP khớp cả 88 lượt, và hạng baseline B trên SigLIP 2 khớp A. Mọi lượt mới chạy local, dùng 0 Gemini.

### A và B trên các ca mới

Chọn 24 ảnh mốc ứng viên với seed 314, tránh khoảng ±120 số hiệu frame của nhãn cũ trong cùng Batch/giờ. Xem ảnh nguồn và các frame lân cận rồi khóa 19 cửa sổ có mô tả đủ rõ. Soạn bốn gợi ý EN cho mỗi ca từ ảnh, cùng mô tả VI, trước khi mở hạng và không dùng caption partner làm câu truy vấn. Các cửa sổ được một người rà và chưa bao phủ mọi ảnh tương đương trong kho. [Nhãn 19 cửa sổ mới](evaluation/kis_new_windows_20261130.jsonl)

| Tập và chế độ | Hit@24 tại 0 / 30 / 60 / 90 giây | Từng vào top 24 | Hit@100 tại 60 giây |
| --- | --- | ---: | ---: |
| 22 ca cũ, SigLIP 2 + BM25 | 1 / 8 / 10 / 11 | 14/22 | 16/22 |
| 22 ca cũ, B theo trường | 1 / 10 / 12 / 12 | 14/22 | 15/22 |
| 22 ca cũ, B ghép theo người | 1 / 10 / 13 / 12 | 14/22 | 15/22 |
| 19 ca mới, SigLIP 2 + BM25 | 2 / 1 / 3 / 4 | 5/19 | 8/19 |
| 19 ca mới, B theo trường | 2 / 4 / 3 / 6 | 8/19 | 8/19 |
| 19 ca mới, B ghép theo người | 2 / 4 / 4 / 6 | 9/19 | 8/19 |

Trên ca mới, B ghép theo người đưa **5/19** ca vào top 24 đến hết 30 giây so với **2/19** của baseline. Thêm 4 ca và mất 0 ca theo chỉ số từng vào top 24. Bootstrap theo ca cho chênh lệch **+5,3 đến +42,1 điểm phần trăm** trên nhãn cửa sổ này. Ở 90 giây, ảnh hợp lệ xếp trên frame đối chứng đã rà ở **8/12** cặp, baseline **7/12**. Tách điểm vật cầm và mở thêm pool chưa thêm ca từng vào top 24. B ưu tiên cộng điểm cho cùng một người, với p95 phần metadata riêng **16,35 ms** trên 76 gợi ý mới. [Replay B trên 22 ca](artifacts/kis_experiment_plan_20261130/B_siglip.json) · [Replay A/B trên 19 ca mới](artifacts/kis_experiment_plan_20261130/new_confirmation.json)

**A dùng lưới theo gợi ý hiện tại.** Trên lưới 24 ô, quota và baseline đều đạt 12/22 ca trên tập cũ, 3/19 trên tập mới, khi ngân sách là 24 ảnh phân biệt cho cả phiên. Chrome đo 36 lượt trên cổng 8006 với lưới 20/24/48, kích thước viewport 1440×900, 0 lỗi trang. Riêng 12 lượt lưới 24 có thumbnail đầu tiên xuất hiện p95 **546 ms** sau thao tác tìm trong phiên đã nạp. Có 5/12 lượt có ảnh đích trong lưới và trong vùng nhìn, còn 3/12 khi tính ngân sách tích lũy theo quy tắc tự động. Mỗi kích thước dùng nhóm ca riêng. Số này đo trình duyệt và ảnh phân biệt do script đếm. [Đo Chrome](artifacts/kis_experiment_plan_20261130/A_browser.json) · [Replay A](artifacts/kis_experiment_plan_20261130/A/report.json)

### C, QA và cấu hình chọn

**C dùng đối chứng 100 ảnh đã khóa từ pilot cũ**, gồm ảnh đích và ảnh nhiễu. Xác nhận lại ID, tọa độ, SHA của box partner và tái lập hạng Hit@24 cũ bằng các vector CLIP crop đã lưu. Dùng SigLIP 2 toàn ảnh, ở 60 giây cả toàn ảnh, ô chồng lấn và box partner đều đạt **21/22** trong pilot. Riêng ba ca còn thiếu đích trong pool B, SigLIP 2 toàn ảnh đạt **3/3** trong pilot và thêm box đạt **2/3**. Trần truy xuất trên toàn corpus cần đọc từ A/B vì pilot có chủ đích đưa ảnh mốc vào mẫu. Chọn SigLIP 2 toàn ảnh cho app. [Pilot ghép vùng](artifacts/kis_experiment_plan_20261130/C_siglip/report.json)

**QA dùng ảnh bằng chứng do người thi chọn.** Chạy lại đủ 24 câu với SigLIP 2 và Qwen. Trong 16 câu một ảnh có đáp án, Qwen đúng **14**, sai **0**, bỏ qua **2** khi cho đúng ảnh. Dùng top 1 của SigLIP 2, Qwen đúng **8**, sai **3**, bỏ qua **5**. Bốn câu thiếu chứng cứ đều được bỏ qua trong hai luồng một ảnh. Nhận hai ảnh cùng lúc hoặc qua contact sheet bỏ qua **4/4** câu so sánh có đáp án. Hỏi hai câu con đã soạn cho từng ảnh, rồi ghép bằng quy tắc, đúng **3/4** khi chạy lại. Q24 về thứ tự thời gian giữ ở trạng thái thiếu chứng cứ. Bản thử giữ thao tác xem A/B và xác nhận thủ công. [QA 24 câu](artifacts/kis_experiment_plan_20261130/D_qa_siglip.json) · [QA tách từng vế](artifacts/kis_experiment_plan_20261130/D_qa_pair_split.json)

**Chọn B làm tùy chọn trên bản thử 8008**, nhãn **SigLIP 2 + BM25 theo người**. Dùng bộ chấm theo trường và theo người đã đối chứng, với toàn cảnh làm kênh ảnh duy nhất. API thật trên cổng 8008 trả **76/76 danh sách top 24 trùng thứ tự** benchmark và lưu JSONL với mode tương ứng. HTTP nguội **14,95 giây**, p50/p95 sau lần đầu **0,355/0,402 giây**. Bản thi mặc định SigLIP 2 + BM25. Qwen local trả **Xanh dương** cho ảnh laptop QR và Chrome qua **16 mục**, gồm chọn B, mở A/B và nộp QA mock. Có 0 lỗi trang, 0 request ra ngoài localhost và 58 test Python qua. [API B](artifacts/kis_experiment_plan_20261130/B_live_8008.json) · [Chrome bản thử](artifacts/kis_experiment_plan_20261130/B_browser_report.json)

Kho nhãn mở rộng có [240 cửa sổ nháp để rà](artifacts/kis_experiment_plan_20261130/expansion_review_queue.json), lấy từ các khối số hiệu frame, tách khỏi 19 ca đã chấm và 22 ca cũ theo khối có nhãn. Đề nháp dựa vào metadata partner nên cần viết lại từ ảnh và có người rà thứ hai trước khi dùng làm thước đo. Thử ghim và đo người thi thật còn cần lượt người dùng.
