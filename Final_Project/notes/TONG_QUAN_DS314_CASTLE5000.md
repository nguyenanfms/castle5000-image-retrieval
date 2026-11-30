# Tổng quan đề bài và hệ thống Castle5000

**Đồ án cuối kỳ môn DS314 – Rút trích và Truy vấn thông tin, UIT**

**Bản hệ thống** Castle Local trên máy ngày 29/11/2026. Mốc bàn giao trên GitHub là nhánh `ph`, commit `10f6535`. [Mã nguồn trên GitHub](https://github.com/nguyenanfms/castle5000-image-retrieval/tree/10f6535/Final_Project)

Xem bản hướng dẫn dùng chung đã hợp nhất kiến trúc, cách chạy, KIS/QA và phép đo ở [README tiếng Việt](../README_VI.md).

Castle Local giúp đội thi tìm ảnh trong kho Castle5000, xem bằng chứng và nộp bài qua API DRES. Hệ thống dùng OpenCLIP để tìm ảnh theo mô tả, kết hợp điểm BM25 từ metadata của nhóm để ưu tiên các chi tiết như đồ vật và trang phục. Người thi có thể xem ảnh rồi xác nhận nộp. Khi bật xử lý gợi ý, app mặc định dùng Gemini 4 Hydrogen `LOW` với Flash-Lite 3.5 `MINIMAL` dự phòng lỗi tạm thời. KIS dùng checklist để đề xuất ảnh cho người thi xác nhận.

## 1. Đề bài và hình thức thi

Castle5000 gồm 5.000 ảnh chụp trong bối cảnh bếp bằng camera tĩnh. Ảnh gốc trên máy đều có kích thước `1280 × 720`. Thử thách là tìm khoảnh khắc hoặc trả lời về một chi tiết nhìn thấy trong kho ảnh. Nhiều frame có cùng góc camera và bố cục. Hành động đang diễn ra, vật trên tay, vị trí người và trạng thái đồ vật thường là các dấu hiệu phân biệt. [Báo cáo kiểm kê ảnh](../artifacts/data_audit.json)

| Loại task | Đầu vào đội nhận | Kết quả gửi DRES | Cách chấm |
|---|---|---|---|
| **KIS** — Known-Item Search | Mô tả một ảnh hoặc sự kiện | Mã của một ảnh thuộc collection `castle5000` | DRES đối chiếu tự động với tập mã ảnh đúng. Một sự kiện có thể có nhiều ảnh được chấp nhận. |
| **QA** — Question & Answer | Câu hỏi về nội dung nhìn thấy, ví dụ màu sắc, vật thể hoặc số lượng | Một đáp án chữ ngắn theo ngôn ngữ câu hỏi | Trọng tài chấm. DRES thường báo đã nhận và chờ chấm. |

BTC khởi chạy task, đồng hồ đếm ngược và đề được hiển thị. Hướng dẫn DRES nêu mỗi task thường kéo dài 5 phút. Bài đúng sớm có lợi về điểm, bài sai bị phạt. Với QA, điểm tính theo thời điểm gửi đáp án. Hướng dẫn dẫn chiếu công thức tính điểm ở buổi 6. *DRES_HuongDan_Castle5000_QA.pdf, mục 1, 7–9.*

### Gợi ý hiện theo thời gian

Theo mô tả buổi thi của nhóm, đề chiếu trên TV và được bổ sung khoảng mỗi 30 giây. Một task có thể có bốn mức ở `0s`, `30s`, `60s`, `90s` và có thêm mức `120s` khi đề có năm mức. Đây là lịch dùng để diễn tập. Khi thi, lấy thời gian thực tế từ màn hình đề.

Người thi đọc TV và gõ/dán phần đã hiện. Ở ô **Đề và các gợi ý đã hiện**, giữ các dòng còn liên quan, thêm dòng mới rồi bấm **Xử lý gợi ý**. Với KIS, ưu tiên các cụm mô tả hành động, màu sắc, đồ vật và quan hệ vị trí. Với QA, giữ nguyên câu hỏi và bổ sung các gợi ý để model biết cần trả lời điều gì. Nếu đã có mô tả tiếng Anh tốt, có thể tìm trực tiếp qua **Tìm ảnh**. Nút **Cập nhật task** đồng bộ loại bài khi BTC chuyển câu. [Kế hoạch diễn tập](KE_HOACH_THUC_HIEN.md)

### Vai trò của các thành phần

| Thành phần | Công việc |
|---|---|
| DRES Viewer hoặc TV | Hiển thị đề, gợi ý, thời gian và bảng điểm. |
| Người thi | Đọc và nhập gợi ý, đối chiếu ảnh hoặc đáp án, chọn gửi theo xác nhận hoặc bật tự nộp cho buổi thi. |
| Castle Local | Lập chỉ mục, tìm ảnh, hiển thị ứng viên và bằng chứng, tạo đáp án tự động khi được bật, gửi dữ liệu đúng định dạng. |
| DRES API | Xác thực, cung cấp evaluation và task, nhận bài và trả trạng thái chấm. |
| GitHub nhánh `ph` | Lưu mã nguồn để nhóm phát triển, chia sẻ và bàn giao bài. Mỗi lượt thi gửi mã ảnh hoặc câu trả lời từ app qua API. |

## 2. Kiến trúc tổng thể

```mermaid
flowchart LR
    subgraph Offline[Chuẩn bị dữ liệu]
        Photos[Ảnh Castle5000 theo Batch] --> Build[OpenCLIP mã hóa ảnh]
        Build --> Index[Chỉ mục vector CLIP]
        Photos --> Catalog[Danh mục ảnh và mã DRES]
        Metadata[Metadata ảnh của nhóm] --> BM25[Chỉ mục từ khóa BM25]
    end
    TV[Đề và gợi ý trên TV] --> User[Người thi nhập gợi ý]
    User --> UI[Web Castle Local]
    UI --> API[FastAPI trên máy]
    API --> Search[Tìm ảnh và xếp hạng]
    API --> Model[Gemini API]
    Model -->|Mô tả tiếng Anh| Search
    Index --> Search
    BM25 --> Search
    Catalog --> Search
    Search -->|Ứng viên| UI
    Search -->|Ảnh ứng viên| Model
    Model -->|Đáp án và bằng chứng| API
    API --> Gateway[Gateway nộp bài]
    Gateway --> Practice[DRES mock trên máy]
    Gateway --> DRES[DRES API của BTC]
    DRES -->|Trạng thái bài nộp| Gateway
```

Hệ thống có một bước chuẩn bị trước buổi thi và một vòng lặp xử lý khi có đề. Bước chuẩn bị mã hóa ảnh thành vector và lưu chỉ mục. Khi người dùng tìm, backend chỉ mã hóa câu mô tả hoặc lấy vector ảnh đã có, rồi tính điểm với chỉ mục. Bước kiểm chứng bằng model thị giác chỉ đọc nhóm ảnh đầu và được gọi khi bấm **Xử lý gợi ý** trong chế độ tự nộp. Tách hai bước giúp **Tìm ảnh** tiếp tục dùng được khi Ollama dừng hoặc Gemini gặp lỗi. [Backend](../castle/app.py) · [Tìm kiếm](../castle/index.py) · [Xử lý gợi ý](../castle/auto_answer.py)

## 3. Công nghệ và trách nhiệm

| Công nghệ | Vai trò trong Castle Local |
|---|---|
| Python, FastAPI, Uvicorn | Chạy web và API trên `127.0.0.1`. Khởi tạo chỉ mục, quản lý phiên, nhận truy vấn và gọi gateway. |
| HTML, CSS, JavaScript | Giao diện tiếng Việt, bộ lọc, lưới thumbnail, hộp xem ảnh, ảnh lân cận, nhập gợi ý và lịch sử nộp. |
| OpenCLIP ViT-B/32, `laion2b_s34b_b79k` | Mô hình pretrained mã hóa ảnh và văn bản thành vector cùng không gian 512 chiều. Dùng trọng số đã huấn luyện sẵn. |
| PyTorch, CUDA | Chạy encoder ảnh và chữ trên GPU khi khả dụng. Cấu hình `auto` dùng CPU khi CUDA vắng mặt. |
| NumPy | Lưu ma trận `float32`, chuẩn hóa L2 và tính điểm toàn bộ ứng viên bằng phép nhân ma trận–vector. |
| Pillow | Đọc ảnh, chuẩn hướng EXIF khi build, tạo thumbnail và JPEG có số thứ tự cho model thị giác. |
| Metadata và BM25 của repo nhóm | Tìm từ khóa trong các mô tả tiếng Anh đã sinh trước cho từng ảnh. Ghép bằng tên file và đưa điểm bổ sung vào xếp hạng. |
| Qwen3-VL 2B và Ollama | VLM chạy local dùng trong các phép đo Qwen. |
| Gemini API | Provider tùy chọn cho cùng công việc. Bản thử `gemini-4-hydrogen` được cấu hình mức suy luận `HIGH`. |
| Pydantic và HTTPX | Kiểm tra cấu trúc input và JSON của model, gọi Ollama, Gemini và DRES qua HTTP. |
| PowerShell, `unittest`, FastAPI TestClient và Playwright | Tiện ích cài đặt, build, khởi động, kiểm thử logic, gọi API trong tiến trình và kiểm thử giao diện Chrome. |

Máy đã xác minh chạy Windows với RTX 3050 Laptop 6 GB VRAM, khoảng 11,7 GiB RAM và Python 3.14.3 trong `D:\UIT\.venvs\ml-gpu`. Bộ môi trường thực nghiệm dùng `torch 2.14.1+cu130`, `torchvision 0.29.2` và `open_clip_torch 3.3.0`. Các script setup ghi lại dependency đang có và dùng constraints bảo toàn các gói lõi của môi trường. [Kết quả kiểm tra máy](EXPERIMENTS.md) · [Bài báo CLIP](https://proceedings.mlr.press/v139/radford21a.html) · [OpenCLIP](https://github.com/mlfoundations/open_clip) · [Qwen3-VL trên Ollama](https://ollama.com/library/qwen3-vl:2b) · [Gemini 4 Hydrogen](https://ai.google.dev/gemini-api/docs/models/gemini-4-hydrogen)

## 4. Dữ liệu và cách tạo chỉ mục

### Danh mục ảnh

`castle/catalog.py` quét đệ quy các ảnh trong `data/`. Mỗi bản ghi có đường dẫn tương đối, tên file, Batch, phần giờ và số frame phân tích từ tên, mã DRES và khóa dùng trong API. `Batch1`, `Batch2`, `Batch3` là cách tổ chức thư mục. Phần `08` dùng cho bộ lọc giờ và `353` dùng cho thứ tự frame trong nhóm nguồn/giờ. Thời gian chính xác của frame cần dữ liệu thời gian riêng.

Tên `08_353.jpg` ánh xạ thành `day1_Kitchen_08_353`. Nếu cấu hình một CSV ánh xạ chính thức, app ưu tiên cột `imageID`. Trường hợp mã bị trùng hoặc thiếu sẽ bị chặn ở bước nộp KIS. CSV ánh xạ mã DRES và metadata JSONL mô tả của partner phục vụ hai công việc khác nhau. [Danh mục ảnh](../castle/catalog.py) · [Cấu hình](../config.json)

### Build một thế hệ chỉ mục

1. Đọc danh mục và đánh dấu file loại trừ. Bản đã kiểm tra bỏ 12 file khớp hai hash bảng màu mẫu và 17 đường dẫn xem thủ công trong `data/exclude.txt`. Ảnh gốc được giữ trên đĩa.
2. Xác minh ảnh mở được, chuẩn hướng, chuyển RGB và tạo thumbnail tối đa `400 × 300`. Nếu đã có vector đọc được trong cache của đúng model và fingerprint ảnh, tái sử dụng vector đó.
3. Mã hóa phần còn lại theo batch. Cấu hình bắt đầu với 16 ảnh một batch. Khi CUDA hết bộ nhớ ở batch lớn hơn một, script giảm một nửa và thử lại. Vector hoàn thành được lưu để dùng khi chạy lại.
4. Tập hợp `embeddings.npy` và `manifest.json` của một generation. Ma trận phải hữu hạn và các vector được chuẩn hóa L2. App chỉ trỏ `CURRENT.json` sang generation mới sau khi dữ liệu của generation đó đã được ghi.
5. Lúc server khởi động, đọc generation hiện hành và kiểm tra model, tiền tố mã ảnh, shape, số hàng cùng danh mục. Thao tác tìm chữ đầu tiên mới nạp mô hình CLIP vào bộ nhớ.

Generation kiểm chứng `5abe8458b4f54ed982c399f023fbf72c` có **4.971 ảnh × 512 chiều**, `float32`, khoảng **9,71 MiB** phần vector. Có 1.824 ảnh thuộc Batch1, 1.767 Batch2 và 1.380 Batch3. Báo cáo build ghi 5.000 ảnh quét, 29 loại trừ và 0 lỗi đọc/embedding. Metadata của nhóm còn đánh dấu 21 ảnh dạng `test_card` trong index này. Cấu hình local ngày 29/11 ẩn chúng khi tìm và duyệt lưới, dùng cùng generation cho phép đo đối chứng. [Mã build](../castle/index.py) · [Báo cáo build](../artifacts/build_report.json) · [Kết quả rà bảng màu](PROGRESS.md#cập-nhật-clone-trích-metadata-và-luồng-nhập-từ-tv--25112026)

## 5. Hai kỹ thuật truy vấn ảnh

### CLIP với điểm cosine

Image encoder biểu diễn ảnh bằng vector `vᵢ`. Text encoder biến mô tả, ví dụ `a person holding an open silver laptop in a kitchen`, thành vector `q`. Cả hai được chuẩn hóa về độ dài một. Khi đó `score_CLIP(i) = vᵢ · q` tương đương cosine similarity. Backend dùng NumPy tính các điểm, sắp xếp giảm dần và trả top K. Cache trong bộ nhớ giữ tối đa 128 vector truy vấn gần đây để hỗ trợ vòng lặp thử lại cùng câu.

Với khoảng 5.000 ảnh, phép tìm chính xác trên toàn bộ vector đủ nhỏ và cho phép đối chiếu thứ hạng dễ dàng. **Tìm ảnh tương tự** dùng vector của ảnh đã chọn làm `q`. Một truy vấn rỗng mở lưới theo thứ tự frame. Bộ lọc Batch/giờ thu hẹp tập kết quả. Nút xem frame lân cận hỗ trợ phân biệt hai khoảnh khắc có bố cục giống nhau. Nếu các số frame trong cùng nguồn và giờ bị trùng, app giới hạn lân cận về cùng Batch.

Điểm cosine dùng để xếp hạng. Vật nhỏ, chi tiết bị che, động tác tay và quan hệ ai cầm vật gì có thể bị lấn át trong biểu diễn toàn ảnh. Mô tả tiếng Anh ngắn, đặt cụm phân biệt ở đầu, giúp giữ chi tiết trong giới hạn token của CLIP. [Encoder](../castle/model.py) · [Xếp hạng và lân cận](../castle/index.py)

Preprocess đã xác minh trên máy dùng `Resize` cạnh ngắn về 224 rồi `CenterCrop` về `224 × 224`. Ảnh gốc `1280 × 720` đi qua kích thước `398 × 224`, nên khoảng 44% chiều ngang bị cắt ở hai mép. Tokenizer CLIP có 77 vị trí. Truy vấn laptop ở mốc 90 giây dùng 55 token kể cả token mở và đóng, còn truy vấn sát camera ở mốc 90 giây dùng 46 token. [Kết quả kiểm tra preprocess và tokenizer](PROGRESS.md)

### CLIP kết hợp BM25

Partner đã dùng Gemini 3.1 Flash-Lite sinh metadata offline cho 5.000 tên ảnh. Mỗi bản ghi có caption, hoạt động, người và trang phục, hành động, đồ họ đang cầm, vị trí, đồ vật và trạng thái, chữ nhìn thấy, ước lượng số người và chi tiết riêng. Castle Local ghép **4.971/4.971** ảnh có trong index. Những dữ liệu này được đọc từ file cục bộ trong mỗi lần chạy app.

`MetadataStore` đọc và kiểm tra JSONL, `MetadataMatcher` xây điểm khớp từ vựng. BM25 ưu tiên từ hiếm, điều chỉnh độ dài mô tả và làm bão hòa lợi ích của lặp từ. Mã của partner dùng `k1=1.2`, `b=0.75`, tách token tiếng Anh, bỏ nhiều từ phổ biến và quy gần đúng về số ít. Một mô tả có từ `laptop`, `QR`, `plaid` hoặc `zip-up` có thể phân biệt tốt hơn so với từ xuất hiện gần như mọi ảnh như `kitchen`.

```text
score_hybrid(i) = score_CLIP(i) + 0.5 × std(score_CLIP) × metadata_match(i)
```

Điểm metadata dùng phần dương của BM25 sau chuẩn hóa theo phân bố toàn kho. Khi truy vấn nói rõ số người và bộ phân tích nhận ra cách diễn đạt, bộ khớp trộn thêm điểm dựa trên ước lượng số người. Castle Local gọi `bonus` với một câu truy vấn, nên phần khớp theo từng cụm thực thể là khả năng của mã partner dành cho đầu vào `details`. App tính điểm hybrid trên cả corpus rồi mới trả các ảnh qua bộ lọc, giữ thang điểm tương đối giữa các ảnh khi đổi Batch hoặc giờ.

Web ưu tiên **CLIP + BM25** khi metadata sẵn sàng, có thể đổi sang **CLIP** để đối chiếu. API gọi thiếu `mode` dùng `clip`. Cấu hình thiếu metadata hoặc module partner sẽ đưa tìm ảnh về CLIP. Vì metadata là mô tả do model sinh, từ khóa có thể bị sót hoặc ghi nhầm. Một ảnh đứng đầu nhờ metadata vẫn cần đối chiếu nội dung trực quan trước khi gửi. [Tích hợp metadata](../castle/partner_metadata.py) · [BM25 của partner](https://github.com/nguyenanfms/castle5000-image-retrieval/blob/b317148/backend/app/metadata_search.py) · [Schema metadata](https://github.com/nguyenanfms/castle5000-image-retrieval/blob/b317148/backend/app/image_metadata.py)

## 6. Model ngôn ngữ và thị giác làm gì

App gọi một VLM ở hai vị trí. Trước truy xuất, model dịch khi cần và rút gọn gợi ý thành câu tìm tiếng Anh, ưu tiên giữ hành động, vật thể, màu sắc, quan hệ và phủ định. Với QA, model tạo mô tả cảnh cần tìm và giữ đáp án chưa biết ở trạng thái cần suy ra từ ảnh. Sau truy xuất, model đọc nhóm ảnh thực để xác định ảnh KIS hoặc trả lời QA. Việc đưa toàn bộ 4.971 ảnh vào thứ tự ứng viên do tầng CLIP và BM25 thực hiện.

| Provider | Cấu hình và đầu vào | Điều kiện vận hành |
|---|---|---|
| **Gemini 4 Hydrogen** | Mặc định `CASTLE_AUTO_PROVIDER=gemini`, `CASTLE_GEMINI_MODEL=gemini-4-hydrogen`, gửi schema JSON với `thinkingLevel=LOW`. Flash-Lite 3.5 `MINIMAL` dự phòng. | Cần API key, mạng và quota. Văn bản và các ảnh ứng viên của yêu cầu được gửi đến Gemini. Dùng trong phạm vi thể lệ cho phép. |
| **Ollama + Qwen3-VL 2B** | Cấu hình tái lập phép đo Qwen với `CASTLE_AUTO_PROVIDER=ollama`, `CASTLE_OLLAMA_MODEL=qwen3-vl:2b`. | Ollama phải đang chạy và đã có model. Suy luận dùng tài nguyên máy. |

Provider được chọn khi mở server. Khóa Gemini đọc từ biến môi trường `GEMINI_API_KEY` ở backend. Từ ngày 29/11, **Xử lý gợi ý** có ngân sách 20 giây cho cả lượt trước khi tạo quyết định. Mỗi yêu cầu đến model nhận phần thời gian còn lại trong ngân sách. Backend kiểm tra JSON theo schema. Khi quá hạn, app trả `504` và có thể tiếp tục dùng **Tìm ảnh** hoặc gửi gợi ý mới. [Adapter model](../castle/auto_answer.py) · [Hướng dẫn chạy provider](../README_VI.md#thử-gemini-4-hydrogen-trên-cổng-8001)

### KIS tự nộp

1. Sau khi bật tự nộp cho evaluation, người thi nhập gợi ý và bấm **Xử lý gợi ý**. App xác nhận task còn khớp rồi tạo câu tìm tiếng Anh.
2. Truy xuất 24 kết quả theo chế độ đang chọn. Lấy tối đa tám ứng viên có mã DRES hợp lệ và duy nhất. Mỗi ảnh được thu vừa khung `768 × 576` rồi chèn số thứ tự ở lề trên để model trỏ đúng ảnh.
3. Model xem các ảnh để chọn mô tả khớp. Khi danh sách có hơn hai ảnh và model chọn ngoài top 1 hoặc chưa chọn, app thực hiện thêm một lượt đối chiếu hai ảnh.
4. App yêu cầu model mô tả độc lập ảnh được chọn, rồi so mô tả đó với gợi ý gốc. Kết quả trả về là một xác nhận có cấu trúc. Quy trình yêu cầu mô tả phải có các chi tiết phân biệt của đề. Điểm CLIP cao giúp ảnh lọt vào lượt xem, quyết định nộp cần thêm bước xác nhận này.
5. Nếu có quyết định, trang hiện mã ảnh và bằng chứng. Khi request và task còn hiệu lực, trang gọi bước commit. Nếu bằng chứng thiếu, app hiển thị **Chưa đủ bằng chứng. Thêm gợi ý tiếp theo.** và vẫn cho xem ứng viên.

KIS cũng có lựa chọn `CASTLE_KIS_VERIFY=checklist`. Model tách điều kiện và đọc trực tiếp ảnh, trả `present`, `contradicted` hoặc `unclear` cho từng điều kiện. Khi từng điều kiện có bằng chứng, app hiện ảnh đề xuất để người thi xem và xác nhận nộp. [Cách thử checklist](../README_VI.md#thử-checklist-kis)

### Đề xuất QA

Ví dụ, với câu **Các chụp đèn treo phía trên đảo bếp có màu gì?**, model tạo mô tả tìm các đèn trên đảo bếp. CLIP hoặc CLIP + BM25 đưa những frame liên quan lên đầu. VLM xem các frame rồi trả chỉ số ảnh, quan sát và đáp án ngắn theo ngôn ngữ gốc, ví dụ `trắng`. App hiện bằng chứng và gợi ý điền đáp án. Người thi sửa nếu cần và xác nhận nộp.

Phần QA hiện tại dùng **một frame làm bằng chứng cho đáp án**. Prompt yêu cầu bỏ qua khi chi tiết bị che, các ảnh mâu thuẫn hoặc câu hỏi buộc phải đối chiếu nhiều thời điểm. Đếm số người khác nhau từng xuất hiện trong nhiều frame sẽ cần phát hiện vùng người, ghép cùng người giữa các frame và kiểm chứng theo sự kiện. Bản hiện tại phù hợp hơn với câu hỏi về màu sắc, vật thể hoặc số lượng có thể nhìn rõ trong một frame. [Luồng chuẩn bị và gửi](../castle/app.py) · [Luật xử lý KIS và QA](../castle/auto_answer.py)

## 7. Từ web local đến bài nộp DRES

### Nộp theo xác nhận

- **KIS.** Tìm ảnh, mở ứng viên, đối chiếu ảnh lớn hoặc frame lân cận, kiểm tra **Mã nộp DRES**, bấm nút nộp ảnh và xác nhận. Khi luyện local, nút hiện **Nộp thử local**.
- **QA.** Tìm và đọc ảnh liên quan, nhập **Đáp án QA**, bấm nút nộp và xác nhận. Chữ được cắt khoảng trắng ở đầu và cuối. Ảnh hỗ trợ việc kiểm tra tại chỗ. Bài gửi lên DRES gồm đáp án chữ.

### Nộp tự động ở chế độ KIS caption

Người thi bật chế độ KIS caption cho evaluation đang chọn. Với một gợi ý đã nhập, backend chuẩn bị kết quả tại `/api/dres/auto/prepare`. Nếu có bằng chứng và kết quả còn hợp lệ, frontend gọi `/api/dres/auto/commit` để gửi. Cấu hình mặc định ngày thi dùng KIS checklist và QA theo xác nhận. Các nút tìm và mở ảnh dùng được trong lúc xem xét.

### Kiểm tra trước khi gửi

Ở chế độ thật, backend gọi `POST /login` của DRES, lưu `sessionId` trong phiên trên server và cấp cookie phiên local cho trình duyệt. Backend đọc danh sách buổi thi qua `GET /client/evaluation/list` và lấy loại task qua `GET /client/evaluation/currentTask/{evaluation_id}`. Giá trị `taskType` phân biệt `LSC Known-Item Search` với `LSC Question & Answer Text`. Khi chọn evaluation mới, trạng thái tự nộp và dữ liệu đã chuẩn bị của evaluation trước hết hiệu lực.

Backend kiểm tra evaluation `ACTIVE`, task còn đang chạy, loại bài và tham chiếu task khớp ngay trước khi gửi. Khóa theo phiên và ticket tự nộp giúp xử lý các tình huống bấm trùng, tắt tự nộp hoặc kết quả đến khi gợi ý đã đổi. Sau một lần nộp của task trong phiên, luồng tự nộp sẽ báo xem lịch sử. Lịch sử trong phiên và `artifacts/submissions.jsonl` lưu đáp án hoặc mã ảnh và verdict. Mật khẩu chỉ đi qua lần đăng nhập thật. Session ID từ DRES được giữ trong RAM. [Gateway DRES](../castle/dres.py) · [Quản lý trạng thái giao diện](../web/app.js)

### JSON gửi đến DRES

Cả hai loại dùng `POST /api/v2/submit/{evaluation_id}?session={session_id}`. DRES gắn bài vào task đang chạy ở thời điểm nhận. Gateway gửi một đáp án cho mỗi request.

**KIS** với ảnh `08_353.jpg`.

```json
{
  "answerSets": [
    {
      "answers": [
        {
          "mediaItemName": "day1_Kitchen_08_353",
          "mediaItemCollectionName": "castle5000"
        }
      ]
    }
  ]
}
```

**QA** với đáp án màu đèn.

```json
{
  "answerSets": [
    {
      "answers": [
        {
          "text": "trắng"
        }
      ]
    }
  ]
}
```

### Đọc kết quả và xử lý lỗi

| Kết quả | Cách hiểu và thao tác |
|---|---|
| `200` với `CORRECT` hoặc `WRONG` | DRES đã có kết quả. Đọc trường `submission` để biết đúng hay sai. |
| `202 INDETERMINATE` | DRES đã nhận, QA đang chờ trọng tài chấm. Xem bảng điểm khi verdict cập nhật. |
| `UNDECIDABLE` | Gateway hiển thị bài cần trọng tài chấm. |
| `MOCK_ACCEPTED` | App đã ghi nhận thao tác luyện local. Kiểm tra đúng/sai bằng ground truth của bài luyện. |
| `401` | Phiên hết hạn hoặc xác thực sai. Đăng nhập lại. |
| `400`, `404` hoặc `412` từ DRES | Kiểm tra task đang chạy, evaluation, loại bài, mã ảnh và lịch sử trùng. `412` cũng có thể xảy ra khi nhóm đã có bài đúng. |
| `UNKNOWN` trong lịch sử | Kết quả phía DRES có thể chưa rõ sau timeout hoặc lỗi máy chủ/phản hồi. Xem Viewer và lịch sử trước khi quyết định gửi tiếp. Backend giữ dấu bài đã thử và tránh gửi lại tự động. |
| `Task này đã có lượt nộp. Xem lịch sử.` | Phiên hiện tại đã có lượt nộp cho task. Trong mock, tạo phiên mới bằng **Ngắt kết nối local → Kết nối luyện local**, chọn lại task và bật tự nộp nếu cần. |

*DRES_HuongDan_Castle5000_QA.pdf, mục 4–10.* [Hướng dẫn thực hành DRES](../README_VI.md#5-luyện-local-và-nộp-kis-qa-qua-dres) · [DRES mã nguồn mở](https://github.com/dres-dev/DRES)

## 8. Cấu trúc thư mục và API local

```text
D:\UIT\DS314\
├── Final_Project\                         Bản Castle Local đang dùng trên máy
│   ├── castle\
│   │   ├── __main__.py                     CLI doctor, scan, build, serve, evaluate
│   │   ├── config.py                       Đọc cấu hình và đường dẫn cache
│   │   ├── catalog.py                      Danh mục, lọc bảng màu, ánh xạ mã DRES
│   │   ├── model.py                        Encoder OpenCLIP
│   │   ├── index.py                        Tạo index, xếp hạng, ảnh lân cận
│   │   ├── partner_metadata.py             Ghép metadata và nạp BM25
│   │   ├── auto_answer.py                  Chuẩn hóa truy vấn và đọc ảnh bằng VLM
│   │   ├── app.py                          FastAPI, route và phục vụ web
│   │   └── dres.py                         Phiên, task, gateway nộp bài và lịch sử
│   ├── web\                                index.html, style.css, app.js
│   ├── scripts\                            Setup, doctor, build, start, smoke test
│   ├── tests\                              test_system.py, test_doctor.py
│   ├── evaluation\                         Nhãn dev, holdout, đề luyện, file loại trừ
│   ├── notes\                              Tiến độ, thực nghiệm, báo cáo và kế hoạch
│   ├── data\                               Ảnh gốc
│   │   ├── Batch1\
│   │   ├── Batch2\
│   │   └── Batch3\
│   ├── artifacts\                          Index, vector cache, thumbnail, nhật ký
│   ├── .cache\                             Trọng số CLIP và bộ nhớ đệm
│   ├── .runtime\                           Interpreter, constraints và metadata partner
│   └── config.json                         Vị trí dữ liệu, model và thông số DRES
├── castle5000-image-retrieval\             Bản clone của partner ở b317148
└── castle5000-ph\                         Worktree nhánh ph, chứa bản Final_Project để bàn giao
```

Ở bản local độc lập, `config.json` đọc module BM25 từ `../castle5000-image-retrieval/backend/app` và metadata từ `.runtime/partner_metadata/b317148`. Trên nhánh `ph`, app nằm ở `Final_Project/` trong repo nhóm. Cấu hình nhánh đọc module từ thư mục cha và metadata từ `../runtime-data/image-metadata`. Nhánh chứa mã nguồn, test và hướng dẫn. Bản mới clone cần đặt đường dẫn dữ liệu và tạo lại index CLIP. Metadata được chuẩn bị tại máy chạy cho chế độ hybrid, còn khóa API cần khi chọn Gemini. [Cấu hình của nhánh `ph`](https://github.com/nguyenanfms/castle5000-image-retrieval/blob/10f6535/Final_Project/config.json) · [Hướng dẫn bàn giao](https://github.com/nguyenanfms/castle5000-image-retrieval/blob/10f6535/Final_Project/README_VI.md)

| API local | Vai trò |
|---|---|
| `GET /`, `GET /api/status` | Mở web, xem index sẵn sàng, model, thiết bị và độ phủ metadata. Thiết bị thực tế được báo sau lượt encode. |
| `POST /api/search` | Nhận `query`, `k`, `batch`, `hour`, `image_key`, `mode`. Trả ứng viên, thời gian trong handler và chế độ thực tế. |
| `GET /api/image/{key}`, `GET /api/neighbors/{key}` | Phục vụ ảnh lớn/thumbnail và trả các frame lân cận. |
| `POST /api/dres/login`, `GET /api/dres/evaluations`, `POST /api/dres/select` | Mở phiên `mock` hoặc `real`, liệt kê và chọn buổi thi. |
| `GET /api/dres/task`, `GET /api/dres/status` | Trả thông tin task, phiên và lịch sử hiện tại. |
| `POST /api/dres/submit`, `POST /api/dres/submit-text` | Nộp KIS hoặc QA theo xác nhận. |
| `POST /api/dres/auto/mode`, `POST /api/dres/auto/prepare`, `POST /api/dres/auto/commit` | Bật/tắt tự nộp, chuẩn bị quyết định và gửi kết quả còn hiệu lực. |
| `POST /api/dres/logout` | Kết thúc phiên của Castle Local. |

## 9. Cách mở và kiểm tra trên máy

### Bản local đã có dữ liệu và chỉ mục

```powershell
cd D:\UIT\DS314\Final_Project
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\doctor.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1 -Port 8000
```

Mở `http://127.0.0.1:8000/` khi terminal báo Uvicorn lắng nghe. Giữ terminal mở khi dùng web. Nếu gặp `ERR_CONNECTION_REFUSED`, kiểm tra cổng trong dòng `Uvicorn running on …` và tiến trình PowerShell còn chạy. Nếu web mở nhưng báo index chưa sẵn sàng, xem `/api/status`, đường dẫn `data_dir` và `artifacts/CURRENT.json`. Với máy mới, dùng `setup.ps1` với đường dẫn Python phù hợp, đặt `data/`, khôi phục danh sách loại trừ khi tái lập benchmark cũ, rồi chạy `build_index.ps1`. [Hướng dẫn setup và build](../README_VI.md#2-cài-bằng-venv-ml-gpu-có-sẵn)

### Thử tìm ảnh và nộp mock

1. Chọn **CLIP + BM25**, bỏ lọc Batch/giờ, nhập `a person holding an open silver laptop in a kitchen` và bấm **Tìm ảnh**. Mở `08_353.jpg` để xem QR và mã DRES.
2. Đổi sang **CLIP**, giữ cùng câu, xem thứ hạng thay đổi. Bản kiểm chứng thấy ảnh hạng 30 ở CLIP và hạng 1 ở hybrid. Chọn danh sách đủ lớn nếu muốn thấy hạng 30.
3. Chọn **Luyện local → Kết nối luyện local → KIS · Luyện tìm ảnh và nộp thử**, mở ảnh, bấm **Nộp thử local** và xác nhận. Kiểm tra `MOCK_ACCEPTED` trong lịch sử.
4. Chọn **QA · Luyện nộp đáp án chữ**. Tìm `pendant lights above the kitchen island`, xem ảnh và nhập `white` cho câu hỏi tiếng Anh. Nộp thử QA và kiểm tra lịch sử.
5. Muốn thử Gemini thật trên luồng mock, nhập khóa vào tiến trình server theo README. Kết nối phiên luyện mới, bật **Tự nộp** và bấm **Xử lý gợi ý**. Kiểm tra provider và model tại `/api/status`. [Hướng dẫn Gemini](../README_VI.md#thử-gemini-4-hydrogen-trên-cổng-8001)

### Một bài KIS luyện theo từng mốc

Ground truth là **`Batch1/08_353.jpg`**, mã **`day1_Kitchen_08_353`**. Ảnh được chọn trước khi viết gợi ý. Khác biệt nằm ở laptop hướng sát ống kính, QR sáng giữa màn hình xanh đậm, bàn phím ở tiền cảnh và người mặc áo ca rô đỏ gần bếp phía sau.

| Mốc | Truy vấn tiếng Anh đã đo | Hạng CLIP | Hạng CLIP + BM25 |
|---:|---|---:|---:|
| 0 giây | several people in a kitchen | 4.950 | 2.914 |
| 30 giây | a person holding an open silver laptop in a kitchen | 30 | 1 |
| 60 giây | an open silver laptop held close to the camera in a kitchen with a bright QR code on a dark blue screen | 1 | 1 |
| 90 giây | a silver laptop held directly in front of the camera, with a bright QR code centered on its dark blue screen. The keyboard is in the foreground and the laptop hides most of the holder's face. A man in a red plaid shirt stands by the stove behind it | 1 | 1 |

Hạng được tính trên toàn bộ 4.971 ảnh. Mỗi dòng là một truy vấn có thể dùng trong ô **Tìm ảnh**. Với **Xử lý gợi ý**, VLM có thể viết lại câu tìm và thứ hạng có thể đổi. Hạng 1 ở phần tìm ảnh và quyết định gửi bài là hai kết quả được đo ở hai bước khác nhau. [Ảnh đích local](../data/Batch1/08_353.jpg) · [Đề luyện](../evaluation/README.md) · [Dữ liệu đo hạng](../artifacts/partner_metadata_probe_b317148.json)

## 10. Kiểm chứng đã có và giới hạn

| Phép kiểm tra | Kết quả | Cách đọc |
|---|---|---|
| Unit test | **41/41** đạt ngày 29/11/2026. | Kiểm tra xếp hạng, cache, chỉ mục, API, payload, đổi task, chặn trùng, timeout, checklist và lọc bảng màu. |
| Build và tìm ảnh CUDA | Build CUDA đầu tiên mất **218,63 giây** cho 4.988 ảnh. Bản 4.971 ảnh dùng cache khi build lại mất **44,13 giây**. Nhánh `ph` và bản local trả ảnh laptop hạng 30/1 với metadata 4.971. | Hai lần build có số ảnh và trạng thái cache khác nhau. Hai lượt tìm dùng mô hình thật với index và cache local. |
| Chrome | Đã kiểm tra lưới, bộ lọc, ảnh giống, ảnh lớn, lân cận, giao diện mobile và luyện KIS/QA. | Các thao tác nộp trong lượt này dùng mock. |
| CLIP warm trên localhost | p50 **32,164 ms**, p95 **58,2604 ms** cho 9 truy vấn. Truy vấn lặp dùng cache vector có p50 **10,262 ms**. | Mẫu nhỏ, đo sau khi model nạp và bỏ thời gian trình duyệt render. |
| Nhãn baseline | Dev Hit@50 **1/9**, MRR@200 **0,00652**. Holdout Hit@50 **0/3**. | Một số sự kiện có thêm ảnh phù hợp ngoài nhãn. Dùng bộ này để tái lập baseline. |
| Thử BM25 trên cùng kho | Hit@5 **4/9 → 7/9** trên ba ca và chín mức gợi ý. | Số đo thăm dò có các mức từ cùng sự kiện. Điểm thi cần tập đề gán nhãn rộng hơn. |
| Bộ KIS theo mốc | **12 ca, 48 truy vấn**. Ở 60 giây, crop giữa + BM25 có Hit@24 **6/8 dev** và **2/4 holdout**. Letterbox + BM25 đạt **4/8** và **1/4**. | Cùng checkpoint, tập ID và nhãn. App chọn crop giữa + BM25 để luyện. |
| Qwen KIS với laptop | `08_353.jpg` hạng 1. Model chọn đúng ở lượt xem nhóm ảnh, rồi từ chối sau bước mô tả độc lập vì caption thiếu chi tiết sát ống kính và nền xanh đậm. | Tìm đúng ứng viên vẫn có thể cần thành viên xem và nộp theo xác nhận. |
| Qwen QA với màu đèn | Lượt ngày 29/11 trả **trắng** sau **9,05 giây** ở bước chuẩn bị, dẫn chứng `day1_Kitchen_15_1446` và ghi `MOCK_ACCEPTED`. | Một ca QA có thể trả lời từ một ảnh. |
| Gemini Hydrogen High | Schema ảnh/văn bản đạt trong test adapter. Thử QA qua server Gemini gặp **503** sau **6,97 giây** và timeout sau **151,98 giây** ở lượt kế tiếp. | Hai lượt model thật chưa tạo được đáp án. Tìm ảnh hybrid local vẫn trả ảnh đèn phù hợp. |
| Nộp DRES | Cả payload và luồng gửi KIS/QA đã qua mock hoặc HTTP giả lập. | Xác minh verdict với hệ thống chấm thật thuộc buổi luyện có task và tài khoản BTC cấp. |

**Hit@K** là tỷ lệ truy vấn có ít nhất một ảnh đã gán nhãn đúng trong top K. **MRR@200** là trung bình nghịch đảo hạng của ảnh đúng đầu tiên, tính 0 cho ca ngoài top 200. Các số ở trên dùng tập, thời điểm và công cụ đo khác nhau. Báo cáo độ trễ đầy đủ ngày thi cần tính cả thời gian người đọc/gõ gợi ý, thời gian lưới hiển thị, kiểm chứng ảnh, gửi đáp án và phản hồi DRES. [Thực nghiệm baseline](EXPERIMENTS.md) · [Kết quả kiểm thử](../VALIDATION.md) · [Nhật ký chạy Qwen/Gemini và bàn giao](PROGRESS.md)

## 11. Đóng góp của bản hiện tại và phạm vi còn phát triển

Castle Local đóng gói pipeline OpenCLIP, tìm chính xác bằng NumPy, giao diện duyệt ảnh và gateway DRES vào app chạy tại máy. Bản `ph` bổ sung khai thác metadata của nhóm cho CLIP + BM25, chuẩn hóa gợi ý tiếng Việt hoặc tiếng Anh, kiểm chứng bằng VLM, QA có ảnh nguồn và cơ chế tự nộp có kiểm tra task. Phần model sử dụng trọng số pretrained, phần đóng góp chính là áp dụng, tích hợp và đo từng bước trên corpus của môn.

| Khía cạnh | Castle Local trên `ph` | Bản partner tại `b317148` |
|---|---|---|
| Truy xuất toàn ảnh | OpenCLIP ViT-B/32, NumPy exact cosine, BM25 tùy chọn | SigLIP 2 và BM25 trên metadata. Có dữ liệu chỉ mục đóng gói trong runtime Git LFS. |
| Đối chiếu chi tiết | Đọc ảnh ứng viên bằng VLM và xem ảnh lân cận | Chỉ mục vùng SigLIP 2, cơ chế kiểm chứng theo chi tiết và khung bằng chứng. |
| QA | Một frame, Qwen qua Ollama hoặc Gemini | QA qua Gemini. Mã nguồn có xử lý nhiều ảnh, phát hiện người/vật bằng Grounding DINO và ghép người giữa các frame cho câu đếm. |
| Giao diện và API | HTML/CSS/JS trên FastAPI, có luyện KIS và QA, nộp theo xác nhận và tự nộp | Giao diện `/search-v2/`, luồng tìm ảnh, hỏi đáp và cấu hình DRES riêng. |
| Tích hợp thực tế | Dùng metadata và BM25 lấy từ repo partner | Nguồn của caption, schema và matcher. Các kết quả đo trong mục 10 áp dụng cho Castle Local. |

Các phần đang theo dõi trong kế hoạch gồm tăng số task luyện có nhãn theo sự kiện, ghi độ trễ theo từng mốc gợi ý, đo lỗi viết lại truy vấn, đánh giá mức tự nộp đúng/sai/bỏ qua, mở rộng QA nhiều frame và chạy thử cả KIS/QA trong buổi luyện chính thức. Ca QA đếm nhiều thời điểm và ca KIS có chi tiết nhỏ là các bài kiểm tra quan trọng cho bước tiếp theo. [README bản partner ở commit đã đối chiếu](https://github.com/nguyenanfms/castle5000-image-retrieval/blob/b317148/README.md) · [Kế hoạch của nhóm](KE_HOACH_THUC_HIEN.md)

### Nguồn trong dự án

- *DRES_HuongDan_Castle5000_QA.pdf*, bản hướng dẫn 9 trang BTC cung cấp, đặc biệt mục 1–2, 6–10 cho đề bài, API và cách chấm.
- Ghi chú về máy, quyết định kỹ thuật và các phép đo 20–28/11/2026. [Bối cảnh](PROJECT_CONTEXT.md) · [Quyết định kỹ thuật](DECISIONS.md) · [Thực nghiệm](EXPERIMENTS.md) · [Tiến độ](PROGRESS.md)
- Các câu truy vấn luyện nội bộ và mã ảnh chuẩn được ghi để kiểm tra lại. [Bộ đánh giá](../evaluation/README.md) · [Hướng dẫn chạy Castle Local](../README_VI.md)
