# Kiến trúc image_retrieval

```mermaid
flowchart LR
    I["Ảnh và thời điểm chụp"] --> G["Chỉ mục toàn ảnh SigLIP 2"]
    I --> V["Chỉ mục vùng và tọa độ"]
    Q["Truy vấn KIS hoặc mô tả cảnh từ QA"] --> T["Tách cảnh đích, điều kiện và gợi ý thời gian"]
    T --> A["Chấm điểm toàn ảnh và metadata"]
    G --> A
    A --> K["Cộng điểm thời gian khi bật"]
    I -.-> K
    K --> E["Chọn ảnh đại diện từng sự kiện"]
    E --> B["Kiểm vùng và điều kiện"]
    V --> B
    B --> H["Danh sách ảnh KIS đã xếp hạng"]
    H -->|"Bật lọc"| L["Gemini chỉ kiểm hạng 1 đến N ban đầu"]
    L -->|"Ưu tiên khớp, ẩn không khớp"| U["Trang kết quả KIS"]
    H -->|"Tắt lọc"| U
    H -->|"Ảnh theo thứ tự KIS"| QA["QA đọc ảnh và trả lời"]
    U --> D["Ảnh được chọn để nộp DRES"]
```

| Thư mục | Nội dung |
| --- | --- |
| `backend/app/`, `backend/tests/` | API FastAPI, truy xuất, QA, phiên, DRES và kiểm thử |
| `frontend/` | Trang tìm ảnh và trang kiểm tra vùng |
| `tools/` | Tạo chỉ mục, đóng gói Kaggle, đánh giá, nhập và xuất kết quả |
| `experiments/regionclip/` | Cấu hình GPU, trọng số tham chiếu và ca preview |
| `experiments/evaluation/` | Quy trình, phân tập và mẫu nhãn |
| `notebooks/` | Preview 5 ảnh, chẩn đoán có nhãn và tạo chỉ mục |
| `docs/` | Hướng dẫn, sơ đồ và báo cáo |
| `data/`, `output/`, `archive/` | Chỉ mục, dữ liệu và đầu ra trên máy. Git bỏ qua |

Chỉ mục vùng phải khớp ID ảnh với chỉ mục toàn ảnh. `/api/search` nhận truy vấn, giới hạn kết quả và các trường tùy chọn như `detail_queries`, `conditions` và `temporal`. `/api/search/verify` dùng `limit` để giới hạn phạm vi kiểm theo hạng ban đầu. Giao diện giữ số hạng gốc khi hiện lại ảnh bị lọc và dùng ID gốc khi nộp DRES.
