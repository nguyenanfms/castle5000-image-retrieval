# Mẫu nhãn

Lưu tệp nhóm đang gán trong `private/`. Mỗi dòng mô tả một ảnh.
`group` biểu diễn nhóm sự kiện hoặc cụm đã kiểm chứng, không dùng vị trí
xếp hạng của mô hình. Một ảnh có thể có nhiều đích.

```json
[
  {
    "id": "example.jpg",
    "group": "example-event",
    "review_status": "pending",
    "targets": [
      {"kind": "person", "label": "person", "box": [0.1, 0.1, 0.4, 0.9]},
      {"kind": "object", "label": "refrigerator", "box": [0.4, 0.1, 0.8, 0.9]},
      {"kind": "interaction", "box": [0.1, 0.1, 0.8, 0.9], "action": {"answerable": false}}
    ]
  }
]
```

Chọn tên lớp từ `../../regionclip/object_concepts.json`. Một đích tương tác
có thể giữ khung và bỏ `label`. Khi hành động xác định được, thêm danh
sách `queries` gồm ít nhất hai mô tả đối chứng và điền nguyên văn câu
đúng vào `correct` trong `action`. Chỉ đổi trạng thái sang `verified`
sau khi kiểm tra ảnh thật.

Đặt `interactions_exhaustive=true` nếu người xem đã đánh dấu đầy đủ
mọi vùng tương tác theo tiêu chí của nhóm. Chỉ những ảnh này được dùng
để đếm các vùng ghép không khớp chuẩn.

Tệp truy vấn truy xuất có mỗi dòng gồm `query`, `group`,
`review_status`, `answers` là mảng ID đã kiểm chứng và tùy chọn
`detail_queries` là mảng mô tả chi tiết.
