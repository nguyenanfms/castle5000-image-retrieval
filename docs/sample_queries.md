# Truy vấn mẫu để kiểm thử (Castle5000)

Truy vấn nên viết bằng tiếng Anh. Mỗi nhóm kiểm thử một hành vi khác nhau của `split_query` (`/api/parse-query`) và `/api/search`.

## 1. Một chủ thể (không được tách)
| Truy vấn | Kết quả mong đợi |
|---|---|
| A man wears a blue sweater and black pants. | 1 điều kiện |
| A woman is cooking in the kitchen. | 1 điều kiện |
| Two people are sitting on a sofa watching TV. | 1 điều kiện |
| A girl holds a red cup near the window. | 1 điều kiện |

## 2. Nhiều chủ thể (phải tách)
| Truy vấn | Kết quả mong đợi |
|---|---|
| A man opens the refrigerator while another man washes dishes. | 2 điều kiện |
| A woman reads a book, a boy plays guitar. | 2 điều kiện |
| A man cooks and a woman sets the table but a girl is drawing. | 3 điều kiện |
| Someone opens the door; somebody walks in. | 2 điều kiện |

## 3. Đại từ / thuộc tính đi theo chủ thể
| Truy vấn | Kết quả mong đợi |
|---|---|
| A man opens the refrigerator. He wears a striped sweater. | 1 điều kiện (gộp) |
| A woman holds a bag. Her coat is green. | 1 điều kiện (gộp) |
| A man opens the refrigerator. He wears a striped sweater. Its upper part is light while the lower part is black. Other people are not washing dishes. | 2 điều kiện |

## 4. Phủ định
- Other people are not washing dishes.
- A man is not wearing a hat while a woman is wearing one.
- No one is sitting at the table.

## 5. Tên có danh xưng (không tách ở dấu chấm)
- Mr. Linh wears blue. Another man is cooking. → 2 điều kiện
- Dr. Smith talks to Mrs. Lee in the hallway. → 1 điều kiện

## 6. Trùng lặp và giới hạn
- People cook. People cook. → 1 điều kiện
- 7 mệnh đề nối bằng `;` → tối đa 5, phần dư gộp vào mệnh đề cuối (`limit=5`)
- Chuỗi rỗng / chỉ có khoảng trắng → `[]`

## 7. Trường hợp biên
- A MAN opens the door WHILE ANOTHER MAN waits. (không phân biệt hoa/thường)
- A man    opens   the   door.  (nhiều khoảng trắng)
- A man opens the door!!! (dấu câu thừa)
- Một người đàn ông mở tủ lạnh (tiếng Việt, kiểm tra hành vi khi ngoài tiếng Anh)

## Gọi thử API
```powershell
$body = @{ query = 'A man opens the fridge while another man washes dishes' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/parse-query -ContentType 'application/json' -Body $body

# Tìm kiếm với tự tách
$body = @{ query = 'A man opens the fridge while another man washes dishes'; auto_split = $true } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/search -ContentType 'application/json' -Body $body
```
> `/api/search` cần phiên đăng nhập (session). Hãy sửa cổng và header cho đúng với cấu hình của bạn.
