# Smart Medical Assistant — Aurora UI · Streamlit (bản 2)

**Bản demo học thuật** dành cho nghiên cứu mô hình phân loại bệnh từ triệu chứng. **Không phải phần mềm y tế đã kiểm định hoặc phác đồ điều trị.** Kết quả AI chưa phải chẩn đoán; không tự kê đơn, thay thuốc, dừng thuốc hoặc trì hoãn xử trí các dấu hiệu nguy hiểm.

## 1. Tính năng

- **Màn hình Chẩn đoán AI:** chọn triệu chứng bằng tiếng Việt (132/132 nhãn), nạp ca mẫu; dùng đúng mã đặc trưng tiếng Anh để suy luận.
- **Màn hình Kết quả:** xếp hạng Top 3, hiển thị xác suất chỉ khi mô hình hỗ trợ, biểu đồ, các luật cảnh báo và lời khuyên từ CSV.
- **Màn hình Lộ trình chăm sóc:** bộ nội dung riêng cho **41/41 nhóm bệnh** với thông tin về khoảng thời gian thường gặp nếu có căn cứ, mục tiêu, chuyên khoa, dấu hiệu cần theo dõi và **14 ngày đầu** có chương trình theo **sáng – chiều – tối**. Mỗi ngày có thêm một checkpoint riêng. Có bộ chọn ngày, bảng tổng quan, checkbox lưu trong phiên và xuất lịch 14 ngày `.txt`.
- **Giao diện nhiều màu:** thiết kế Aurora sử dụng tím, xanh dương, xanh ngọc, hồng cam, điểm nhấn màu vàng; thẻ thông tin, khung lịch, thanh tiến trình và bố cục thích ứng màn hình.
- **An toàn:** các tình huống nghi nhồi máu cơ tim, xuất huyết não hoặc triệu chứng kích hoạt luật cấp cứu được chuyển sang mốc chăm sóc **tại cơ sở y tế**, không hiển thị lịch chữa tại nhà. Ngưỡng mô hình thấp chỉ là một cảnh báo học thuật, không dùng để kết luận tình trạng sức khỏe.

## 2. Cách chạy

Trong thư mục đã giải nén `SmartMedicalAssistant`, mở Terminal / PowerShell rồi chạy:

```powershell
pip install -r requirements.txt
python train_evaluate.py --data data/Training.csv
streamlit run app.py
```

Lệnh `train_evaluate.py` chỉ cần chạy nếu chưa có các tệp mô hình `.joblib`. Nó huấn luyện 10 bộ phân loại, lưu tại `results/models`, tạo `results/best_model.joblib` và `results/test_set.csv`. Nếu đã có các tệp mô hình từ phiên bản trước, sao chép chúng vào thư mục `results/` tương ứng để không phải huấn luyện lại.

Mặc định mở tại `http://localhost:8501`.

## 3. Cấu trúc

| Tệp/thư mục | Nội dung |
|---|---|
| `app.py` | Giao diện Streamlit nhiều màu, 3 màn hình, lịch tương tác |
| `vi_labels.py` | 132 triệu chứng và 41 tên bệnh tiếng Việt; không đổi mã mô hình |
| `care_plans.py` | 41 mẫu lộ trình, giai đoạn, lịch 14 ngày, xuất TXT; không kê đơn |
| `diagnose.py` | Hàm dự đoán và luật an toàn từ dự án gốc |
| `train_evaluate.py` | Huấn luyện 10 mô hình từ dự án gốc |
| `inspect_model.py` | Kiểm tra trọng số và giải thích mô hình (nếu hỗ trợ) |
| `data/` | Bộ dữ liệu Training, Testing, symptom_precaution |
| `results/` | Tạo ra sau huấn luyện; không đóng gói mô hình .joblib chưa được tải lên |
| `examples/` | Một bản xuất lộ trình mẫu để xem trước |

## 4. Lưu ý về thời gian điều trị

Mốc thời gian trong bản demo được đưa ra **theo từng nhóm bệnh**, nhưng không phải thời gian chắc chắn khỏi bệnh. Đặc biệt:

- Bệnh **cảm lạnh** thường cải thiện trong 1–2 tuần. Bệnh **mụn trứng cá** có thể cần nhiều tháng để cải thiện.
- Bệnh **lao** cần liệu trình nhiều tháng theo phác đồ bác sĩ. Với **sốt xuất huyết**, giai đoạn nguy cơ có thể xuất hiện lúc hạ sốt và cần được theo dõi theo chỉ định.
- Các bệnh **mạn tính** (đái tháo đường, tăng huyết áp, vảy nến…) không có mốc “khỏi sau 14 ngày”. 14 ngày chỉ là lịch khởi tạo theo dõi.
- Các tình huống **khẩn cấp** không được dùng lịch này để trì hoãn cấp cứu.

Các nguồn tham khảo chính được liên kết tại bệnh tương ứng trong `care_plans.py`, ví dụ: NHS Common Cold, NHS Acne, NHS Pneumonia; CDC Dengue, CDC TB; WHO Hepatitis C. Những mẫu khác là nội dung giáo dục tổng quát cần được bác sĩ kiểm duyệt trước khi dùng ngoài demo.

## 5. Tùy chỉnh

- Đổi màu: chỉnh phần CSS `AURORA DESIGN SYSTEM` trong `app.py`.
- Chỉnh kế hoạch bệnh: sửa mục tương ứng trong `PLANS` / `_ADDITIONAL` tại `care_plans.py`. Không đổi tên khóa bệnh nếu mô hình hiện tại vẫn sử dụng tên cũ.
- Việt hóa nhãn mới: thêm vào `SYMPTOM_VI` tại `vi_labels.py`; luôn giữ mã triệu chứng gốc của mô hình.
- Lộ trình xuất TXT đủ 14 ngày. Checkbox chỉ lưu trong phiên hiện tại, **không phải hồ sơ bệnh án**.

## 6. Giới hạn đã kiểm tra

- Đã kiểm tra biên dịch cú pháp Python và xác nhận 41 bệnh đều có lộ trình ngày 1–14 (574 bản ghi ngày).
- Không có các tệp mô hình `.joblib` do người dùng chưa tải lên; cần chạy huấn luyện hoặc sao chép mô hình cũ.
- Chưa chạy kiểm thử trình duyệt Streamlit trực tiếp trong môi trường tạo tệp vì không có gói Streamlit để thực thi. Người dùng nên mở chạy thử tại máy cá nhân để xác nhận bố cục trên thiết bị của mình.
