# EDA ORAND-CAR-2014

## Vì sao có CAR-A và CAR-B?

Theo README gốc, ảnh đến từ ngân hàng ở hai quốc gia khác nhau. Tác giả chia thành CAR-A và CAR-B theo nguồn ảnh, phản ánh khác biệt về nền nhiễu, chất lượng và nét viết. README không nêu tên hai quốc gia. Mỗi bộ có train/test riêng.

| Nguồn | Train | Test | Tổng |
|---|---:|---:|---:|
| CAR-A | 2.009 | 3.784 | 5.793 |
| CAR-B | 3.000 | 2.926 | 5.926 |
| Tổng | 5.009 | 6.710 | 11.719 |

## Kết quả kiểm tra

- Đủ ảnh cho mọi dòng nhãn, không có ảnh PNG ngoài danh sách nhãn.
- Giải mã được toàn bộ ảnh; khi có file nén gốc, phần giải mã đọc ảnh từ file nén, còn sự tồn tại của file được đối chiếu với thư mục đã giải nén.
- Toàn bộ nhãn chỉ chứa chữ số 0–9, dài từ 2 đến 8 ký tự; không có nhãn bắt đầu bằng 0.
- 11.715 ảnh RGB và 4 ảnh RGBA. Cần thống nhất chế độ màu khi đưa vào mô hình.
- Có 3 nhóm ảnh trùng pixel, mỗi nhóm 2 ảnh, nhãn giống nhau. Không nhóm nào giao giữa train và test. Đây là kiểm tra trùng chính xác, chưa kiểm tra ảnh gần giống hay trùng người viết.
- Nhãn lặp lại là bình thường vì nhiều séc có cùng số tiền; không nên xóa ảnh chỉ vì trùng nhãn.

## So sánh hai nguồn

| Đặc trưng | CAR-A | CAR-B |
|---|---:|---:|
| Chiều rộng trung vị | 157 px | 182 px |
| Chiều cao trung vị | 53 px | 56 px |
| Độ dài nhãn trung vị | 5 | 6 |
| Độ dài nhãn nhỏ nhất/lớn nhất | 2 / 8 | 3 / 8 |

CAR-B có chuỗi dài hơn và chữ số 0 xuất hiện thường xuyên hơn. Phân bố ký tự không cân bằng nên cần xem cả độ chính xác toàn chuỗi và tỷ lệ lỗi ký tự.

Qua ảnh mẫu, dữ liệu có nền hoa văn, đường kẻ, nét dính, nét mờ và dấu chấm phân cách số tiền. Ví dụ ảnh ghi `40.000` có nhãn `40000`; mục tiêu là chuỗi chữ số, không phải chép mọi dấu trên ảnh. Kiểm tra định dạng nhãn và ảnh mẫu không chứng minh mọi nhãn đều chính xác.

## Gợi ý sử dụng

Có thể huấn luyện chung trên train của A và B. Giữ test gốc để đánh giá, trích validation từ train và bảo đảm có đại diện của cả hai nguồn. Nếu chia lại, giữ các ảnh trùng trong cùng một tập. Báo cáo riêng kết quả trên A/B để thấy mức chênh lệch giữa hai nguồn.

Giữ tỷ lệ ảnh khi resize và thêm padding thay vì kéo méo toàn bộ về cùng hình dạng. Chọn thông số preprocessing và mô hình bằng train/validation, không dựa vào kết quả test. Chưa thay đổi dữ liệu, nhãn hoặc cách chia gốc.

## File kết quả

- `../../notebooks/eda_orand.ipynb`: notebook đã chạy, chứa bảng và hình.
- `distributions.png`: phân bố số ảnh, độ dài nhãn, chữ số và tỷ lệ ảnh.
- `samples.png`: 16 ảnh mẫu kèm nhãn.
- `summary.json`: thống kê kiểm tra.
- `image_manifest.json`: thông tin từng ảnh, giữ nhãn dạng chuỗi.
- `duplicate_images.json`: danh sách ảnh trùng pixel.

Các file JSON và PNG trong thư mục này được lưu từ lần kiểm tra chi tiết ban đầu. Notebook `../../notebooks/eda_orand.ipynb` hiện đã được viết lại thành các bước cơ bản, có giải thích tiếng Việt và đọc bộ đã gộp tại `data/raw/ORAND-CAR-2014-merged`. Chạy notebook để xem thống kê và biểu đồ trực tiếp; notebook không ghi đè các file kết quả kiểm tra chi tiết này.
