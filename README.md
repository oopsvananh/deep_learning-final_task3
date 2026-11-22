# Deep Learning — Final Task 3

Nhận dạng chuỗi chữ số viết tay với dataset ORAND-CAR-2014.

## Cài đặt và chạy sau khi clone

Dùng Python 3.11 trở lên (khuyến nghị Python 3.12). Chạy từ thư mục gốc repo:

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/merge_orand.py
python src/preprocess.py
```

- `download_data.py` tải file nén khoảng 204 MB từ Orand, kiểm tra SHA-256 và giải nén vào `data/raw/ORAND-CAR-2014/`. Nếu đã có file nén, script kiểm tra và dùng lại; dữ liệu đã giải nén được kiểm tra mà không ghi đè.
- `merge_orand.py` tạo `data/raw/ORAND-CAR-2014-merged/`, gồm ảnh, nhãn và manifest phục vụ preprocess. Chỉ chạy bước này một lần; bỏ qua nếu thư mục merged đã được tạo thành công trước đó. Script từ chối ghi đè thư mục có sẵn.
- `preprocess.py` giữ nguyên logic hiện tại: loại ảnh trùng, tạo lại danh sách train/val/test, tạo DataLoader và in thông tin một batch cho mỗi tập.

Không cần Git LFS. Ảnh dataset, file nén, dữ liệu xử lý và checkpoint được giữ trên máy, không đưa vào Git. `data/splits/` được đưa vào Git để mọi người dùng cùng cách chia tập.

## Tải dữ liệu thủ công hoặc dùng file có sẵn

Nguồn: [trang dataset chính thức của Orand](https://www.orand.cl/icfhr2014-hdsr/), [file nén](https://www.orand.cl/orand_car/ORAND-CAR-2014.tar.gz), [checksum chính thức](https://www.orand.cl/orand_car/SHA256SUM).

Nếu mạng lỗi, có thể tải bằng trình duyệt rồi dùng:

```bash
python scripts/download_data.py --archive "duong/dan/ORAND-CAR-2014.tar.gz"
```

Script chỉ chấp nhận bản dataset có SHA-256:

```text
7c4b3d9e820bbcdfd291f5679b74013bd055b4f771dc64ebd8b8ce599ff4a61a
```

Dataset được phát hành theo CC BY-NC-ND 4.0. Giấy phép và hướng dẫn trích dẫn gốc nằm trong dữ liệu tải về. Khi sử dụng, trích dẫn bài *ICFHR 2014 Competition on Handwritten Digit String Recognition in Challenging Datasets (HDSRC 2014)* theo hướng dẫn của Orand.

## Chia tập và tái lập kết quả

Repo lưu `data/splits/train.txt`, `val.txt`, `test.txt` làm bộ chia tập tham chiếu. Mã `src/preprocess.py` không được thay đổi: khi chạy, chương trình loại ảnh trùng theo pixel hash, chia train/val/test theo tỷ lệ 70/15/15 với `SEED=42`, rồi ghi lại các file split. Kết quả tạo lại có thể phụ thuộc phiên bản thư viện; kiểm tra `git diff -- data/splits` để so sánh với bộ chia tập đã commit.

## Cấu trúc dự án

```text
data/raw/         # Dataset tải và chuẩn bị trên máy (Git ignore)
data/splits/      # Danh sách train/val/test được quản lý bằng Git
scripts/          # Tải và gộp dữ liệu
src/              # Preprocessing và DataLoader
notebooks/        # EDA, thử nghiệm
results/          # Kết quả, biểu đồ
checkpoints/      # Model weights trên máy (Git ignore)
requirements.txt  # Các thư viện Python
```
