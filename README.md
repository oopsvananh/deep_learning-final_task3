# Deep Learning — Final Task 3

Nhận dạng chuỗi chữ số viết tay với **DIDA — 12k digit strings**.

## Dữ liệu

Tải bản 12.000 ảnh chuỗi số và nhãn từ [DIDA chính thức](https://didadataset.github.io/DIDA/) hoặc [Kaggle được tác giả dẫn tới](https://www.kaggle.com/datasets/ayavariabdi/didadataset), rồi đặt tại:

```text
data/raw/
├── DIDA_12000_String_Digit_Images/
│   └── DIDA_1/
│       ├── 1.jpg
│       └── ...
└── DIDA_12000_String_Digit_Labels.csv
```

CSV không có header: mỗi dòng là `image_id,label`. Nhãn được đọc dưới dạng chuỗi. Chọn bản **12k có nhãn**; các bản chuỗi số 30k và 58k được trang chính thức ghi là không có nhãn.

Khi sử dụng dữ liệu, trích dẫn công trình DIGITNET/DIDA theo hướng dẫn trên trang chính thức và kiểm tra điều kiện sử dụng của bản tải. Dữ liệu ảnh, báo cáo xử lý và checkpoint được giữ trên máy, không đưa vào Git.

## Khám phá dữ liệu

```bash
python -m pip install -r requirements.txt
```

Mở [`notebooks/eda_dida.ipynb`](notebooks/eda_dida.ipynb) trong môi trường Jupyter/VS Code có Python kernel, rồi chạy từ trên xuống. Nếu chưa có môi trường notebook, có thể cài `jupyterlab` và `ipykernel`.

Notebook kiểm tra ảnh–nhãn, ảnh lỗi và trùng pixel, thống kê độ dài/chữ số/kích thước và hiển thị ảnh mẫu. Cùng nhãn không đồng nghĩa cùng ảnh; kiểm tra trùng pixel chưa loại trừ các ảnh cùng nguồn nhưng khác crop hoặc cách nén. Quét toàn bộ ảnh có thể mất vài phút. Notebook không sửa dữ liệu gốc và không tạo split.

## Preprocessing và DataLoader

Chạy từ thư mục dự án:

```bash
python src/preprocess.py
```

Trên máy hiện tại, môi trường `.venv` được dùng để kiểm tra với PyTorch CPU. Có thể chạy trực tiếp bằng PowerShell:

```powershell
.\.venv\Scripts\python.exe -X utf8 src/preprocess.py
```

Chương trình đọc CSV DIDA, kiểm tra ảnh và loại bản trùng hoàn toàn theo pixel trước khi chia train/val/test 70/15/15, phân tầng theo độ dài nhãn với seed 42. Không cần manifest hoặc pHash. Mỗi lần chạy sẽ ghi lại `data/splits/train.txt`, `val.txt`, `test.txt` từ nhãn CSV hiện tại. Nhãn ảnh `5419` trong bản dữ liệu cục bộ đã được sửa từ `1814` sang `1815`.

DataLoader chuyển grayscale, resize cao 64 giữ tỷ lệ, đưa pixel về [0, 1] và padding nền trắng theo batch. Chữ số 0–9 được mã hóa thành 1–10, blank CTC là 0. Augmentation nhẹ và xáo trộn chỉ áp dụng cho train. Cuối chương trình in một batch mỗi tập để kiểm tra.

Đây là cách chia baseline theo ảnh, chưa bảo đảm độc lập người viết/tài liệu nguồn. Không loại ảnh chỉ vì cùng nhãn; nếu xác nhận có ảnh cùng nguồn cần giữ chúng trong cùng một tập.

Các script tải và gộp ORAND cũ đã được loại bỏ. Không cần bước gộp CAR-A/CAR-B cho DIDA.

## Cấu trúc dự án

```text
data/raw/         # DIDA tải trên máy (Git ignore)
data/processed/   # Báo cáo kiểm tra cục bộ (Git ignore)
data/splits/      # Split DIDA train/val/test
src/              # Preprocessing và DataLoader hiện tại
notebooks/        # EDA DIDA
checkpoints/      # Model weights trên máy (Git ignore)
requirements.txt  # Thư viện Python
```
