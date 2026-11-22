# Deep Learning — Final Task 3

## Cấu trúc dự án

```text
deep_learning-final_task3/
├── data/                # Dataset gốc và dữ liệu xử lý
├── notebooks/           # EDA, thử nghiệm
├── src/                 # Preprocessing, model, training
├── checkpoints/         # Model weights
├── results/             # Metrics, biểu đồ
├── requirements.txt     # Các thư viện Python cần thiết
└── README.md
```

Các thư mục có file `.gitkeep` để Git lưu được cấu trúc khi chưa có nội dung.

## Cài đặt thư viện

Bổ sung các thư viện sử dụng trong dự án vào `requirements.txt`, sau đó chạy từ thư mục gốc dự án:

```bash
python -m pip install -r requirements.txt
```

## Dataset và preprocessing

Repo bao gồm dataset gốc, dataset đã gộp trong `data/raw/ORAND-CAR-2014-merged/` và danh sách chia tập trong `data/splits/`. Dữ liệu đã giải nén được lưu trực tiếp trong Git để chạy preprocessing sau khi clone và cài thư viện.

```bash
python src/preprocess.py
```

File nén `data/raw/ORAND-CAR-2014.tar.gz` được bỏ qua vì repo đã có đầy đủ dữ liệu giải nén. Không cần Git LFS hay tải dataset riêng để chạy preprocessing.
