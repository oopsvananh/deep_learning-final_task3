from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# 1. Tham số và đường dẫn
IMAGE_HEIGHT = 64
BATCH_SIZE = 32
SEED = 42

project_dir = Path(__file__).resolve().parent.parent
DATA_DIR = project_dir / "data" / "raw" / "DIDA_12000_String_Digit_Images"
LABEL_FILE = project_dir / "data" / "raw" / "DIDA_12000_String_Digit_Labels.csv"
SPLIT_DIR = project_dir / "data" / "splits"


# 2. Đọc nhãn (đọc dạng chuỗi để không mất số 0 ở đầu)
def read_labels():
    data = pd.read_csv(LABEL_FILE, header=None, names=["image_id", "label"],
                       dtype=str, keep_default_na=False, encoding="utf-8-sig")
    data["image_path"] = "DIDA_1/" + data["image_id"] + ".jpg"
    print("Tổng số ảnh:", len(data))
    return data


# 3. Chia train / val / test
def split_data(data):
    # Chia theo nhãn: ảnh cùng nhãn luôn nằm chung một tập,
    # vì ảnh cùng nhãn thường rất giống nhau (cùng nguồn, cùng người viết).
    labels = data["label"].unique()
    train_labels, rest_labels = train_test_split(labels, test_size=0.3, random_state=SEED)
    val_labels, test_labels = train_test_split(rest_labels, test_size=0.5, random_state=SEED)

    train_data = data[data["label"].isin(train_labels)]
    val_data = data[data["label"].isin(val_labels)]
    test_data = data[data["label"].isin(test_labels)]
    return train_data, val_data, test_data


# 4. Lưu đường dẫn ảnh và nhãn của từng tập ra file
def save_splits(train_data, val_data, test_data):
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    all_splits = [("train", train_data), ("val", val_data), ("test", test_data)]
    for name, data in all_splits:
        data[["image_path", "label"]].to_csv(SPLIT_DIR / (name + ".txt"),
                                             sep="\t", header=False, index=False)
        print(name, len(data))


def run_preprocessing():
    data = read_labels()
    train_data, val_data, test_data = split_data(data)
    save_splits(train_data, val_data, test_data)


# 5. Augmentation (chỉ dùng cho tập train): xoay nhẹ và đổi độ sáng
augmentation = transforms.Compose([
    transforms.RandomApply([transforms.RandomRotation(
        degrees=3, interpolation=transforms.InterpolationMode.BILINEAR,
        expand=True, fill=255)]),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.1, contrast=0.1)]),
])


# 6. Mã hóa nhãn cho CTC
# CTC dùng ID 0 cho blank, nên chữ số 0-9 được đổi thành ID 1-10.
# Ví dụ: "205" -> [3, 1, 6]
def encode_label(label):
    encoded = []
    for digit in label:
        encoded.append(int(digit) + 1)
    return encoded


# 7. Dataset: đọc từng ảnh và nhãn
class DIDADataset(Dataset):
    def __init__(self, split_file, training=False):
        data = pd.read_csv(split_file, sep="\t", header=None,
                           names=["image_path", "label"], dtype=str,
                           keep_default_na=False)
        self.image_paths = data["image_path"].tolist()
        self.labels = data["label"].tolist()
        self.training = training

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        # Mở ảnh và chuyển sang ảnh xám
        image = Image.open(DATA_DIR / self.image_paths[index])
        image = image.convert("L")

        # Chỉ augmentation khi train
        if self.training:
            image = augmentation(image)

        # Resize về chiều cao 64, giữ nguyên tỷ lệ
        new_width = round(image.width * IMAGE_HEIGHT / image.height)
        new_width = max(1, new_width)
        image = image.resize((new_width, IMAGE_HEIGHT), Image.Resampling.BILINEAR)

        # Đổi ảnh thành tensor (1, cao, rộng), pixel nằm trong khoảng 0-1
        image_tensor = transforms.ToTensor()(image)

        label = self.labels[index]
        return image_tensor, encode_label(label), label

# 8. Ghép nhiều mẫu thành một batch
def make_batch(samples):
    # Bước 1: Lưu chiều rộng từng ảnh và tìm chiều rộng lớn nhất
    widths = []
    for image, encoded_label, label in samples:
        widths.append(image.shape[2])
    max_width = max(widths)

    # Bước 2: Tạo khung nền trắng (1.0) cho cả batch rồi dán từng ảnh vào bên trái
    images = torch.ones(len(samples), 1, IMAGE_HEIGHT, max_width)
    targets = []
    target_lengths = []
    texts = []

    for i in range(len(samples)):
        image, encoded_label, label = samples[i]
        width = widths[i]

        images[i, :, :, :width] = image
        targets.extend(encoded_label)
        target_lengths.append(len(encoded_label))
        texts.append(label)

    return {
        "images": images,
        "targets": torch.tensor(targets, dtype=torch.long),
        "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
        "image_widths": torch.tensor(widths, dtype=torch.long),
        "texts": texts,
    }

# 9. Tạo DataLoader cho 3 tập
def make_dataloaders():
    torch.manual_seed(SEED)

    train_dataset = DIDADataset(SPLIT_DIR / "train.txt", training=True)
    val_dataset = DIDADataset(SPLIT_DIR / "val.txt")
    test_dataset = DIDADataset(SPLIT_DIR / "test.txt")

    # Chỉ xáo trộn tập train
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, collate_fn=make_batch)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                            shuffle=False, collate_fn=make_batch)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE,
                             shuffle=False, collate_fn=make_batch)
    return train_loader, val_loader, test_loader


# 10. Chạy thử: kiểm tra một batch của mỗi tập
if __name__ == "__main__":
    run_preprocessing()
    train_loader, val_loader, test_loader = make_dataloaders()

    for name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        batch = next(iter(loader))
        print("---", name, "---")
        print("Image shape:", batch["images"].shape)
        print("Pixel min / max:", batch["images"].min().item(), "/", batch["images"].max().item())
        print("Target ID min / max:", batch["targets"].min().item(), "/", batch["targets"].max().item())
        print("Targets length / Sum lengths:", len(batch["targets"]), "/", batch["target_lengths"].sum().item())
        print("Ví dụ nhãn:", batch["texts"][:3])
        print()