from pathlib import Path
import json

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# 1. Configuration
IMAGE_HEIGHT = 64
BATCH_SIZE = 32
SEED = 42

# CTC dùng 0 cho blank; chữ số 0–9 được mã hóa thành ID 1–10.
BLANK_ID = 0
project_dir = Path(__file__).resolve().parent.parent
DATA_DIR = project_dir / "data" / "raw" / "ORAND-CAR-2014-merged"
LABEL_FILE = DATA_DIR / "labels" / "all.txt"
SPLIT_DIR = project_dir / "data" / "splits"


# 2. Read image và label
def read_labels(label_file=LABEL_FILE):
    rows = []
    with open(label_file, encoding="utf-8") as file:
        for line in file:
            image_path, label = line.strip().split("\t")
            rows.append([image_path, label])
    return pd.DataFrame(rows, columns=["image_path", "label"])


# 3. Remove duplicates
def remove_duplicates(data):
    with open(DATA_DIR / "manifest.json", encoding="utf-8") as file:
        manifest = json.load(file)

    image_hashes = {}
    for item in manifest:
        image_hashes["imgs/" + item["filename"]] = item["pixel_sha256"]

    hashes = []
    for image_path in data["image_path"]:
        hashes.append(image_hashes[image_path])
    data = data.copy()
    data["image_hash"] = hashes

    before = len(data)
    data = data.drop_duplicates("image_hash").reset_index(drop=True)
    print("Duplicate images excluded:", before - len(data))
    return data


# 4. Train/val/test split
def split_data(data):
    data = data.copy()
    groups = []

    for image_path, label in zip(data["image_path"], data["label"]):
        source = Path(image_path).name[0]  
        length = len(label)
        # Gộp độ dài hiếm để mỗi nhóm đủ mẫu cho stratify (CAR-B chỉ có 5 nhãn dài 3 và 3 nhãn dài 8).
        if length <= 4:
            length_group = "2-4"
        elif length == 5:
            length_group = "5"
        elif length == 6:
            length_group = "6"
        else:
            length_group = "7-8"
        groups.append(source + "_" + length_group)

    data["group"] = groups
    train_data, temp = train_test_split(
        data, test_size=0.3, random_state=SEED, stratify=data["group"]
    )
    val_data, test_data = train_test_split(
        temp, test_size=0.5, random_state=SEED, stratify=temp["group"]
    )
    return train_data, val_data, test_data


# 5. Lưu danh sách ảnh và nhãn của từng tập
def save_file(data, filename):
    with open(SPLIT_DIR / filename, "w", encoding="utf-8") as file:
        for image_path, label in zip(data["image_path"], data["label"]):
            file.write(f"{image_path}\t{label}\n")
    print(filename, len(data))


def save_splits(train_data, val_data, test_data):
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    save_file(train_data, "train.txt")
    save_file(val_data, "val.txt")
    save_file(test_data, "test.txt")


def run_preprocessing():
    data = read_labels()
    data = remove_duplicates(data)
    train_data, val_data, test_data = split_data(data)
    save_splits(train_data, val_data, test_data)
    return train_data, val_data, test_data


# 6. Augmentation 
augmentation = transforms.Compose([
    transforms.RandomApply([transforms.RandomRotation(
        3, interpolation=transforms.InterpolationMode.BILINEAR, expand=True, fill=255
    )]),
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.1, contrast=0.1)
    ]),
])


# 7. Chuyển về ảnh xám và resize giữ tỷ lệ
def preprocess_image(image_path, training=False):
    with Image.open(image_path) as image:
        image = image.convert("L")

        if training:
            image = augmentation(image)

        width, height = image.size
        ratio = IMAGE_HEIGHT / height
        new_width = max(1, round(width * ratio))
        image = image.resize((new_width, IMAGE_HEIGHT), Image.Resampling.BILINEAR)

    return image


# 8. Mã hóa nhãn: ví dụ "205" -> [3, 1, 6]
def encode_label(label):
    return [int(digit) + 1 for digit in label]


# 9. Dataset: đọc từng ảnh
class ORANDDataset(Dataset):
    def __init__(self, label_file, training=False):
        data = read_labels(label_file)
        self.image_paths = data["image_path"].tolist()
        self.labels = data["label"].tolist()
        self.training = training
        self.to_tensor = transforms.ToTensor()  # Pixel về 0–1, thêm chiều kênh.

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = DATA_DIR / self.image_paths[index]
        image = preprocess_image(image_path, training=self.training)
        label = self.labels[index]
        encoded_label = encode_label(label)

        return self.to_tensor(image), encoded_label, label


# 10. Ghép batch
def make_batch(samples):
    # Tạo khung trắng theo ảnh rộng nhất.
    widths = [image.shape[2] for image, encoded_label, label in samples]
    images = torch.ones(len(samples), 1, IMAGE_HEIGHT, max(widths))
    targets = []
    target_lengths = []
    texts = []

    # Đặt ảnh vào khung và gom nhãn.
    for i, (image, encoded_label, label) in enumerate(samples):
        images[i, :, :, :widths[i]] = image
        targets.extend(encoded_label)
        target_lengths.append(len(encoded_label))
        texts.append(label)

    # CTC cần độ dài nhãn; chiều rộng ảnh dùng để tính độ dài đầu ra CNN.
    return {
        "images": images,
        "targets": torch.tensor(targets, dtype=torch.long),
        "target_lengths": torch.tensor(target_lengths, dtype=torch.long),
        "image_widths": torch.tensor(widths, dtype=torch.long),
        "texts": texts,
    }


# 11. Tạo DataLoader
def make_dataloaders():
    torch.manual_seed(SEED)
    train = ORANDDataset(SPLIT_DIR / "train.txt", training=True)
    val = ORANDDataset(SPLIT_DIR / "val.txt")
    test = ORANDDataset(SPLIT_DIR / "test.txt")

    train_loader = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, collate_fn=make_batch)
    val_loader = DataLoader(val, batch_size=BATCH_SIZE, collate_fn=make_batch)
    test_loader = DataLoader(test, batch_size=BATCH_SIZE, collate_fn=make_batch)
    return train_loader, val_loader, test_loader



# 12. Run
if __name__ == "__main__":
    run_preprocessing()
    train_loader, val_loader, test_loader = make_dataloaders()

    for name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        batch = next(iter(loader))
        images = batch["images"]
        targets = batch["targets"]

        print(name)
        print("Số ảnh:", len(loader.dataset), "| Số batch:", len(loader))
        print("Image shape:", images.shape)
        print("Min pixel:", images.min().item())
        print("Max pixel:", images.max().item())
        print("Chiều rộng ảnh (min/max):", batch["image_widths"].min().item(), batch["image_widths"].max().item())
        print("Độ dài nhãn (min/max):", batch["target_lengths"].min().item(), batch["target_lengths"].max().item())
        print("Target ID (min/max):", targets.min().item(), targets.max().item())
        print("Ví dụ nhãn:", batch["texts"][:3])
        print()
