from pathlib import Path
import json

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# 1. Thông số và đường dẫn dữ liệu
IMAGE_HEIGHT = 64
BATCH_SIZE = 32
SEED = 42

# CTC dùng 0 cho blank; chữ số 0–9 được mã hóa thành ID 1–10.
BLANK_ID = 0
project_dir = Path(__file__).resolve().parent.parent
DATA_DIR = project_dir / "data" / "raw" / "ORAND-CAR-2014-merged"
LABEL_FILE = DATA_DIR / "labels" / "all.txt"
SPLIT_DIR = project_dir / "data" / "splits"


# 2. Đọc đường dẫn ảnh và nhãn
def read_labels(label_file=LABEL_FILE):
    rows = []
    with open(label_file, encoding="utf-8") as file:
        for line in file:
            image_path, label = line.strip().split("\t")
            rows.append([image_path, label])
    data = pd.DataFrame(rows, columns=["image_path", "label"])
    return data


# 3. Loại ảnh trùng theo nội dung pixel
def remove_duplicates(data):
    with open(DATA_DIR / "manifest.json", encoding="utf-8") as file:
        manifest = json.load(file)

    image_hashes = {}
    for item in manifest:
        image_path = "imgs/" + item["filename"]
        image_hashes[image_path] = item["pixel_sha256"]

    hashes = []
    for image_path in data["image_path"]:
        hashes.append(image_hashes[image_path])
    data = data.copy()
    data["image_hash"] = hashes

    before = len(data)
    data = data.drop_duplicates("image_hash")
    data = data.reset_index(drop=True)
    print("Duplicate images excluded:", before - len(data))
    return data


# 4. Chia train / validation / test theo tỷ lệ 70 / 15 / 15
def split_data(data):
    data = data.copy()
    groups = []

    for image_path, label in zip(data["image_path"], data["label"]):
        filename = Path(image_path).name
        source = filename[0]  # a hoặc b: nguồn ảnh CAR-A hoặc CAR-B.
        length = len(label)
        # Gộp độ dài hiếm để mỗi nhóm đủ mẫu khi chia tập.
        if length <= 4:
            length_group = "2-4"
        elif length == 5:
            length_group = "5"
        elif length == 6:
            length_group = "6"
        else:
            length_group = "7-8"
        group = source + "_" + length_group
        groups.append(group)

    data["group"] = groups
    # Lấy 70% để train, giữ lại 30% cho validation và test.
    train_data, remaining_data = train_test_split(data, test_size=0.3, random_state=SEED, stratify=data["group"])
    val_data, test_data = train_test_split(remaining_data, test_size=0.5, random_state=SEED, stratify=remaining_data["group"])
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
    # Đọc nhãn và loại ảnh trùng.
    data = read_labels()
    data = remove_duplicates(data)
    # Chia tập và lưu danh sách đường dẫn ảnh, không sao chép ảnh.
    train_data, val_data, test_data = split_data(data)
    save_splits(train_data, val_data, test_data)
    return train_data, val_data, test_data


# 6. Augmentation: chỉ áp dụng cho tập train
augmentation = transforms.Compose([
    transforms.RandomApply([
        transforms.RandomRotation(degrees=3, interpolation=transforms.InterpolationMode.BILINEAR, expand=True, fill=255)
    ]),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.1, contrast=0.1)]),
])


# 7. Chuyển về ảnh xám và resize giữ tỷ lệ
def preprocess_image(image_path, training=False):
    with Image.open(image_path) as image:
        image = image.convert("L")

        if training:
            image = augmentation(image)

        width, height = image.size
        ratio = IMAGE_HEIGHT / height
        new_width = round(width * ratio)
        new_width = max(1, new_width)
        image = image.resize((new_width, IMAGE_HEIGHT), Image.Resampling.BILINEAR)

    return image


# 8. Mã hóa nhãn: ví dụ "205" -> [3, 1, 6]
def encode_label(label):
    encoded_label = []
    for digit in label:
        digit_id = int(digit) + 1
        encoded_label.append(digit_id)
    return encoded_label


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

        # Chuyển pixel về 0–1, tạo tensor có dạng (1, chiều cao, chiều rộng).
        image_tensor = self.to_tensor(image)
        return image_tensor, encoded_label, label


# 10. Ghép batch
def make_batch(samples):
    # Lấy chiều rộng của từng ảnh.
    widths = []
    for image, encoded_label, label in samples:
        width = image.shape[2]
        widths.append(width)

    # Tạo khung trắng theo ảnh rộng nhất trong batch.
    batch_size = len(samples)
    max_width = max(widths)
    images = torch.ones(batch_size, 1, IMAGE_HEIGHT, max_width)
    targets = []
    target_lengths = []
    texts = []

    # Đặt ảnh vào khung và gom nhãn.
    for i, (image, encoded_label, label) in enumerate(samples):
        width = widths[i]
        images[i, :, :, :width] = image
        targets.extend(encoded_label)
        target_lengths.append(len(encoded_label))
        texts.append(label)

    # Chuyển nhãn và các độ dài sang tensor để dùng với CTC.
    targets = torch.tensor(targets, dtype=torch.long)
    target_lengths = torch.tensor(target_lengths, dtype=torch.long)
    image_widths = torch.tensor(widths, dtype=torch.long)

    return {
        "images": images,
        "targets": targets,
        "target_lengths": target_lengths,
        "image_widths": image_widths,
        "texts": texts,
    }


# 11. Tạo DataLoader
def make_dataloaders():
    torch.manual_seed(SEED)

    # Tạo Dataset cho từng tập.
    train_dataset = ORANDDataset(SPLIT_DIR / "train.txt", training=True)
    val_dataset = ORANDDataset(SPLIT_DIR / "val.txt")
    test_dataset = ORANDDataset(SPLIT_DIR / "test.txt")

    # Chỉ xáo trộn dữ liệu của tập train.
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=make_batch)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=make_batch)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=make_batch)
    return train_loader, val_loader, test_loader



# 12. Chạy thử và kiểm tra một batch của mỗi tập
if __name__ == "__main__":
    run_preprocessing()
    train_loader, val_loader, test_loader = make_dataloaders()

    loaders = [("train", train_loader), ("val", val_loader), ("test", test_loader)]
    for name, loader in loaders:
        batch = next(iter(loader))
        images = batch["images"]
        targets = batch["targets"]
        image_widths = batch["image_widths"]
        target_lengths = batch["target_lengths"]

        print(name)
        print("Số ảnh:", len(loader.dataset), "| Số batch:", len(loader))
        print("Image shape:", images.shape)
        print("Min pixel:", images.min().item())
        print("Max pixel:", images.max().item())
        print("Chiều rộng ảnh (min/max):", image_widths.min().item(), image_widths.max().item())
        print("Độ dài nhãn (min/max):", target_lengths.min().item(), target_lengths.max().item())
        print("Target ID (min/max):", targets.min().item(), targets.max().item())
        print("Ví dụ nhãn:", batch["texts"][:3])
        print()
