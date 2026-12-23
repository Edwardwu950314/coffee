import io
import json
import os
import random
from pathlib import Path

import cv2  # 動態模糊用的卷積（專案本來就有安裝 opencv）
import numpy as np
import torch
from PIL import Image, ImageFilter  # 用來開啟、讀取圖片檔案
from torch.utils.data import Dataset  # PyTorch 規定的「資料集」基底類別
from torchvision import transforms  # 圖片前處理工具（縮放、轉張量、正規化等）

# 專案根目錄：所有預設路徑都以這裡為基準，不管從哪個資料夾執行程式都能找到檔案
PROJECT_ROOT = Path(__file__).resolve().parent

# 只接受這些副檔名的圖片，避免資料夾裡混到其他無關檔案
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# ImageNet 資料集算出來的平均值/標準差。
# 因為 backbone 是用同樣方式正規化的資料訓練出來的，輸入格式要一致模型才看得懂。
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_class_names(data_dir):
    """
    類別名稱 = data_dir 底下每一個子資料夾的名字，例如 coffee/water/bad、coffee/water/good
    用 sorted() 排序是為了確保每次執行「類別名稱 -> 數字編號」的對應關係都一致，
    否則今天訓練時 bad=0，明天推論時 bad 卻變成 1，模型就會亂猜。
    """
    return sorted([
        name for name in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, name))
    ])


def is_image_file(file_name):
    return str(file_name).lower().endswith(IMAGE_EXTENSIONS)


def list_images(folder):
    """回傳資料夾（含子資料夾）底下所有圖片的路徑，已排序。"""
    return sorted(p for p in Path(folder).rglob("*") if p.is_file() and is_image_file(p.name))


class RandomMotionBlur:
    """
    模擬「豆子在輸送帶上移動、快門來不及凍結」造成的動態模糊。
    隨機選一個長度與方向，在該方向上把像素平均，就像豆子在曝光期間沿著這條線滑過去。
    """

    def __init__(self, p=0.5, min_len=3, max_len=15):
        self.p, self.min_len, self.max_len = p, min_len, max_len

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        length = random.randint(self.min_len, self.max_len)
        angle = random.uniform(0, 180)
        kernel = np.zeros((length, length), dtype=np.float32)
        c = (length - 1) / 2
        dx, dy = np.cos(np.radians(angle)) * c, np.sin(np.radians(angle)) * c
        cv2.line(kernel, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0, 1)
        kernel /= kernel.sum()
        blurred = cv2.filter2D(np.asarray(img), -1, kernel, borderType=cv2.BORDER_REFLECT)
        return Image.fromarray(blurred)


class RandomGaussianBlur:
    """模擬手機對焦沒對準（失焦）造成的整張圖變糊。"""

    def __init__(self, p=0.3, min_radius=0.5, max_radius=2.0):
        self.p, self.min_radius, self.max_radius = p, min_radius, max_radius

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        return img.filter(ImageFilter.GaussianBlur(random.uniform(self.min_radius, self.max_radius)))


class RandomDownscale:
    """
    模擬串流畫面中豆子只佔幾十個像素：先縮到原尺寸的一小部分（細節就丟掉了），再放大回原尺寸。
    縮小與放大都用 BILINEAR，放大回來的圖會是糊糊的方塊感，跟實際串流裁出來的豆子很像。
    """

    def __init__(self, p=0.5, min_scale=0.15, max_scale=0.5):
        self.p, self.min_scale, self.max_scale = p, min_scale, max_scale

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        w, h = img.size
        scale = random.uniform(self.min_scale, self.max_scale)
        small = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)


class RandomJPEG:
    """模擬串流的 JPEG / 影片壓縮：存成低品質 JPEG 再讀回來，會出現方塊雜訊與色彩斷層。"""

    def __init__(self, p=0.5, min_quality=30, max_quality=90):
        self.p, self.min_quality, self.max_quality = p, min_quality, max_quality

    def __call__(self, img):
        if random.random() >= self.p:
            return img
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=random.randint(self.min_quality, self.max_quality))
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")


class RandomGaussianNoise:
    """
    模擬相機在光線不足時的感光雜訊。作用在 ToTensor 之後、Normalize 之前的張量上（數值範圍 0~1），
    加完後 clamp 回 0~1，避免出現不可能的亮度。隨機數用 torch，DataLoader 的每個 worker 才會各自有不同的雜訊。
    """

    def __init__(self, p=0.3, min_std=0.01, max_std=0.05):
        self.p, self.min_std, self.max_std = p, min_std, max_std

    def __call__(self, tensor):
        if random.random() >= self.p:
            return tensor
        std = random.uniform(self.min_std, self.max_std)
        return (tensor + torch.randn_like(tensor) * std).clamp(0.0, 1.0)


class RandomRotate90:
    """隨機轉 0 / 90 / 180 / 270 度（不插值，不會產生黑角或模糊）。咖啡豆沒有固定方向，這樣的旋轉完全合理。"""

    def __call__(self, img):
        k = random.randint(0, 3)
        return img if k == 0 else img.transpose({1: Image.ROTATE_90, 2: Image.ROTATE_180, 3: Image.ROTATE_270}[k])


def build_transform(image_size, train, dynamic_aug=False, light_aug=False):
    """
    訓練與推論共用同一個函式建立前處理，確保兩邊的 resize 大小、正規化數值永遠一致。
    dynamic_aug=True（只在 train=True 時有效）會額外模擬輸送帶上的動態模糊、串流壓縮與雜訊；
    False 時訓練 transform 與加入此功能之前完全相同。
    """
    if train and light_aug:
        # 輕量增強：翻轉、90° 旋轉、輕微縮放與平移，顏色只做很小的調整（比預設少了大角度旋轉、大幅裁切與隨機遮擋）
        steps = [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            RandomRotate90(),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),  # 平移最多 5%、縮放 ±10%
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.01),
        ]
        if dynamic_aug:
            steps += [RandomMotionBlur(), RandomGaussianBlur(), RandomDownscale(), RandomJPEG()]
        steps.append(transforms.ToTensor())
        if dynamic_aug:
            steps.append(RandomGaussianNoise())
        steps.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
        return transforms.Compose(steps)

    if train:
        # 訓練用：故意加入隨機變化（資料增強 / augmentation），
        # 讓模型看到「同一顆豆子的不同角度、大小、亮度版本」，避免死記照片、提升泛化能力。
        # 咖啡豆拍照沒有固定方向，所以上下翻轉、任意旋轉都是合理的變化。
        steps = [
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(0.85, 1.15)),  # 隨機裁切一部分再縮放
            transforms.RandomHorizontalFlip(),                                            # 隨機左右翻轉
            transforms.RandomVerticalFlip(),                                              # 隨機上下翻轉
            transforms.RandomRotation(degrees=30),                                        # 隨機旋轉 ±30 度
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),  # 隨機調整亮度/對比/飽和度/色調
        ]
        if dynamic_aug:
            # 順序比照真實串流：相機拍攝（動態模糊、失焦）→ 畫面縮小（豆子像素少）→ 串流壓縮
            steps += [RandomMotionBlur(), RandomGaussianBlur(), RandomDownscale(), RandomJPEG()]
        steps.append(transforms.ToTensor())                                               # 圖片轉成 PyTorch 看得懂的張量 (Tensor)
        if dynamic_aug:
            steps.append(RandomGaussianNoise())                                           # 感光雜訊（要在張量上、Normalize 之前加）
        steps += [
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), value="random"),         # 隨機遮住一小塊，逼模型不能只靠單一局部特徵
        ]
        return transforms.Compose(steps)

    # 驗證/測試/推論用：不做隨機變化，每次看同一張圖都應該得到一樣的結果
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_split(split_file):
    """
    讀取 prepare_dataset.py 產生的切分檔（splits/<method>.json），回傳 (class_names, {"train": [...], "val": [...], "test": [...]})。
    每筆樣本是 (圖片絕對路徑, 標籤數字)。切分檔裡存的是相對專案根目錄的路徑，換電腦也能用。
    """
    with open(split_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    class_names = data["class_names"]
    splits = {
        name: [(str(PROJECT_ROOT / path), label) for path, label in samples]
        for name, samples in data["splits"].items()
    }
    return class_names, splits


class ImageListDataset(Dataset):
    """
    給 PyTorch 用的資料集類別，負責「每次要拿一張圖片時，去哪裡拿、怎麼處理」。
    samples 是 [(圖片路徑, 標籤數字), ...]，由 load_split() 提供。
    """

    def __init__(self, samples, transform):
        if not samples:
            raise ValueError("Dataset is empty")
        self.samples = samples
        self.transform = transform

    def __len__(self):
        # PyTorch 需要知道這個資料集總共有幾筆資料
        return len(self.samples)

    def __getitem__(self, idx):
        # PyTorch 訓練時會不斷呼叫這個方法，用索引 idx 拿「第幾筆資料」
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")  # 統一轉成 RGB，避免灰階或帶透明通道的圖片格式不一致
        return self.transform(image), label  # 回傳「處理好的圖片張量」和「正確答案(數字標籤)」

    def targets(self):
        return [label for _, label in self.samples]
