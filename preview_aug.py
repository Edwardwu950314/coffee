"""
目視檢查資料增強：從 splits/water.json 的 train 隨機取 8 張，每張產生三個版本並排成一張圖 aug_preview.png：
  第 1 欄 原圖　第 2 欄 原本的增強（dynamic_aug=False）　第 3 欄 加上動態增強（dynamic_aug=True）
用來確認動態增強後的樣子接近串流畫面、沒有過度失真。

用法：python preview_aug.py [--method water] [--seed 0] [--out aug_preview.png]
"""
import argparse
import random

import torch
from PIL import Image, ImageDraw

from dataset import IMAGENET_MEAN, IMAGENET_STD, PROJECT_ROOT, build_transform, load_split

CELL = 224


def to_pil(tensor):
    """把 Normalize 過的張量還原成可以顯示的圖片。"""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    arr = (tensor * std + mean).clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(arr)


def main():
    parser = argparse.ArgumentParser(description="Preview normal vs dynamic augmentation.")
    parser.add_argument("--method", default="water")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "aug_preview.png"))
    args = parser.parse_args()

    _, splits = load_split(PROJECT_ROOT / "splits" / f"{args.method}.json")
    rng = random.Random(args.seed)
    picks = rng.sample(splits["train"], args.count)
    normal = build_transform(CELL, train=True, dynamic_aug=False)
    dynamic = build_transform(CELL, train=True, dynamic_aug=True)

    titles = ["original", "current aug", "+ dynamic aug"]
    header = 22
    sheet = Image.new("RGB", (CELL * 3, header + CELL * len(picks)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, title in enumerate(titles):
        draw.text((i * CELL + 6, 5), title, fill="black")
    for row, (path, _) in enumerate(picks):
        img = Image.open(path).convert("RGB")
        random.seed(args.seed * 1000 + row)
        torch.manual_seed(args.seed * 1000 + row)
        cells = [img.resize((CELL, CELL), Image.LANCZOS), to_pil(normal(img)), to_pil(dynamic(img))]
        for col, cell in enumerate(cells):
            sheet.paste(cell, (col * CELL, header + row * CELL))
    sheet.save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
