"""
資料集去背：把 cache/<method>/<class>/*.jpg（prepare_dataset.py 裁好的豆子小圖）的背景（白紙與陰影）去掉。

做法：HSV 顏色找出豆子核心 -> 以它當種子跑 GrabCut 精修邊緣（陰影會被切掉）-> 只留最大連通塊 -> 背景填色。
輸出（不覆蓋原本的 cache）：
  cache_nobg/<method>/<class>/*.jpg   背景填成純色（預設白色，可用 --bg 改）
  cache_nobg/<method>/<class>/*.png   加上 --alpha 時改存透明背景 PNG
  splits/<method>_nobg.json（--dst 為 cache_nobg_alpha 則是 _nobg_alpha）與 splits/<method>.json 相同的切分，只是路徑換成去背後的圖
找不到豆子的圖會維持原樣並列在最後的清單。
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from dataset import PROJECT_ROOT, list_images


def bean_alpha(bgr):
    """回傳 0~255 的豆子遮罩（邊緣已稍微羽化）；找不到豆子回傳 None。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    seed = cv2.inRange(hsv, (10, 25, 25), (45, 255, 255))  # 與 beans.find_beans 同一組色相範圍（放寬到 0 會讓陰影混進來，缺角改由下面的凸包補）
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(seed)
    if n < 2:
        return None
    core = (cc == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    if core.sum() < 30:
        return None

    gc = np.full(core.shape, cv2.GC_BGD, np.uint8)
    gc[cv2.dilate(core, np.ones((15, 15), np.uint8)) > 0] = cv2.GC_PR_BGD
    gc[core > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(core, np.ones((11, 11), np.uint8)) > 0] = cv2.GC_FGD
    cv2.grabCut(bgr, gc, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    mask = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)

    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n >= 2:
        mask = (cc == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # 豆子近似凸形：邊緣被切掉的缺角（貼邊的黑斑被當陰影）用凸包補回來
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        hull = cv2.convexHull(np.vstack(cnts))
        mask = cv2.fillConvexPoly(np.zeros_like(mask), hull, 1)
    # 豆子內部不可能是背景：把遮罩裡的洞補滿（蟲蛀洞、黑斑是壞豆的瑕疵，不能被當成背景挖掉）
    padded = cv2.copyMakeBorder(mask * 255, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    outside = padded.copy()
    cv2.floodFill(outside, None, (0, 0), 255)
    holes = cv2.bitwise_not(outside)[1:-1, 1:-1]
    mask = ((mask > 0) | (holes > 0)).astype(np.uint8)
    return cv2.GaussianBlur(mask * 255, (3, 3), 0)


def whiten_background(pil, bg=(255, 255, 255)):
    """PIL 圖 -> 去背後填純色背景的 PIL 圖（去背版模型推論前用）；找不到豆子就原樣回傳。"""
    from PIL import Image
    bgr = cv2.cvtColor(np.asarray(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    alpha = bean_alpha(bgr)
    if alpha is None:
        return pil.convert("RGB")
    a = alpha[..., None] / 255.0
    out = (bgr * a + np.array(bg[::-1], np.float32) * (1 - a)).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))


def read(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def write(path, img, quality=95):
    ext = path.suffix
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else []
    cv2.imencode(ext, img, params)[1].tofile(str(path))  # 專案路徑含中文，不能直接用 cv2.imwrite


def main():
    parser = argparse.ArgumentParser(description="Remove the background of the cropped bean dataset.")
    parser.add_argument("--method", nargs="+", default=["water", "sun", "honey"])
    parser.add_argument("--src", type=Path, default=PROJECT_ROOT / "cache")
    parser.add_argument("--dst", type=Path, default=PROJECT_ROOT / "cache_nobg")
    parser.add_argument("--bg", type=int, nargs=3, default=(255, 255, 255), metavar=("R", "G", "B"), help="Background color")
    parser.add_argument("--alpha", action="store_true", help="Save transparent PNG instead of filled JPG")
    args = parser.parse_args()

    failed = []
    for method in args.method:
        files = list_images(args.src / method)
        for n, path in enumerate(files, 1):
            out = args.dst / path.relative_to(args.src)
            out = out.with_suffix(".png" if args.alpha else ".jpg")
            out.parent.mkdir(parents=True, exist_ok=True)
            bgr = read(path)
            alpha = bean_alpha(bgr)
            if alpha is None:
                failed.append(path)
                alpha = np.full(bgr.shape[:2], 255, np.uint8)  # 找不到就保留原圖
            if args.alpha:
                write(out, np.dstack([bgr, alpha]))
            else:
                a = alpha[..., None] / 255.0
                bg = np.array(args.bg[::-1], np.float32)
                write(out, (bgr * a + bg * (1 - a)).astype(np.uint8))
            if n % 200 == 0:
                print(f"  {method}: {n}/{len(files)}")
        print(f"{method}: {len(files)} images -> {args.dst / method}")

        split_file = PROJECT_ROOT / "splits" / f"{method}.json"
        if split_file.exists():
            data = json.loads(split_file.read_text(encoding="utf-8"))
            ext = ".png" if args.alpha else ".jpg"
            for name, rows in data["splits"].items():
                data["splits"][name] = [
                    [Path(str(p).replace("cache/", f"{args.dst.name}/", 1)).with_suffix(ext).as_posix(), label]
                    for p, label in rows]
            out_json = PROJECT_ROOT / "splits" / f"{method}{args.dst.name.replace('cache', '')}.json"
            out_json.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"Saved: {out_json}")

    print(f"\nNo bean found (kept original): {len(failed)}")
    for p in failed:
        print("  ", p)


if __name__ == "__main__":
    main()
