import argparse
import csv
import json
import os
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 不開視窗畫圖，直接存成圖片檔（伺服器/無畫面環境也能跑）
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import PROJECT_ROOT, ImageListDataset, build_transform, load_split
from model import TIMM_ARCHS, CoffeeBeanClassifier, save_checkpoint


def set_seed(seed):
    """固定所有亂數來源，讓同樣的設定每次訓練出來的結果都一樣，實驗才能重現、比較。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_confusion_matrix(preds, labels, num_classes):
    """
    混淆矩陣：一張表格，橫軸是「模型猜的類別」，縱軸是「真正的類別」。
    cm[真實類別, 預測類別] += 1，可以一眼看出模型「常常把哪一類誤判成哪一類」。
    對角線上的數字 = 猜對的數量；對角線以外的數字 = 猜錯、且錯成哪一類。
    """
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(labels), np.asarray(preds)), 1)
    return cm


def metrics_from_cm(cm):
    """
    從混淆矩陣算出各項指標：
    - precision（精確率）：模型說是 A 的圖裡，真的是 A 的比例
    - recall（召回率 / 每類準確率）：真的是 A 的圖裡，被模型找出來的比例
    - F1：precision 與 recall 的調和平均
    - macro-F1：每個類別的 F1 直接平均，每類權重相同，
      不會因為某類圖片特別多就掩蓋少數類別的表現，比 accuracy 更適合類別不平衡的資料。
    用 np.maximum(..., 1) 避免分母為 0。
    """
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {
        "accuracy": tp.sum() / max(cm.sum(), 1),
        "macro_f1": f1.mean(),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def build_param_groups(model, lr, weight_decay, layer_decay):
    """
    Layer-wise LR decay：越靠近輸入的層學習率越小（lr × layer_decay^離分類頭的層數），
    讓預訓練學到的底層特徵不會被一下子改壞，分類頭則用完整的 lr。
    分 6 層：stem=0、四個 stage=1~4、head（最後 LayerNorm + 分類層）=5。
    bias 與 LayerNorm 的一維參數不做 weight decay（大模型微調的慣例）。
    """
    def layer_id(name):
        if name.startswith("backbone.stem"):
            return 0
        if name.startswith("backbone.stages."):
            return int(name.split(".")[2]) + 1
        return 5

    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lid = layer_id(name)
        wd = 0.0 if p.ndim <= 1 else weight_decay
        g = groups.setdefault((lid, wd), {"params": [], "lr": lr * layer_decay ** (5 - lid), "weight_decay": wd})
        g["params"].append(p)
    return list(groups.values())


def run_epoch(model, loader, criterion, device, num_classes, optimizer=None, scaler=None):
    """
    跑完一個 epoch。有傳 optimizer 就是「訓練」（會更新參數），沒傳就是「評估」（只考試，不學習）。
    回傳 (平均 loss, 混淆矩陣)。
    """
    training = optimizer is not None
    model.train(training)  # 切換訓練/評估模式（會影響 BatchNorm 等層的行為）
    total_loss, all_preds, all_labels = 0.0, [], []

    # 評估時不需要計算梯度，省記憶體、跑更快
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # autocast：在 GPU 上自動用半精度 (float16) 運算，速度更快、更省顯示卡記憶體
            with torch.autocast(device_type=device.type, enabled=scaler is not None):
                logits = model(images)             # 1. 模型猜答案
                loss = criterion(logits, labels)   # 2. 算猜錯多少

            if training:
                optimizer.zero_grad()              # 清空上一批留下的梯度，避免累加錯誤
                if scaler is not None:
                    scaler.scale(loss).backward()  # 3. 反向傳播，算出每個參數該往哪個方向調整
                    scaler.step(optimizer)         # 4. 真的去調整參數
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * images.size(0)
            all_preds.append(logits.argmax(dim=1).cpu())  # 分數最高的類別 = 模型的預測結果
            all_labels.append(labels.cpu())

    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    return total_loss / len(labels), compute_confusion_matrix(preds, labels, num_classes)


def plot_confusion_matrix(cm, class_names, save_path, title):
    """把混淆矩陣畫成熱力圖存檔，顏色越深代表數量越多，格子裡標上實際數字。"""
    size = max(4, 0.6 * len(class_names))
    fig, ax = plt.subplots(figsize=(size + 2, size + 1))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    threshold = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > threshold else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_curves(history, save_path):
    """畫出 loss 曲線與驗證指標曲線。"""
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epochs, [h["train_loss"] for h in history], label="Train Loss", color="royalblue")
    ax1.plot(epochs, [h["val_loss"] for h in history], label="Val Loss", color="darkorange")
    ax1.set_title("Loss")
    ax2.plot(epochs, [h["train_acc"] for h in history], label="Train Accuracy", color="royalblue")
    ax2.plot(epochs, [h["val_acc"] for h in history], label="Val Accuracy", color="darkorange")
    ax2.plot(epochs, [h["val_macro_f1"] for h in history], label="Val Macro-F1", color="forestgreen")
    ax2.set_title("Validation Metrics")
    for ax in (ax1, ax2):
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def describe_model(args):
    """這次訓練的是哪個模型：代號（對得上 models/<method>_<代號>/）與顯示名稱，寫進 config.json / timing.json / report.txt。"""
    names = {"resnet18": "ResNet18", "resnet50": "ResNet50", "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny", "convnextv2_base": "ConvNeXtV2-Base"}
    variant = args.deploy_name or ("(not deployed)" if args.no_deploy else "default")  # default = 這次會蓋掉 models/<method>/best.pth
    return {"variant": variant, "model_label": names.get(args.arch, args.arch) + ("＋輕量增強" if args.light_aug else "") + ("＋動態增強" if args.dynamic_aug else "")}


def write_report(path, class_names, results, model_line=None):
    """把每個資料集（val/test）的整體指標與每類 precision/recall/F1 寫成文字報告；model_line 會寫在最上面，標明是哪個模型的紀錄。"""
    with open(path, "w", encoding="utf-8") as f:
        if model_line:
            f.write(f"model: {model_line}\n\n")
        for split, (loss, cm) in results.items():
            m = metrics_from_cm(cm)
            f.write(f"===== {split} =====\n")
            f.write(f"loss={loss:.4f}  accuracy={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}\n\n")
            f.write(f"{'class':<24}{'precision':>10}{'recall':>10}{'f1':>8}{'support':>9}\n")
            for i, name in enumerate(class_names):
                f.write(f"{name:<24}{m['precision'][i]:>10.4f}{m['recall'][i]:>10.4f}"
                        f"{m['f1'][i]:>8.4f}{cm[i].sum():>9}\n")
            f.write("\n")


@torch.no_grad()
def predict_probs(model, dataset, device, batch_size):
    """對整個資料集逐張預測，回傳 shape=(張數, 類別數) 的機率（softmax 後），順序與 dataset.samples 相同。"""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probs = [torch.softmax(model(images.to(device)), dim=1).cpu() for images, _ in loader]
    return torch.cat(probs).numpy()


def analyze_errors(out_dir, split, samples, probs, class_names):
    """
    逐張記錄預測結果，並挑出所有判錯的照片：
    - 漏抓（missed）：真的是壞豆，卻被判成好豆 —— 最危險，壞豆混進成品
    - 誤判（false alarm）：真的是好豆，卻被判成壞豆
    p_bad = 模型認為這顆是壞豆的信心度（0~1）。漏抓的照片 p_bad 越低代表模型越「理直氣壯地錯」。
    輸出：predictions_<split>.csv（每張的 p_bad）、errors_<split>.txt（錯誤清單）、
    errors/<split>/{missed,false_alarm}/（把錯的照片複製過去，檔名前面加上 p_bad 方便排序）。
    回傳 (漏抓清單, 誤判清單)，每筆為 (路徑, p_bad)。
    """
    bad_idx = class_names.index("bad")
    missed, false_alarm = [], []
    with open(out_dir / f"predictions_{split}.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "actual", "predicted", "p_bad", "correct"])
        for (path, label), p in zip(samples, probs):
            pred = int(p.argmax())
            p_bad = float(p[bad_idx])
            writer.writerow([Path(path).name, class_names[label], class_names[pred], f"{p_bad:.4f}", int(pred == label)])
            if pred != label:
                (missed if label == bad_idx else false_alarm).append((path, p_bad))
    # 漏抓：p_bad 越低越離譜；誤判：p_bad 越高越離譜
    missed.sort(key=lambda r: r[1])
    false_alarm.sort(key=lambda r: -r[1])

    lines = [f"[{split}] 共 {len(samples)} 張，判錯 {len(missed) + len(false_alarm)} 張",
             f"\n漏抓壞豆（實際 bad → 判成 good）{len(missed)} 張："]
    lines += [f"  p_bad={p:.3f}  {Path(path).name}" for path, p in missed]
    lines.append(f"\n誤判好豆（實際 good → 判成 bad）{len(false_alarm)} 張：")
    lines += [f"  p_bad={p:.3f}  {Path(path).name}" for path, p in false_alarm]
    text = "\n".join(lines)
    (out_dir / f"errors_{split}.txt").write_text(text + "\n", encoding="utf-8")

    for kind, rows in (("missed", missed), ("false_alarm", false_alarm)):
        folder = out_dir / "errors" / split / kind
        for path, p in rows:
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, folder / f"{p:.3f}_{Path(path).name}")
    return text


def main():
    # 用命令列參數讓使用者可以不改程式碼就調整訓練設定，例如：
    # python train.py --epochs 30 --lr 5e-5
    parser = argparse.ArgumentParser(description="Train a coffee bean defect classifier.")
    parser.add_argument("--method", type=str, default="water",
                        help="Processing method to train (water / sun / honey)")
    parser.add_argument("--split", type=Path, default=None,
                        help="Split file created by prepare_dataset.py (default: splits/<method>.json)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output folder (default: runs/<method>/<timestamp>_<model>)")
    parser.add_argument("--epochs", type=int, default=30)       # 整份訓練資料最多重複看幾遍
    parser.add_argument("--patience", type=int, default=8)      # 驗證分數連續幾個 epoch 沒進步就提早停止
    parser.add_argument("--batch-size", type=int, default=16)   # 一次丟幾張圖片進模型
    parser.add_argument("--lr", type=float, default=1e-4)       # learning rate：每次調整參數的步伐大小
    parser.add_argument("--img-size", type=int, default=224)    # 圖片統一縮放成幾 x 幾
    parser.add_argument("--arch", type=str, default="resnet18",
                        choices=["resnet18", "resnet50", "efficientnet_b0", "convnext_tiny", "convnextv2_base"])  # backbone 架構
    parser.add_argument("--drop-path", type=float, default=0.0,
                        help="Stochastic depth rate (only for timm models such as convnextv2_base; suggest 0.2~0.3)")
    parser.add_argument("--layer-decay", type=float, default=1.0,
                        help="Layer-wise LR decay (only for convnextv2_base; 1.0 = off, suggest 0.7~0.8)")
    parser.add_argument("--dropout", type=float, default=0.5)          # 分類頭前的 Dropout 比例
    parser.add_argument("--weight-decay", type=float, default=0.05)    # 參數懲罰強度，越大越抑制 overfitting
    parser.add_argument("--label-smoothing", type=float, default=0.1)  # 標籤平滑：不讓模型對答案過度自信
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--no-class-weights", action="store_true", help="Disable class-balanced loss")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision on GPU")
    parser.add_argument("--device", type=str, default="auto")   # 用 CPU 還是 GPU 訓練
    parser.add_argument("--dynamic-aug", action="store_true",
                        help="Add conveyor-style augmentation (motion blur, downscale, JPEG, noise) to training")
    parser.add_argument("--light-aug", action="store_true",
                        help="Light augmentation: flips, 90-degree rotation, slight scale/translate, very mild color jitter")
    parser.add_argument("--deploy-name", type=str, default=None,
                        help="Copy best weights to models/<method>_<name>/best.pth instead of models/<method>/best.pth")
    parser.add_argument("--no-deploy", action="store_true",
                        help="Do not copy weights into models/ at all (keep results under runs/ only)")
    args = parser.parse_args()

    start_time = time.perf_counter()  # 記錄整個訓練程序花的時間（含最後的評估），存在 timing.json
    set_seed(args.seed)

    # 自動判斷有沒有可用的 GPU（cuda），有的話用 GPU 訓練會快非常多
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    args.split = args.split or PROJECT_ROOT / "splits" / f"{args.method}.json"
    if not args.split.exists():
        raise FileNotFoundError(f"{args.split} not found. Run `python prepare_dataset.py --method {args.method}` first.")
    class_names, splits = load_split(args.split)
    num_classes = len(class_names)

    # 每次訓練都存到獨立的資料夾，不會覆蓋上一次的結果，方便比較不同實驗
    # 資料夾名稱後面接模型名稱（有 --deploy-name 就用它，否則用 backbone[_dyn]），一眼就看得出是哪個模型的紀錄
    run_suffix = args.deploy_name or (args.arch + ("_light" if args.light_aug else "") + ("_dyn" if args.dynamic_aug else ""))
    out_dir = args.out_dir or PROJECT_ROOT / "runs" / args.method / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{run_suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_info = describe_model(args)
    model_line = f"{model_info['model_label']}  (variant={model_info['variant']}, arch={args.arch}, dynamic_aug={args.dynamic_aug}, light_aug={args.light_aug}, method={args.method})"
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, **model_info}, f, indent=2, ensure_ascii=False)

    print(f"Model: {model_line}")
    print(f"Training [{args.method}] on {num_classes} classes {class_names} using {device}")
    print(f"train={len(splits['train'])}  val={len(splits['val'])}  test={len(splits['test'])}")
    print(f"Outputs: {out_dir}")

    # 建立訓練集（會做資料增強）跟驗證/測試集（不做資料增強，維持穩定評估標準）
    train_dataset = ImageListDataset(splits["train"], build_transform(args.img_size, train=True, dynamic_aug=args.dynamic_aug, light_aug=args.light_aug))
    eval_transform = build_transform(args.img_size, train=False)
    val_dataset = ImageListDataset(splits["val"], eval_transform)
    test_dataset = ImageListDataset(splits["test"], eval_transform)

    # DataLoader 負責把 dataset 包裝成「一批一批」丟給模型，
    # shuffle=True 讓訓練集每個 epoch 的順序都打亂，避免模型記住資料的排列順序
    loader_kwargs = dict(
        batch_size=args.batch_size, num_workers=args.workers,
        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    # 建立模型，並搬到指定的裝置（CPU 或 GPU）上
    is_timm = args.arch in TIMM_ARCHS
    if (args.drop_path or args.layer_decay != 1.0) and not is_timm:
        print(f"Note: --drop-path / --layer-decay only apply to {list(TIMM_ARCHS)}; ignored for {args.arch}.")
    model = CoffeeBeanClassifier(num_classes=num_classes, arch=args.arch, dropout=args.dropout,
                                 drop_path=args.drop_path if is_timm else 0.0).to(device)

    # loss 函式：CrossEntropyLoss 是分類任務最常用的損失函數。
    # 類別權重：圖片越少的類別權重越高，避免模型只顧著猜「圖片多的類別」。
    class_weights = None
    if not args.no_class_weights:
        counts = np.bincount(train_dataset.targets(), minlength=num_classes).astype(float)
        weights = counts.sum() / (num_classes * np.maximum(counts, 1))
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    # optimizer：根據 loss.backward() 算出來的梯度，實際去調整模型參數
    # weight_decay 是一種讓參數不要長得太誇張的正則化手法，避免 overfitting
    if is_timm and args.layer_decay != 1.0:
        param_groups = build_param_groups(model, args.lr, args.weight_decay, args.layer_decay)
    else:
        param_groups = model.parameters()
    optimizer = optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)

    # scheduler：如果驗證 loss 連續 3 個 epoch 都沒進步，就自動把 learning rate 減半，
    # 讓模型在快收斂時用更小的步伐微調，避免一直在最佳解附近震盪。
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    # 混合精度只在 GPU 上啟用
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" and not args.no_amp else None

    best_f1, best_loss, best_epoch = -1.0, float("inf"), 0
    history = []
    history_path = out_dir / "history.csv"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_cm = run_epoch(model, train_loader, criterion, device, num_classes, optimizer, scaler)
        val_loss, val_cm = run_epoch(model, val_loader, criterion, device, num_classes, scaler=scaler)
        scheduler.step(val_loss)  # 把這次驗證 loss 回報給 scheduler，讓它決定要不要降 learning rate

        train_m, val_m = metrics_from_cm(train_cm), metrics_from_cm(val_cm)
        row = {
            "epoch": epoch,
            "lr": max(g["lr"] for g in optimizer.param_groups),  # 有 layer decay 時記錄最大的（分類頭）
            "train_loss": train_loss,
            "train_acc": train_m["accuracy"],
            "val_loss": val_loss,
            "val_acc": val_m["accuracy"],
            "val_macro_f1": val_m["macro_f1"],
        }
        history.append(row)
        with open(history_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader()
            writer.writerows(history)

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_m['accuracy']:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_m['accuracy']:.4f} val_f1={val_m['macro_f1']:.4f}"
        )

        # 以驗證集 macro-F1 挑最佳模型（分數相同時選 loss 較低者），
        # 最後留下的是「在沒看過的資料上表現最好」的版本，而不一定是最後一個 epoch。
        if (val_m["macro_f1"], -val_loss) > (best_f1, -best_loss):
            best_f1, best_loss, best_epoch = val_m["macro_f1"], val_loss, epoch
            save_checkpoint(out_dir / "best.pth", model, class_names, args.img_size, epoch=epoch)
            print("   * Best model saved.")

        # 每個 epoch 結束都覆寫一次「最後狀態」，方便需要時除錯
        save_checkpoint(out_dir / "last.pth", model, class_names, args.img_size, epoch=epoch)

        # Early stopping：驗證分數太久沒進步就停止，避免浪費時間、持續 overfitting
        if epoch - best_epoch >= args.patience:
            print(f"Early stopping: no improvement for {args.patience} epochs.")
            break

    plot_curves(history, out_dir / "training_curves.png")

    # ---------- 用「最佳權重」做最後評估：val 與 test 各一次 ----------
    # test 集到這裡才第一次使用，不參與任何挑選模型的決定，所以分數才客觀。
    best = torch.load(out_dir / "best.pth", map_location=device, weights_only=True)
    model.load_state_dict(best["model_state"])
    results = {
        "val": run_epoch(model, val_loader, criterion, device, num_classes),
        "test": run_epoch(model, test_loader, criterion, device, num_classes),
    }
    for split, (_, cm) in results.items():
        plot_confusion_matrix(cm, class_names, out_dir / f"confusion_matrix_{split}.png",
                              f"Confusion Matrix ({split}, epoch {best_epoch})")
    report_path = out_dir / "report.txt"
    write_report(report_path, class_names, results, model_line)

    # 列出 val / test 所有判錯的照片（含每張的壞豆信心度）
    error_texts = {}
    for split, dataset in (("val", val_dataset), ("test", test_dataset)):
        probs = predict_probs(model, dataset, device, args.batch_size)
        error_texts[split] = analyze_errors(out_dir, split, dataset.samples, probs, class_names)

    test_m = metrics_from_cm(results["test"][1])
    print(f"\nBest epoch: {best_epoch}  (val macro-F1={best_f1:.4f})")
    print(f"Test accuracy={test_m['accuracy']:.4f}  macro-F1={test_m['macro_f1']:.4f}")
    print("\n" + error_texts["test"])
    print(f"(val 的錯誤清單見 {out_dir / 'errors_val.txt'}；錯誤照片已複製到 {out_dir / 'errors'})")
    # 把這次的最佳權重放到固定位置，predict.py / 之後的 App 用 --method 切換時就是讀這裡
    print(f"Saved weights: {out_dir / 'best.pth'}, {out_dir / 'last.pth'}")
    if args.no_deploy:
        if args.deploy_name:
            print("Note: --no-deploy takes priority, --deploy-name is ignored.")
        print("Not deployed (--no-deploy).")
    else:
        # 指定 --deploy-name 時放到另一個資料夾，不會動到原本部署中的 models/<method>/best.pth
        folder = f"{args.method}_{args.deploy_name}" if args.deploy_name else args.method
        final_path = PROJECT_ROOT / "models" / folder / "best.pth"
        final_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_dir / "best.pth", final_path)
        print(f"Deployed model: {final_path}")
    print(f"Saved report:  {report_path}")
    # 機器可讀的最終指標，cv_compare.py 之類的腳本直接讀這個
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({split: {"loss": loss, "accuracy": float(m["accuracy"]), "macro_f1": float(m["macro_f1"]),
                           "recall": [float(x) for x in m["recall"]], "best_epoch": best_epoch}
                   for split, (loss, cm) in results.items() for m in [metrics_from_cm(cm)]}, f, indent=2)
    elapsed = time.perf_counter() - start_time
    with open(out_dir / "timing.json", "w", encoding="utf-8") as f:
        json.dump({**model_info, "total_seconds": round(elapsed, 1), "best_epoch": best_epoch, "epochs_run": epoch}, f, indent=2, ensure_ascii=False)
    print(f"Elapsed: {elapsed / 60:.1f} min  (saved to {out_dir / 'timing.json'})")


if __name__ == "__main__":
    main()
