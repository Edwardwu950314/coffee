"""
用 K-fold 交叉驗證比較多個模型（預設：ConvNeXt-Tiny vs ConvNeXtV2-Base）。

為什麼要這樣做：單一的 val / test 切分只有一兩百張，準確率有 ±3% 左右的誤差，
兩個模型差 1~2% 可能只是剛好抽到比較好分的圖。這裡把 train+val+test 全部合起來，
分層切成 K 份，每份輪流當一次「測試集」，看 K 次的平均與標準差；
同一份切分給所有模型用（paired），所以可以逐 fold 比較「誰贏幾次、平均差多少」。

每個 fold：
  test = 該 fold（只在最後評分，從不參與挑模型）
  val  = 剩下的資料再抽 10%（早停、挑最佳 epoch 用）
  train= 其餘
實際訓練呼叫 train.py（--no-deploy，不會動到 models/），結果存在 runs/cv/<method>_<時間>/。

用法：
  python cv_compare.py --method water
  python cv_compare.py --method water --folds 5 --epochs 30
  python cv_compare.py --method water --models tiny base --folds 3     # 先小跑確認流程
"""
import argparse
import json
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from dataset import PROJECT_ROOT

# 模型代號 -> 傳給 train.py 的參數（Base 用建議的微調設定；Tiny 維持專案原本的設定）
MODELS = {
    "tiny": ["--arch", "convnext_tiny"],
    "base": ["--arch", "convnextv2_base", "--lr", "1e-4", "--layer-decay", "0.75",
             "--drop-path", "0.2", "--weight-decay", "0.05"],
}


def make_folds(samples, k, seed):
    """每個類別各自打亂後輪流分到 k 份，確保每份的好/壞比例都跟整體一樣。回傳 k 個 index 清單。"""
    rng = random.Random(seed)
    by_class = {}
    for i, (_, label) in enumerate(samples):
        by_class.setdefault(label, []).append(i)
    folds = [[] for _ in range(k)]
    for label in sorted(by_class):
        idx = by_class[label]
        rng.shuffle(idx)
        for n, i in enumerate(idx):
            folds[n % k].append(i)
    return folds


def write_fold_split(path, base, samples, folds, fold, val_ratio, seed):
    """產生第 fold 份的切分檔（格式與 prepare_dataset.py 輸出相同，路徑維持相對專案根目錄）。"""
    test_idx = set(folds[fold])
    rest = [i for i in range(len(samples)) if i not in test_idx]
    rng = random.Random(seed + fold)
    val_idx = set()
    for label in {samples[i][1] for i in rest}:  # val 也分層抽
        group = [i for i in rest if samples[i][1] == label]
        rng.shuffle(group)
        val_idx.update(group[:round(len(group) * val_ratio)])
    pick = lambda ids: [list(samples[i]) for i in sorted(ids)]
    data = {**base, "splits": {
        "train": pick(i for i in rest if i not in val_idx),
        "val": pick(val_idx),
        "test": pick(test_idx),
    }}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def summarize(results):
    """results[model] = [每 fold 的 test 指標 dict]。印出平均±標準差，以及與第一個模型逐 fold 的配對比較。"""
    names = list(results)
    print("\n" + "=" * 70)
    print(f"{'model':<8}{'accuracy':>20}{'macro-F1':>20}{'bad recall':>20}")
    for name in names:
        acc = np.array([r["accuracy"] for r in results[name]])
        f1 = np.array([r["macro_f1"] for r in results[name]])
        bad = np.array([r["recall"][0] for r in results[name]])  # class_names 排序後 bad=0
        fmt = lambda a: f"{a.mean() * 100:.2f}% ± {a.std(ddof=1) * 100:.2f}"
        print(f"{name:<8}{fmt(acc):>20}{fmt(f1):>20}{fmt(bad):>20}")
    ref = names[0]
    for name in names[1:]:
        diff = np.array([b["accuracy"] - a["accuracy"] for a, b in zip(results[ref], results[name])])
        se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
        wins = int((diff > 0).sum())
        print(f"\n{name} - {ref}（accuracy，逐 fold 配對）：{[f'{d * 100:+.2f}' for d in diff]}")
        print(f"  平均差 {diff.mean() * 100:+.2f}%，標準誤 {se * 100:.2f}%，{name} 贏 {wins}/{len(diff)} 個 fold")
        if len(diff) > 1:
            verdict = "差距明顯大過波動，可以說有差" if abs(diff.mean()) > 2 * se else "差距沒有明顯大過波動，不能說誰比較好"
            print(f"  → {verdict}（粗略標準：|平均差| > 2 × 標準誤）")


def main():
    parser = argparse.ArgumentParser(description="K-fold cross-validation comparison of models.")
    parser.add_argument("--method", default="water")
    parser.add_argument("--models", nargs="+", default=["tiny", "base"], choices=list(MODELS),
                        help="第一個當基準；比較時是 其他 - 第一個")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--val-ratio", type=float, default=0.1, help="每個 fold 從非測試資料抽多少當 val（早停用）")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dynamic-aug", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    split_file = PROJECT_ROOT / "splits" / f"{args.method}.json"
    base = json.loads(split_file.read_text(encoding="utf-8"))
    samples = [tuple(s) for part in base["splits"].values() for s in part]  # train+val+test 合併
    folds = make_folds(samples, args.folds, args.seed)
    out_root = args.out_dir or PROJECT_ROOT / "runs" / "cv" / f"{args.method}_{datetime.now():%Y%m%d-%H%M%S}"
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"{len(samples)} 張圖、{args.folds} folds（每 fold 約 {len(folds[0])} 張當測試），輸出：{out_root}")

    results = {m: [] for m in args.models}
    for fold in range(args.folds):
        split_path = out_root / f"split_fold{fold}.json"
        write_fold_split(split_path, base, samples, folds, fold, args.val_ratio, args.seed)
        for m in args.models:  # 同一 fold 內每個模型用同一份切分、同一個 seed
            run_dir = out_root / f"fold{fold}_{m}"
            metrics_path = run_dir / "metrics.json"
            if not metrics_path.exists():  # 中斷後重跑可以接續，已完成的不重訓
                cmd = [sys.executable, str(PROJECT_ROOT / "train.py"), "--method", args.method,
                       "--split", str(split_path), "--out-dir", str(run_dir), "--no-deploy",
                       "--epochs", str(args.epochs), "--patience", str(args.patience),
                       "--batch-size", str(args.batch_size), "--seed", str(args.seed), *MODELS[m]]
                if args.dynamic_aug:
                    cmd.append("--dynamic-aug")
                print(f"\n>>> fold {fold + 1}/{args.folds}  model={m}\n    {' '.join(cmd)}")
                subprocess.run(cmd, check=True)
            results[m].append(json.loads(metrics_path.read_text(encoding="utf-8"))["test"])

    (out_root / "cv_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    summarize(results)


if __name__ == "__main__":
    main()
