"""同一種處理法的多個模型：代號、顯示名稱，以及掃描 models/ 找得到的權重。

電腦版（web_app.py / predict.py）與 Orin 版（bean_classifier.py）共用；不依賴 torch。相容 Python 3.6。
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BENCHMARK_FILE = ROOT / "docs" / "model_eval.json"  # 離線測試成績（網頁統整視窗顯示用），沒有這個檔案就不顯示

# 預設的模型放在 models/<method>/best.pth（key = "default"），其他的放在 models/<method>_<name>/best.pth（key = <name>）。
VARIANT_LABELS = {"default": "原始（部署中）", "r18": "ResNet18", "r18_dyn": "ResNet18＋動態增強",
                  "convnext": "ConvNeXt-Tiny", "convnext_dyn": "ConvNeXt-Tiny＋動態增強",
                  "convnext_light": "ConvNeXt-Tiny＋輕量增強",
                  "convnextv2": "ConvNeXtV2-Base", "convnextv2_dyn": "ConvNeXtV2-Base＋動態增強",
                  "convnext_nobg": "ConvNeXt-Tiny（去背）", "convnext_dyn_nobg": "ConvNeXt-Tiny＋動態增強（去背）",
                  "convnext_light_nobg": "ConvNeXt-Tiny＋輕量增強（去背）"}
VARIANT_SHORT = {"default": "原始", "r18": "R18", "r18_dyn": "R18+動態", "convnext": "CNX", "convnext_dyn": "CNX+動態",
                 "convnext_light": "CNX+輕量", "convnextv2": "CNXv2-B", "convnextv2_dyn": "CNXv2-B+動態",
                 "convnext_nobg": "CNX去背", "convnext_dyn_nobg": "CNX+動態去背", "convnext_light_nobg": "CNX+輕量去背"}
VARIANT_TAGS = {"default": "original", "r18": "r18", "r18_dyn": "r18+dyn", "convnext": "convnext", "convnext_dyn": "convnext+dyn",
                "convnext_light": "convnext+light", "convnextv2": "cnxv2-base", "convnextv2_dyn": "cnxv2-base+dyn",
                "convnext_nobg": "convnext+nobg", "convnext_dyn_nobg": "convnext+dyn+nobg",
                "convnext_light_nobg": "convnext+light+nobg"}  # 標在畫面上用（cv2 畫不出中文）

# 使用者介面（網頁、命令列 --variant）只列這 6 個 ConvNeXt-Tiny：原圖訓練 3 個 + 去背資料訓練 3 個。
# 其他模型的權重仍留在 models/，只是不出現在選單；要再列出來就把代號加進這裡。
UI_VARIANTS = ("convnext", "convnext_dyn", "convnext_light", "convnext_nobg", "convnext_dyn_nobg", "convnext_light_nobg")


def list_variants(method):
    """回傳這個處理法現有的模型 [(key, 權重路徑), ...]，依 VARIANT_LABELS 的順序排列，其餘的接在後面。"""
    found = []
    default = ROOT / "models" / method / "best.pth"
    if default.exists():
        found.append(("default", default))
    for path in sorted((ROOT / "models").glob("{}_*/best.pth".format(method))):
        found.append((path.parent.name[len(method) + 1:], path))
    found = [item for item in found if item[0] in UI_VARIANTS]
    order = list(VARIANT_LABELS)
    return sorted(found, key=lambda item: (order.index(item[0]) if item[0] in order else len(order), item[0]))


def load_benchmark():
    """讀離線測試成績，回傳 (結果列表, {"latency_ms":..., "gpu":...})；檔案不存在或壞掉就回傳 ([], {})，不影響主程式。"""
    try:
        with open(str(BENCHMARK_FILE), encoding="utf-8") as f:
            data = json.load(f)
        return data.get("results", []), {"latency_ms": data.get("latency_ms"), "gpu": data.get("gpu")}
    except (OSError, ValueError):
        return [], {}
