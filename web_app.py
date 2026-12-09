#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""咖啡豆辨識網頁版（電腦用，不需要 Orin / Arduino / 序列埠）。

用電腦 webcam、手機串流或影片檔當輸入，持續找出畫面裡的豆子並追蹤，每顆豆子累積
--samples 次辨識後就定案並計入統計（同一顆不會重複計算）。操作畫面在瀏覽器：

    python web_app.py                              # 手機串流（同 webcam.py 的預設網址）
    python web_app.py --source 0                   # 電腦 webcam
    python web_app.py --source "2026-10-21 21-10-19.mp4"   # 影片檔（播完會重頭播）
    python web_app.py --lan                        # 讓同網路的手機 / 筆電也能連
    python web_app.py --method sun --variant r18_dyn       # 起始用日曬的 ResNet18＋動態增強模型

每種處理法可以挑不同的模型（原始 / r18 / r18_dyn / convnext / convnext_dyn，找得到的才會出現），
畫面左上角會標出目前用的是哪個模型；各模型的統計分開累計，網頁上的「統整」按鈕可以一起比較。

網頁畫面與 bean_classifier.py（Orin 版）共用 web_ui.py。
"""

import argparse
import json
import os
import threading
import time
import webbrowser

import cv2
from PIL import Image

from beans import Tracker, crop_square, find_beans
from dataset import PROJECT_ROOT
from predict import CROP_SIZE, METHODS, VARIANT_LABELS, VARIANT_SHORT, VARIANT_TAGS, Predictor, list_variants
from web_ui import Stats, start_web_ui

ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
METHOD_KEYS = {"1": 0, "2": 1, "3": 2}  # 與網頁介面約定的按鍵：1 水洗 / 2 日曬 / 3 蜜處理
BENCHMARK_FILE = PROJECT_ROOT / "docs" / "model_eval.json"  # 離線測試成績（統整視窗顯示用），沒有這個檔案就不顯示


def load_benchmark():
    """讀離線測試成績；檔案不存在或壞掉就回傳 ([], {})，不影響主程式。"""
    try:
        with open(BENCHMARK_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data.get("results", []), {"latency_ms": data.get("latency_ms"), "gpu": data.get("gpu")}
    except (OSError, ValueError):
        return [], {}


def rate(part, total):
    return part / total if total else 0.0


class BeanApp:
    """相機讀取、豆子偵測 / 追蹤 / 辨識、畫面標註；提供 web_ui 需要的介面。"""

    def __init__(self, args):
        self.args = args
        self.variants = {m: list_variants(m) for m in METHODS}  # {處理法: [(模型代號, 權重路徑), ...]}
        self.stats_by_key = {}  # {(處理法, 模型代號): Stats}，每個模型各自計數
        self._stats_lock = threading.Lock()
        self.started = time.time()
        self.benchmark, self.benchmark_info = load_benchmark()
        self.threshold = args.bad_threshold
        self.method = args.method
        self.variant = args.variant if self._has_variant(args.method, args.variant) else "default"
        if self.variant != args.variant:
            print("找不到 {} 的模型 {}，改用 {}".format(args.method, args.variant, self.variant))
        self.loading = False
        self.paused = False
        self.mode = "standalone"
        self.hint = "框上的 #編號 是追蹤編號、百分比是壞豆機率；每顆累積 {} 次辨識後定案並計入統計。左上角標的是目前使用的模型。".format(args.samples)

        self._predictors = {}
        self._get_predictor(self.method, self.variant)

        source = args.source
        self._is_file = os.path.isfile(source)
        if self._is_file:
            self._cap = cv2.VideoCapture(source)
        elif source.isdigit():
            self._cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        else:
            self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            raise SystemExit("無法開啟相機 / 影片：{}（用 --source 指定，例如 0 或影片路徑）".format(source))

        self._lock = threading.Lock()
        self._frame = None      # 最新的原始畫面
        self._frozen = None     # 暫停時凍結的已標註畫面
        self._results = []      # 最近一次辨識的 [(box, p_bad, track_id, final_result)]
        self._results_key = (self.method, self.variant)  # 產生 _results 的模型；畫面左上角標的就是它
        self._tracker = Tracker(max_missed=args.max_missed)
        self._proc = threading.Lock()   # 一輪偵測 / 辨識；切換模型、重置追蹤器時要等它做完
        self._busy = threading.Lock()
        self._running = True
        threading.Thread(target=self._read_loop, daemon=True).start()
        threading.Thread(target=self._detect_loop, daemon=True).start()

    # ---- 模型與統計 ----
    def _has_variant(self, method, variant):
        return any(key == variant for key, _ in self.variants[method])

    def _stats_for(self, method, variant):
        with self._stats_lock:
            return self.stats_by_key.setdefault((method, variant), Stats())

    @property
    def stats(self):
        """目前模型的統計（網頁畫面顯示、重置的對象）。"""
        return self._stats_for(self.method, self.variant)

    def _get_predictor(self, method, variant):
        key = (method, variant)
        if key not in self._predictors:
            paths = dict(self.variants[method])
            if variant not in paths:
                raise FileNotFoundError("{} 沒有模型 {}".format(method, variant))
            predictor = Predictor(method, model_path=paths[variant])
            # 先跑一次暖機，第一次推論要初始化 CUDA，不先做的話會把「平均推論時間」拉高
            predictor.predict([Image.new("RGB", (CROP_SIZE, CROP_SIZE), "gray")], crop=False)
            self._predictors[key] = predictor
        return self._predictors[key]

    # ---- 背景執行緒 ----
    def _read_loop(self):
        fps = self._cap.get(cv2.CAP_PROP_FPS) if self._is_file else 0
        delay = 1.0 / fps if fps and fps > 1 else 1.0 / 30
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                if self._is_file:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # 影片播完就重頭播
                else:
                    time.sleep(0.05)
                continue
            if self.args.rotate:
                frame = cv2.rotate(frame, ROTATIONS[self.args.rotate])
            with self._lock:
                self._frame = frame
            if self._is_file:
                time.sleep(delay)

    def _detect_loop(self):
        samples = self.args.samples
        while self._running:
            started = time.time()
            if self.paused or self.loading:
                time.sleep(0.05)
                continue
            with self._lock:
                frame = None if self._frame is None else self._frame.copy()
            if frame is None:
                time.sleep(0.05)
                continue
            self._proc.acquire()  # 與 select_model() / reset() 互斥，切換或重置時不會有一輪辨識把舊豆子又記進統計
            try:
                method, variant = self.method, self.variant  # 這一輪用的模型；結果記到它自己的統計
                stats = self._stats_for(method, variant)
                pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                boxes = find_beans(frame)
                tracks = self._tracker.update(boxes)
                # 只對還沒累積夠次數的豆子跑模型；累積夠了就沿用平均值，不重複辨識
                todo = [(t, b) for t, b in zip(tracks, boxes) if t.result is None]
                if todo:
                    crops = [crop_square(pil, box, CROP_SIZE) for _, box in todo]
                    t0 = time.perf_counter()
                    outputs = self._get_predictor(method, variant).predict(crops, crop=False)
                    stats.add_latency((time.perf_counter() - t0) * 1000.0 / len(crops), len(crops))
                    for (t, _), crop, (_, _, p_bad) in zip(todo, crops, outputs):
                        t.probs.append(p_bad)
                        t.crop = crop
                        if len(t.probs) >= samples:
                            t.result = "BAD" if t.p_bad >= self.threshold else "GOOD"
                            t.p_bad_result = t.p_bad
                            stats.add(t.id, t.result, t.p_bad, crop, model=variant)
                self._results = [(t.box, t.p_bad, t.id, t.result) for t in tracks]
                self._results_key = (method, variant)
            except Exception as error:  # 單次失敗不要讓整個辨識停掉
                print("辨識發生錯誤：{}".format(error))
            finally:
                self._proc.release()
            time.sleep(max(0.0, self.args.interval - (time.time() - started)))

    # ---- web_ui 需要的介面 ----
    @staticmethod
    def _banner(frame, text):
        """在畫面左上角標出使用的模型（cv2 畫不出中文，所以用英文代號）。字體大小隨畫面寬度調整。"""
        scale = max(0.6, frame.shape[1] / 1280.0) * 0.9
        thickness = max(1, int(round(scale * 2)))
        (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        pad = int(8 * scale + 4)
        cv2.rectangle(frame, (0, 0), (text_w + 2 * pad, text_h + baseline + 2 * pad), (30, 30, 30), -1)
        cv2.putText(frame, text, (pad, pad + text_h), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    def _annotate(self, frame):
        for box, p_bad, track_id, result in self._results:
            is_bad = (result == "BAD") if result else (p_bad >= self.threshold)
            color = (0, 0, 255) if is_bad else (0, 200, 0)
            x1, y1, x2, y2 = (int(v) for v in box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if result else 1)
            cv2.putText(frame, "#{} {:.0%}".format(track_id, p_bad), (x1, max(y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        method, variant = self._results_key
        self._banner(frame, "{} | {}".format(method, VARIANT_TAGS.get(variant, variant)))
        return frame

    def frame(self):
        if self.paused and self._frozen is not None:
            return self._frozen.copy()
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
        return None if frame is None else self._annotate(frame)

    def state_info(self):
        with self._stats_lock:
            items = list(self.stats_by_key.items())
        return {"method": self.method, "variant": self.variant, "model_label": VARIANT_LABELS.get(self.variant, self.variant),
                "variants": {m: [{"key": k, "label": VARIANT_LABELS.get(k, k), "short": VARIANT_SHORT.get(k, k)} for k, _ in vs]
                             for m, vs in self.variants.items()},
                "loading": self.loading, "paused": self.paused,
                "threshold": self.threshold, "camera_ok": self._frame is not None,
                "arduino_ok": None, "mode": self.mode, "hint": self.hint, "has_summary": True,
                "counts": {m: sum(s.total() for (mm, _), s in items if mm == m) for m in METHODS}}

    def summary(self):
        """網頁「統整」視窗的資料：各處理法 × 模型的累計、依處理法 / 依模型合計、離線測試成績。"""
        with self._stats_lock:
            items = list(self.stats_by_key.items())
        current = (self.method, self.variant)
        method_order = {m: i for i, m in enumerate(METHODS)}
        variant_order = {k: i for i, k in enumerate(VARIANT_LABELS)}
        rows = []
        for (method, variant), stats in items:
            snap = stats.snapshot()
            if snap["total"] == 0 and (method, variant) != current:
                continue
            rows.append({"method": method, "variant": variant, "label": VARIANT_LABELS.get(variant, variant),
                         "total": snap["total"], "good": snap["good"], "bad": snap["bad"], "bad_rate": snap["bad_rate"],
                         "avg_p_bad": snap["avg_p_bad"], "avg_ms": snap["avg_ms"], "current": (method, variant) == current,
                         "p_sum": snap["p_sum"], "p_n": snap["p_n"], "lat_sum": snap["lat_sum"], "lat_n": snap["lat_n"]})
        rows.sort(key=lambda r: (method_order.get(r["method"], 99), variant_order.get(r["variant"], 99), r["variant"]))

        def combine(group):
            total = sum(r["total"] for r in group)
            good = sum(r["good"] for r in group)
            p_n = sum(r["p_n"] for r in group)
            lat_n = sum(r["lat_n"] for r in group)
            return {"total": total, "good": good, "bad": total - good, "bad_rate": rate(total - good, total),
                    "avg_p_bad": sum(r["p_sum"] for r in group) / p_n if p_n else None,
                    "avg_ms": sum(r["lat_sum"] for r in group) / lat_n if lat_n else None}

        by_method = [dict(method=m, **combine([r for r in rows if r["method"] == m])) for m in METHODS
                     if any(r["method"] == m for r in rows)]
        variants_used = sorted({r["variant"] for r in rows}, key=lambda k: (variant_order.get(k, 99), k))
        by_variant = [dict(variant=v, label=VARIANT_LABELS.get(v, v), **combine([r for r in rows if r["variant"] == v]))
                      for v in variants_used]
        benchmark = [dict(r, label=VARIANT_LABELS.get(r["variant"], r["variant"]), current=(r["method"], r["variant"]) == current)
                     for r in self.benchmark]
        for r in rows:  # 內部用的加總不用送給網頁
            for key in ("p_sum", "p_n", "lat_sum", "lat_n"):
                r.pop(key)
        return {"available": True, "uptime_s": time.time() - self.started, "totals": combine_totals(by_method),
                "current": {"method": self.method, "variant": self.variant, "label": VARIANT_LABELS.get(self.variant, self.variant)},
                "rows": rows, "by_method": by_method, "by_variant": by_variant, "benchmark": benchmark,
                "latency_ms": self.benchmark_info.get("latency_ms"), "gpu": self.benchmark_info.get("gpu")}

    def set_threshold(self, value):
        self.threshold = min(max(value, 0.0), 1.0)

    def _reset_tracking(self):
        """重建追蹤器：編號從 1 重新開始，畫面上的豆子會被當成新豆子重新辨識。"""
        with self._proc:
            self._tracker = Tracker(max_missed=self.args.max_missed)
            self._results = []

    def reset(self):
        """網頁的「重置計數」：目前模型的統計歸零，編號也從 1 開始。"""
        self.stats.reset()
        self._reset_tracking()

    def select_model(self, method, variant=None):
        """切換處理法 / 模型。variant 省略就沿用目前的模型代號（目前處理法沒有它就用 default）。回傳是否真的切換了。"""
        if method not in METHODS:
            return False
        if variant is None:
            variant = self.variant
        if not self._has_variant(method, variant):
            variant = "default"
        if (method, variant) == (self.method, self.variant) or not self._busy.acquire(blocking=False):
            return False
        self.loading = True
        try:
            self._get_predictor(method, variant)  # 載入模型要幾秒，不要卡住辨識以外的東西
            with self._proc:
                self.method, self.variant = method, variant
                self._tracker = Tracker(max_missed=self.args.max_missed)  # 換模型後豆子重新辨識
                self._results = []
                self._results_key = (method, variant)
            print("模型：{} / {}".format(method, variant))
            return True
        except FileNotFoundError as error:
            print(error)
            return False
        finally:
            self.loading = False
            self._busy.release()

    def handle_key(self, key):
        if key == " ":
            if self.paused:
                self.paused, self._frozen = False, None
            else:
                self._frozen = self.frame()
                self.paused = True
        elif key == "s":
            frame = self.frame()
            if frame is not None:
                path = "capture_{}_{}_{}.png".format(int(time.time()), self.method, self.variant)  # 檔名也帶上模型
                cv2.imwrite(path, frame)
                print("saved", path)
        elif key in METHOD_KEYS:
            self.select_model(METHODS[METHOD_KEYS[key]])

    def close(self):
        self._running = False
        self._cap.release()


def combine_totals(by_method):
    total = sum(r["total"] for r in by_method)
    good = sum(r["good"] for r in by_method)
    p_weight = [(r["avg_p_bad"], r["total"]) for r in by_method if r["avg_p_bad"] is not None]
    return {"total": total, "good": good, "bad": total - good, "bad_rate": rate(total - good, total),
            "avg_p_bad": sum(p * n for p, n in p_weight) / sum(n for _, n in p_weight) if p_weight else None}


def main():
    parser = argparse.ArgumentParser(description="咖啡豆辨識網頁版（不需要 Orin / Arduino）")
    parser.add_argument("--method", choices=METHODS, default="water", help="起始處理法")
    parser.add_argument("--variant", default="default",
                        help="起始模型：default（原始，部署中）/ r18 / r18_dyn / convnext / convnext_dyn；網頁上可以隨時切換")
    parser.add_argument("--source", default="http://192.168.1.146:8080/video",
                        help="電腦 webcam 編號（0, 1, ...）、手機串流網址，或影片檔路徑")
    parser.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0, help="畫面順時針旋轉幾度")
    parser.add_argument("--bad-threshold", type=float, default=0.5, help="壞豆機率 >= 此值判 BAD（網頁上可即時調整）")
    parser.add_argument("--interval", type=float, default=0.3, help="每次辨識的間隔秒數")
    parser.add_argument("--samples", type=int, default=5, help="每顆豆子累積幾次辨識後定案")
    parser.add_argument("--max-missed", type=int, default=8, help="豆子連續幾次沒偵測到就丟掉它的編號")
    parser.add_argument("--port", type=int, default=8000, help="網頁埠號")
    parser.add_argument("--lan", action="store_true", help="允許同網路的其他裝置連線（預設只有本機）")
    parser.add_argument("--no-browser", action="store_true", help="不要自動開啟瀏覽器")
    args = parser.parse_args()

    app = BeanApp(args)
    server = start_web_ui(app, args.port, "0.0.0.0" if args.lan else "127.0.0.1")
    if server is None:
        raise SystemExit("網頁介面啟動失敗，請換一個 --port")
    if not args.no_browser:
        webbrowser.open("http://localhost:{}".format(args.port))
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()
