#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jetson Nano 咖啡豆辨識程式：收到 Arduino 的 S,編號 後拍照辨識，回傳 GOOD,編號 或 BAD,編號。

通訊格式與時間限制見 Jetson Nano 端程式需求文件。序列埠上只能送 GOOD,編號 / BAD,編號，
所以所有除錯訊息一律 print 到終端機。相容 Python 3.6（Jetson Nano 內建版本）。
"""

import gc
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np
import serial
import torch
from PIL import Image

try:
    import termios
    import tty
except ImportError:  # 沒有終端機鍵盤輸入（例如 Windows）就不啟用按鍵功能
    termios = None

from dataset import PROJECT_ROOT, build_transform
from model import load_checkpoint
from beans import Tracker, crop_square, draw_banner, find_beans
from remove_background import whiten_background
from variants import VARIANT_LABELS, VARIANT_TAGS, list_variants, load_benchmark
from web_ui import Stats, build_summary, save_session_report, start_web_ui, variants_state

# 網頁介面：Orin 螢幕開瀏覽器連 http://localhost:WEB_PORT，其他裝置連 http://<Orin 的 IP>:WEB_PORT。不需要就改成 False。
WEB_ENABLED = True
WEB_PORT = 8000

SERIAL_PORT = "/dev/ttyACM0"
BAUD_RATE = 115200

# USB 相機填編號（通常是 0）；CSI 相機請改成 GStreamer 字串並把 CAMERA_BACKEND 改成 cv2.CAP_GSTREAMER。
CAMERA_SOURCE = "http://192.168.1.146:8080/video"  # 手機 IP Webcam 串流；改回 0 就是 USB 相機
CAMERA_BACKEND = cv2.CAP_ANY

# 畫面順時針旋轉幾度（0 / 90 / 180 / 270）。不轉 = 0。豆子要在畫面上由左往右移動，新進來的豆子在畫面最左邊。
ROTATE = 0
ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
# 收到 S 時，畫面裡還找不到新豆子（還沒進入畫面）最多等多久，仍沒有就回傳 BAD。
CLAIM_WAIT_S = 0.3
# 一個新框要連續被偵測到幾次才顯示 / 才能被認領，濾掉只閃一下的雜訊。
MIN_HITS = 2
# 每顆豆子認領後，在 SAMPLE_WINDOW_S 秒內最多辨識 SAMPLES 張（含認領當下那張）再取壞豆機率平均。
# 從 D3 到擋板約 2.3 秒，窗口要小於這個時間並留餘裕。SAMPLES = 1 就是只辨識認領當下那一張。
SAMPLES = 5
SAMPLE_WINDOW_S = 1.2
SAMPLE_INTERVAL_S = 0.2
CLASSIFY_THREADS = 4  # 多顆豆子的取樣窗口會重疊，所以用多個辨識執行緒

# 在螢幕上顯示即時畫面（像 webcam.py 一樣）。Orin 固定接螢幕，所以從 SSH 啟動時預設畫面顯示在 Orin 的螢幕上（DISPLAY=:0）。
# 沒接螢幕或桌面沒登入時，開視窗失敗會自動關閉預覽，辨識照常運作；不想要預覽就改成 False。
SHOW_PREVIEW = True
if sys.platform != "win32":
    os.environ.setdefault("DISPLAY", ":0")

# 模型：水洗 water / 日曬 sun / 蜜處理 honey，模型放在 models/<method>_<模型代號>/best.pth。
METHOD = "water"
# 可選的模型見 variants.py 的 UI_VARIANTS：convnext / convnext_dyn / convnext_light，以及去背版（代號結尾 _nobg，推論前會先去背）。
# 這裡是起始模型，之後可以在網頁介面隨時切換。
VARIANT = "convnext"
# 壞豆機率 >= 這個值就判 BAD。調低 = 寧可錯殺也不漏抓壞豆。
BAD_THRESHOLD = 0.5
# 要與 prepare_dataset.py 的 --size 相同（訓練時裁出的豆子小圖大小）。
CROP_SIZE = 256

# 蒐集訓練資料用：在網頁上選「存為好豆 / 存為壞豆」後，每顆豆子辨識時會把整張相機畫面存到
#   SAVE_DIR/<處理法>_<good|bad>_<YYYYMMDD>/<YYYYMMDD>_<編號>_<毫秒時間>.jpg
# 標籤是你在網頁上選的（一次只放同一類豆子），不是模型判的；網頁選「不存」就不會存。找不到豆子的那幾次不存。
SAVE_DIR = "captures"

# 從收到 S 到送出結果超過這個秒數就印出警告。
SLOW_WARNING_S = 1.0


class LatestFrameCamera:
    """背景執行緒持續讀取相機，隨時取得最新畫面，避免讀到相機緩衝區裡的舊畫面。"""

    def __init__(self, source, backend):
        self._capture = cv2.VideoCapture(source, backend)
        if not self._capture.isOpened():
            raise RuntimeError("無法開啟相機：{}".format(source))
        self._lock = threading.Lock()
        self._frame = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            ok, frame = self._capture.read()
            if ok:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        with self._lock:
            if self._frame is None:
                return None
            return self._frame.copy()

    def close(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self._capture.release()


class ArduinoLink:
    """管理與 Arduino 的序列埠連線；讀取在主執行緒，寫入在辨識執行緒，所以寫入要上鎖。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._port = None

    def connect(self):
        while True:
            try:
                port = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
            except serial.SerialException as error:
                print("無法開啟 {}，2 秒後重試：{}".format(SERIAL_PORT, error))
                time.sleep(2)
                continue
            # 開啟序列埠會讓 Arduino Mega 自動重新開機，要等它開完再開始收資料。
            time.sleep(2)
            port.reset_input_buffer()
            with self._lock:
                self._port = port
            print("已連線 Arduino：{}".format(SERIAL_PORT))
            return port

    def disconnect(self):
        with self._lock:
            port = self._port
            self._port = None
        if port is not None:
            try:
                port.close()
            except serial.SerialException:
                pass

    @property
    def connected(self):
        return self._port is not None

    def send(self, text):
        with self._lock:
            if self._port is None:
                return False
            try:
                self._port.write(text.encode("ascii"))
                return True
            except serial.SerialException as error:
                print("送出失敗：{}".format(error))
                return False


class BeanModel:
    """訓練好的好豆 / 壞豆分類模型，前處理與訓練（predict.py）完全相同。"""

    def __init__(self, method=METHOD, variant=VARIANT):
        self.method = method
        self.variant = variant
        path = dict(list_variants(method)).get(variant)
        if path is None:
            raise FileNotFoundError("找不到模型 {} / {}（models/ 底下沒有對應的 best.pth），請先訓練：python train.py --method {}".format(method, variant, method))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Base（timm）模型的權重很大，在 GPU 上改用半精度，Jetson 才放得下
        self.half = self.device.type == "cuda" and variant.startswith("convnextv2")
        self.model, self.class_names, image_size = load_checkpoint(path, self.device, half=self.half)
        self.transform = build_transform(image_size, train=False)
        self.bad_index = self.class_names.index("bad")
        self.remove_bg = variant.endswith("_nobg")  # 去背資料訓練的模型，輸入也要先去背
        self.on_latency = None  # 每次推論完呼叫 on_latency(毫秒)，網頁統整用來算平均推論時間

    @torch.no_grad()
    def p_bad(self, image):
        """image 是已經裁成方形的單顆豆子（PIL），回傳它是壞豆的機率。"""
        started = time.perf_counter()
        if self.remove_bg:
            image = whiten_background(image)
        x = self.transform(image).unsqueeze(0).to(self.device)
        if self.half:
            x = x.half()
        result = torch.softmax(self.model(x), dim=1)[0, self.bad_index].item()  # .item() 會等 GPU 算完，時間才準
        if self.on_latency:
            self.on_latency((time.perf_counter() - started) * 1000.0)
        return result


def load_model(method=METHOD, variant=VARIANT):
    """載入某個處理法的某個 AI 模型，並先用一張影像跑一次推論暖機。"""
    model = BeanModel(method, variant)
    model.p_bad(Image.new("RGB", (CROP_SIZE, CROP_SIZE), (200, 200, 200)))  # 第一次推論特別慢（CUDA 初始化等），先跑掉
    model.on_latency = None  # 暖機那次不算進平均
    print("模型已載入：{} / {}（{}），裝置：{}".format(method, variant, model.class_names, model.device))
    return model


METHODS = ("water", "sun", "honey")  # 按鍵 1 / 2 / 3 對應水洗 / 日曬 / 蜜處理
METHOD_NAMES = {"water": "水洗", "sun": "日曬", "honey": "蜜處理"}


class Vision:
    """背景執行緒持續找出並追蹤畫面裡的豆子（左到右移動）。

    每顆豆子有一個追蹤編號；收到 S 時用 claim() 把感應器編號綁到「最靠左、還沒被認領」的那顆，
    之後這顆豆子繼續被追蹤、帶著自己的編號，所以下一個 S 進來時不會再去辨識它。
    """

    def __init__(self, camera):
        self.camera = camera
        self.tracker = Tracker()
        self._lock = threading.Lock()
        self._frame = None
        self._running = True
        self.paused = False  # 暫停時不偵測 / 追蹤（由 Controls 設定）
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            if self.paused:
                time.sleep(0.05)
                continue
            frame = self.camera.read()
            if frame is None:
                time.sleep(0.01)
                continue
            if ROTATE:
                frame = cv2.rotate(frame, ROTATIONS[ROTATE])
            boxes = find_beans(frame)
            with self._lock:
                self.tracker.update(boxes)
                self._frame = frame

    def claim(self, bean_id):
        """回傳 (追蹤物件, 當時畫面, 框)；等到 CLAIM_WAIT_S 都沒有新豆子就回傳 None。"""
        deadline = time.monotonic() + CLAIM_WAIT_S
        while True:
            with self._lock:
                fresh = [t for t in self.tracker.tracks if t.bean_id is None and t.missed == 0 and t.hits >= MIN_HITS]
                if fresh and self._frame is not None:
                    track = min(fresh, key=lambda t: t.center[0])  # 由左到右，最靠左的就是剛進來的
                    track.bean_id = bean_id
                    return track, self._frame.copy(), track.raw_box
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.02)

    def sample(self, track):
        """回傳這顆豆子目前的 (畫面, 框)；它這一刻沒被偵測到就回傳 None。"""
        with self._lock:
            if self._frame is None or track.missed != 0:
                return None
            return self._frame.copy(), track.raw_box

    def annotated(self):
        """目前畫面加上每顆豆子的框：黃 = 還沒編號，綠 = GOOD，紅 = BAD，框上寫感應器編號。"""
        with self._lock:
            if self._frame is None:
                return None
            display = self._frame.copy()
            tracks = [(t.box, t.bean_id, t.result, t.p_bad_result) for t in self.tracker.tracks
                      if t.hits >= MIN_HITS or t.bean_id is not None]  # 短暫漏偵測時框仍保留，不閃爍
        for box, bean_id, result, p_bad in tracks:
            color = (0, 255, 255) if result is None else ((0, 0, 255) if result == "BAD" else (0, 200, 0))
            cv2.rectangle(display, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), color, 3)
            label = "?" if bean_id is None else "{} {}".format(bean_id, "" if result is None else "{} {:.0%}".format(result, p_bad))
            cv2.putText(display, label, (int(box[0]), max(int(box[1]) - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        return display

    def close(self):
        self._running = False
        self._thread.join(timeout=1.0)


class Controls:
    """終端機按鍵：1 水洗 / 2 日曬 / 3 蜜處理 / 空白鍵 暫停（畫面凍結、停止偵測，收到 Arduino 的拍照通知也不辨識、不回覆）/ s 存圖 / q 離開。

    模型是共用的，切換時換掉 model 即可；辨識執行緒每顆豆子都會重新讀取目前的模型。
    網頁介面還可以在每種處理法的多個模型之間切換（select_model），各模型的統計分開累計。
    """

    def __init__(self, model, vision, link=None):
        self.model = model
        self.vision = vision
        self.link = link
        self.feed_state, self.feed_msg = "", ""  # Arduino 回報的下料狀態（見 set_feed），網頁顯示用
        self.variants = {m: list_variants(m) for m in METHODS}  # {處理法: [(模型代號, 權重路徑), ...]}
        self.stats_by_key = {}      # {(處理法, 模型代號): Stats}，每個模型各自計數
        self._stats_lock = threading.Lock()
        self._load_lock = threading.Lock()
        self.started = time.time()
        self.benchmark, self.benchmark_info = load_benchmark()  # 離線測試成績（沒有 docs/model_eval.json 就不顯示）
        self.threshold = BAD_THRESHOLD  # 可由網頁介面即時調整
        self.loading = False            # 正在載入模型（網頁介面顯示用）
        self.paused = False
        self.frozen = None
        self.frozen_tag = ""
        self.quit = threading.Event()
        self.capture_label = None       # None＝不存；"good" / "bad"＝把辨識用的畫面存成這個標籤（網頁介面切換）
        self.capture_count = 0
        self._watch(self.model)

    def stats_for(self, method, variant):
        with self._stats_lock:
            return self.stats_by_key.setdefault((method, variant), Stats())

    def _watch(self, model):
        """把這個模型的推論時間記到它自己的統計。"""
        stats = self.stats_for(model.method, model.variant)
        model.on_latency = stats.add_latency

    @property
    def stats(self):
        """目前模型的統計（網頁畫面顯示、重置的對象）。"""
        return self.stats_for(self.model.method, self.model.variant)

    def tag(self):
        """標在畫面上的目前模型，例如 water | r18+dyn。"""
        return "{} | {}".format(self.model.method, VARIANT_TAGS.get(self.model.variant, self.model.variant))

    # ---- 網頁介面使用的介面 ----
    def handle_key(self, key):
        self.handle(key)

    def request_refeed(self):
        """重新下料：送 R 給 Arduino（終端機按 r 與網頁按鈕共用）。是否有效由 Arduino 判斷。回傳是否送出。"""
        if self.link and self.link.send("R\n"):
            print("已送出 R，等待 Arduino 回覆")
            return True
        print("R 未送出：Arduino 沒有連線")
        return False

    def set_feed(self, state, msg):
        """記下 Arduino 回報的下料狀態，網頁介面顯示用。state：ok / probing / stopped / resuming。"""
        self.feed_state, self.feed_msg = state, msg

    def set_capture_label(self, label):
        if label not in (None, "good", "bad"):
            return False
        self.capture_label = label
        print("存圖標籤：{}".format(label or "不存"))
        return True

    def set_threshold(self, value):
        self.threshold = min(max(value, 0.0), 1.0)
        print("壞豆門檻：{:.2f}".format(self.threshold))

    def state_info(self):
        with self._stats_lock:
            items = list(self.stats_by_key.items())
        return {
            "method": self.model.method,
            "variant": self.model.variant,
            "model_label": VARIANT_LABELS.get(self.model.variant, self.model.variant),
            "variants": variants_state(self.variants),
            "has_summary": True,
            "capture_label": self.capture_label or "",
            "capture_count": self.capture_count,
            "capture_root": SAVE_DIR,
            "loading": self.loading,
            "paused": self.paused,
            "threshold": self.threshold,
            "camera_ok": self.vision.annotated() is not None,
            "arduino_ok": bool(self.link and self.link.connected),
            "feed": {"state": self.feed_state, "msg": self.feed_msg},
            "counts": {m: sum(s.total() for (mm, _), s in items if mm == m) for m in METHODS},
        }

    def summary(self):
        """網頁「統整」視窗的資料。"""
        with self._stats_lock:
            items = list(self.stats_by_key.items())
        return build_summary(items, (self.model.method, self.model.variant), self.started, METHODS, self.benchmark, self.benchmark_info)

    def select_model(self, method, variant=None):
        """切換處理法 / 模型。variant 省略就沿用目前的模型代號（目前處理法沒有它就用選單第一個）。回傳是否真的切換了。"""
        if method not in METHODS:
            return False
        if variant is None:
            variant = self.model.variant
        if not any(key == variant for key, _ in self.variants[method]):
            variant = self.variants[method][0][0] if self.variants[method] else "default"
        if (method, variant) == (self.model.method, self.model.variant) or not self._load_lock.acquire(False):
            return False
        self.loading = True
        try:
            new = load_model(method, variant)
            self._watch(new)
            old, self.model = self.model, new
            print("處理法：{}　模型：{}".format(METHOD_NAMES[method], VARIANT_LABELS.get(variant, variant)))
            del old  # 釋放舊模型的記憶體（Jetson 的記憶體有限）；正在辨識中的那幾顆會先用完它
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return True
        except FileNotFoundError as error:
            print(error)
            return False
        except RuntimeError as error:  # 多半是 GPU 記憶體不足：保留原本的模型繼續跑，不要讓切換的執行緒直接掛掉
            print("切換到 {} / {} 失敗（記憶體不足？），繼續使用原本的模型：{}".format(method, variant, str(error).splitlines()[0]))
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False
        finally:
            self.loading = False
            self._load_lock.release()

    def frame(self):
        """預覽與存圖用的畫面（含框）；暫停時一直是凍結的那一張。"""
        if self.paused and self.frozen is not None:
            frame, tag = self.frozen.copy(), self.frozen_tag
        else:
            frame, tag = self.vision.annotated(), self.tag()
        if frame is not None:
            draw_banner(frame, tag + ("  [paused]" if self.paused else ""))  # 左上角標出使用的模型
        return frame

    def handle(self, key):
        if key == "q":
            self.quit.set()
        elif key == " ":
            self.paused = not self.paused
            self.frozen = self.vision.annotated() if self.paused else None
            self.frozen_tag = self.tag()
            self.vision.paused = self.paused
            print("暫停（停止偵測與辨識，Arduino 的拍照通知會被忽略）" if self.paused else "繼續")
        elif key == "s":
            frame = self.frame()
            if frame is None:
                print("沒有相機畫面，無法存圖")
            else:
                path = "capture_{}_{}_{}.png".format(int(time.time()), self.model.method, self.model.variant)  # 檔名帶上模型
                cv2.imwrite(path, frame)
                print("saved", path)
        elif key in ("1", "2", "3"):
            self.select_model(METHODS[int(key) - 1])
        elif key in ("r", "R"):
            self.request_refeed()

    def run(self):
        """在背景執行緒讀鍵盤（不用按 Enter）；stdin 不是終端機時什麼都不做。"""
        if termios is None or not sys.stdin.isatty():
            return
        print("按鍵：1 水洗 / 2 日曬 / 3 蜜處理 / 空白鍵 暫停 / s 存圖 / r 重新下料 / q 離開")
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while not self.quit.is_set():
                self.handle(sys.stdin.read(1))
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def classify_bean(model, image, threshold=BAD_THRESHOLD):
    """回傳 ("GOOD" 或 "BAD", 壞豆機率)。"""
    p_bad = model.p_bad(image)
    return ("BAD" if p_bad >= threshold else "GOOD"), p_bad


def parse_request(line):
    """解析 "S,12" 這種拍照通知，成功回傳編號，不是拍照通知就回傳 None。"""
    if not line.startswith("S,"):
        return None
    try:
        bean_id = int(line[2:])
    except ValueError:
        return None
    if 0 <= bean_id <= 65535:
        return bean_id
    return None


def sample_more(controls, model, track, first_p_bad, received_at):
    """在取樣窗口內對同一顆豆子多辨識幾張，回傳所有張數的壞豆機率平均。"""
    probs = [first_p_bad]
    deadline = received_at + SAMPLE_WINDOW_S
    while len(probs) < SAMPLES and time.monotonic() + SAMPLE_INTERVAL_S < deadline:
        time.sleep(SAMPLE_INTERVAL_S)
        sample = controls.vision.sample(track)
        if sample is None:
            continue
        frame, box = sample
        image = crop_square(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), box, CROP_SIZE)
        probs.append(model.p_bad(image))
    return sum(probs) / len(probs)


def classify_worker(controls, jobs, link):
    while True:
        bean_id, received_at, track, image, frame = jobs.get()
        model = controls.model  # 這顆用哪個模型辨識，就記到那個處理法的統計
        p_bad = None
        note = ""

        if image is None:
            print("豆子 {}：畫面裡找不到新的豆子，回傳 BAD".format(bean_id))
            result = "BAD"
            note = "not_found"
        else:
            try:
                result, p_bad = classify_bean(model, image, controls.threshold)
                if track is not None and SAMPLES > 1:
                    p_bad = sample_more(controls, model, track, p_bad, received_at)
                    result = "BAD" if p_bad >= controls.threshold else "GOOD"
            except Exception as error:
                print("豆子 {}：辨識發生錯誤（{}），回傳 BAD".format(bean_id, error))
                result = "BAD"
                note = "error"

        if result not in ("GOOD", "BAD"):
            print("豆子 {}：辨識結果 {!r} 不是 GOOD/BAD，回傳 BAD".format(bean_id, result))
            result = "BAD"

        if track is not None:
            track.p_bad_result = p_bad
            track.result = result  # 豆子帶著結果繼續被追蹤，之後不會再被辨識

        sent = link.send("{},{}\n".format(result, bean_id))
        elapsed = time.monotonic() - received_at
        slow = "（太慢！）" if elapsed > SLOW_WARNING_S else ""
        status = "" if sent else "（未送出）"
        shown = "" if p_bad is None else "（壞豆機率 {:.0%}）".format(p_bad)
        print("豆子 {} -> {}{}，耗時 {:.0f} ms{}{}".format(bean_id, result, shown, elapsed * 1000, slow, status))
        controls.stats_for(model.method, model.variant).add(bean_id, result, p_bad, image, elapsed * 1000, note, model=model.variant)

        label = controls.capture_label
        if label and frame is not None and image is not None:
            try:
                now = time.time()
                date = time.strftime("%Y%m%d", time.localtime(now))
                folder = os.path.join(SAVE_DIR, "{}_{}_{}".format(model.method, label, date))
                os.makedirs(folder, exist_ok=True)
                # 檔名帶日期（prepare_dataset.py 靠它分組），不放模型判的結果（不能當標籤）
                if cv2.imwrite(os.path.join(folder, "{}_{:05d}_{}.jpg".format(date, bean_id, int(now * 1000))), frame):
                    controls.capture_count += 1
            except Exception as error:  # 存圖失敗不能影響分選
                print("存圖失敗：{}".format(error))


def show_preview(controls):
    """顯示相機畫面並處理視窗上的按鍵（與終端機按鍵相同）。"""
    global SHOW_PREVIEW
    frame = controls.frame()
    try:
        if frame is not None:
            cv2.imshow("Coffee Bean Classifier", frame)
        key = cv2.waitKey(15) & 0xFF
    except cv2.error as error:
        print("無法開啟預覽視窗，改為不顯示畫面：{}".format(error))
        SHOW_PREVIEW = False
        return
    if key != 255:
        controls.handle(chr(key))


def main():
    model = load_model()
    camera = LatestFrameCamera(CAMERA_SOURCE, CAMERA_BACKEND)
    vision = Vision(camera)
    link = ArduinoLink()
    controls = Controls(model, vision, link)
    jobs = queue.Queue()
    if WEB_ENABLED:
        start_web_ui(controls, WEB_PORT)

    for _ in range(CLASSIFY_THREADS):
        threading.Thread(target=classify_worker, args=(controls, jobs, link), daemon=True).start()
    threading.Thread(target=controls.run, daemon=True).start()

    def capture(bean_id, received_at):
        # 在主執行緒立刻認領，順序才會和 S 的順序一致；辨識（慢）才交給另一個執行緒
        claimed = vision.claim(bean_id)
        if claimed is None:
            jobs.put((bean_id, received_at, None, None, None))
            return
        track, frame, box = claimed
        image = crop_square(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), box, CROP_SIZE)
        jobs.put((bean_id, received_at, track, image, frame))

    port = link.connect()
    buffer = b""
    try:
        while not controls.quit.is_set():
            if SHOW_PREVIEW:
                show_preview(controls)
            try:
                # 有預覽時不能卡在等序列埠，否則畫面會一格一格的
                chunk = port.read(port.in_waiting) if SHOW_PREVIEW else port.read(port.in_waiting or 1)
            except serial.SerialException as error:
                print("Arduino 斷線（{}），重新連線中…".format(error))
                link.disconnect()
                port = link.connect()
                buffer = b""
                continue

            if not chunk:
                continue
            buffer += chunk

            while b"\n" in buffer:
                raw, buffer = buffer.split(b"\n", 1)
                line = raw.decode("ascii", errors="ignore").strip()
                bean_id = parse_request(line)

                if bean_id is not None:
                    if controls.paused:
                        print("暫停中，忽略拍照通知 S,{}（沒有辨識、也沒有回覆 Arduino）".format(bean_id))
                    else:
                        capture(bean_id, time.monotonic())
                elif line == "ERR,NO_BEAN_AT_D2":
                    print("【下料暫停】D2 沒看到豆子，自動試推中")
                    controls.set_feed("probing", "下料暫停：D2 沒看到豆子，自動試推中")
                elif line == "ERR,FEED_STOPPED":
                    print("【推板已停止】請檢查履帶、料斗、推板，排除後按 r 重新下料")
                    controls.set_feed("stopped", "推板已停止：請檢查履帶、料斗、推板，排除後按「重新下料」")
                elif line == "DBG,RESUME_OK":
                    print("【下料】已接受 R，推板再推一趟")
                    controls.set_feed("resuming", "已接受重新下料，推板再推一趟，等 D2 看到豆子")
                elif line == "DBG,RESUME_IGNORED":
                    print("【下料】推板沒有完全停止，R 無效")
                    controls.set_feed(controls.feed_state, "推板沒有完全停止，重新下料無效（等出現「推板已停止」再按）")
                elif line.startswith("DBG,FEED_RESUME,"):
                    print("【下料】D2 看到豆子，恢復下料")
                    controls.set_feed("ok", "D2 看到豆子，已恢復下料")
                elif line.startswith("DBG,PROBE,"):
                    print("【下料】自動試推第 {} 次".format(line.split(",")[2]))
                    controls.set_feed("probing", "下料暫停：自動試推第 {} 次".format(line.split(",")[2]))
                elif line.startswith("ERR,"):
                    print("Arduino 回報：{}".format(line))
                elif line:
                    print("忽略無法辨識的訊息：{}".format(line))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            path = save_session_report(controls)
            if path:
                print("辨識紀錄已存到：{}".format(path))
        except Exception as error:  # 存檔失敗不能擋住後面的清理
            print("辨識紀錄存檔失敗：{}".format(error))
        link.disconnect()
        vision.close()
        camera.close()
        if SHOW_PREVIEW:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
