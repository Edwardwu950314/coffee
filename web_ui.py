#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""咖啡豆分選機網頁介面（只用標準函式庫，不需額外安裝套件）。

bean_classifier.py 啟動時會呼叫 start_web_ui()，在背景提供：
  /              操作畫面（即時影像、統計、模型切換、門檻、辨識紀錄）
  /stream        MJPEG 即時影像
  /api/state     目前狀態（JSON，畫面每 0.5 秒輪詢一次）
  /thumb/<seq>   某筆辨識紀錄的豆子縮圖
  /api/summary   各處理法 / 模型的累計數據統整（app 有提供 summary() 才有內容）
  POST /api/...  method / model / pause / save / reset / threshold

Orin 螢幕開瀏覽器連 http://localhost:8000；手機或筆電連 http://<Orin 的 IP>:8000。
本模組不 import bean_classifier（避免循環），所需功能都由 controls 物件提供。
選模型（select_model）與統整（summary）是選用功能：app 沒提供時，網頁會自動隱藏對應的按鈕。
相容 Python 3.6。
"""

import base64
import html
import itertools
import json
import os
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

import cv2
import numpy as np

from variants import VARIANT_LABELS, VARIANT_SHORT

STREAM_FPS = 15
JPEG_QUALITY = 70
THUMB_SIZE = 96
RECENT_LIMIT = 300  # 縮圖每張約 3～5 KB，300 筆約 1 MB；超過就丟最舊的
RATE_WINDOW_S = 60
_SEQ = itertools.count(1)  # 紀錄編號全域唯一（不同模型的紀錄合併顯示時縮圖才不會撞號）


def _derive(snap):
    """由 good / bad / not_found / errors 算出衍生欄位。
    bad＝純壞豆（模型判成壞豆）；not_found、errors 另外算（它們雖然也回傳 BAD 給 Arduino，但不是模型判的）。
    壞豆率（含）＝所有回傳 BAD 的 / 全部；壞豆率（不含）＝純壞豆 /（好豆＋純壞豆）。"""
    good, sent_bad, nf, er = snap["good"], snap["bad"], snap["not_found"], snap["errors"]
    real_bad = sent_bad - nf - er
    valid = good + real_bad
    total = good + sent_bad
    snap.update({
        "bad": real_bad, "total": total, "valid": valid,
        "bad_rate": _rate(sent_bad, total),      # 含找不到豆子 / 錯誤
        "bad_rate_excl": _rate(real_bad, valid),  # 不含
        "avg_p_bad": (snap["p_sum"] / snap["p_n"]) if snap["p_n"] else None,
        "avg_ms": (snap["lat_sum"] / snap["lat_n"]) if snap["lat_n"] else None,
    })
    return snap


def _rate(part, total):
    return part / total if total else 0.0


def merge_snapshots(snaps):
    """把數個 Stats.snapshot() 合成一份（同處理法、不同模型的統計與辨識紀錄放在同一個畫面）。"""
    raw = {k: 0 for k in ("good", "not_found", "errors", "p_sum", "p_n", "lat_sum", "lat_n", "per_minute")}
    raw["bad"] = 0
    recent = []
    for s in snaps:
        for k in raw:
            raw[k] += s[k] + (s["not_found"] + s["errors"] if k == "bad" else 0)  # snapshot 的 bad 已扣掉 nf/er，還原成「回傳 BAD 的數量」
        recent.extend(s["recent"])
    recent.sort(key=lambda r: r["time"], reverse=True)
    raw["recent"] = recent[:RECENT_LIMIT]
    return _derive(raw)


class Stats:
    """辨識統計與最近的辨識紀錄（辨識執行緒寫入，網頁執行緒讀取）。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._clear()

    def _clear(self):
        self.good = 0
        self.bad = 0
        self.not_found = 0  # 收到 S 但畫面裡找不到豆子（回傳 BAD）
        self.errors = 0     # 辨識發生例外（回傳 BAD）
        self.recent = deque(maxlen=RECENT_LIMIT)
        self.times = deque()
        self.p_sum = 0.0   # 已定案的豆子的壞豆機率加總（算平均用）
        self.p_n = 0
        self.lat_sum = 0.0  # 推論時間加總（毫秒）與次數（算平均用）
        self.lat_n = 0

    def reset(self):
        with self._lock:
            self._clear()

    def total(self):
        with self._lock:
            return self.good + self.bad

    def add_latency(self, ms, n=1):
        """記錄 n 次推論、平均每次 ms 毫秒（網頁統整用）。"""
        with self._lock:
            self.lat_sum += ms * n
            self.lat_n += n

    def add(self, bean_id, result, p_bad, image=None, elapsed_ms=None, note="", model=""):
        """image 是 PIL 方形豆子圖（可為 None）。model 是這筆辨識用的模型代號（網頁紀錄上會標出來）。"""
        thumb = None
        if image is not None:
            try:
                small = np.asarray(image.convert("RGB").resize((THUMB_SIZE, THUMB_SIZE)))
                ok, buf = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
                thumb = buf.tobytes() if ok else None
            except Exception:
                thumb = None
        now = time.time()
        with self._lock:
            seq = next(_SEQ)
            if result == "GOOD":
                self.good += 1
            else:
                self.bad += 1
            if note == "not_found":
                self.not_found += 1
            elif note == "error":
                self.errors += 1
            if not note and p_bad is not None:
                self.p_sum += p_bad
                self.p_n += 1
            self.times.append(now)
            self.recent.appendleft({"seq": seq, "bean_id": bean_id, "result": result, "p_bad": p_bad,
                                    "ms": elapsed_ms, "note": note, "time": now, "thumb": thumb, "model": model})

    def export_recent(self):
        """記錄的複本（含縮圖 bytes），結束時存檔用。"""
        with self._lock:
            return [dict(r) for r in self.recent]

    def thumb(self, seq):
        with self._lock:
            for item in self.recent:
                if item["seq"] == seq:
                    return item["thumb"]
        return None

    def snapshot(self):
        now = time.time()
        with self._lock:
            while self.times and now - self.times[0] > RATE_WINDOW_S:
                self.times.popleft()
            snap = {
                "good": self.good, "bad": self.bad,  # bad 含找不到豆子 / 辨識錯誤（它們都回傳 BAD）；_derive 會拆出純壞豆
                "per_minute": len(self.times) * 60.0 / RATE_WINDOW_S,
                "not_found": self.not_found, "errors": self.errors,
                "p_sum": self.p_sum, "p_n": self.p_n, "lat_sum": self.lat_sum, "lat_n": self.lat_n,
                "recent": [{"seq": r["seq"], "bean_id": r["bean_id"], "result": r["result"], "p_bad": r["p_bad"],
                            "ms": r["ms"], "note": r["note"], "time": r["time"], "has_thumb": r["thumb"] is not None,
                            "model": r["model"]}
                           for r in self.recent],
            }
        return _derive(snap)


def variants_state(variants):
    """{處理法: [(模型代號, 路徑), ...]} -> 網頁模型選單用的 {處理法: [{key, label, short}, ...]}。"""
    return {m: [{"key": k, "label": VARIANT_LABELS.get(k, k), "short": VARIANT_SHORT.get(k, k)} for k, _ in vs]
            for m, vs in variants.items()}


def build_summary(stats_items, current, started, methods, benchmark=(), benchmark_info=None):
    """
    網頁「統整」視窗的資料。stats_items 是 [((處理法, 模型代號), Stats), ...]，current 是目前的 (處理法, 模型代號)。
    回傳各處理法 x 模型的累計、依處理法 / 依模型合計、離線測試成績（benchmark，標出目前模型）。
    電腦版（web_app.py）與 Orin 版（bean_classifier.py）共用。
    """
    method_order = {m: i for i, m in enumerate(methods)}
    variant_order = {k: i for i, k in enumerate(VARIANT_LABELS)}
    rows = []
    for (method, variant), stats in stats_items:
        snap = stats.snapshot()
        if snap["total"] == 0 and (method, variant) != current:
            continue  # 沒用過的模型不列出來
        rows.append({"method": method, "variant": variant, "label": VARIANT_LABELS.get(variant, variant),
                     "total": snap["total"], "good": snap["good"], "bad": snap["bad"], "bad_rate": snap["bad_rate"],
                     "not_found": snap["not_found"], "errors": snap["errors"], "bad_rate_excl": snap["bad_rate_excl"],
                     "avg_p_bad": snap["avg_p_bad"], "avg_ms": snap["avg_ms"], "current": (method, variant) == current,
                     "p_sum": snap["p_sum"], "p_n": snap["p_n"], "lat_sum": snap["lat_sum"], "lat_n": snap["lat_n"]})
    rows.sort(key=lambda r: (method_order.get(r["method"], 99), variant_order.get(r["variant"], 99), r["variant"]))

    def combine(group):
        total = sum(r["total"] for r in group)
        good = sum(r["good"] for r in group)
        nf = sum(r["not_found"] for r in group)
        er = sum(r["errors"] for r in group)
        real_bad = total - good - nf - er
        p_n = sum(r["p_n"] for r in group)
        lat_n = sum(r["lat_n"] for r in group)
        return {"total": total, "good": good, "bad": real_bad, "not_found": nf, "errors": er,
                "bad_rate": _rate(total - good, total), "bad_rate_excl": _rate(real_bad, good + real_bad),
                "avg_p_bad": sum(r["p_sum"] for r in group) / p_n if p_n else None,
                "avg_ms": sum(r["lat_sum"] for r in group) / lat_n if lat_n else None}

    by_method = [dict(method=m, **combine([r for r in rows if r["method"] == m])) for m in methods
                 if any(r["method"] == m for r in rows)]
    used = sorted({r["variant"] for r in rows}, key=lambda k: (variant_order.get(k, 99), k))
    by_variant = [dict(variant=v, label=VARIANT_LABELS.get(v, v), **combine([r for r in rows if r["variant"] == v])) for v in used]
    totals = combine(rows)
    bench = [dict(r, label=VARIANT_LABELS.get(r["variant"], r["variant"]), current=(r["method"], r["variant"]) == current)
             for r in benchmark]
    for r in rows:  # 內部用的加總不用送給網頁
        for key in ("p_sum", "p_n", "lat_sum", "lat_n"):
            r.pop(key)
    info = benchmark_info or {}
    return {"available": True, "uptime_s": time.time() - started, "totals": totals,
            "current": {"method": current[0], "variant": current[1], "label": VARIANT_LABELS.get(current[1], current[1])},
            "rows": rows, "by_method": by_method, "by_variant": by_variant, "benchmark": bench,
            "latency_ms": info.get("latency_ms"), "gpu": info.get("gpu")}


class _Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_handler(app):
    """app 需提供：stats、frame()、state_info()、handle_key(key)、set_threshold(v)。選用：select_model(method, variant)、summary()。"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # 不要把每個請求都印到終端機
            pass

        def _send(self, code, body, content_type, cache=False):
            if isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")  # 縮圖編號不重複，可快取
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, code=200):
            self._send(code, json.dumps(data, ensure_ascii=False), "application/json; charset=utf-8")

        @staticmethod
        def _stats_of_method(app, method):
            """這個處理法所有模型的 Stats（app 沒有 stats_by_key 就只有目前模型）。"""
            lock = getattr(app, "_stats_lock", None)
            if lock is None or not hasattr(app, "stats_by_key"):
                return [app.stats]
            with lock:
                found = [st for (m, _), st in app.stats_by_key.items() if m == method]
            return found or [app.stats]

        def _stats_snapshot(self, app, method, merge):
            if not merge:
                return app.stats.snapshot()
            return merge_snapshots([st.snapshot() for st in self._stats_of_method(app, method)])

        def _find_thumb(self, app, seq):
            data = app.stats.thumb(seq)
            lock = getattr(app, "_stats_lock", None)
            if data is None and lock is not None and hasattr(app, "stats_by_key"):
                with lock:
                    others = list(app.stats_by_key.values())
                for st in others:
                    data = st.thumb(seq)
                    if data is not None:
                        break
            return data

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif path == "/api/state":
                state = app.state_info()
                state["stats"] = self._stats_snapshot(app, state["method"], "merge=1" in self.path)
                state["server_time"] = time.time()
                self._json(state)
            elif path == "/api/summary":
                summary = getattr(app, "summary", None)
                self._json(summary() if summary else {"available": False})
            elif path.startswith("/thumb/"):
                try:
                    data = self._find_thumb(app, int(path[len("/thumb/"):]))
                except ValueError:
                    data = None
                if data is None:
                    self._send(404, "not found", "text/plain")
                else:
                    self._send(200, data, "image/jpeg", cache=True)
            elif path == "/stream":
                self._stream()
            else:
                self._send(404, "not found", "text/plain")

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            delay = 1.0 / STREAM_FPS
            try:
                while True:
                    frame = app.frame()
                    if frame is not None:
                        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                        if ok:
                            data = buf.tobytes()
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                                             str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                    time.sleep(delay)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass  # 瀏覽器關掉分頁

        def do_POST(self):
            path = self.path.split("?")[0]
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            except ValueError:
                body = {}
            if path == "/api/method":
                key = {"water": "1", "sun": "2", "honey": "3"}.get(body.get("method"))
                if key is None:
                    return self._json({"ok": False, "error": "unknown method"}, 400)
                # 載入模型要幾秒，丟到背景去做，畫面用 state 裡的 loading 顯示進度
                threading.Thread(target=app.handle_key, args=(key,), daemon=True).start()
            elif path == "/api/model":
                select = getattr(app, "select_model", None)
                if select is None:
                    return self._json({"ok": False, "error": "not supported"}, 400)
                # 同 /api/method：載入模型要幾秒，丟到背景做
                threading.Thread(target=select, args=(body.get("method"), body.get("variant")), daemon=True).start()
            elif path == "/api/capture":
                setter = getattr(app, "set_capture_label", None)
                if setter is None or not setter(body.get("label") or None):
                    return self._json({"ok": False, "error": "not supported"}, 400)
            elif path == "/api/pause":
                app.handle_key(" ")
            elif path == "/api/save":
                app.handle_key("s")
            elif path == "/api/refeed":
                # 重新下料（只有 Orin 版有）：等同終端機按 r，是否有效由 Arduino 判斷，結果顯示在 state 的 feed
                request = getattr(app, "request_refeed", None)
                if request is None:
                    return self._json({"ok": False, "error": "not supported"}, 400)
                if not request():
                    return self._json({"ok": False, "error": "Arduino 沒有連線"}, 409)
            elif path == "/api/reset":
                # 電腦版（web_app）還要一併重建追蹤器讓編號歸零；Orin 版的編號由 Arduino 決定，只清統計
                (getattr(app, "reset", None) or app.stats.reset)()
                if body.get("all"):  # 合併顯示時：同處理法其他模型的計數也一起歸零
                    for st in self._stats_of_method(app, app.state_info()["method"]):
                        st.reset()
            elif path == "/api/threshold":
                try:
                    app.set_threshold(float(body.get("value")))
                except (TypeError, ValueError):
                    return self._json({"ok": False, "error": "bad value"}, 400)
            else:
                return self._json({"ok": False, "error": "not found"}, 404)
            self._json({"ok": True})

    return Handler


METHOD_NAMES = {"water": "水洗", "sun": "日曬", "honey": "蜜處理"}
SESSION_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "session_logs")


def _report_item(r):
    if r["thumb"] is not None:
        img = '<img src="data:image/jpeg;base64,{}" alt="豆子 {}">'.format(base64.b64encode(r["thumb"]).decode("ascii"), r["bean_id"])
    else:
        img = '<div class="noimg">{}</div>'.format("畫面找不到豆子" if r["note"] == "not_found" else "無影像")
    p = "" if r["p_bad"] is None else "{}%".format(int(round(r["p_bad"] * 100)))
    model = VARIANT_SHORT.get(r["model"], r["model"])
    m = '<div class="m" title="{}">{}</div>'.format(html.escape(r["model"]), html.escape(model)) if r["model"] else ""
    when = datetime.fromtimestamp(r["time"]).strftime("%H:%M:%S")
    return ('<div class="item {res}" title="{when}">{img}<div class="t"><span>#{bid}</span><span class="r">{res}</span>'
            '<span>{p}</span></div>{m}</div>').format(res=r["result"], when=when, img=img, bid=r["bean_id"], p=p, m=m)


def _report_stats(snap):
    return ('<div class="counts"><div class="count good"><div class="n">{good}</div><div class="l">好豆 GOOD</div></div>'
            '<div class="count bad"><div class="n">{bad}</div><div class="l">壞豆 BAD</div></div></div>'
            '<div class="count nf"><div class="n">{nf}</div><div class="l">找不到豆子（另計，不算壞豆）</div></div>'
            '<div class="meta"><span>壞豆率（不含找不到）<b>{r2}</b></span><span>壞豆率（含）<b>{r1}</b></span></div>'
            '<div class="meta"><span>總計 <b>{total}</b> 顆</span><span>辨識錯誤 <b>{er}</b></span></div>').format(
        good=snap["good"], bad=snap["bad"], nf=snap["not_found"], er=snap["errors"], total=snap["total"],
        r1="{:.1f}%".format(snap["bad_rate"] * 100), r2="{:.1f}%".format(snap["bad_rate_excl"] * 100))


def save_session_report(app, directory=None):
    """程式結束時把統計與最近的辨識紀錄（每個處理法最多 RECENT_LIMIT 筆，含縮圖）存成一個獨立的 HTML，外觀同網頁介面。
    沒有任何辨識紀錄就不存。回傳檔案路徑或 None。app 需有 stats_by_key、_stats_lock、started。"""
    with app._stats_lock:
        items = list(app.stats_by_key.items())
    if not any(st.total() for _, st in items):
        return None
    methods = []
    for (method, _), _st in items:
        if method not in methods:
            methods.append(method)
    sections = []
    for method in methods:
        group = [st for (m, _), st in items if m == method]
        recent = sorted((r for st in group for r in st.export_recent()), key=lambda r: r["time"], reverse=True)[:RECENT_LIMIT]
        snap = merge_snapshots([st.snapshot() for st in group])
        if not snap["total"]:
            continue
        rows = "".join('<tr><td class="l">{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{:.1f}%</td><td>{:.1f}%</td></tr>'.format(
            html.escape(VARIANT_LABELS.get(v, v)), sn["total"], sn["good"], sn["bad"], sn["not_found"] + sn["errors"],
            sn["bad_rate_excl"] * 100, sn["bad_rate"] * 100)
            for (m, v), st in items if m == method and st.total() for sn in [st.snapshot()])
        sections.append(
            '<section class="panel" style="margin-bottom:16px"><h2>{name}　各模型合計</h2>{stats}'
            '<div class="tw" style="margin-top:12px"><table><thead><tr><th class="l">模型</th><th>顆數</th><th>好豆</th><th>壞豆</th>'
            '<th>找不到</th><th>壞豆率(不含)</th><th>壞豆率(含)</th></tr></thead><tbody>{rows}</tbody></table></div>'
            '<h2 style="margin-top:16px">辨識紀錄（最近 {n} 筆）</h2><div class="log">{log}</div></section>'.format(
                name=METHOD_NAMES.get(method, method), stats=_report_stats(snap), rows=rows, n=len(recent),
                log="".join(_report_item(r) for r in recent)))
    css = PAGE.split("<style>", 1)[1].split("</style>", 1)[0]
    now = datetime.now()
    started = datetime.fromtimestamp(getattr(app, "started", time.time()))
    page = ('<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>咖啡豆分選紀錄 {end}</title><style>{css}</style></head><body>'
            '<header><h1>☕ 咖啡豆分選紀錄</h1><span class="light">{start} ～ {end}</span></header>'
            '<main style="grid-template-columns:1fr">{body}</main></body></html>').format(
        css=css, body="".join(sections), start=started.strftime("%Y-%m-%d %H:%M:%S"), end=now.strftime("%Y-%m-%d %H:%M:%S"))
    directory = directory or SESSION_DIR
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "辨識紀錄_{}.html".format(now.strftime("%Y%m%d_%H%M%S")))
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path


def start_web_ui(app, port=8000, host="0.0.0.0"):
    """在背景執行緒啟動網頁伺服器；埠被占用等失敗時印訊息並回傳 None，不影響辨識。"""
    try:
        server = _Server((host, port), _make_handler(app))
    except OSError as error:
        print("無法啟動網頁介面（port {}）：{}".format(port, error))
        return None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("網頁介面：http://localhost:{}（同網路的裝置請連 http://<本機 IP>:{}）".format(port, port))
    return server


PAGE = r"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>咖啡豆分選機</title>
<style>
:root{
  --bg:#14110f; --panel:#1f1b18; --panel2:#2a2521; --line:#3a332d; --text:#f2ece6; --muted:#a39a90;
  --good:#3fb950; --bad:#f85149; --warn:#d29922; --accent:#c8915a;
}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--text);
  font-family:"Noto Sans TC","Microsoft JhengHei",system-ui,-apple-system,sans-serif;font-size:16px}
header{display:flex;align-items:center;gap:16px;padding:12px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{margin:0;font-size:20px;font-weight:700;letter-spacing:.05em;flex:1;min-width:160px}
.lights{display:flex;gap:14px;flex-wrap:wrap}
.light{display:flex;align-items:center;gap:6px;font-size:14px;color:var(--muted)}
.dot{width:12px;height:12px;border-radius:50%;background:var(--bad)}
.dot.on{background:var(--good)} .dot.wait{background:var(--warn)}
.feed{margin-top:10px;padding:8px 12px;border-radius:10px;border:1px solid var(--line);background:var(--panel2);font-size:14px}
.feed.ok{border-color:var(--good)} .feed.probing,.feed.resuming{border-color:var(--warn);color:var(--warn)}
.feed.stopped{border-color:var(--bad);color:var(--bad);font-weight:700}
button.alert{border-color:var(--bad);color:var(--bad);font-weight:700}
main{display:grid;grid-template-columns:minmax(0,3fr) minmax(300px,2fr);gap:16px;padding:16px}
@media(max-width:900px){main{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px}
.panel h2{margin:0 0 10px;font-size:14px;font-weight:600;color:var(--muted);letter-spacing:.08em}
.video{position:relative;background:#000;border-radius:8px;overflow:hidden;aspect-ratio:4/3}
.video img{width:100%;height:100%;object-fit:contain;display:block}
.badge{position:absolute;top:10px;left:10px;background:rgba(0,0,0,.65);padding:4px 10px;border-radius:6px;font-size:14px}
.counts{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.count{background:var(--panel2);border-radius:10px;padding:12px;text-align:center}
.count .n{font-size:44px;font-weight:700;line-height:1.1;font-variant-numeric:tabular-nums}
.count .l{font-size:14px;color:var(--muted)}
.count.nf{margin-top:10px}.count.nf .n{font-size:28px;color:var(--warn)}
.toggle{display:flex;align-items:center;gap:8px;margin:-4px 0 10px;font-size:14px;cursor:pointer}
.toggle input{width:20px;height:20px;accent-color:var(--accent)}
.count.good .n{color:var(--good)} .count.bad .n{color:var(--bad)}
.meta{display:flex;justify-content:space-between;margin-top:10px;font-size:15px;color:var(--muted)}
.meta b{color:var(--text);font-variant-numeric:tabular-nums}
.bar{height:8px;border-radius:4px;background:var(--good);margin-top:10px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--bad);width:0;transition:width .3s}
.seg{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
button{font:inherit;color:var(--text);background:var(--panel2);border:1px solid var(--line);border-radius:10px;
  min-height:52px;padding:8px 12px;cursor:pointer;touch-action:manipulation}
button:hover{border-color:var(--accent)}
button:active{transform:scale(.98)}
button.active{background:var(--accent);color:#1a1209;border-color:var(--accent);font-weight:700}
button:disabled{opacity:.55;cursor:wait}
button:focus-visible,input:focus-visible{outline:3px solid #7cb7ff;outline-offset:2px}
.row{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:8px}
.stack{display:flex;flex-direction:column;gap:16px}
.slider{display:flex;align-items:center;gap:12px}
.slider input{flex:1;height:32px;accent-color:var(--accent)}
.slider output{min-width:48px;text-align:right;font-weight:700;font-variant-numeric:tabular-nums}
.hint{font-size:13px;color:var(--muted);margin-top:6px}
.log{max-height:70vh;overflow-y:auto;display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:10px;grid-column:1/-1}
.item{background:var(--panel2);border-radius:10px;overflow:hidden;border:2px solid var(--line)}
.item.GOOD{border-color:var(--good)} .item.BAD{border-color:var(--bad)}
.item img,.item .noimg{width:100%;aspect-ratio:1;object-fit:cover;display:block;background:#000}
.noimg{display:flex;align-items:center;justify-content:center;color:var(--muted);font-size:13px;text-align:center;padding:6px}
.item .t{padding:6px 8px;font-size:13px;display:flex;justify-content:space-between;gap:4px}
.item .r{font-weight:700} .item.GOOD .r{color:var(--good)} .item.BAD .r{color:var(--bad)}
.empty{color:var(--muted);padding:20px;text-align:center;grid-column:1/-1}
#toast{position:fixed;left:50%;bottom:24px;transform:translateX(-50%);background:var(--panel2);border:1px solid var(--line);
  padding:10px 18px;border-radius:10px;opacity:0;transition:opacity .2s;pointer-events:none}
#toast.show{opacity:1}
.offline{display:none;background:var(--bad);color:#fff;text-align:center;padding:8px;font-weight:600}
.hbtn{min-height:40px;padding:6px 14px;font-size:14px}
.models{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px}
.item .m{padding:0 8px 6px;font-size:12px;color:var(--muted);text-align:center}
.modal{display:none;position:fixed;inset:0;background:rgba(0,0,0,.72);z-index:10;justify-content:center;align-items:flex-start;overflow:auto;padding:24px 12px}
.modal.open{display:flex}
.sheet{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;width:min(1040px,100%)}
.sheet-head{display:flex;justify-content:space-between;align-items:center;gap:12px}
.sheet h3{margin:20px 0 8px;font-size:14px;font-weight:600;color:var(--muted);letter-spacing:.08em}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin-top:12px}
.kpi{background:var(--panel2);border-radius:10px;padding:10px;text-align:center}
.kpi b{display:block;font-size:24px;font-variant-numeric:tabular-nums}
.kpi span{font-size:13px;color:var(--muted)}
.tw{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--muted);font-weight:600}
th.l,td.l{text-align:left}
tr.cur td{background:rgba(200,145,90,.2)}
.note{font-size:13px;color:var(--muted);margin-top:8px;line-height:1.6}
</style>
</head>
<body>
<div class="offline" id="offline" role="alert">與主機的連線中斷，重新連線中…</div>
<header>
  <h1>☕ 咖啡豆分選機</h1>
  <div class="lights" aria-live="polite">
    <span class="light"><i class="dot" id="l-cam"></i>相機</span>
    <span class="light"><i class="dot" id="l-ard"></i>Arduino</span>
    <span class="light"><i class="dot" id="l-model"></i><span id="l-model-t">模型</span></span>
  </div>
  <button class="hbtn" id="b-summary" style="display:none" aria-haspopup="dialog">📊 統整</button>
</header>
<main>
  <section class="panel">
    <h2>即時影像</h2>
    <div class="video">
      <img id="stream" alt="即時影像" src="/stream">
      <div class="badge" id="badge">—</div>
    </div>
    <div class="hint" id="hint-video">框的顏色：黃＝尚未辨識、綠＝好豆、紅＝壞豆；框上數字是感應器編號。</div>
  </section>

  <div class="stack">
    <section class="panel">
      <h2>統計（目前：<span id="stat-m">—</span>）</h2>
      <label class="toggle"><input type="checkbox" id="split"> <span id="split-t"></span></label>
      <div class="counts">
        <div class="count good"><div class="n" id="n-good">0</div><div class="l">好豆 GOOD</div></div>
        <div class="count bad"><div class="n" id="n-bad">0</div><div class="l">壞豆 BAD</div></div>
      </div>
      <div class="count nf"><div class="n" id="n-nf">0</div><div class="l">找不到豆子（另計，不算壞豆）</div></div>
      <div class="bar" aria-hidden="true"><i id="bar"></i></div>
      <div class="meta"><span>壞豆率（不含找不到）<b id="rate2">0%</b></span><span>壞豆率（含）<b id="rate">0%</b></span></div>
      <div class="meta"><span>總計 <b id="total">0</b> 顆</span><span><b id="pm">0</b> 顆/分</span><span id="er-w">辨識錯誤 <b id="er">0</b></span></div>
    </section>

    <section class="panel">
      <h2>處理法（模型）</h2>
      <div class="seg" role="group" aria-label="處理法">
        <button data-m="water">水洗</button>
        <button data-m="sun">日曬</button>
        <button data-m="honey">蜜處理</button>
      </div>
    </section>

    <section class="panel" id="model-panel" style="display:none">
      <h2>模型（目前：<span id="model-now">—</span>）</h2>
      <div class="models" id="models" role="group" aria-label="模型"></div>
      <div class="hint">切換後畫面上的豆子會重新辨識；各模型的統計分開累計，按右上角「📊 統整」可以比較。</div>
    </section>

    <section class="panel">
      <h2>壞豆門檻</h2>
      <div class="slider">
        <input id="th" type="range" min="0.05" max="0.95" step="0.05" value="0.5" aria-label="壞豆門檻">
        <output id="th-v">0.50</output>
      </div>
      <div class="hint">壞豆機率 ≥ 門檻就判 BAD。調低＝寧可錯殺也不漏抓；只影響之後的豆子。</div>
    </section>

    <section class="panel" id="cap-panel" style="display:none">
      <h2>現場拍攝存圖（目前：<span id="cap-now">不存</span>）</h2>
      <div class="seg" role="group" aria-label="存圖標籤">
        <button data-c="">不存</button>
        <button data-c="good">存為好豆</button>
        <button data-c="bad">存為壞豆</button>
      </div>
      <div class="hint" id="cap-hint"></div>
    </section>

    <section class="panel">
      <h2>控制</h2>
      <div class="row">
        <button id="b-pause">⏸ 暫停</button>
        <button id="b-save">📷 存圖</button>
        <button id="b-reset">↺ 重置計數</button>
        <button id="b-refeed" style="display:none">🔄 重新下料</button>
      </div>
      <div class="feed" id="feed" style="display:none"></div>
      <div class="hint">暫停會凍結畫面並停止偵測與辨識；Orin 版暫停中收到 Arduino 的拍照通知會忽略（不辨識、不回覆、不計數）。</div>
    </section>
  </div>

  <section class="panel log-wrap" style="grid-column:1/-1">
    <h2>辨識紀錄（最近 300 筆，可捲動）</h2>
    <div class="log" id="log"><div class="empty">尚無紀錄</div></div>
  </section>
</main>
<div class="modal" id="sum" role="dialog" aria-modal="true" aria-labelledby="sum-title">
  <div class="sheet">
    <div class="sheet-head">
      <h2 id="sum-title" style="margin:0;font-size:18px;color:var(--text)">📊 數據統整</h2>
      <button class="hbtn" id="sum-close">✕ 關閉</button>
    </div>
    <div id="sum-body"><div class="empty">載入中…</div></div>
  </div>
</div>
<div id="toast" role="status"></div>

<script>
const $ = id => document.getElementById(id);
const NAMES = {water:"水洗", sun:"日曬", honey:"蜜處理"};
const merged = () => !$("split").checked;  // 勾「分開」＝只看目前模型；沒勾＝同處理法所有模型合併
$("split").checked = localStorage.getItem("splitModels") === "1";
function splitText(){ $("split-t").textContent = $("split").checked ? "各模型分開統計（只顯示目前模型）" : "同處理法的各模型合併顯示（紀錄上會標模型）"; }
splitText();
$("split").onchange = () => { localStorage.setItem("splitModels", $("split").checked ? "1" : "0"); splitText(); lastSeq = ""; };
let lastFeed = null, paused = false, thDragging = false, lastSeq = "", fails = 0, curMethod = "", modelSig = "", variantShort = {}, sumTimer = null, sumLast = "";

function toast(msg){ const t=$("toast"); t.textContent=msg; t.classList.add("show"); clearTimeout(toast.h); toast.h=setTimeout(()=>t.classList.remove("show"),1800); }
async function post(path, body){
  try{ const r = await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body||{})}); return r.ok; }
  catch(e){ toast("送出失敗"); return false; }
}
function light(id, state){ $(id).className = "dot " + state; }

function render(s){
  const st = s.stats;
  $("n-good").textContent = st.good; $("n-bad").textContent = st.bad; $("total").textContent = st.total;
  $("rate").textContent = pct(st.bad_rate); $("rate2").textContent = pct(st.bad_rate_excl);
  $("bar").style.width = (st.bad_rate_excl*100) + "%";
  $("pm").textContent = st.per_minute.toFixed(1);
  $("n-nf").parentElement.style.display = $("er-w").style.display = (s.mode === "standalone" && !st.not_found && !st.errors) ? "none" : "";
  $("n-nf").textContent = st.not_found; $("er").textContent = st.errors;

  const solo = s.mode === "standalone";  // 電腦版：沒有 Arduino、沒有「收到 S」的流程
  $("l-ard").parentElement.style.display = solo ? "none" : "";
  if(s.hint) $("hint-video").textContent = s.hint;
  light("l-cam", s.camera_ok ? "on" : "");
  light("l-ard", s.arduino_ok ? "on" : "");
  light("l-model", s.loading ? "wait" : "on");
  const mname = NAMES[s.method] || s.method;
  const fullName = mname + (s.model_label ? "　" + s.model_label : "");
  $("l-model-t").textContent = s.loading ? "模型載入中…" : "模型 " + fullName;
  $("badge").textContent = fullName + (s.paused ? "　⏸ 已暫停" : "") + (s.loading ? "　載入中…" : "");
  $("b-summary").style.display = s.has_summary ? "" : "none";

  const vs = s.variants ? s.variants[s.method] : null;  // 這個處理法可選的模型（app 沒提供就不顯示選單）
  $("model-panel").style.display = vs ? "" : "none";
  if(s.variants) Object.values(s.variants).forEach(list => list.forEach(v => { variantShort[v.key] = v.short; }));
  if(vs){
    const sig = s.method + "|" + vs.map(v => v.key).join(",");
    if(sig !== modelSig){
      modelSig = sig;
      $("models").innerHTML = vs.map(v => '<button data-v="' + v.key + '">' + v.label + "</button>").join("");
      document.querySelectorAll("[data-v]").forEach(b => b.onclick = async () => {
        await post("/api/model", {method: curMethod, variant: b.dataset.v});
        toast("切換模型：" + b.textContent);
      });
    }
    document.querySelectorAll("[data-v]").forEach(b => { b.classList.toggle("active", b.dataset.v === s.variant); b.disabled = !!s.loading; });
    $("model-now").textContent = s.model_label || s.variant;
  }

  document.querySelectorAll("[data-m]").forEach(b=>{
    b.classList.toggle("active", b.dataset.m === s.method);
    b.disabled = !!s.loading;
    const n = s.counts ? s.counts[b.dataset.m] : null;  // 各處理法各自的累計顆數
    b.textContent = NAMES[b.dataset.m] + (n == null ? "" : "（" + n + "）");
  });
  curMethod = s.method;
  const capOn = s.capture_label !== undefined;  // app 有提供存圖功能才顯示
  $("cap-panel").style.display = capOn ? "" : "none";
  if(capOn){
    document.querySelectorAll("[data-c]").forEach(b => b.classList.toggle("active", b.dataset.c === s.capture_label));
    $("cap-now").textContent = s.capture_label === "good" ? "好豆" : s.capture_label === "bad" ? "壞豆" : "不存";
    $("cap-hint").textContent = s.capture_label
      ? "存到 " + s.capture_root + "/" + s.method + "_" + s.capture_label + "_日期/，已存 " + s.capture_count + " 張。一次只放同一類豆子；標籤是你選的，不是模型判的。"
      : "選了才會存整張畫面；一次只放同一類豆子，換類別或處理法時記得切換。已存 " + s.capture_count + " 張。";
  }
  $("stat-m").textContent = merged() ? mname + "　全部模型合計" : fullName;
  $("b-pause").textContent = s.paused ? "▶ 繼續" : "⏸ 暫停";
  const feed = s.feed; lastFeed = feed; paused = !!s.paused;  // 只有 Orin 版有：Arduino 回報的下料狀態
  $("b-refeed").style.display = feed ? "" : "none";
  $("b-refeed").disabled = !s.arduino_ok;
  $("b-refeed").classList.toggle("alert", !!feed && feed.state === "stopped");
  $("feed").style.display = feed && feed.msg ? "" : "none";
  if(feed){ $("feed").className = "feed " + feed.state; $("feed").textContent = feed.msg; }
  if(!thDragging){ $("th").value = s.threshold; $("th-v").textContent = s.threshold.toFixed(2); }

  const top = s.method + ":" + (merged() ? "*" : (s.variant || "")) + ":" + (st.recent.length ? st.recent[0].seq : 0);  // 換處理法 / 模型時紀錄也要重畫
  if(top !== lastSeq){
    lastSeq = top;
    const log = $("log");
    if(!st.recent.length){ log.innerHTML = '<div class="empty">尚無紀錄</div>'; return; }
    log.innerHTML = st.recent.map(r=>{
      const img = r.has_thumb ? `<img src="/thumb/${r.seq}" alt="豆子 ${r.bean_id}">`
        : `<div class="noimg">${r.note==="not_found"?"畫面找不到豆子":"無影像"}</div>`;
      const p = r.p_bad==null ? "" : Math.round(r.p_bad*100)+"%";
      const m = r.model ? `<div class="m" title="${r.model}">${variantShort[r.model] || r.model}</div>` : "";
      return `<div class="item ${r.result}">${img}<div class="t"><span>#${r.bean_id}</span><span class="r">${r.result}</span><span>${p}</span></div>${m}</div>`;
    }).join("");
  }
}

async function poll(){
  try{
    const r = await fetch("/api/state" + (merged() ? "?merge=1" : ""),{cache:"no-store"});
    render(await r.json());
    if(fails>0){ $("stream").src = "/stream?" + Date.now(); }  // 斷線後恢復，重連影像
    fails = 0; $("offline").style.display = "none";
  }catch(e){ if(++fails>=3) $("offline").style.display = "block"; }
  setTimeout(poll, 500);
}

const pct = x => x == null ? "—" : (Math.round(x * 1000) / 10) + "%";
const num = (x, d) => x == null ? "—" : x.toFixed(d);
function dur(sec){ const m = Math.floor(sec / 60); return m >= 60 ? Math.floor(m / 60) + " 時 " + (m % 60) + " 分" : m + " 分 " + Math.floor(sec % 60) + " 秒"; }
function kpi(label, value){ return '<div class="kpi"><b>' + value + "</b><span>" + label + "</span></div>"; }
function tbl(head, rows, left){
  const cls = i => i < left ? ' class="l"' : "";
  return '<div class="tw"><table><thead><tr>' + head.map((h, i) => "<th" + cls(i) + ">" + h + "</th>").join("") + "</tr></thead><tbody>" +
    rows.map(r => '<tr class="' + (r.cur ? "cur" : "") + '">' + r.c.map((c, i) => "<td" + cls(i) + ">" + c + "</td>").join("") + "</tr>").join("") +
    "</tbody></table></div>";
}
function renderSummary(d){
  if(d.available === false){ $("sum-body").innerHTML = '<div class="empty">這個版本沒有統整功能</div>'; return; }
  const key = JSON.stringify(d);
  if(key === sumLast) return;  // 沒有變化就不重畫，避免閃爍
  sumLast = key;
  const t = d.totals, usage = d.rows.length > 0;
  let h = '<div class="kpis">' + kpi("執行時間", dur(d.uptime_s)) + kpi("總顆數", t.total) + kpi("好豆", t.good) + kpi("壞豆", t.bad) + kpi("找不到豆子", t.not_found + t.errors) +
    kpi("壞豆率（不含）", pct(t.bad_rate_excl)) + kpi("壞豆率（含）", pct(t.bad_rate)) + kpi("目前模型", (NAMES[d.current.method] || d.current.method) + "<br>" + d.current.label) + "</div>";
  h += "<h3>各處理法 × 模型（本次執行累計）</h3>";
  if(usage){
    h += tbl(["處理法", "模型", "顆數", "好豆", "壞豆", "找不到", "壞豆率(不含)", "壞豆率(含)", "平均壞豆機率", "平均推論 ms/張"],
      d.rows.map(r => ({cur: r.current, c: [NAMES[r.method] || r.method, r.label, r.total, r.good, r.bad, r.not_found + r.errors, pct(r.bad_rate_excl), pct(r.bad_rate), pct(r.avg_p_bad), num(r.avg_ms, 1)]})), 2);
    h += "<h3>依處理法合計</h3>" + tbl(["處理法", "顆數", "好豆", "壞豆", "找不到", "壞豆率(不含)", "壞豆率(含)", "平均壞豆機率"],
      d.by_method.map(r => ({c: [NAMES[r.method] || r.method, r.total, r.good, r.bad, r.not_found + r.errors, pct(r.bad_rate_excl), pct(r.bad_rate), pct(r.avg_p_bad)]})), 1);
    h += "<h3>依模型合計（跨處理法）</h3>" + tbl(["模型", "顆數", "好豆", "壞豆", "找不到", "壞豆率(不含)", "壞豆率(含)", "平均壞豆機率", "平均推論 ms/張"],
      d.by_variant.map(r => ({c: [r.label, r.total, r.good, r.bad, r.not_found + r.errors, pct(r.bad_rate_excl), pct(r.bad_rate), pct(r.avg_p_bad), num(r.avg_ms, 1)]})), 1);
    h += '<div class="note">這裡只統計「已定案」的豆子（每顆累積足夠次數辨識後才計入）。「找不到」＝畫面找不到豆子或辨識錯誤（仍回傳 BAD 給 Arduino，但不是模型判的）；壞豆率(含)＝(壞豆＋找不到)/總顆數，(不含)＝壞豆/(好豆＋壞豆)。不同模型看的不一定是同一批豆子，差異僅供參考；要公平比較請看下面的離線測試成績。</div>';
  }else{
    h += '<div class="empty">還沒有豆子定案，有資料後這裡會出現各模型的累計數據。</div>';
  }
  if(d.benchmark && d.benchmark.length){
    h += "<h3>離線測試成績（固定的 test 集，不是本次執行）</h3>";
    h += tbl(["處理法", "模型", "訓練資料", "test acc", "test F1", "漏抓", "誤判", "動態測試 acc", "動態測試漏抓", "best epoch", "訓練(分)"],
      d.benchmark.map(r => ({cur: r.current, c: [NAMES[r.method] || r.method, r.label, r.new_crop ? "新裁切" : "舊裁切", pct(r.test_acc), num(r.test_f1, 3),
        r.missed, r.false_alarm, pct(r.degraded_acc), r.degraded_missed, r.best_epoch + "/" + r.epochs_run, r.train_min == null ? "—" : r.train_min]})), 3);
    h += '<div class="note">test 只有約 150～200 張，差 1～2 張不算有意義。漏抓＝壞豆被判成好豆；誤判＝好豆被判成壞豆。動態測試＝降到 0.25 倍再放大＋水平動態模糊＋JPEG 壓縮，只是近似，且對有動態增強的模型有利。' +
      (d.latency_ms ? "　單張推論時間（" + d.gpu + "）：" + Object.keys(d.latency_ms).map(k => k + " " + d.latency_ms[k] + " ms").join("、") + "。" : "") + "</div>";
  }
  $("sum-body").innerHTML = h;
}
async function loadSummary(){
  try{ const r = await fetch("/api/summary", {cache: "no-store"}); renderSummary(await r.json()); }catch(e){}
}
function openSummary(){ sumLast = ""; $("sum").classList.add("open"); loadSummary(); sumTimer = setInterval(loadSummary, 1000); $("sum-close").focus(); }
function closeSummary(){ $("sum").classList.remove("open"); clearInterval(sumTimer); $("b-summary").focus(); }
$("b-summary").onclick = openSummary;
$("sum-close").onclick = closeSummary;
$("sum").onclick = e => { if(e.target === $("sum")) closeSummary(); };
document.addEventListener("keydown", e => { if(e.key === "Escape" && $("sum").classList.contains("open")) closeSummary(); });

document.querySelectorAll("[data-m]").forEach(b=> b.onclick = async ()=>{ await post("/api/method",{method:b.dataset.m}); toast("切換到 " + NAMES[b.dataset.m]); });
document.querySelectorAll("[data-c]").forEach(b => b.onclick = async () => { if(await post("/api/capture", {label: b.dataset.c})) toast("存圖：" + b.textContent); });
$("b-pause").onclick = ()=> post("/api/pause");
$("b-refeed").onclick = async ()=>{
  const f = lastFeed;
  if(!f || f.state !== "stopped"){
    if(!confirm("推板還沒完全停止（出現「推板已停止」才有效），現在按會被 Arduino 忽略。\n履帶沒轉時每按一次還會多落 1 顆豆子。仍要送出嗎？")) return;
  }
  if(paused && !confirm("辨識目前是暫停的，恢復下料後豆子會因為沒有辨識結果全部進壞豆區。仍要送出嗎？")) return;
  toast(await post("/api/refeed") ? "已送出重新下料，等待 Arduino 回覆" : "未送出：Arduino 沒有連線");
};
$("b-save").onclick = async ()=>{ if(await post("/api/save")) toast("已存圖到主機"); };
$("b-reset").onclick = async ()=>{ if(confirm("確定要把「" + $("stat-m").textContent + "」的計數歸零嗎？（其他處理法不受影響）")){ await post("/api/reset", {all: merged()}); lastSeq=""; toast("已重置 " + (NAMES[curMethod]||curMethod)); } };
$("th").oninput = e=>{ thDragging = true; $("th-v").textContent = (+e.target.value).toFixed(2); };
$("th").onchange = async e=>{ await post("/api/threshold",{value:+e.target.value}); thDragging = false; };
poll();
</script>
</body>
</html>
"""
