#!/usr/bin/env python3
"""ArecaCam App v0.3 - receives photos from the ESP32-CAM and detects bunches."""
import argparse
import csv
import os
import queue
import random
import re
import statistics
import threading
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request

DATA_DIR = os.environ.get("ARECACAM_DATA", os.path.join(os.path.expanduser("~"), "arecacam_data"))
MODEL_PATH = os.environ.get("ARECACAM_MODEL", "")
FAKE = os.environ.get("ARECACAM_FAKE_DETECT", "") == "1"
CONF = float(os.environ.get("ARECACAM_CONF", "0.25"))
IOU = float(os.environ.get("ARECACAM_IOU", "0.5"))
TILING = os.environ.get("ARECACAM_TILING", "") == "1"
CLASS_NAMES = os.environ.get("ARECACAM_CLASSES", "bunch").split(",")
SMALL_PX = 30

UPLOAD_LOG = os.path.join(DATA_DIR, "uploads.csv")
COUNTS_LOG = os.path.join(DATA_DIR, "counts.csv")
DET_LOG = os.path.join(DATA_DIR, "detections.csv")


class OnnxDetector:
    """YOLOv8-style ONNX model: input 1x3xHxW (0..1, RGB), output 1x(4+classes)xN."""
    def __init__(self, path, names):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        self.h = int(h) if isinstance(h, int) else 640
        self.w = int(w) if isinstance(w, int) else 640
        self.names = names

    def _letterbox(self, img):
        h, w = img.shape[:2]
        r = min(self.h / h, self.w / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.h, self.w, 3), 114, np.uint8)
        top, left = (self.h - nh) // 2, (self.w - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, r, left, top

    def _infer(self, img_bgr):
        canvas, r, left, top = self._letterbox(img_bgr)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (self.w, self.h), swapRB=True)
        out = self.sess.run(None, {self.in_name: blob})[0]
        pred = out[0].T
        scores = pred[:, 4:]
        cls = scores.argmax(1)
        conf = scores.max(1)
        keep = conf >= CONF
        pred, cls, conf = pred[keep], cls[keep], conf[keep]
        cx, cy, bw, bh = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        x = (cx - bw / 2 - left) / r
        y = (cy - bh / 2 - top) / r
        boxes = np.stack([x, y, bw / r, bh / r], axis=1)
        return boxes, conf, cls

    @staticmethod
    def _nms(boxes, conf, cls):
        if len(boxes) == 0:
            return boxes, conf, cls
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), conf.tolist(), CONF, IOU)
        idx = np.array(idx).flatten().astype(int)
        return boxes[idx], conf[idx], cls[idx]

    @staticmethod
    def _starts(n, tile):
        if n <= tile:
            return [0]
        step = int(tile * 0.8)
        s = list(range(0, n - tile, step))
        s.append(n - tile)
        return s

    def detect(self, img_bgr):
        if not TILING:
            boxes, conf, cls = self._infer(img_bgr)
        else:
            H, W = img_bgr.shape[:2]
            t = self.w
            all_b, all_c, all_k = [], [], []
            for y0 in self._starts(H, t):
                for x0 in self._starts(W, t):
                    b, c, k = self._infer(img_bgr[y0:y0 + t, x0:x0 + t])
                    if len(b):
                        b[:, 0] += x0
                        b[:, 1] += y0
                        all_b.append(b)
                        all_c.append(c)
                        all_k.append(k)
            if all_b:
                boxes, conf, cls = np.vstack(all_b), np.concatenate(all_c), np.concatenate(all_k)
            else:
                boxes, conf, cls = np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
        boxes, conf, cls = self._nms(boxes, conf, cls)
        out = []
        for (x, y, w, h), c, k in zip(boxes, conf, cls):
            name = self.names[int(k)] if int(k) < len(self.names) else str(int(k))
            out.append((name, round(float(c), 3), round(float(x), 1), round(float(y), 1),
                        round(float(x + w), 1), round(float(y + h), 1)))
        return out


class FakeDetector:
    """Random boxes. ONLY for testing the pipeline when you have no trained model."""
    def detect(self, img_bgr):
        H, W = img_bgr.shape[:2]
        out = []
        for _ in range(random.randint(0, 6)):
            x, y = random.randint(0, W - 200), random.randint(0, H - 200)
            out.append(("bunch", round(random.uniform(0.3, 0.95), 2), x, y,
                        x + random.randint(40, 120), y + random.randint(50, 150)))
        return out


def load_detector(model_path=None):
    model_path = model_path if model_path is not None else MODEL_PATH
    if FAKE:
        return FakeDetector()
    if not model_path:
        return None
    try:
        return OnnxDetector(model_path, CLASS_NAMES)
    except Exception as exc:
        print("COULD NOT LOAD MODEL:", exc)
        return None


def draw(img, dets):
    for name, conf, x1, y1, x2, y2 in dets:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, (0, 200, 255), 3)
        cv2.putText(img, "%s %.2f" % (name, conf), (p1[0], max(p1[1] - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    return img


def blur_score(gray):
    return round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)


state = {"capture": False, "interval_ms": 2000, "plot": "P01", "device": "-", "last_seen": "never",
         "count": 0, "pitch": "", "rssi": "", "last_n": "", "last_small": ""}
view = {"name": None, "jpg": None}
jobs = queue.Queue()
log_lock = threading.Lock()
app = Flask(__name__)
DETECT = None


def clean(s, n=16):
    return re.sub(r"[^A-Za-z0-9_-]", "", str(s))[:n] or "x"


def cmd_string():
    return "capture=%d;interval=%d;plot=%s" % (int(state["capture"]), state["interval_ms"], state["plot"])


def append_row(path, header, row):
    with log_lock:
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(header)
            w.writerow(row)


def worker():
    while True:
        path, meta = jobs.get()
        try:
            img = cv2.imread(path)
            if img is None:
                continue
            dets = DETECT.detect(img)
            name = os.path.basename(path)
            for d in dets:
                append_row(DET_LOG, ["image", "class", "conf", "x1", "y1", "x2", "y2"], [name, *d])
            widths = [d[4] - d[2] for d in dets]
            med_w = round(statistics.median(widths), 1) if widths else ""
            mean_c = round(sum(d[1] for d in dets) / len(dets), 3) if dets else ""
            blur = blur_score(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            append_row(COUNTS_LOG, ["server_time", "image", "plot", "pitch_deg", "blur", "n_bunch",
                                    "mean_conf", "median_box_px"],
                       [meta["time"], name, meta["plot"], meta["pitch"], blur, len(dets), mean_c, med_w])
            ok, buf = cv2.imencode(".jpg", draw(img, dets), [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok and view["name"] == name:
                view["jpg"] = buf.tobytes()
            state["last_n"] = len(dets)
            state["last_small"] = ("boxes narrower than %d px: bunches may be too small for the camera"
                                   % SMALL_PX) if (med_w != "" and med_w < SMALL_PX) else ""
        except Exception as exc:
            print("detection error:", exc)


@app.post("/upload")
def upload():
    body = request.get_data()
    if len(body) < 1000 or body[:2] != b"\xff\xd8":
        return "bad image", 400
    dev = clean(request.headers.get("X-Device", "cam1"))
    plot = clean(request.headers.get("X-Plot", state["plot"]))
    pitch = request.headers.get("X-Pitch", "")
    now = datetime.now()
    folder = os.path.join(DATA_DIR, now.strftime("%Y-%m-%d"), plot)
    os.makedirs(folder, exist_ok=True)
    name = "%s_%s_%s.jpg" % (dev, plot, now.strftime("%Y%m%d_%H%M%S_%f")[:-3])
    path = os.path.join(folder, name)
    with open(path, "wb") as f:
        f.write(body)
    append_row(UPLOAD_LOG, ["server_time", "device", "plot", "seq", "pitch_deg", "rssi", "file", "bytes"],
               [now.isoformat(timespec="milliseconds"), dev, plot, request.headers.get("X-Seq", ""),
                pitch, request.headers.get("X-RSSI", ""), name, len(body)])
    state.update(device=dev, last_seen=now.strftime("%H:%M:%S"), pitch=pitch,
                 rssi=request.headers.get("X-RSSI", ""))
    state["count"] += 1
    view["name"], view["jpg"] = name, body
    if DETECT is not None:
        jobs.put((path, {"time": now.isoformat(timespec="milliseconds"), "plot": plot, "pitch": pitch}))
    return cmd_string()


@app.get("/api/cmd")
def api_cmd():
    state["device"] = clean(request.headers.get("X-Device", state["device"]))
    state["last_seen"] = datetime.now().strftime("%H:%M:%S")
    return cmd_string()


@app.post("/api/set")
def api_set():
    d = request.get_json(silent=True) or {}
    if "capture" in d:
        state["capture"] = bool(d["capture"])
    if "plot" in d:
        state["plot"] = clean(d["plot"])
    if "interval_ms" in d:
        try:
            state["interval_ms"] = min(60000, max(500, int(d["interval_ms"])))
        except (TypeError, ValueError):
            pass
    return jsonify(ok=True)


@app.get("/api/status")
def api_status():
    return jsonify(dict(state, queue=jobs.qsize(), detector=type(DETECT).__name__ if DETECT else "none",
                        server_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S")))


@app.get("/last.jpg")
def last():
    if view["jpg"]:
        return Response(view["jpg"], mimetype="image/jpeg")
    return Response(status=204)


@app.get("/summary")
def summary():
    rows = []
    if os.path.exists(COUNTS_LOG):
        with open(COUNTS_LOG, newline="") as f:
            rows = list(csv.DictReader(f))
    groups = {}
    for r in rows:
        groups.setdefault(r["plot"], []).append(r)
    html = ["<h2>ArecaCam summary</h2><table border=1 cellpadding=6><tr><th>plot</th><th>frames</th>"
            "<th>mean bunches/frame</th><th>median</th><th>median box width (px)</th></tr>"]
    for plot, rs in sorted(groups.items()):
        n = [float(r["n_bunch"]) for r in rs]
        w = [float(r["median_box_px"]) for r in rs if r.get("median_box_px")]
        html.append("<tr><td>%s</td><td>%d</td><td>%.2f</td><td>%.1f</td><td>%s</td></tr>" % (
            plot, len(rs), sum(n) / len(n), statistics.median(n),
            "%.0f" % statistics.median(w) if w else "-"))
    html.append("</table><p>Counts are per frame. Use analyze_yield.py to turn them into per-palm "
                "counts and validate them against field counts.</p><p><a href='/'>back</a></p>")
    return "".join(html)


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ArecaCam</title>
<style>body{font-family:sans-serif;margin:0;background:#111;color:#eee}img{width:100%;display:block}
.p{padding:10px}button{font-size:18px;padding:12px 16px;margin:4px 2px;border:0;border-radius:8px}
input{font-size:16px;padding:8px;width:90px}pre{white-space:pre-wrap}a{color:#8cf}</style></head><body>
<img id="im" src="/last.jpg"><div class="p">
Plot <input id="plot" value="P01"> Every <input id="iv" type="number" value="2" step="0.5" min="0.5"> s<br>
<button style="background:#2e7d32;color:#fff" onclick="setc(true)">START</button>
<button style="background:#c62828;color:#fff" onclick="setc(false)">STOP</button>
<a href="/summary">summary</a><pre id="st">...</pre></div><script>
function setc(c){fetch('/api/set',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({capture:c,plot:document.getElementById('plot').value,
interval_ms:Math.round(parseFloat(document.getElementById('iv').value)*1000)})}).then(poll)}
function poll(){fetch('/api/status').then(r=>r.json()).then(a=>{
document.getElementById('st').textContent=(a.capture?'CAPTURING':'idle')+'\\nframes: '+a.count+
'\\ndevice: '+a.device+' last seen '+a.last_seen+'\\npitch: '+a.pitch+' RSSI: '+a.rssi+
'\\nAI: '+a.detector+' queue: '+a.queue+' bunches in last frame: '+a.last_n+
'\\n'+a.last_small+'\\nserver time: '+a.server_time;
document.getElementById('im').src='/last.jpg?'+Date.now();});}
setInterval(poll,2000);poll();</script></body></html>"""


@app.get("/")
def index():
    return render_template_string(PAGE)


def main():
    global DETECT
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-image", help="run the detector on one photo and exit")
    ap.add_argument("--model", default=None, help="path to .onnx model (overrides ARECACAM_MODEL)")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    DETECT = load_detector(a.model)
    if a.test_image:
        if DETECT is None:
            raise SystemExit("no detector: give --model file.onnx (or set ARECACAM_FAKE_DETECT=1)")
        img = cv2.imread(a.test_image)
        if img is None:
            raise SystemExit("cannot read image " + a.test_image)
        dets = DETECT.detect(img)
        for d in dets:
            print(d)
        print("bunches found:", len(dets))
        cv2.imwrite("test_annotated.jpg", draw(img, dets))
        print("wrote test_annotated.jpg")
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    if DETECT is not None:
        threading.Thread(target=worker, daemon=True).start()
    print("data folder:", DATA_DIR, "| AI:", type(DETECT).__name__ if DETECT else "none")
    print("open http://<this-computer-ip>:%d on your phone" % a.port)
    app.run(host="0.0.0.0", port=a.port, threaded=True)


if __name__ == "__main__":
    main()
