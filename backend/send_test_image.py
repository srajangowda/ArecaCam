#!/usr/bin/env python3
"""Pretend to be the ESP32-CAM: send a JPEG to the ArecaCam App a few times."""
import sys
import time
import urllib.request

path = sys.argv[1]
base = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000"
count = int(sys.argv[3]) if len(sys.argv) > 3 else 3
data = open(path, "rb").read()
for i in range(count):
    req = urllib.request.Request(
        base + "/upload", data=data, method="POST",
        headers={"Content-Type": "image/jpeg", "X-Device": "cam1", "X-Plot": "P01",
                 "X-Seq": str(i), "X-Pitch": "45.0", "X-RSSI": "-60"})
    with urllib.request.urlopen(req) as r:
        print("frame", i, "-> HTTP", r.status, "| reply:", r.read().decode())
    time.sleep(1)
