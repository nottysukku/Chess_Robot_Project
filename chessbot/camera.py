"""Threaded camera reader with auto-reconnect.

The default source is the DroidCam app on the phone, reached over the USB
cable through `adb forward tcp:4747 tcp:4747`.
"""
import re
import subprocess
import threading
import time
import urllib.request

import cv2

from . import config


def default_gateways():
    """IPv4 default gateways (when the PC is on the phone's hotspot, that's the phone)."""
    try:
        out = subprocess.run(["ipconfig"], capture_output=True, text=True, timeout=6).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gws, take_next = [], False
    for line in out.splitlines():
        if "Default Gateway" in line or take_next:
            part = line.split(":", 1)[-1].strip() if "Default Gateway" in line else line.strip()
            take_next = "Default Gateway" in line and not part
            if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", part) and part not in gws:
                gws.append(part)
    return gws


def probe_droidcam(url, timeout=2.5):
    """'ok' if the URL serves an MJPEG stream, 'busy' if DroidCam has another viewer, else None."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            ctype = r.headers.get("Content-Type", "")
            if "multipart" in ctype:
                return "ok"
            body = r.read(2000).decode("utf-8", "ignore")
            return "busy" if "Busy" in body else None
    except (OSError, ValueError):
        return None


def adb_forward(port=config.DROIDCAM_PORT):
    """Forward the DroidCam port over USB. Returns (ok, message)."""
    adb = config.find_adb()
    if not adb:
        return False, "adb not found"
    try:
        out = subprocess.run([adb, "devices"], capture_output=True, text=True, timeout=8)
        lines = [l for l in out.stdout.splitlines()[1:] if l.strip()]
        if not lines:
            return False, "phone not visible to adb (check cable / USB debugging)"
        if "unauthorized" in lines[0]:
            return False, "tap 'Allow USB debugging' on the phone"
        subprocess.run([adb, "forward", f"tcp:{port}", f"tcp:{port}"],
                       capture_output=True, text=True, timeout=8)
        return True, "forwarded"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"adb error: {exc}"


class Camera(threading.Thread):
    def __init__(self, source):
        super().__init__(daemon=True)
        self.source = source
        self._lock = threading.Lock()
        self._frame = None
        self._seq = 0
        self._t = 0.0
        self._stop = threading.Event()
        self.status = {"connected": False, "fps": 0.0, "size": None,
                       "message": "starting", "source": str(source)}

    # -- public -------------------------------------------------------
    def latest(self):
        with self._lock:
            return self._frame, self._seq, self._t

    def stop(self):
        self._stop.set()

    def set_source(self, source):
        self.source = source
        self.status["source"] = str(source)
        self._reopen = True

    # -- internals ----------------------------------------------------
    def _resolve_auto(self):
        """Try DroidCam over Wi-Fi (phone hotspot = gateway) first, then over USB via adb."""
        busy = False
        for gw in default_gateways():
            url = f"http://{gw}:{config.DROIDCAM_PORT}/video"
            res = probe_droidcam(url)
            if res == "ok":
                return url, "Wi-Fi"
            busy |= res == "busy"
        ok, msg = adb_forward()
        if ok:
            url = config.DEFAULT_CAMERA
            res = probe_droidcam(url)
            if res == "ok":
                return url, "USB"
            busy |= res == "busy"
        if busy:
            self.status["message"] = "DroidCam is busy — close other viewers (browser tab / DroidCam PC client)"
        else:
            self.status["message"] = "DroidCam not found — open the DroidCam app on the phone"
        return None, None

    def _open(self):
        src = self.source
        if src == "auto":
            url, link = self._resolve_auto()
            if not url:
                return None
            self.status["source"] = f"{url} ({link})"
            src = url
            time.sleep(1.6)  # DroidCam serves one viewer; give it time to drop the probe
        elif isinstance(src, str) and src.isdigit():
            src = int(src)
        if isinstance(src, int):
            return cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if f":{config.DROIDCAM_PORT}" in src and ("127.0.0.1" in src or "localhost" in src):
            ok, msg = adb_forward()
            if not ok:
                self.status["message"] = msg
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000]
        return cv2.VideoCapture(src, cv2.CAP_FFMPEG, params)

    def run(self):
        self._reopen = False
        while not self._stop.is_set():
            cap = self._open()
            if not cap or not cap.isOpened():
                self.status.update(connected=False)
                if self.status["message"] in ("starting", "streaming", "stream lost"):
                    self.status["message"] = "waiting for camera (is DroidCam open on the phone?)"
                time.sleep(1.5)
                continue
            self.status.update(message="streaming")
            frames, t_fps = 0, time.time()
            fails = 0
            while not self._stop.is_set() and not self._reopen:
                ok, frame = cap.read()
                if not ok or frame is None:
                    fails += 1
                    if fails > 10:
                        break
                    time.sleep(0.05)
                    continue
                fails = 0
                now = time.time()
                with self._lock:
                    self._frame = frame
                    self._seq += 1
                    self._t = now
                frames += 1
                if now - t_fps >= 1.0:
                    self.status.update(connected=True, fps=round(frames / (now - t_fps), 1),
                                       size=[frame.shape[1], frame.shape[0]])
                    frames, t_fps = 0, now
            cap.release()
            self._reopen = False
            self.status.update(connected=False, fps=0.0, message="stream lost")
            time.sleep(1.0)
