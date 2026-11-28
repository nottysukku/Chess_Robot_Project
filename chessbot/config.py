"""Paths, defaults and small JSON helpers."""
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CALIBRATION_FILE = ROOT / "calibration.json"
SETTINGS_FILE = ROOT / "settings.json"
STOCKFISH_PATH = ROOT / "stockfish" / "stockfish-windows-x86-64-avx2.exe"
DATASET_DIR = ROOT / "piece_dataset"
DEBUG_DIR = ROOT / "debug"

# DroidCam on the phone serves MJPEG on port 4747. Over USB we forward that
# port with adb, so the stream is reachable on localhost.
DROIDCAM_PORT = 4747
DEFAULT_CAMERA = f"http://127.0.0.1:{DROIDCAM_PORT}/video"

WEB_PORT = 5050

DEFAULT_SETTINGS = {
    "camera": "auto",             # "auto" (DroidCam Wi-Fi, then USB), a URL, or a webcam index
    "engine_level": 5,            # Stockfish "Skill Level" 0..20
    "human_color": "white",
    "coach": True,                # rate the human's moves
    "auto_orient": True,          # detect which side White is on at game start
    "collect_training_data": False,  # save labelled square crops during games
    "save_debug_images": True,
}


def find_adb():
    exe = shutil.which("adb")
    if exe:
        return exe
    local = os.environ.get("LOCALAPPDATA", "")
    cand = Path(local) / "Android" / "Sdk" / "platform-tools" / "adb.exe"
    return str(cand) if cand.exists() else None


def load_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def save_json(path, data):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, path)


def load_settings():
    data = dict(DEFAULT_SETTINGS)
    data.update(load_json(SETTINGS_FILE, {}) or {})
    return data


def save_settings(settings):
    save_json(SETTINGS_FILE, settings)
