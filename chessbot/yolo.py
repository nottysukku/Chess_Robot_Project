"""Pretrained YOLOv8 chess-piece detector run through onnxruntime (no PyTorch needed).

Default model: NAKSTStudio/yolov8m-chess-piece-detection (AGPL-3.0), downloaded to
models/nakst_yolov8m/best.onnx.  Classes: board + 12 piece types.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import chess

from . import config

MODEL_DIR = config.ROOT / "models" / "nakst_yolov8m"

NAME_TO_PIECE = {
    "white_king": chess.Piece(chess.KING, chess.WHITE), "white_queen": chess.Piece(chess.QUEEN, chess.WHITE),
    "white_rook": chess.Piece(chess.ROOK, chess.WHITE), "white_bishop": chess.Piece(chess.BISHOP, chess.WHITE),
    "white_knight": chess.Piece(chess.KNIGHT, chess.WHITE), "white_pawn": chess.Piece(chess.PAWN, chess.WHITE),
    "black_king": chess.Piece(chess.KING, chess.BLACK), "black_queen": chess.Piece(chess.QUEEN, chess.BLACK),
    "black_rook": chess.Piece(chess.ROOK, chess.BLACK), "black_bishop": chess.Piece(chess.BISHOP, chess.BLACK),
    "black_knight": chess.Piece(chess.KNIGHT, chess.BLACK), "black_pawn": chess.Piece(chess.PAWN, chess.BLACK),
}


def annotate(img, dets):
    out = img.copy()
    for d in dets:
        x0, y0, x1, y1 = (int(v) for v in d["box"])
        name = d["name"]
        col = (80, 220, 80) if name.startswith("white") else (60, 60, 240) if name.startswith("black") else (255, 190, 0)
        cv2.rectangle(out, (x0, y0), (x1, y1), col, 2)
        label = f'{name.replace("white_", "W ").replace("black_", "B ")} {d["conf"]:.2f}'
        cv2.putText(out, label, (x0, max(14, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, (x0, max(14, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return out


def available(model_dir=MODEL_DIR):
    return (Path(model_dir) / "best.onnx").exists() and (Path(model_dir) / "config.json").exists()


class YoloPieces:
    def __init__(self, model_dir=MODEL_DIR):
        import onnxruntime as ort
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text())
        self.names = {int(k): v for k, v in cfg["id2label"].items()}
        self.size = int(cfg.get("image_size", 640))
        self.sess = ort.InferenceSession(str(model_dir / "best.onnx"), providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name

    def detect(self, img, conf=0.25, iou=0.5):
        """Return list of dicts {name, conf, box:(x0,y0,x1,y1)} in image pixels."""
        h, w = img.shape[:2]
        s = self.size / max(h, w)
        nw, nh = int(round(w * s)), int(round(h * s))
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        dx, dy = (self.size - nw) // 2, (self.size - nh) // 2
        pad[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        x = cv2.cvtColor(pad, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        out = self.sess.run(None, {self.input: x})[0][0]          # (4+nc, 8400)
        boxes, scores = out[:4].T.copy(), out[4:].T
        if boxes.max() <= 2.0:          # some exports give normalised boxes
            boxes *= self.size
        cls = scores.argmax(1)
        cf = scores.max(1)
        keep = cf >= conf
        boxes, cls, cf = boxes[keep], cls[keep], cf[keep]
        if not len(cf):
            return []
        xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                         boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], 1)
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - dx) / s
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - dy) / s
        idx = cv2.dnn.NMSBoxes([[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy],
                               cf.tolist(), conf, iou)
        idx = np.array(idx).reshape(-1)
        return [{"name": self.names[int(cls[i])], "conf": float(cf[i]),
                 "box": tuple(float(v) for v in xyxy[i])} for i in idx]
