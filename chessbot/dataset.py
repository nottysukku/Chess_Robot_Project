"""Guided capture of labelled square crops for a piece classifier.

All photos come from the phone on its stand, in the exact pose used for
play.  The app crops each of the 64 squares itself (base at the bottom, head
at the top, following the camera lean) and files the crop under the right
label in piece_dataset/{train,val}/<label>/, matching train_piece_classifier.py.
"""
import random
import time

import chess
import chess.svg
import cv2

from . import config

CLASSES = ["wp", "wn", "wb", "wr", "wq", "wk", "bp", "bn", "bb", "br", "bq", "bk", "empty"]
BACK = "RNBQKBNR"


def _sideways(white_files, black_files):
    """White back rank on one file, pawns next to it; Black likewise on the other side."""
    grid = [["" for _ in range(8)] for _ in range(8)]  # [rank][file]
    (wb, wp), (bb, bp) = white_files, black_files
    for rank in range(8):
        grid[rank][wb] = BACK[rank]
        grid[rank][wp] = "P"
        grid[rank][bb] = BACK[rank].lower()
        grid[rank][bp] = "p"
    rows = []
    for rank in range(7, -1, -1):
        row, empty = "", 0
        for f in range(8):
            c = grid[rank][f]
            if c:
                row += (str(empty) if empty else "") + c
                empty = 0
            else:
                empty += 1
        rows.append(row + (str(empty) if empty else ""))
    return "/".join(rows)


PLAN = [
    {"id": "empty", "title": "1. Empty board",
     "fen": "8/8/8/8/8/8/8/8",
     "how": "Take every piece off the board. Teaches what empty light and dark squares look like."},
    {"id": "start", "title": "2. Starting position",
     "fen": chess.STARTING_BOARD_FEN,
     "how": "Normal starting setup, White on its usual side."},
    {"id": "swapped", "title": "3. Colours swapped",
     "fen": "RNBQKBNR/PPPPPPPP/8/8/8/8/pppppppp/rnbqkbnr",
     "how": "White pieces on Black's two back ranks, Black pieces on White's. Each piece is seen leaning the other way."},
    {"id": "middle", "title": "4. Armies in the middle",
     "fen": "8/8/pppppppp/rnbqkbnr/RNBQKBNR/PPPPPPPP/8/8",
     "how": "White pawns on rank 3, White pieces on rank 4, Black pieces on rank 5, Black pawns on rank 6."},
    {"id": "middle_swapped", "title": "5. Middle, swapped",
     "fen": "8/8/PPPPPPPP/RNBQKBNR/rnbqkbnr/pppppppp/8/8",
     "how": "Black pawns on rank 3, Black pieces on rank 4, White pieces on rank 5, White pawns on rank 6."},
    {"id": "side_a", "title": "6. Sideways (White on a/b files)",
     "fen": _sideways((0, 1), (7, 6)),
     "how": "White's back-rank pieces down the a-file (rook on a1 … rook on a8), pawns on the b-file. "
            "Black's pieces down the h-file, pawns on the g-file."},
    {"id": "side_h", "title": "7. Sideways (White on h/g files)",
     "fen": _sideways((7, 6), (0, 1)),
     "how": "Mirror of step 6: White's pieces down the h-file with pawns on g; Black's down the a-file with pawns on b."},
    {"id": "shifted", "title": "8. Shifted one file",
     "fen": "rrnbqkbn/pppppppp/8/8/8/8/PPPPPPPP/RRNBQKBN",
     "how": "Starting position but every piece moved one square toward the h-file (the h-file pieces wrap to the a-file). "
            "Now each piece stands on the opposite square colour."},
]


def step_by_id(step_id):
    return next((s for s in PLAN if s["id"] == step_id), None)


def label_for(piece):
    if piece is None:
        return "empty"
    return ("w" if piece.color == chess.WHITE else "b") + piece.symbol().lower()


def _overlaps(poly, box):
    if box is None:
        return False
    x0, y0, x1, y1 = box
    return not (poly[:, 0].max() < x0 or poly[:, 0].min() > x1 or
                poly[:, 1].max() < y0 or poly[:, 1].min() > y1)


def save_crops(frame, geom, base_board, tag, empty_keep=1.0, val_frac=0.15, skip_box=None):
    """Save one 96x96 crop per square; squares under the DroidCam watermark are skipped."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    saved = 0
    for sq in chess.SQUARES:
        if _overlaps(geom.square_polygon_image(sq), skip_box):
            continue
        label = label_for(base_board.piece_at(sq))
        if label == "empty" and random.random() > empty_keep:
            continue
        split = "val" if random.random() < val_frac else "train"
        d = config.DATASET_DIR / split / label
        d.mkdir(parents=True, exist_ok=True)
        crop = geom.square_crop(frame, sq, 96)
        cv2.imwrite(str(d / f"{label}_{tag}_{stamp}_{chess.square_name(sq)}.png"), crop)
        saved += 1
    return saved


def counts():
    out = {}
    for c in CLASSES:
        n = 0
        for split in ("train", "val"):
            d = config.DATASET_DIR / split / c
            if d.exists():
                n += sum(1 for _ in d.glob("*.png"))
        out[c] = n
    return out


def diagram(step_id, size=260):
    step = step_by_id(step_id)
    if not step:
        return None
    return chess.svg.board(chess.BaseBoard(step["fen"]), size=size, coordinates=True,
                           colors={"square light": "#e9dfc9", "square dark": "#8a6f55",
                                   "margin": "#1b1f24", "coord": "#9aa4af"})
