"""Overlays for the live camera view and the top-down view."""
import cv2
import numpy as np
import chess

from .geometry import MARGIN

ORANGE = (0, 140, 240)
GREEN = (68, 158, 47)
BLUE = (230, 160, 40)
GRID = (120, 220, 120)
RED = (60, 60, 230)


def _fill(img, poly, color, alpha):
    over = img.copy()
    cv2.fillConvexPoly(over, np.int32(np.round(poly)), color, cv2.LINE_AA)
    cv2.addWeighted(over, alpha, img, 1 - alpha, 0, img)


def _arrow(img, p0, p1, color, thick):
    p0 = tuple(int(round(v)) for v in p0)
    p1 = tuple(int(round(v)) for v in p1)
    cv2.arrowedLine(img, p0, p1, (20, 20, 20), thick + 4, cv2.LINE_AA, tipLength=0.25)
    cv2.arrowedLine(img, p0, p1, color, thick, cv2.LINE_AA, tipLength=0.25)


def _label(img, text, org, scale=0.55, color=(255, 255, 255)):
    org = (int(org[0]), int(org[1]))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _status_pill(img, ov):
    text, color = None, None
    if ov.get("moving"):
        text, color = "HAND ON BOARD", (40, 170, 255)
    elif ov.get("phase") == "execute":
        text, color = "MAKE THE ENGINE'S MOVE", ORANGE
    elif ov.get("phase") == "human":
        text, color = "YOUR MOVE", GREEN
    elif ov.get("phase") == "thinking":
        text, color = "THINKING...", (200, 200, 200)
    if not text:
        return
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    x, y = 14, 14
    cv2.rectangle(img, (x, y), (x + tw + 24, y + th + 18), (25, 25, 25), -1)
    cv2.circle(img, (x + 12, y + (th + 18) // 2), 5, color, -1, cv2.LINE_AA)
    cv2.putText(img, text, (x + 22, y + th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                cv2.LINE_AA)


def render_live(frame, geom, ov):
    img = frame.copy()
    if geom is None:
        _label(img, "Board not calibrated - click Calibrate", (20, 40), 0.8, (0, 220, 255))
        return img
    # grid
    for i in range(9):
        p = geom.to_image([[i, 0], [i, 8], [0, i], [8, i]])
        thick = 2 if i in (0, 8) else 1
        cv2.line(img, tuple(np.int32(p[0])), tuple(np.int32(p[1])), GRID, thick, cv2.LINE_AA)
        cv2.line(img, tuple(np.int32(p[2])), tuple(np.int32(p[3])), GRID, thick, cv2.LINE_AA)
    # coordinates along White's edge and left edge
    for f in range(8):
        a = geom.center_board(chess.square(f, 0))
        b = geom.center_board(chess.square(f, 1))
        pos = np.array(a) + 0.78 * (np.array(a) - np.array(b))
        q = geom.to_image([pos])[0]
        _label(img, "abcdefgh"[f], (q[0] - 5, q[1] + 5), 0.55, (120, 240, 255))
    for r in range(8):
        a = geom.center_board(chess.square(0, r))
        b = geom.center_board(chess.square(1, r))
        pos = np.array(a) + 0.78 * (np.array(a) - np.array(b))
        q = geom.to_image([pos])[0]
        _label(img, str(r + 1), (q[0] - 5, q[1] + 5), 0.55, (120, 240, 255))
    # squares that changed in the last check
    for name in ov.get("hot", [])[:8]:
        _fill(img, geom.square_polygon_image(chess.parse_square(name)), (0, 200, 255), 0.18)
    mv = ov.get("pending")
    if mv is not None:
        _fill(img, geom.square_polygon_image(mv.from_square), ORANGE, 0.40)
        _fill(img, geom.square_polygon_image(mv.to_square), GREEN, 0.45)
        _arrow(img, geom.square_center_image(mv.from_square), geom.square_center_image(mv.to_square),
               ORANGE, 5)
    hint = ov.get("hint")
    if hint is not None:
        _fill(img, geom.square_polygon_image(hint.to_square), BLUE, 0.30)
        _arrow(img, geom.square_center_image(hint.from_square), geom.square_center_image(hint.to_square),
               BLUE, 4)
    _status_pill(img, ov)
    return img


def render_topdown(canvas, geom, ov, out_size=640):
    pps = canvas.shape[0] / (8 + 2 * MARGIN)
    img = canvas.copy()
    for _ in range(geom.rotation):          # turn so White is at the bottom
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    m = MARGIN * pps

    def cell_poly(sq):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        x0, y0 = m + f * pps, m + (7 - r) * pps
        return np.array([[x0, y0], [x0 + pps, y0], [x0 + pps, y0 + pps], [x0, y0 + pps]])

    def center(sq):
        return cell_poly(sq).mean(axis=0)

    for i in range(9):
        a = int(round(m + i * pps))
        cv2.line(img, (a, int(m)), (a, int(m + 8 * pps)), GRID, 1, cv2.LINE_AA)
        cv2.line(img, (int(m), a), (int(m + 8 * pps), a), GRID, 1, cv2.LINE_AA)
    for f in range(8):
        _label(img, "abcdefgh"[f], (m + (f + 0.42) * pps, m + 8 * pps + 0.45 * pps), 0.5, (120, 240, 255))
    for r in range(8):
        _label(img, str(r + 1), (m - 0.4 * pps, m + (7 - r + 0.6) * pps), 0.5, (120, 240, 255))
    for name in ov.get("hot", [])[:8]:
        _fill(img, cell_poly(chess.parse_square(name)), (0, 200, 255), 0.2)
    mv = ov.get("pending")
    if mv is not None:
        _fill(img, cell_poly(mv.from_square), ORANGE, 0.4)
        _fill(img, cell_poly(mv.to_square), GREEN, 0.45)
        _arrow(img, center(mv.from_square), center(mv.to_square), ORANGE, 4)
    hint = ov.get("hint")
    if hint is not None:
        _arrow(img, center(hint.from_square), center(hint.to_square), BLUE, 3)
    _status_pill(img, ov)
    if img.shape[0] != out_size:
        img = cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return img
