"""Vision: motion/stability, change maps, legal-move matching, orientation.

The approach never needs to recognise piece types.  The game state is always
known, so each time the board settles after a hand was over it we compare the
new image with the reference image of the last known position and ask which
legal move best explains the pixels that changed.  Every candidate move is
turned into a predicted change mask using the camera model (a piece of known
height on a known square leans outward by a known amount), so tall pieces
spilling onto neighbouring squares don't confuse e2-e3 with e2-e4.
"""
import time

import cv2
import numpy as np
import chess

from .geometry import PIECE_HEIGHT

WORK_PPS = 48    # canvas resolution used for diffs
SCORE_PPS = 24   # resolution used for move scoring
MOTION_PPS = 12  # resolution used for motion detection


# --------------------------------------------------------------------- motion
class MotionMonitor:
    """Detects a hand over the board and when the scene has settled again."""

    def __init__(self, pixel_thresh=16, frac_on=0.004, stable_secs=0.9):
        self.pixel_thresh = pixel_thresh
        self.frac_on = frac_on
        self.stable_secs = stable_secs
        self.prev = None
        self.last_motion_t = 0.0
        self.had_motion = False
        self.level = 0.0

    def reset(self):
        self.prev = None
        self.had_motion = False

    def update(self, small_gray, t):
        g = cv2.GaussianBlur(small_gray, (3, 3), 0)
        just_settled = False
        if self.prev is not None and self.prev.shape == g.shape:
            d = cv2.absdiff(g, self.prev)
            frac = float((d > self.pixel_thresh).mean())
            self.level = 0.7 * self.level + 0.3 * frac
            if frac > self.frac_on:
                self.last_motion_t = t
                self.had_motion = True
        else:
            self.last_motion_t = t
        self.prev = g
        stable = (t - self.last_motion_t) >= self.stable_secs
        if stable and self.had_motion:
            self.had_motion = False
            just_settled = True
        return {"moving": not stable, "stable": stable, "just_settled": just_settled,
                "level": self.level}


# --------------------------------------------------------------------- watermark
class WatermarkFinder:
    """Finds the moving 'using droidcam.app' text of the free DroidCam app.

    The text jumps to random places, so a jump between two snapshots would
    look like pieces changing.  We locate it by template matching on a
    bright-thin-stroke (top-hat) map and mask that strip out of the diff.
    """

    def __init__(self, path=None, threshold=0.34):
        from pathlib import Path
        path = path or Path(__file__).with_name("assets") / "droidcam_watermark.png"
        tpl = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        self.tpl = None if tpl is None else tpl.astype(np.float32)
        self.threshold = threshold
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self._scaled = {}

    def find(self, frame):
        """Return (x0, y0, x1, y1) of the watermark in image pixels, or None."""
        if self.tpl is None or frame is None:
            return None
        w = frame.shape[1]
        tpl = self._scaled.get(w)
        if tpl is None:
            s = w / 1280.0
            tpl = self.tpl if abs(s - 1) < 1e-3 else cv2.resize(self.tpl, None, fx=s, fy=s)
            self._scaled[w] = tpl
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, self.kernel).astype(np.float32)
        if th.shape[0] < tpl.shape[0] or th.shape[1] < tpl.shape[1]:
            return None
        r = cv2.matchTemplate(th, tpl, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx < self.threshold:
            return None
        pad = 6
        x0, y0 = loc
        return (x0 - pad, y0 - pad, x0 + tpl.shape[1] + pad, y0 + tpl.shape[0] + pad)

    @staticmethod
    def canvas_mask(box, geom, pps):
        """Warp an image-space box into the canvas as a boolean mask."""
        n = geom.canvas_size(pps)
        if box is None:
            return np.zeros((n, n), bool)
        x0, y0, x1, y1 = box
        pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
        q = cv2.perspectiveTransform(pts, geom.canvas_matrix(pps)).reshape(-1, 2)
        m = np.zeros((n, n), np.uint8)
        cv2.fillConvexPoly(m, np.int32(np.round(q)), 1)
        return m.astype(bool)


# --------------------------------------------------------------------- change map
def _lab(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


def _texture(L):
    Lb = cv2.GaussianBlur(L, (3, 3), 0)
    gx = cv2.Sobel(Lb, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(Lb, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.GaussianBlur(cv2.magnitude(gx, gy), (0, 0), 2.0)


def _align_shift(ref_L, cur_L):
    """Small translation that best aligns cur to ref (phone wobble)."""
    a = cv2.resize(ref_L, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    b = cv2.resize(cur_L, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(a, b, warp, cv2.MOTION_TRANSLATION,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4),
                                       None, 3)
    except cv2.error:
        return 0.0, 0.0
    dx, dy = float(warp[0, 2]) * 2, float(warp[1, 2]) * 2
    if abs(dx) > 8 or abs(dy) > 8:
        return 0.0, 0.0
    return dx, dy


def change_map(ref, cur, valid, t0=14.0, t1=40.0, ignore=None):
    """Per-pixel change in [0,1] between two warped canvases."""
    if ignore is not None:
        valid = valid & ~ignore
    a = _lab(ref)
    b = _lab(cur)
    dx, dy = _align_shift(a[..., 0], b[..., 0])
    if dx or dy:
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        b = cv2.warpAffine(b, M, (b.shape[1], b.shape[0]), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
    m = valid
    ga = np.median(a[..., 0][m])
    gb = np.median(b[..., 0][m])
    if gb > 1:
        b[..., 0] *= ga / gb
    for ch in (1, 2):
        b[..., ch] += np.median(a[..., ch][m]) - np.median(b[..., ch][m])
    dL = b[..., 0] - a[..., 0]
    dA = b[..., 1] - a[..., 1]
    dB = b[..., 2] - a[..., 2]
    dc = np.sqrt((0.5 * dL) ** 2 + dA ** 2 + dB ** 2)
    dg = np.abs(_texture(b[..., 0]) - _texture(a[..., 0]))
    d = np.maximum(dc, 0.8 * dg)
    D = np.clip((d - t0) / (t1 - t0), 0, 1)
    D[~m] = 0
    D = cv2.medianBlur((D * 255).astype(np.uint8), 5).astype(np.float32) / 255.0
    return D, {"shift": [round(dx, 2), round(dy, 2)]}


# --------------------------------------------------------------------- moves
def move_changes(board, move):
    """(square, piece_type) entries whose appearance changes when `move` is played."""
    piece = board.piece_at(move.from_square)
    entries = [(move.from_square, piece.piece_type)]
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if chess.square_file(move.to_square) > chess.square_file(move.from_square):
            rook_from, rook_to = chess.square(7, rank), chess.square(5, rank)
            king_to = chess.square(6, rank)
        else:
            rook_from, rook_to = chess.square(0, rank), chess.square(3, rank)
            king_to = chess.square(2, rank)
        entries += [(king_to, chess.KING), (rook_from, chess.ROOK), (rook_to, chess.ROOK)]
        return entries
    entries.append((move.to_square, move.promotion or piece.piece_type))
    if board.is_en_passant(move):
        cap = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
        entries.append((cap, chess.PAWN))
    else:
        captured = board.piece_at(move.to_square)
        if captured:
            entries.append((move.to_square, captured.piece_type))
    return entries


def changed_squares(board, move):
    return sorted({sq for sq, _ in move_changes(board, move)})


class MoveMatcher:
    """Scores every legal move against the change map, square by square.

    For each square a move touches we take the mean change inside the predicted
    footprint of the tallest piece involved there.  A real move shows change on
    *every* one of its squares, so the weakest square's evidence is the key
    number: e2-e3 vs e2-e4 differ exactly in whether e3 or e4 changed.
    """
    BETA = 0.12        # per-square evidence below this counts against a move
    MIN_EVIDENCE = 0.15
    MIN_EXPLAINED = 0.45

    def __init__(self, geom):
        self.geom = geom
        self.sq_px = SCORE_PPS * SCORE_PPS

    def _squares(self, board, move):
        per = {}
        for sq, pt in move_changes(board, move):
            per[sq] = max(per.get(sq, 0.0), PIECE_HEIGHT[pt])
        return per

    def square_levels(self, D24):
        out = {}
        for sq in chess.SQUARES:
            disk = self.geom.base_disk(sq, SCORE_PPS, 0.32)
            out[chess.square_name(sq)] = round(float(D24[disk].mean()), 3)
        return out

    def evaluate(self, board, D, expected=None, promotion=chess.QUEEN, clf_probs=None, clf_fn=None):
        n = self.geom.canvas_size(SCORE_PPS)
        D24 = cv2.resize(D, (n, n), interpolation=cv2.INTER_AREA)
        total = float(D24.sum()) / self.sq_px
        result = {"total_change": round(total, 3), "candidates": [], "best": None,
                  "accepted": False, "reason": "", "squares": self.square_levels(D24),
                  "clf_probs": None}
        if total < 0.3:
            result["reason"] = "no_change"
            return result
        if clf_probs is None and clf_fn is not None:
            clf_probs = clf_fn()
        result["clf_probs"] = clf_probs

        if clf_probs is not None:
            from . import dataset
            from .classifier import square_match

        scored = []
        for mv in board.legal_moves:
            if mv.promotion and mv.promotion != promotion:
                continue
            per = self._squares(board, mv)
            evs, union = [], None
            for sq, h in per.items():
                f = self.geom.footprint(sq, h, SCORE_PPS)
                evs.append(float(D24[f].mean()))
                union = f if union is None else (union | f)
            explained = float(D24[union].sum()) / self.sq_px
            pix_score = sum(e - self.BETA for e in evs)
            clf_min, clf_mean = None, None
            score = pix_score
            if clf_probs is not None:
                b2 = board.copy()
                b2.push(mv)
                clf_evs = [square_match(clf_probs[sq], dataset.label_for(b2.piece_at(sq))) for sq in per]
                clf_min = min(clf_evs)
                clf_mean = sum(clf_evs) / len(clf_evs)
                score = pix_score + 0.85 * (clf_mean - 0.5) * len(evs)
            scored.append({"move": mv, "score": score, "pix_score": pix_score,
                           "min_ev": min(evs), "explained": explained,
                           "clf_min": clf_min, "clf_mean": clf_mean})
        if not scored:
            result["reason"] = "no_legal_moves"
            return result
        scored.sort(key=lambda r: r["score"], reverse=True)
        best = scored[0]
        runner = scored[1] if len(scored) > 1 else None
        frac = best["explained"] / max(total, 1e-6)
        result["candidates"] = [
            {"uci": r["move"].uci(), "san": board.san(r["move"]), "score": round(r["score"], 3),
             "coverage": round(r["min_ev"], 3),
             **({"clf": round(r["clf_min"], 2)} if r["clf_min"] is not None else {})}
            for r in scored[:4]]
        result["best"] = best["move"]
        result["residual"] = round(total - best["explained"], 3)
        result["explained_frac"] = round(frac, 3)
        result["margin"] = round(best["score"] - (runner["score"] if runner else -1.0), 3)

        clf_ok = (best["clf_min"] is not None and best["clf_min"] >= 0.65 and best["clf_mean"] >= 0.75)
        if expected is not None and best["move"] == expected:
            ok = (best["min_ev"] >= 0.10 and frac >= 0.35) or (clf_ok and best["min_ev"] >= 0.05)
            result["accepted"] = bool(ok)
            result["reason"] = "ok" if ok else "weak"
            return result
        clear_winner = (runner is None or runner["min_ev"] < 0.6 * best["min_ev"]
                        or result["margin"] >= 0.25
                        or (clf_ok and (runner["clf_min"] is None or best["clf_min"] - runner["clf_min"] >= 0.25)))
        min_ev_req = 0.06 if clf_ok else (0.22 if (best["clf_min"] is not None and best["clf_min"] < 0.35) else self.MIN_EVIDENCE)
        min_exp_req = 0.30 if clf_ok else self.MIN_EXPLAINED
        if best["min_ev"] < min_ev_req:
            result["reason"] = "weak"
        elif not clear_winner:
            result["reason"] = "ambiguous"
        elif frac < min_exp_req:
            result["reason"] = "extra_changes"
        else:
            result["accepted"] = True
            result["reason"] = "ok"
        return result


# --------------------------------------------------------------------- orientation
def detect_orientation(canvas, geom):
    """Find which side White is on, assuming the starting position is set up.

    Works in raw board coordinates (independent of the current rotation):
    the empty middle four lines show a clean checker pattern, the four
    occupied lines don't, and White's pieces are brighter than Black's.
    Returns (rotation, confidence 0..1, details).
    """
    pps = WORK_PPS
    lab = _lab(canvas)
    n = canvas.shape[0]
    feats = np.zeros((8, 8, 3), np.float32)
    from .geometry import MARGIN
    for row in range(8):
        for col in range(8):
            cxp = int((col + 0.5 + MARGIN) * pps)
            cyp = int((row + 0.5 + MARGIN) * pps)
            r = int(0.28 * pps)
            patch = lab[max(0, cyp - r):min(n, cyp + r), max(0, cxp - r):min(n, cxp + r)]
            feats[row, col] = patch.reshape(-1, 3).mean(axis=0)

    def axis_score(occupied_lines, along_rows):
        empty_lines = [2, 3, 4, 5]
        cells_e, cells_o = [], []
        for a in range(8):
            for b in range(8):
                row, col = (a, b) if along_rows else (b, a)
                (cells_e if a in empty_lines else cells_o).append((row, col))
        par = lambda rc: (rc[0] + rc[1]) % 2
        mu = {}
        for p in (0, 1):
            vals = np.array([feats[r, c] for (r, c) in cells_e if par((r, c)) == p])
            mu[p] = vals.mean(axis=0)
        resid_e = np.array([np.linalg.norm(feats[r, c] - mu[par((r, c))]) for (r, c) in cells_e])
        sigma = resid_e.mean() + 1.0
        dev_o = np.array([np.linalg.norm(feats[r, c] - mu[par((r, c))]) for (r, c) in cells_o])
        contrast = abs(mu[0][0] - mu[1][0]) / sigma
        return dev_o.mean() / sigma, contrast, mu

    s_rows, c_rows, mu_rows = axis_score([0, 1, 6, 7], True)
    s_cols, c_cols, mu_cols = axis_score([0, 1, 6, 7], False)
    along_rows = s_rows >= s_cols
    mu = mu_rows if along_rows else mu_cols
    axis_ratio = max(s_rows, s_cols) / (min(s_rows, s_cols) + 1e-6)

    def side_brightness(lines):
        vals = []
        for a in lines:
            for b in range(8):
                row, col = (a, b) if along_rows else (b, a)
                vals.append(feats[row, col][0] - mu[(row + col) % 2][0])
        return float(np.mean(vals))

    def side_occupancy(lines):
        """How unlike empty squares the given two lines look (≈1 when empty)."""
        devs, base = [], []
        for a in range(8):
            for b in range(8):
                row, col = (a, b) if along_rows else (b, a)
                d = np.linalg.norm(feats[row, col] - mu[(row + col) % 2])
                (devs if a in lines else base if a in (2, 3, 4, 5) else []).append(d)
        return float(np.mean(devs) / (np.mean(base) + 1.0))

    occ_low, occ_high = side_occupancy([0, 1]), side_occupancy([6, 7])
    low = side_brightness([0, 1])    # top rows / left cols
    high = side_brightness([6, 7])   # bottom rows / right cols
    if along_rows:
        rotation = 0 if high > low else 2
    else:
        rotation = 3 if high > low else 1
    diff = abs(high - low)
    both_sides = float(np.clip((min(occ_low, occ_high) - 1.6) / 1.4, 0, 1))
    confidence = float(min(1.0, diff / 25.0) * min(1.0, (axis_ratio - 1.0) / 0.5) * both_sides)
    details = {"axis": "rows" if along_rows else "cols", "axis_ratio": round(float(axis_ratio), 2),
               "occupancy": [round(occ_low, 2), round(occ_high, 2)],
               "side_diff": round(float(diff), 1),
               "checker_contrast": round(float(max(c_rows, c_cols)), 2)}
    return rotation, confidence, details


def save_debug(dirpath, ref, cur, D, tag):
    try:
        dirpath.mkdir(parents=True, exist_ok=True)
        heat = cv2.applyColorMap((D * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        strip = np.hstack([ref, cur, heat])
        stamp = time.strftime("%H%M%S")
        cv2.imwrite(str(dirpath / f"{stamp}_{tag}.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 80])
        files = sorted(dirpath.glob("*.jpg"))
        for f in files[:-60]:
            f.unlink(missing_ok=True)
    except OSError:
        pass
