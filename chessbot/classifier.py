"""Trained 13-class chess piece classifier (MobileNetV2 on user's piece_dataset).

Loads ``models/piece_classifier.keras`` (falling back to ``.h5``) and scores
squares directly from upright ``BoardGeometry.square_crop`` patches.
"""
import logging
import threading

import chess
import cv2
import numpy as np

from . import config, dataset

log = logging.getLogger("chessbot")

CLASSES = list(dataset.CLASSES)
IDX = {c: i for i, c in enumerate(CLASSES)}
WHITE_IDX = [i for i, c in enumerate(CLASSES) if c.startswith("w")]
BLACK_IDX = [i for i, c in enumerate(CLASSES) if c.startswith("b")]
EMPTY_IDX = IDX["empty"]

MODEL_KERAS = config.ROOT / "models" / "piece_classifier.keras"
MODEL_H5 = config.ROOT / "models" / "piece_classifier.h5"
IMG_SIZE = 96


def model_path():
    if MODEL_KERAS.exists():
        return MODEL_KERAS
    if MODEL_H5.exists():
        return MODEL_H5
    return None


def available():
    return model_path() is not None


def square_match(probs_row, expected_label):
    """Confidence in [0, 1] that a square's predicted distribution matches `expected_label`.

    Blends exact piece match (0.4) with empty/white/black group match (0.6) so
    rarely-sampled pieces (king/queen) still distinguish occupancy and colour cleanly.
    """
    p_exact = float(probs_row[IDX[expected_label]])
    if expected_label == "empty":
        p_group = float(probs_row[EMPTY_IDX])
    elif expected_label.startswith("w"):
        p_group = float(probs_row[WHITE_IDX].sum())
    else:
        p_group = float(probs_row[BLACK_IDX].sum())
    return 0.6 * p_group + 0.4 * p_exact


def board_agreement(board, probs):
    """Mean `square_match` across all 64 squares for `board`."""
    total = 0.0
    for sq in chess.SQUARES:
        total += square_match(probs[sq], dataset.label_for(board.piece_at(sq)))
    return total / 64.0


def find_move_from_board(board, probs, expected=None, promotion=chess.QUEEN):
    """Recover a legal move directly from 64-square classifier probabilities.

    Used as a fallback when pixel diff against `ref` is stale (e.g. `ref`
    captured before setup) or washed out by lighting drift.
    """
    from .vision import changed_squares

    base = board_agreement(board, probs)
    scored = []
    for mv in board.legal_moves:
        if mv.promotion and mv.promotion != promotion:
            continue
        b2 = board.copy()
        b2.push(mv)
        s = board_agreement(b2, probs)
        touched = [square_match(probs[sq], dataset.label_for(b2.piece_at(sq)))
                   for sq in changed_squares(board, mv)]
        scored.append({"move": mv, "score": s, "touched_min": min(touched)})
    if not scored:
        return {"move": None, "base": base, "board_matches": base >= 0.84}
    scored.sort(key=lambda r: r["score"], reverse=True)
    best = scored[0]
    runner = scored[1] if len(scored) > 1 else None

    if expected is not None:
        exp_row = next((r for r in scored if r["move"] == expected), None)
        if exp_row and exp_row["score"] >= 0.80 and exp_row["score"] > base + 0.015 and exp_row["touched_min"] >= 0.55:
            return {"move": expected, "score": exp_row["score"], "base": base, "board_matches": False}
        return {"move": None, "base": base, "board_matches": base >= 0.84}

    margin = best["score"] - (runner["score"] if runner else 0.0)
    ok = (best["score"] >= 0.80 and best["score"] > base + 0.015
          and margin >= 0.010 and best["touched_min"] >= 0.55)
    return {
        "move": best["move"] if ok else None,
        "score": best["score"],
        "base": base,
        "margin": margin,
        "board_matches": (not ok) and base >= 0.84 and best["score"] <= base + 0.008,
    }


LABEL_TO_PIECE = {
    "wp": chess.Piece(chess.PAWN, chess.WHITE),
    "wn": chess.Piece(chess.KNIGHT, chess.WHITE),
    "wb": chess.Piece(chess.BISHOP, chess.WHITE),
    "wr": chess.Piece(chess.ROOK, chess.WHITE),
    "wq": chess.Piece(chess.QUEEN, chess.WHITE),
    "wk": chess.Piece(chess.KING, chess.WHITE),
    "bp": chess.Piece(chess.PAWN, chess.BLACK),
    "bn": chess.Piece(chess.KNIGHT, chess.BLACK),
    "bb": chess.Piece(chess.BISHOP, chess.BLACK),
    "br": chess.Piece(chess.ROOK, chess.BLACK),
    "bq": chess.Piece(chess.QUEEN, chess.BLACK),
    "bk": chess.Piece(chess.KING, chess.BLACK),
}
WHITE_NON_KING = [IDX[c] for c in ("wp", "wn", "wb", "wr", "wq")]
BLACK_NON_KING = [IDX[c] for c in ("bp", "bn", "bb", "br", "bq")]


def infer_position(probs, turn=chess.WHITE):
    """Reconstruct the most likely legal chess position from (64, 13) probabilities.

    Enforces exactly 1 White King, 1 Black King (non-adjacent), and no pawns on
    ranks 1/8.  Returns dict with ``fen``, ``valid``, ``issue``, ``piece_count``,
    ``avg_conf``, and ``low_conf_squares``.
    """
    logp = np.log(np.clip(probs, 1e-6, 1.0))
    wk_idx, bk_idx = IDX["wk"], IDX["bk"]
    wp_idx, bp_idx = IDX["wp"], IDX["bp"]

    # Score each square's log-odds of hosting WK or BK vs any other label.
    wk_scores, bk_scores = [], []
    for sq in chess.SQUARES:
        other_w = max(float(logp[sq, i]) for i in range(len(CLASSES)) if i != wk_idx)
        other_b = max(float(logp[sq, i]) for i in range(len(CLASSES)) if i != bk_idx)
        wk_scores.append((float(logp[sq, wk_idx]) - other_w, sq))
        bk_scores.append((float(logp[sq, bk_idx]) - other_b, sq))
    wk_scores.sort(reverse=True)
    bk_scores.sort(reverse=True)

    best_pair = None
    best_king_val = -1e9
    for sw, wsq in wk_scores[:10]:
        for sb, bsq in bk_scores[:10]:
            if wsq == bsq or chess.square_distance(wsq, bsq) <= 1:
                continue
            if sw + sb > best_king_val:
                best_king_val = sw + sb
                best_pair = (wsq, bsq)
    wk_sq, bk_sq = best_pair or (chess.E1, chess.E8)

    board = chess.Board.empty()
    board.set_piece_at(wk_sq, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(bk_sq, chess.Piece(chess.KING, chess.BLACK))

    confs = []
    low_conf = []
    wp_cands, bp_cands = [], []
    for sq in chess.SQUARES:
        if sq in (wk_sq, bk_sq):
            p_k = float(probs[sq, WHITE_IDX if sq == wk_sq else BLACK_IDX].sum())
            confs.append(p_k)
            continue
        p = probs[sq].copy()
        p[wk_idx] = 0.0
        p[bk_idx] = 0.0
        rank = chess.square_rank(sq)
        if rank in (0, 7):
            p[wp_idx] = 0.0
            p[bp_idx] = 0.0

        w_sum = float(p[WHITE_NON_KING].sum())
        b_sum = float(p[BLACK_NON_KING].sum())
        e_prob = float(p[EMPTY_IDX])
        if e_prob >= w_sum and e_prob >= b_sum:
            confs.append(e_prob)
            continue

        is_white = w_sum >= b_sum
        pool = WHITE_NON_KING if is_white else BLACK_NON_KING
        best_i = max(pool, key=lambda i: float(p[i]))
        lbl = CLASSES[best_i]
        board.set_piece_at(sq, LABEL_TO_PIECE[lbl])
        confs.append(w_sum if is_white else b_sum)
        if float(p[best_i]) < 0.55:
            low_conf.append(chess.square_name(sq))
        if lbl == "wp":
            wp_cands.append((float(p[wp_idx]), sq, p))
        elif lbl == "bp":
            bp_cands.append((float(p[bp_idx]), sq, p))

    # Enforce at most 8 pawns per colour (downgrade weakest extras to best non-pawn piece).
    for cands, non_pawn_pool in ((wp_cands, [IDX[c] for c in ("wn", "wb", "wr", "wq")]),
                                 (bp_cands, [IDX[c] for c in ("bn", "bb", "br", "bq")])):
        if len(cands) > 8:
            cands.sort()  # weakest pawn probability first
            for _, sq, p in cands[:len(cands) - 8]:
                best_alt = max(non_pawn_pool, key=lambda i: float(p[i]))
                board.set_piece_at(sq, LABEL_TO_PIECE[CLASSES[best_alt]])

    # Enforce at most 16 pieces per colour (remove weakest non-king extras if needed).
    for color in (chess.WHITE, chess.BLACK):
        ksq = wk_sq if color == chess.WHITE else bk_sq
        pieces = [(confs[sq], sq) for sq, pc in board.piece_map().items()
                  if pc.color == color and sq != ksq]
        if len(pieces) > 15:
            pieces.sort()
            for _, sq in pieces[:len(pieces) - 15]:
                board.remove_piece_at(sq)

    # Infer plausible castling rights from king/rook positions
    castling = ""
    if board.piece_at(chess.E1) == LABEL_TO_PIECE["wk"]:
        if board.piece_at(chess.H1) == LABEL_TO_PIECE["wr"]:
            castling += "K"
        if board.piece_at(chess.A1) == LABEL_TO_PIECE["wr"]:
            castling += "Q"
    if board.piece_at(chess.E8) == LABEL_TO_PIECE["bk"]:
        if board.piece_at(chess.H8) == LABEL_TO_PIECE["br"]:
            castling += "k"
        if board.piece_at(chess.A8) == LABEL_TO_PIECE["br"]:
            castling += "q"
    board.set_castling_fen(castling or "-")
    board.turn = turn

    # If chosen turn leaves opponent in check, see if the other turn is valid
    issue = None
    if not board.is_valid():
        alt = board.copy()
        alt.turn = not turn
        if alt.is_valid():
            board.turn = not turn
            issue = f"Switched turn to {'White' if board.turn == chess.WHITE else 'Black'} (the king is in check)."
        else:
            issue = "Position has an invalid check/king state — click squares below to adjust."

    n_pieces = len(board.piece_map())
    if n_pieces <= 3:
        issue = "Very few pieces detected — make sure the board is set up and calibrated."

    return {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "valid": board.is_valid(),
        "issue": issue,
        "piece_count": n_pieces,
        "avg_conf": round(float(np.mean(confs)), 3),
        "low_conf_squares": low_conf,
    }


class PieceClassifier:
    """Thread-safe lazy loader for the trained piece classifier."""

    def __init__(self):
        self._lock = threading.Lock()
        self._model = None
        self._failed = False

    def _load(self):
        if self._model is not None or self._failed:
            return self._model
        path = model_path()
        if path is None:
            return None
        try:
            from tensorflow import keras
            log.info("Loading trained piece classifier: %s", path.name)
            self._model = keras.models.load_model(str(path), compile=False)
            dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), np.float32)
            _ = self._model(dummy, training=False)
            log.info("Piece classifier ready (%s)", path.name)
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not load piece classifier: %s", exc)
            self._failed = True
        return self._model

    def warmup(self):
        with self._lock:
            self._load()

    def predict_board(self, frame, geom):
        """Return (64, 13) probability array indexed by ``chess.SQUARES`` (0..63), or None."""
        if frame is None or geom is None:
            return None
        with self._lock:
            model = self._load()
            if model is None:
                return None
            crops = np.empty((64, IMG_SIZE, IMG_SIZE, 3), np.float32)
            for sq in chess.SQUARES:
                bgr = geom.square_crop(frame, sq, IMG_SIZE)
                crops[sq] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            preds = model(crops, training=False).numpy()
            return np.asarray(preds, np.float32)
