"""Stockfish wrappers plus the chess-language helpers used for guidance."""
import math
import threading

import chess
import chess.engine

PIECE_NAME = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
              chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}
PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5,
               chess.QUEEN: 9, chess.KING: 100}
LEVEL_NAMES = {0: "Beginner", 3: "Casual", 6: "Club", 10: "Strong", 15: "Expert", 20: "Maximum"}


def level_name(level):
    name = "Beginner"
    for k in sorted(LEVEL_NAMES):
        if level >= k:
            name = LEVEL_NAMES[k]
    return name


class Engine:
    def __init__(self, path, hash_mb=64):
        self._lock = threading.Lock()
        self.eng = chess.engine.SimpleEngine.popen_uci(str(path))
        self.eng.configure({"Hash": hash_mb, "Threads": 1})
        self.name = self.eng.id.get("name", "Stockfish")

    def play(self, board, level):
        level = max(0, min(20, int(level)))
        think = 0.15 if level <= 5 else 0.4 if level <= 12 else 0.9 if level <= 17 else 1.5
        with self._lock:
            self.eng.configure({"Skill Level": level})
            return self.eng.play(board, chess.engine.Limit(time=think)).move

    def analyse(self, board, seconds=0.5):
        with self._lock:
            info = self.eng.analyse(board, chess.engine.Limit(time=seconds))
        pv = info.get("pv") or []
        return info["score"], (pv[0] if pv else None)

    def close(self):
        try:
            self.eng.quit()
        except Exception:
            pass


def cp_white(score):
    """Centipawns from White's point of view (mates mapped to +-10000)."""
    return score.white().score(mate_score=10000)


def win_percent(cp):
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * cp)) - 1)


def classify(before_cp_pov, after_cp_pov, played, best):
    """Rate a move by how much winning chance it gave away (lichess-style)."""
    drop = win_percent(before_cp_pov) - win_percent(after_cp_pov)
    if best is not None and played == best:
        return "best", "Best move!", drop
    if drop >= 30:
        return "blunder", "Blunder", drop
    if drop >= 20:
        return "mistake", "Mistake", drop
    if drop >= 10:
        return "inaccuracy", "Inaccuracy", drop
    if drop <= 2:
        return "excellent", "Excellent move", drop
    return "good", "Good move", drop


def describe_score(score):
    w = score.white()
    if w.is_mate():
        m = w.mate()
        return f"M{abs(m)}" if m else "#"
    cp = w.score()
    return f"{cp / 100:+.1f}"


def color_name(color):
    return "white" if color == chess.WHITE else "black"


def san_to_speech(board, move):
    """'Nxf6+' -> 'knight takes f6, check'."""
    san = board.san(move)
    if san.startswith("O-O-O"):
        text = "castles queen side"
    elif san.startswith("O-O"):
        text = "castles king side"
    else:
        piece = board.piece_at(move.from_square)
        name = PIECE_NAME[piece.piece_type]
        to = chess.square_name(move.to_square)
        if board.is_capture(move):
            text = f"{name} takes {to}"
        else:
            text = f"{name} to {to}"
        if move.promotion:
            text += f", promotes to {PIECE_NAME[move.promotion]}"
    if san.endswith("#"):
        text += ", checkmate"
    elif san.endswith("+"):
        text += ", check"
    return text


def execution_steps(board, move):
    """Plain-language instructions for physically making `move` on the board."""
    piece = board.piece_at(move.from_square)
    col = color_name(piece.color)
    name = PIECE_NAME[piece.piece_type]
    fr, to = chess.square_name(move.from_square), chess.square_name(move.to_square)
    steps = []
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if chess.square_file(move.to_square) > chess.square_file(move.from_square):
            rf, rt, kt = chess.square(7, rank), chess.square(5, rank), chess.square(6, rank)
        else:
            rf, rt, kt = chess.square(0, rank), chess.square(3, rank), chess.square(2, rank)
        steps.append(f"Move the {col} king from {fr} to {chess.square_name(kt)}")
        steps.append(f"Move the {col} rook from {chess.square_name(rf)} to {chess.square_name(rt)}")
        return steps
    if board.is_en_passant(move):
        cap = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
        steps.append(f"Move the {col} pawn from {fr} to {to}")
        steps.append(f"Remove the {color_name(not piece.color)} pawn on {chess.square_name(cap)}")
        return steps
    captured = board.piece_at(move.to_square)
    if captured:
        steps.append(f"Remove the {color_name(captured.color)} {PIECE_NAME[captured.piece_type]} on {to}")
    steps.append(f"Move the {col} {name} from {fr} to {to}")
    if move.promotion:
        steps.append(f"Swap the pawn for a {col} {PIECE_NAME[move.promotion]}")
    return steps


def threats_against(board, color, limit=3):
    """Pieces of `color` that are attacked and either undefended or attacked by something cheaper."""
    out = []
    if board.is_check() and board.turn == color:
        out.append("You are in check!")
    items = []
    for sq, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        attackers = board.attackers(not color, sq)
        if not attackers:
            continue
        defenders = board.attackers(color, sq)
        cheapest = min(PIECE_VALUE[board.piece_at(a).piece_type] for a in attackers)
        val = PIECE_VALUE[piece.piece_type]
        if not defenders or cheapest < val:
            items.append((val, f"Your {PIECE_NAME[piece.piece_type]} on {chess.square_name(sq)} is under attack"))
    items.sort(reverse=True)
    out += [t for _, t in items]
    return out[:limit]
