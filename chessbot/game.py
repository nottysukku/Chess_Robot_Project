"""Game controller: camera -> vision -> rules -> engine -> guidance.

Phases
  idle      no game running (camera still live)
  sync      waiting to see the starting position and work out orientation
  human     waiting for the human's move (detected automatically)
  thinking  engine is choosing its reply
  execute   the human must make the engine's move on the board; we verify it
  restore   after a take-back, waiting for the human to restore the position
  over      game finished
"""
import logging
import queue
import threading
import time
import traceback

import cv2
import numpy as np
import chess
import chess.svg

from . import config, dataset
from .camera import Camera
from .classifier import PieceClassifier, available as classifier_available, find_move_from_board, infer_position
from .engine import (Engine, PIECE_NAME, classify, color_name, cp_white, describe_score,
                     execution_steps, level_name, san_to_speech, threats_against)
from .geometry import BoardGeometry, refine_corners
from .render import render_live, render_topdown
from .vision import (MOTION_PPS, WORK_PPS, MotionMonitor, MoveMatcher, WatermarkFinder,
                     change_map, detect_orientation, save_debug)

log = logging.getLogger("chessbot")


class Phase:
    IDLE, SYNC, HUMAN, THINKING, EXECUTE, RESTORE, OVER = (
        "idle", "sync", "human", "thinking", "execute", "restore", "over")


def placement_advice(geom):
    """Concrete suggestions for where to put the phone, from the recovered pose."""
    tips = []
    if geom is None:
        return tips
    # Offset of the point under the lens from the board centre, in chess directions.
    du, dv = geom.cam_nadir[0] - 4.0, geom.cam_nadir[1] - 4.0
    for _ in range(geom.rotation):
        du, dv = dv, -du
    # du > 0: lens is toward the h-file; dv > 0: lens is toward White's side.
    move = []
    if abs(dv) > 1.0:
        move.append(f"{abs(dv):.0f} squares toward {'Black' if dv > 0 else 'White'}'s side")
    if abs(du) > 1.0:
        move.append(f"{abs(du):.0f} squares toward the {'a' if du > 0 else 'h'}-file")
    if move:
        tips.append("Move the phone about " + " and ".join(move) +
                    " so the lens sits over the middle of the board.")
    if geom.tilt_deg > 18:
        tips.append(f"The phone is tilted about {geom.tilt_deg:.0f}° — angle it so the camera looks "
                    "straight down (phone parallel to the table).")
    vfov = 2 * np.arctan(geom.frame_h / 2 / geom.focal)
    ideal = 5.2 / np.tan(vfov / 2)
    if geom.cam_height < ideal - 3.5:
        tips.append(f"Raise the phone to about {ideal:.0f} square-widths above the board "
                    f"(now ~{geom.cam_height:.0f}). Higher = less piece lean.")
    elif geom.cam_height > ideal + 4:
        tips.append(f"You can lower the phone to about {ideal:.0f} square-widths for more detail.")
    xs, ys = geom.corners[:, 0], geom.corners[:, 1]
    if xs.min() < 12 or ys.min() < 12 or xs.max() > geom.frame_w - 12 or ys.max() > geom.frame_h - 12:
        tips.append("The board touches the edge of the picture — leave a margin so leaning pieces stay in view.")
    if not tips:
        tips.append("Camera placement looks good.")
    return tips


class Controller:
    def __init__(self):
        self.settings = config.load_settings()
        self.camera = Camera(self.settings["camera"])
        self.lock = threading.RLock()
        self.cond = threading.Condition(self.lock)
        self.version = 0

        self.calibration = config.load_json(config.CALIBRATION_FILE)
        self.geom = None
        self.matcher = None

        self.board = chess.Board()
        self.human_color = chess.WHITE if self.settings["human_color"] == "white" else chess.BLACK
        self.phase = Phase.IDLE
        self.ref = None
        self.ref_wm = None
        self.wm = WatermarkFinder()
        self.latest_frame = None
        self.latest_canvas = None
        self.motion = MotionMonitor()
        self.motion_state = {"moving": False, "stable": False, "level": 0.0}
        self.pending = None
        self.pending_steps = []
        self.history = []
        self.last_move = None
        self.result = None
        self.message = {"title": "Welcome", "detail": "Calibrate the board, then start a new game.",
                        "tone": "info"}
        self.warnings = []
        self.coach_note = None
        self.eval = None
        self.hint = None
        self.hint_once = False
        self.last_vision = None
        self.last_orientation = None
        self.speech = {"id": 0, "text": ""}
        self.sound = {"id": 0, "kind": ""}
        self.resync_when_stable = False
        self.sync_attempted = False
        self.promotion = chess.QUEEN
        self.engine_error = None
        self.engine = None
        self.coach = None
        self.jobs = queue.Queue()
        self._eval_cache = {}
        self.classifier = PieceClassifier()

        try:
            self.engine = Engine(config.STOCKFISH_PATH)
            self.coach = Engine(config.STOCKFISH_PATH)
        except Exception as exc:  # noqa: BLE001
            self.engine_error = f"Could not start Stockfish: {exc}"
            log.error(self.engine_error)

    # ================================================================ lifecycle
    def start(self):
        self.camera.start()
        threading.Thread(target=self._vision_loop, daemon=True).start()
        threading.Thread(target=self._coach_loop, daemon=True).start()
        threading.Thread(target=self.classifier.warmup, daemon=True).start()

    def shutdown(self):
        self.camera.stop()
        for e in (self.engine, self.coach):
            if e:
                e.close()

    def publish(self):
        with self.cond:
            self.version += 1
            self.cond.notify_all()

    def wait_for_change(self, last, timeout=15.0):
        with self.cond:
            self.cond.wait_for(lambda: self.version != last, timeout)
            return self.version

    # ================================================================ helpers
    def _say(self, text):
        self.speech = {"id": self.speech["id"] + 1, "text": text}

    def _sound(self, kind):
        self.sound = {"id": self.sound["id"] + 1, "kind": kind}

    def _msg(self, title, detail="", tone="info", **extra):
        self.message = {"title": title, "detail": detail, "tone": tone, **extra}

    def _ensure_geometry(self, frame):
        if self.geom is not None or not self.calibration:
            return
        corners = np.array(self.calibration["corners"], float)
        fw, fh = self.calibration.get("frame_size", [frame.shape[1], frame.shape[0]])
        if (fw, fh) != (frame.shape[1], frame.shape[0]):
            corners[:, 0] *= frame.shape[1] / fw
            corners[:, 1] *= frame.shape[0] / fh
        self._build_geometry(corners, (frame.shape[1], frame.shape[0]),
                             self.calibration.get("rotation", 0))

    def _build_geometry(self, corners, size, rotation):
        self.geom = BoardGeometry(corners, size, rotation)
        self.matcher = MoveMatcher(self.geom)
        self.motion.reset()

    def _set_reference(self, canvas, frame):
        self.ref = canvas.copy()
        self.ref_wm = self.wm.find(frame)

    def _ignore_mask(self, frame):
        m = (WatermarkFinder.canvas_mask(self.ref_wm, self.geom, WORK_PPS) |
             WatermarkFinder.canvas_mask(self.wm.find(frame), self.geom, WORK_PPS))
        return m

    # ================================================================ vision loop
    def _vision_loop(self):
        last_seq, last_pub = -1, 0.0
        while True:
            frame, seq, t = self.camera.latest()
            now = time.time()
            if frame is None or seq == last_seq:
                if now - last_pub > 1.0:
                    self.publish()
                    last_pub = now
                time.sleep(0.01)
                continue
            last_seq = seq
            with self.lock:
                self._ensure_geometry(frame)
                geom = self.geom
                self.latest_frame = frame
            if geom is None:
                if now - last_pub > 1.0:
                    self.publish()
                    last_pub = now
                continue
            canvas = geom.warp(frame, WORK_PPS)
            n = geom.canvas_size(MOTION_PPS)
            small = cv2.cvtColor(cv2.resize(canvas, (n, n), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2GRAY)
            m = self.motion.update(small, t)
            changed = False
            with self.lock:
                if geom is not self.geom:      # recalibrated meanwhile
                    continue
                self.latest_canvas = canvas
                if m["moving"] != self.motion_state.get("moving"):
                    changed = True
                self.motion_state = m
                try:
                    if m["stable"]:
                        if self.resync_when_stable:
                            self.resync_when_stable = False
                            self._set_reference(canvas, frame)
                            changed = True
                        if self.phase == Phase.SYNC and (m["just_settled"] or not self.sync_attempted):
                            self._do_sync(canvas, frame)
                            changed = True
                        elif m["just_settled"]:
                            self._on_settled(canvas, frame)
                            changed = True
                except Exception:  # noqa: BLE001
                    log.error(traceback.format_exc())
                    self._msg("Vision error", traceback.format_exc(limit=1), "error")
                    changed = True
            if changed or now - last_pub > 1.0:
                self.publish()
                last_pub = now

    def _on_settled(self, canvas, frame):
        if self.ref is None or self.phase not in (Phase.HUMAN, Phase.EXECUTE):
            return
        D, info = change_map(self.ref, canvas, self.geom.valid_mask(WORK_PPS),
                             ignore=self._ignore_mask(frame))
        expected = self.pending if self.phase == Phase.EXECUTE else None
        res = self.matcher.evaluate(
            self.board, D, expected=expected, promotion=self.promotion,
            clf_fn=lambda: self.classifier.predict_board(frame, self.geom),
        )
        best = res.get("best")
        if not res["accepted"] and res.get("clf_probs") is not None:
            fb = find_move_from_board(self.board, res["clf_probs"], expected=expected,
                                      promotion=self.promotion)
            if fb["move"] is not None:
                best = fb["move"]
                res["best"] = best
                res["accepted"] = True
                res["reason"] = "ok"
                res["candidates"] = [{"uci": best.uci(), "san": self.board.san(best),
                                      "score": round(fb["score"], 3), "coverage": 1.0}]
            elif fb.get("board_matches"):
                self._set_reference(canvas, frame)
                self.last_vision = {
                    "time": time.strftime("%H:%M:%S"), "reason": "ok", "accepted": False,
                    "best": None, "candidates": [], "total_change": res["total_change"],
                    "residual": 0.0, "margin": 0.0, "shift": info["shift"], "hot_squares": [],
                }
                return
        best = res.get("best")
        self.last_vision = {
            "time": time.strftime("%H:%M:%S"), "reason": res["reason"], "accepted": res["accepted"],
            "best": best.uci() if best else None, "candidates": res["candidates"],
            "total_change": res["total_change"], "residual": res.get("residual"),
            "margin": res.get("margin"), "shift": info["shift"],
            "hot_squares": sorted([s for s, v in res["squares"].items() if v > 0.35]),
        }
        if self.settings.get("save_debug_images"):
            save_debug(config.DEBUG_DIR, self.ref, canvas, D,
                       f"{self.phase}_{res['reason']}_{best.uci() if best else 'none'}")
        if res["reason"] == "no_change":
            self._set_reference(canvas, frame)  # soak up slow lighting drift
            return
        if self.phase == Phase.HUMAN:
            if res["accepted"]:
                self._apply_human_move(best, canvas, frame)
            else:
                self._unclear(res)
        else:
            if res["accepted"] and best == self.pending:
                self._confirm_engine_move(canvas, frame)
            elif res["accepted"]:
                exp_san = self.board.san(self.pending)
                self._msg("That's not my move",
                          f"It looks like {self.board.san(best)} was played. Please put it back and "
                          f"play {exp_san} instead.", "error", steps=self.pending_steps,
                          big=self._big(self.pending))
                self._sound("error")
                self._say(f"That's not my move. Please play {san_to_speech(self.board, self.pending)}.")
            else:
                self._msg(f"Waiting for {self.board.san(self.pending)}",
                          "Make my move on the board and take your hand away.", "engine",
                          steps=self.pending_steps, big=self._big(self.pending))

    def _unclear(self, res):
        hint = {"weak": "Only a small change was seen.",
                "ambiguous": "Two moves fit equally well: " +
                             " / ".join(c["san"] for c in res["candidates"][:2]) + ".",
                "extra_changes": "Pieces changed in unexpected places — check nothing was knocked."
                }.get(res["reason"], "")
        self._msg("Couldn't read the move",
                  f"{hint} Straighten the pieces and lift your hand again, or type the move below.",
                  "warn")
        self._sound("error")

    # ================================================================ game flow
    def _big(self, move):
        return f"{chess.square_name(move.from_square)} → {chess.square_name(move.to_square)}"

    def _do_sync(self, canvas, frame, force=False):
        self.sync_attempted = True
        if self.settings.get("auto_orient") and not force:
            rot, conf, det = detect_orientation(canvas, self.geom)
            self.last_orientation = {"rotation": rot, "confidence": round(conf, 2), **det}
            if conf < 0.5:
                self._msg("Set up the starting position",
                          "I can't confirm the starting position yet. Set up all 32 pieces, keep "
                          "hands clear — or press “Board matches screen” to start anyway.", "warn")
                return
            if rot != self.geom.rotation:
                self._apply_rotation(rot)
        self._set_reference(canvas, frame)
        self._sound("start")
        if self.board.turn == self.human_color:
            self._say(f"New game. You play {color_name(self.human_color)}. Make your first move.")
            self._start_human_turn()
        else:
            self._say(f"New game. You play {color_name(self.human_color)}. I'll move first.")
            self._start_engine_turn()

    def _start_human_turn(self):
        self.phase = Phase.HUMAN
        self.pending = None
        self.pending_steps = []
        self.hint_once = False
        side = color_name(self.human_color).capitalize()
        detail = "Make your move on the board. I'll spot it as soon as your hand is clear."
        if self.board.is_check():
            detail = "You're in check! " + detail
        self._msg(f"Your move ({side})", detail, "you")
        self.warnings = threats_against(self.board, self.human_color)
        if self.coach:
            self.jobs.put(("pre", self.board.fen()))

    def _apply_human_move(self, move, canvas=None, frame=None):
        fen_before = self.board.fen()
        san = self.board.san(move)
        self.board.push(move)
        self.history.append(san)
        self.last_move = move
        if canvas is not None:
            self._set_reference(canvas, frame)
            self._collect(frame)
        else:
            self.resync_when_stable = True
        self.hint = None
        self.coach_note = None
        self._sound("move")
        if self.settings.get("coach") and self.coach:
            self.jobs.put(("post", fen_before, move.uci(), self.board.fen()))
        if self.board.is_game_over():
            self._game_over()
            return
        self._start_engine_turn()

    def _start_engine_turn(self):
        self.phase = Phase.THINKING
        self.warnings = []
        self._msg("Thinking…", f"Stockfish ({level_name(self.settings['engine_level'])}) is choosing a move.",
                  "engine")
        if not self.engine:
            self._msg("Engine unavailable", self.engine_error or "", "error")
            return
        board = self.board.copy()
        fen = board.fen()
        level = self.settings["engine_level"]

        def work():
            try:
                move = self.engine.play(board, level)
            except Exception as exc:  # noqa: BLE001
                with self.lock:
                    self._msg("Engine error", str(exc), "error")
                self.publish()
                return
            with self.lock:
                if self.phase != Phase.THINKING or self.board.fen() != fen:
                    return
                self.pending = move
                self.pending_steps = execution_steps(self.board, move)
                san = self.board.san(move)
                self.phase = Phase.EXECUTE
                side = color_name(not self.human_color).capitalize()
                self._msg(f"{side} plays {san}", "Make this move on the board for me:", "engine",
                          steps=self.pending_steps, big=self._big(move))
                after = self.board.copy()
                after.push(move)
                self.warnings = threats_against(after, self.human_color)
                spoken = san_to_speech(self.board, move)
                self._say(f"I play {spoken}. " + ". ".join(self.pending_steps) + ".")
                self._sound("engine")
            self.publish()

        threading.Thread(target=work, daemon=True).start()

    def _confirm_engine_move(self, canvas=None, frame=None):
        move = self.pending
        san = self.board.san(move)
        self.board.push(move)
        self.history.append(san)
        self.last_move = move
        self.pending = None
        self.pending_steps = []
        if canvas is not None:
            self._set_reference(canvas, frame)
            self._collect(frame)
        else:
            self.resync_when_stable = True
        self._sound("ok")
        if self.board.is_game_over():
            self._game_over()
            return
        self._start_human_turn()
        self._say("Your move." if not self.board.is_check() else "Check. Your move.")

    def _game_over(self):
        self.phase = Phase.OVER
        self.result = self.board.result(claim_draw=True)
        outcome = self.board.outcome(claim_draw=True)
        if outcome and outcome.winner is not None:
            you_won = outcome.winner == self.human_color
            title = "Checkmate — you win!" if you_won else "Checkmate — I win"
            self._say("Checkmate! Congratulations, you win!" if you_won else "Checkmate. Good game!")
            self._sound("win" if you_won else "lose")
        else:
            reason = outcome.termination.name.replace("_", " ").lower() if outcome else "draw"
            title = f"Draw ({reason})"
            self._say(f"The game is a draw by {reason}.")
            self._sound("draw")
        self._msg(title, f"Result {self.result}. Press New game to play again.", "over")
        self.warnings = []

    def _collect(self, frame):
        if not self.settings.get("collect_training_data") or frame is None:
            return
        try:
            dataset.save_crops(frame, self.geom, self.board, "game", empty_keep=0.15,
                               skip_box=self.wm.find(frame))
        except Exception:  # noqa: BLE001
            log.error(traceback.format_exc())

    # ================================================================ coach
    def _analyse(self, fen):
        if fen in self._eval_cache:
            return self._eval_cache[fen]
        if len(self._eval_cache) > 400:
            self._eval_cache.clear()
        board = chess.Board(fen)
        if board.is_game_over():
            outcome = board.outcome()
            if outcome.winner is None:
                res = (chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE), None)
            else:
                res = (chess.engine.PovScore(chess.engine.Mate(0), board.turn), None)
        else:
            res = self.coach.analyse(board, 0.6)
        self._eval_cache[fen] = res
        return res

    def _coach_loop(self):
        while True:
            job = self.jobs.get()
            if not self.coach:
                continue
            try:
                if job[0] == "pre":
                    fen = job[1]
                    score, best = self._analyse(fen)
                    with self.lock:
                        if self.board.fen() == fen:
                            b = chess.Board(fen)
                            self.eval = {"cp": cp_white(score), "text": describe_score(score)}
                            if best:
                                self.hint = {"fen": fen, "uci": best.uci(), "san": b.san(best)}
                    self.publish()
                elif job[0] == "post":
                    fen_b, uci, fen_a = job[1:]
                    sb, best = self._analyse(fen_b)
                    sa, _ = self._analyse(fen_a)
                    b = chess.Board(fen_b)
                    mover = b.turn
                    played = chess.Move.from_uci(uci)
                    before = sb.pov(mover).score(mate_score=10000)
                    after = sa.pov(mover).score(mate_score=10000)
                    kind, label, drop = classify(before, after, played, best)
                    note = {"kind": kind, "label": label, "move": b.san(played),
                            "drop": round(drop, 1)}
                    if best and kind in ("inaccuracy", "mistake", "blunder"):
                        note["best"] = b.san(best)
                        note["text"] = f"{label}: {b.san(best)} was stronger."
                    else:
                        note["text"] = label + "."
                    with self.lock:
                        self.coach_note = note
                        self.eval = {"cp": cp_white(sa), "text": describe_score(sa)}
                    self.publish()
            except Exception:  # noqa: BLE001
                log.error(traceback.format_exc())

    # ================================================================ UI actions
    def new_game(self, human_color=None, level=None):
        with self.lock:
            if human_color in ("white", "black"):
                self.settings["human_color"] = human_color
                self.human_color = chess.WHITE if human_color == "white" else chess.BLACK
            if level is not None:
                self.settings["engine_level"] = max(0, min(20, int(level)))
            config.save_settings(self.settings)
            self.board = chess.Board()
            self.history, self.last_move, self.result = [], None, None
            self.pending, self.pending_steps = None, []
            self.coach_note, self.eval, self.hint, self.warnings = None, None, None, []
            self.last_vision = None
            self.ref = None
            if self.geom is None:
                self.phase = Phase.IDLE
                self._msg("Calibrate first", "Click “Calibrate” and mark the four board corners.", "warn")
            else:
                self.phase = Phase.SYNC
                self.sync_attempted = False
                self._msg("Set up the starting position",
                          "Put all 32 pieces on their starting squares and take your hands away.", "info")
        self.publish()
        return {"ok": True}

    def detect_position(self, turn="white"):
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            geom = self.geom
        if frame is None or geom is None:
            return {"ok": False, "error": "Camera or board calibration missing."}
        if not classifier_available():
            return {"ok": False, "error": "Piece classifier not trained yet (run train_piece_classifier.py)."}
        probs = self.classifier.predict_board(frame, geom)
        if probs is None:
            return {"ok": False, "error": "Piece classifier could not run."}
        t = chess.WHITE if turn != "black" else chess.BLACK
        res = infer_position(probs, turn=t)
        return {"ok": True, **res, "rotation": geom.rotation}

    def resume_position(self, fen, human_color=None, level=None):
        try:
            board = chess.Board((fen or "").strip())
        except ValueError as exc:
            return {"ok": False, "error": f"Invalid FEN: {exc}"}
        if not board.is_valid():
            return {"ok": False, "error": "Position isn't legal (check kings, pawns on 1st/8th rank, or opponent in check)."}
        with self.lock:
            if human_color in ("white", "black"):
                self.settings["human_color"] = human_color
                self.human_color = chess.WHITE if human_color == "white" else chess.BLACK
            if level is not None:
                self.settings["engine_level"] = max(0, min(20, int(level)))
            config.save_settings(self.settings)
            self.board = board
            self.history, self.last_move, self.result = [], None, None
            self.pending, self.pending_steps = None, []
            self.coach_note, self.eval, self.hint, self.warnings = None, None, None, []
            self.last_vision = None
            self._eval_cache.clear()
            if self.latest_canvas is not None and self.latest_frame is not None:
                self._set_reference(self.latest_canvas, self.latest_frame)
                self.resync_when_stable = False
            else:
                self.ref = None
                self.resync_when_stable = True
            self._sound("start")
            if self.board.is_game_over():
                self._game_over()
            elif self.board.turn == self.human_color:
                self._say("Position loaded. Your move." if not self.board.is_check()
                          else "Position loaded. Check. Your move.")
                self._start_human_turn()
            else:
                self._say("Position loaded. I'll move from here.")
                self._start_engine_turn()
        self.publish()
        return {"ok": True}

    def manual_move(self, text):
        with self.lock:
            text = (text or "").strip()
            if not text:
                return {"ok": False, "error": "Type a move like e4, Nf3 or e2e4."}
            move = None
            try:
                move = self.board.parse_san(text)
            except ValueError:
                try:
                    move = chess.Move.from_uci(text.lower())
                    if move not in self.board.legal_moves:
                        move = None
                except ValueError:
                    move = None
            if move is None:
                return {"ok": False, "error": f"“{text}” isn't a legal move here."}
            if self.phase == Phase.HUMAN:
                self._apply_human_move(move)
            elif self.phase == Phase.EXECUTE:
                if move != self.pending:
                    return {"ok": False, "error": f"I'm waiting for {self.board.san(self.pending)}."}
                self._confirm_engine_move()
            else:
                return {"ok": False, "error": "Not expecting a move right now."}
        self.publish()
        return {"ok": True}

    def engine_done(self):
        with self.lock:
            if self.phase != Phase.EXECUTE:
                return {"ok": False, "error": "No engine move pending."}
            self._confirm_engine_move()
        self.publish()
        return {"ok": True}

    def resync(self):
        with self.lock:
            if self.latest_canvas is None:
                return {"ok": False, "error": "No camera image yet."}
            if self.phase == Phase.SYNC:
                self._do_sync(self.latest_canvas, self.latest_frame, force=True)
            elif self.phase == Phase.RESTORE:
                self._set_reference(self.latest_canvas, self.latest_frame)
                self._start_human_turn()
            else:
                self.resync_when_stable = True
                self._msg("Re-synced", "I'll treat the board as matching the screen.", "info")
        self.publish()
        return {"ok": True}

    def takeback(self):
        with self.lock:
            if self.phase not in (Phase.HUMAN, Phase.EXECUTE, Phase.OVER) or not self.board.move_stack:
                return {"ok": False, "error": "Nothing to take back."}
            if self.phase == Phase.EXECUTE:
                self.pending, self.pending_steps = None, []
                self.board.pop()
            else:
                self.board.pop()
                if self.board.move_stack and self.board.turn != self.human_color:
                    self.board.pop()
            self.history = self.history[:len(self.board.move_stack)]
            self.last_move = self.board.move_stack[-1] if self.board.move_stack else None
            self.result, self.coach_note, self.hint = None, None, None
            self.phase = Phase.RESTORE
            self._msg("Restore the position",
                      "Put the pieces back exactly as on the screen board, then press “Board matches screen”.",
                      "warn")
        self.publish()
        return {"ok": True}

    def request_hint(self):
        with self.lock:
            self.hint_once = True
            if self.coach and self.phase == Phase.HUMAN and not self.hint:
                self.jobs.put(("pre", self.board.fen()))
        self.publish()
        return {"ok": True}

    def update_settings(self, data):
        allowed = {"engine_level": int, "coach": bool, "auto_orient": bool, "show_hints": bool,
                   "collect_training_data": bool, "save_debug_images": bool}
        with self.lock:
            for k, typ in allowed.items():
                if k in data:
                    self.settings[k] = typ(data[k])
            if "promotion" in data and data["promotion"] in "qrbn":
                self.promotion = chess.Piece.from_symbol(data["promotion"]).piece_type
            config.save_settings(self.settings)
        self.publish()
        return {"ok": True}

    def set_calibration(self, corners, frame_size, rotation=None):
        with self.lock:
            rot = self.geom.rotation if (rotation is None and self.geom) else (rotation or 0)
            self.calibration = {"corners": [[float(x), float(y)] for x, y in corners],
                                "frame_size": [int(frame_size[0]), int(frame_size[1])],
                                "rotation": int(rot)}
            config.save_json(config.CALIBRATION_FILE, self.calibration)
            self._build_geometry(np.array(corners, float), frame_size, rot)
            self.calibration["corners"] = self.geom.corners.tolist()
            config.save_json(config.CALIBRATION_FILE, self.calibration)
            self.ref = None
            if self.phase in (Phase.HUMAN, Phase.EXECUTE, Phase.RESTORE):
                self.resync_when_stable = True
            elif self.phase == Phase.IDLE:
                self._msg("Board calibrated", "Press New game when the pieces are set up.", "info")
        self.publish()
        return {"ok": True, "pose": self.geom.pose_report(), "advice": placement_advice(self.geom)}

    def _apply_rotation(self, rot):
        self.calibration["rotation"] = int(rot) % 4
        config.save_json(config.CALIBRATION_FILE, self.calibration)
        self._build_geometry(self.geom.corners, (self.geom.frame_w, self.geom.frame_h), rot)

    def rotate(self, delta):
        with self.lock:
            if not self.geom:
                return {"ok": False, "error": "Calibrate first."}
            self._apply_rotation((self.geom.rotation + int(delta)) % 4)
        self.publish()
        return {"ok": True}

    def refine(self, corners):
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
        if frame is None:
            return {"ok": False, "error": "No camera image."}
        c, _ = refine_corners(frame, corners)
        return {"ok": True, "corners": c.tolist()}

    def capture_dataset(self, step_id):
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            geom = self.geom
            moving = self.motion_state.get("moving", True)
        if frame is None or geom is None:
            return {"ok": False, "error": "Camera or calibration missing."}
        if moving:
            return {"ok": False, "error": "Hold still — hands off the board, then capture again."}
        step = dataset.step_by_id(step_id)
        if not step:
            return {"ok": False, "error": "Unknown step."}
        base = chess.BaseBoard(step["fen"])
        n = dataset.save_crops(frame, geom, base, step_id,
                               empty_keep=1.0 if step_id == "empty" else 0.35,
                               skip_box=self.wm.find(frame))
        return {"ok": True, "saved": n, "counts": dataset.counts()}

    # ================================================================ outputs
    def snapshot(self):
        with self.lock:
            b = self.board
            show_hint = (self.settings.get("show_hints") or self.hint_once) and self.phase == Phase.HUMAN
            hint = self.hint if (show_hint and self.hint and self.hint["fen"] == b.fen()) else None
            pend = None
            if self.pending:
                pend = {"uci": self.pending.uci(), "san": b.san(self.pending),
                        "from": chess.square_name(self.pending.from_square),
                        "to": chess.square_name(self.pending.to_square), "steps": self.pending_steps}
            geom = self.geom
            board_key = "|".join([b.fen(), pend["uci"] if pend else "", hint["uci"] if hint else "",
                                  self.last_move.uci() if self.last_move else "",
                                  "w" if self.human_color else "b"])
            return {
                "version": self.version,
                "phase": self.phase,
                "human_color": color_name(self.human_color),
                "turn": color_name(b.turn),
                "fen": b.fen(),
                "history": self.history,
                "message": self.message,
                "warnings": self.warnings,
                "coach": self.coach_note,
                "eval": self.eval,
                "hint": hint,
                "pending": pend,
                "last_move": self.last_move.uci() if self.last_move else None,
                "result": self.result,
                "speech": self.speech,
                "sound": self.sound,
                "camera": dict(self.camera.status),
                "calibrated": geom is not None,
                "rotation": geom.rotation if geom else None,
                "pose": geom.pose_report() if geom else None,
                "advice": placement_advice(geom),
                "motion": {"moving": bool(self.motion_state.get("moving")),
                           "level": round(float(self.motion_state.get("level", 0)), 4)},
                "vision": self.last_vision,
                "orientation": self.last_orientation,
                "settings": {k: self.settings.get(k) for k in
                             ("engine_level", "coach", "auto_orient", "show_hints",
                              "collect_training_data", "save_debug_images")},
                "level_name": level_name(self.settings["engine_level"]),
                "engine": {"ok": self.engine is not None,
                           "name": self.engine.name if self.engine else None,
                           "error": self.engine_error},
                "board_key": board_key,
                "check": b.is_check(),
            }

    def board_svg(self, size=520):
        with self.lock:
            b = self.board.copy()
            arrows = []
            if self.pending:
                arrows.append(chess.svg.Arrow(self.pending.from_square, self.pending.to_square,
                                              color="#f08c00cc"))
            snap_hint = (self.settings.get("show_hints") or self.hint_once) and self.phase == Phase.HUMAN
            if snap_hint and self.hint and self.hint["fen"] == b.fen():
                mv = chess.Move.from_uci(self.hint["uci"])
                arrows.append(chess.svg.Arrow(mv.from_square, mv.to_square, color="#2f9e44cc"))
            last = self.last_move
            orient = self.human_color
        check = b.king(b.turn) if b.is_check() else None
        colors = {"square light": "#e9dfc9", "square dark": "#8a6f55",
                  "square light lastmove": "#d9c87a", "square dark lastmove": "#a8954d",
                  "margin": "#1b1f24", "coord": "#9aa4af"}
        return chess.svg.board(b, orientation=orient, lastmove=last, check=check, arrows=arrows,
                               size=size, coordinates=True, colors=colors)

    def render_jpeg(self, mode="live", quality=78):
        with self.lock:
            frame = self.latest_frame
            geom = self.geom
            canvas = self.latest_canvas
            ov = {
                "phase": self.phase,
                "pending": self.pending,
                "hint": (chess.Move.from_uci(self.hint["uci"])
                         if self.hint and self.hint["fen"] == self.board.fen() and self.phase == Phase.HUMAN
                         and (self.settings.get("show_hints") or self.hint_once) else None),
                "moving": bool(self.motion_state.get("moving")),
                "hot": (self.last_vision or {}).get("hot_squares", []),
                "last": self.last_move,
            }
        if frame is None:
            return None
        if mode == "topdown" and geom is not None and canvas is not None:
            img = render_topdown(canvas, geom, ov)
        else:
            img = render_live(frame, geom, ov)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else None

    def raw_jpeg(self):
        with self.lock:
            frame = self.latest_frame
        if frame is None:
            return None, None
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return (buf.tobytes(), (frame.shape[1], frame.shape[0])) if ok else (None, None)
