"""Flask web app: live video, real-time state over Server-Sent Events, controls."""
import json
import logging
import time

from flask import Flask, Response, jsonify, render_template, request

from . import dataset, tts

app = Flask(__name__)
ctl = None  # set by run.py

logging.getLogger("werkzeug").setLevel(logging.WARNING)


@app.get("/")
def index():
    return render_template("index.html")


# ------------------------------------------------------------------ streams
@app.get("/video_feed")
def video_feed():
    mode = request.args.get("mode", "live")
    fps = 12.0

    def gen():
        while True:
            t0 = time.time()
            jpg = ctl.render_jpeg(mode)
            if jpg is None:
                time.sleep(0.2)
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                   str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            time.sleep(max(0.0, 1.0 / fps - (time.time() - t0)))

    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/events")
def events():
    def gen():
        last = -1
        yield "retry: 1500\n\n"
        while True:
            ver = ctl.wait_for_change(last, timeout=10)
            if ver == last:
                yield ": ping\n\n"
                continue
            last = ver
            yield f"data: {json.dumps(ctl.snapshot())}\n\n"

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/state")
def state():
    return jsonify(ctl.snapshot())


@app.get("/api/board.svg")
def board_svg():
    return Response(ctl.board_svg(), mimetype="image/svg+xml", headers={"Cache-Control": "no-store"})


@app.get("/api/frame.jpg")
def frame_jpg():
    jpg, size = ctl.raw_jpeg()
    if jpg is None:
        return Response("no frame", status=503)
    return Response(jpg, mimetype="image/jpeg",
                    headers={"Cache-Control": "no-store", "X-Frame-Size": f"{size[0]}x{size[1]}"})


# ------------------------------------------------------------------ actions
def _body():
    return request.get_json(silent=True) or {}


@app.post("/api/calibration")
def calibration():
    b = _body()
    corners = b.get("corners")
    size = b.get("frame_size")
    if not corners or len(corners) != 4 or not size:
        return jsonify(ok=False, error="Need 4 corners and frame_size."), 400
    return jsonify(ctl.set_calibration(corners, size))


@app.post("/api/calibration/refine")
def calibration_refine():
    b = _body()
    if not b.get("corners") or len(b["corners"]) != 4:
        return jsonify(ok=False, error="Need 4 corners."), 400
    return jsonify(ctl.refine(b["corners"]))


@app.get("/api/calibration")
def calibration_get():
    return jsonify(ctl.calibration or {})


@app.post("/api/rotate")
def rotate():
    return jsonify(ctl.rotate(_body().get("delta", 1)))


@app.post("/api/new_game")
def new_game():
    b = _body()
    return jsonify(ctl.new_game(b.get("color"), b.get("level")))


@app.post("/api/detect_position")
def detect_position():
    b = _body()
    return jsonify(ctl.detect_position(b.get("turn", "white")))


@app.post("/api/resume_position")
def resume_position():
    b = _body()
    return jsonify(ctl.resume_position(b.get("fen", ""), b.get("color"), b.get("level")))


@app.post("/api/move")
def move():
    return jsonify(ctl.manual_move(_body().get("move", "")))


@app.post("/api/engine_done")
def engine_done():
    return jsonify(ctl.engine_done())


@app.post("/api/resync")
def resync():
    return jsonify(ctl.resync())


@app.post("/api/takeback")
def takeback():
    return jsonify(ctl.takeback())


@app.post("/api/hint")
def hint():
    return jsonify(ctl.request_hint())


@app.post("/api/settings")
def settings():
    return jsonify(ctl.update_settings(_body()))


_yolo = None
_speaker = None


def get_speaker():
    global _speaker
    if _speaker is None:
        _speaker = tts.EnglishSpeaker()
    return _speaker


# ------------------------------------------------------------------ speech
@app.get("/api/tts/status")
def tts_status():
    sp = get_speaker()
    return jsonify(available=tts.available(), voices=sp.list_voices(), default=sp.default_voice)


@app.route("/api/tts", methods=["GET", "POST"])
def tts_speak():
    if request.method == "POST":
        b = _body()
        text = b.get("text", "")
        voice = b.get("voice")
        speed = b.get("speed", 1.0)
    else:
        text = request.args.get("text", "")
        voice = request.args.get("voice")
        speed = request.args.get("speed", 1.0)
    text = str(text or "").strip()
    if not text:
        return Response("empty text", status=400)
    if not tts.available():
        return Response("English vocoder model not installed", status=503)
    try:
        spd = float(speed)
    except (TypeError, ValueError):
        spd = 1.0
    wav = get_speaker().synthesize(text, voice_name=voice, speed=spd)
    if wav is None:
        return Response("English vocoder unavailable", status=503)
    return Response(wav, mimetype="audio/wav", headers={"Cache-Control": "public, max-age=300"})


@app.get("/api/yolo_test.jpg")
def yolo_test():
    """Run the pretrained YOLO piece detector on the current (top-down) view."""
    global _yolo
    import cv2
    from . import yolo
    if not yolo.available():
        return Response("YOLO model not downloaded (models/nakst_yolov8m/best.onnx)", status=404)
    if _yolo is None:
        _yolo = yolo.YoloPieces()
    with ctl.lock:
        frame = None if ctl.latest_frame is None else ctl.latest_frame.copy()
        geom = ctl.geom
    if frame is None:
        return Response("no frame", status=503)
    img = frame
    if geom is not None:
        img = geom.warp(frame, 80)
        for _ in range(geom.rotation):
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    dets = _yolo.detect(img, conf=0.2)
    pieces = [d for d in dets if d["name"] != "board"]
    out = yolo.annotate(img, dets)
    cv2.putText(out, f"{len(pieces)} pieces detected (pretrained, not trained on this set)", (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, f"{len(pieces)} pieces detected (pretrained, not trained on this set)", (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(buf.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


# ------------------------------------------------------------------ dataset
@app.get("/api/dataset")
def dataset_info():
    steps = [{k: s[k] for k in ("id", "title", "how", "fen")} for s in dataset.PLAN]
    return jsonify(steps=steps, counts=dataset.counts())


@app.get("/api/dataset/diagram/<step_id>.svg")
def dataset_diagram(step_id):
    svg = dataset.diagram(step_id)
    if svg is None:
        return Response("unknown", status=404)
    return Response(svg, mimetype="image/svg+xml")


@app.post("/api/dataset/capture")
def dataset_capture():
    return jsonify(ctl.capture_dataset(_body().get("step")))
