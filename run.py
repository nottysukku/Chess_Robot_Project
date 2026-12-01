"""Start the Chess Robot web app:  python run.py   then open http://localhost:5050"""
import argparse
import logging
import threading
import webbrowser

from chessbot import config, server
from chessbot.game import Controller


def main():
    ap = argparse.ArgumentParser(description="Chess Robot web app")
    ap.add_argument("--camera", help="camera URL or webcam index (default: DroidCam over USB)")
    ap.add_argument("--port", type=int, default=config.WEB_PORT)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.camera:
        s = config.load_settings()
        s["camera"] = args.camera
        config.save_settings(s)

    ctl = Controller()
    server.ctl = ctl
    ctl.start()
    threading.Thread(target=server.get_speaker().warmup, daemon=True).start()
    url = f"http://localhost:{args.port}"
    print(f"\n  Chess Robot running at {url}\n  (Ctrl+C to stop)\n")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    try:
        server.app.run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)
    finally:
        ctl.shutdown()


if __name__ == "__main__":
    main()
