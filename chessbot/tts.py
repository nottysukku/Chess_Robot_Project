"""Natural English speech synthesis using Piper neural TTS (VITS + HiFi-GAN vocoder).

Voice models live under ``models/piper/`` (``.onnx`` + ``.onnx.json``).
"""
from collections import OrderedDict
import io
import logging
from pathlib import Path
import threading
import wave

from . import config

log = logging.getLogger("chessbot")

MODEL_DIR = config.ROOT / "models" / "piper"
DEFAULT_VOICE = "en_US-lessac-medium"
CACHE_LIMIT = 64


def discover_voices(model_dir=MODEL_DIR):
    """Return {voice_id: Path} for every Piper .onnx model with a matching .onnx.json."""
    root = Path(model_dir)
    if not root.exists():
        return {}
    voices = {}
    for onnx_path in sorted(root.rglob("*.onnx")):
        cfg_path = Path(str(onnx_path) + ".json")
        if cfg_path.exists():
            voices[onnx_path.stem] = onnx_path
    return voices


def available(model_dir=MODEL_DIR):
    """True if piper-tts is installed and at least one voice model is present."""
    if not discover_voices(model_dir):
        return False
    try:
        import piper.voice  # noqa: F401
        return True
    except ImportError:
        return False


class EnglishSpeaker:
    """Thread-safe lazy Piper vocoder wrapper with an in-memory WAV cache."""

    def __init__(self, model_dir=MODEL_DIR, default_voice=DEFAULT_VOICE):
        self.model_dir = Path(model_dir)
        self.default_voice = default_voice
        self._lock = threading.Lock()
        self._voices = {}
        self._cache = OrderedDict()

    def list_voices(self):
        return list(discover_voices(self.model_dir).keys())

    def _resolve_voice(self, voice_name=None):
        found = discover_voices(self.model_dir)
        if not found:
            return None, None
        if voice_name and voice_name in found:
            return voice_name, found[voice_name]
        if self.default_voice in found:
            return self.default_voice, found[self.default_voice]
        first = next(iter(found))
        return first, found[first]

    def _get_model(self, voice_name=None):
        name, path = self._resolve_voice(voice_name)
        if path is None:
            return None, None
        if name not in self._voices:
            from piper.voice import PiperVoice
            log.info("Loading Piper English vocoder: %s", name)
            self._voices[name] = PiperVoice.load(path)
        return name, self._voices[name]

    def warmup(self, voice_name=None):
        """Load the default vocoder model in advance so the first phrase is instant."""
        with self._lock:
            try:
                name, model = self._get_model(voice_name)
                if model is not None:
                    buf = io.BytesIO()
                    with wave.open(buf, "wb") as wf:
                        model.synthesize_wav("Ready.", wf)
                    log.info("English vocoder ready (%s)", name)
            except Exception as exc:
                log.warning("English vocoder warmup failed: %s", exc)

    def synthesize(self, text, voice_name=None, speed=1.0):
        """Return WAV bytes for `text`, or None if no vocoder model is available."""
        text = (text or "").strip()
        if not text:
            return None
        speed = max(0.5, min(2.0, float(speed)))
        with self._lock:
            name, model = self._get_model(voice_name)
            if model is None:
                return None
            key = (name, round(speed, 2), text)
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached

            from piper.config import SynthesisConfig
            syn_cfg = SynthesisConfig(length_scale=1.0 / speed)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                model.synthesize_wav(text, wf, syn_config=syn_cfg)
            wav_bytes = buf.getvalue()
            self._cache[key] = wav_bytes
            if len(self._cache) > CACHE_LIMIT:
                self._cache.popitem(last=False)
            return wav_bytes
