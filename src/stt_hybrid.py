"""Hybrid STT: Vosk for short commands, faster-whisper for long dictation."""
from __future__ import annotations

import tempfile
import wave
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

# Vosk (existing) - import from your current stt.py
try:
    from src.stt import VoskSTT, record_audio
except ImportError:
    VoskSTT = None
    record_audio = None

# Whisper model (singleton)
_whisper_model: Optional[WhisperModel] = None
_whisper_lock = __import__("threading").Lock()


def _get_whisper_model() -> WhisperModel:
    global _whisper_model
    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
    return _whisper_model


def transcribe_with_whisper(audio_path: Path, language: str = "ru") -> str:
    """Transcribe audio file using faster-whisper."""
    model = _get_whisper_model()
    segments, _ = model.transcribe(str(audio_path), language=language, vad_filter=True)
    return " ".join(seg.text for seg in segments).strip()


def record_and_transcribe(
    max_duration: float = 30.0,
    vad_threshold: float = 0.02,
    use_whisper: bool = False
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """
    Record audio and transcribe.
    If use_whisper=True or duration > 10s -> Whisper, else Vosk.
    Returns (audio_data, text) or (None, None).
    """
    # Record audio (reuse your existing VAD recorder)
    if record_audio is None:
        raise RuntimeError("Vosk recorder not available")

    audio_data, text = record_audio(max_duration=max_duration, vad_threshold=vad_threshold)

    if text and not use_whisper:
        # Vosk succeeded for short command
        return audio_data, text

    if audio_data is None:
        return None, None

    # Save to temp file for Whisper
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        wav_path = Path(f.name)

    try:
        # Write wav
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(16000)
            wf.writeframes(audio_data.tobytes())

        # Transcribe with Whisper
        text = transcribe_with_whisper(wav_path)
        return audio_data, text

    except Exception as e:
        print(f"[STT Hybrid] Whisper failed: {e}")
        return audio_data, text  # Return Vosk result as fallback
    finally:
        wav_path.unlink(missing_ok=True)


class HybridSTT:
    """Hybrid STT interface compatible with existing code."""

    def __init__(self):
        self.vosk_stt = VoskSTT() if VoskSTT else None

    def transcribe_short(self, audio_data: np.ndarray) -> str:
        """Fast transcription for commands (< 3 sec). Uses Vosk."""
        if self.vosk_stt:
            return self.vosk_stt.transcribe(audio_data)
        return ""

    def transcribe_long(self, audio_path: Path) -> str:
        """High-quality transcription for dictation. Uses Whisper."""
        return transcribe_with_whisper(audio_path)