"""Piper TTS implementation for Jarvis.

This module provides a TTS backend using the Piper TTS engine.
It runs Piper as a subprocess (Popen) and plays the resulting audio
through a chunked sounddevice.OutputStream, enabling physical
interruption (barge-in) via stop_speaking().

The module is headless-safe: heavy deps (numpy, sounddevice) are imported
inside functions so the module can be imported on servers without audio HW.
"""
from __future__ import annotations

import contextlib
import os
import queue
import subprocess
import tempfile
import threading
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from config import PIPER_CONFIG_PATH, PIPER_MODEL_PATH, USE_TTS

# ── Constants ──────────────────────────────────────────────────────────────
# Playback chunk duration in seconds (smaller = faster stop response,
# but more write() calls). 0.05 s = 50 ms at 22050 Hz ≈ 1100 frames.
_PLAYBACK_CHUNK_SEC = 0.05
_PIPER_TIMEOUT_SEC = 30.0  # synthesis timeout


# ── Global state ───────────────────────────────────────────────────────────
_tts_queue: queue.Queue = queue.Queue()
_tts_thread: threading.Thread | None = None

_lock = threading.Lock()
_current_job: _PiperJob | None = None
_stop_generation: int = 0  # incremented on every stop_speaking()


@dataclass
class _PiperJob:
    """A unit of work in the Piper queue."""
    text: str
    callback: Callable[[bool], None] | None
    # Cancellation state
    stop_generation: int = 0          # generation at publish time
    cancel_event: threading.Event = field(default_factory=threading.Event)
    popen: subprocess.Popen | None = None
    stream: object = None             # sounddevice.OutputStream | None
    wav_path: str | None = None
    cancelled: bool = False           # set by worker on cancellation


class _JobCancelled(Exception):
    """Internal exception signalling that the job was cancelled."""
    pass


# ── Helpers ────────────────────────────────────────────────────────────────

def _is_cancelled(job: _PiperJob) -> bool:
    """Check if a job has been cancelled (generation mismatch or event)."""
    return job.cancel_event.is_set() or job.stop_generation != _stop_generation


def _drain_stderr(proc: subprocess.Popen) -> str:
    """Read and decode stderr from a finished process."""
    if proc.stderr is None:
        return ""
    try:
        return proc.stderr.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def _stop_piper_process(proc: subprocess.Popen | None) -> None:
    """Terminate and reap a Piper subprocess (idempotent)."""
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=2.0)


# ── Worker logic ───────────────────────────────────────────────────────────

def _piper_tts_worker() -> None:
    """Background worker: synthesizes and plays Piper jobs from the queue."""
    while True:
        try:
            text, callback = _tts_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        if text is None:  # Sentinel from shutdown_tts()
            _tts_queue.task_done()
            break

        job = _PiperJob(text=text, callback=callback)
        _start_job(job)
        _tts_queue.task_done()


def _start_job(job: _PiperJob) -> None:
    """Publish the job, run synthesis + playback, handle cleanup."""
    with _lock:
        global _current_job
        _current_job = job
        job.stop_generation = _stop_generation

    success = False
    try:
        if _is_cancelled(job):
            raise _JobCancelled()
        _run_piper(job)
        if not _is_cancelled(job):
            _play_wav(job)
        success = not job.cancelled
    except _JobCancelled:
        success = False
    except Exception as exc:
        print(f"[TTS Error] {exc}")
        success = False
    finally:
        # Clean up temp WAV file after playback (or if synthesis failed)
        if job.wav_path is not None:
            Path(job.wav_path).unlink(missing_ok=True)
        with _lock:
            if _current_job is job:
                _current_job = None
        # Callback AFTER cleanup: is_speaking() already reflects "free" state
        if job.callback:
            job.callback(success)


def _run_piper(job: _PiperJob) -> None:
    """Run Piper synthesis (Popen), feeding text and waiting for the WAV."""
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    job.wav_path = wav_path

    if _is_cancelled(job):
        Path(wav_path).unlink(missing_ok=True)
        job.wav_path = None
        raise _JobCancelled()

    cmd = [
        "piper",
        "--model",
        PIPER_MODEL_PATH,
        "--config",
        PIPER_CONFIG_PATH,
        "--output_file",
        wav_path,
        "--sentence_silence",
        "0.2",
    ]

    popen = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    # Publish the process so stop_speaking() can see it
    with _lock:
        job.popen = popen
        cancelled = _is_cancelled(job)

    if cancelled:
        # stop_speaking() raced us between Popen creation and publication
        _stop_piper_process(popen)
        with _lock:
            if job.popen is popen:
                job.popen = None
        Path(wav_path).unlink(missing_ok=True)
        job.wav_path = None
        raise _JobCancelled()

    try:
        # Feed the text
        stdin = popen.stdin
        if stdin is None:
            raise RuntimeError("Piper: stdin недоступен после Popen")
        stdin.write(job.text.encode("utf-8"))
        stdin.close()

        # Wait for synthesis to finish
        try:
            popen.wait(timeout=_PIPER_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            _stop_piper_process(popen)
            Path(wav_path).unlink(missing_ok=True)
            job.wav_path = None
            raise RuntimeError("Piper: синтез не завершился за отведённое время") from None

    except (BrokenPipeError, OSError) as exc:
        # Piper died externally (cancelled)
        _stop_piper_process(popen)
        if _is_cancelled(job):
            Path(wav_path).unlink(missing_ok=True)
            job.wav_path = None
            raise _JobCancelled() from None
        Path(wav_path).unlink(missing_ok=True)
        job.wav_path = None
        raise RuntimeError(f"Piper: не удалось передать текст: {exc}") from exc

    finally:
        with _lock:
            if job.popen is popen:
                job.popen = None

    # Cancellation has priority over exit code
    if _is_cancelled(job):
        Path(wav_path).unlink(missing_ok=True)
        job.wav_path = None
        raise _JobCancelled()

    if popen.returncode != 0:
        stderr = _drain_stderr(popen)
        Path(wav_path).unlink(missing_ok=True)
        job.wav_path = None
        raise RuntimeError(f"Piper failed: {stderr}")

    # File is kept for _play_wav; cleanup happens in _start_job's finally


def _play_wav(job: _PiperJob) -> None:
    """Play the generated WAV through a chunked OutputStream (cancellable)."""
    import numpy as np
    import sounddevice as sd  # type: ignore[import-untyped]

    if job.wav_path is None:
        return

    with wave.open(job.wav_path, "rb") as wf:
        samplerate = wf.getframerate()
        channels = wf.getnchannels()
        frames_data = wf.readframes(wf.getnframes())

    audio = np.frombuffer(frames_data, dtype=np.int16)
    if channels == 2:
        audio = audio.reshape(-1, 2)  # type: ignore[assignment]

    chunk_frames = max(1, int(samplerate * _PLAYBACK_CHUNK_SEC))
    played = 0

    stream = sd.OutputStream(
        samplerate=samplerate,
        channels=channels,
        dtype="int16",
    )

    with _lock:
        job.stream = stream

    stream.start()
    try:
        while played < len(audio):
            if _is_cancelled(job):
                break
            chunk = audio[played:played + chunk_frames]
            stream.write(chunk)
            played += len(chunk)

        if _is_cancelled(job):
            raise _JobCancelled()

    finally:
        try:
            if job.cancelled or _is_cancelled(job):
                stream.abort()  # discard remaining buffers immediately
            else:
                stream.stop()   # wait for buffered audio to drain
        finally:
            stream.close()
            with _lock:
                if job.stream is stream:
                    job.stream = None


def _legacy_speak(text: str, phrase_key: str | None = None,
                  callback: Callable[[bool], None] | None = None) -> None:
    """Fallback to legacy Silero+mpv TTS (src.tts)."""
    try:
        from src.tts import speak as legacy_speak
        legacy_speak(text, phrase_key)
        if callback:
            callback(True)
    except (ImportError, ModuleNotFoundError, RuntimeError):
        # Legacy TTS unavailable (headless CI, missing deps, etc.)
        if callback:
            callback(False)


def _legacy_speak_phrase(phrase_key: str,
                         callback: Callable[[bool], None] | None = None) -> None:
    """Fallback to legacy phrase player (src.tts.speak_phrase)."""
    try:
        from src.tts import speak_phrase as legacy_speak_phrase
        legacy_speak_phrase(phrase_key)
        if callback:
            callback(True)
    except (ImportError, ModuleNotFoundError, RuntimeError):
        if callback:
            callback(False)


def _legacy_stop_speaking() -> None:
    """Fallback to legacy stop_speaking (src.tts)."""
    try:
        from src.tts import stop_speaking as legacy_stop
        legacy_stop()
    except (ImportError, ModuleNotFoundError, RuntimeError):
        pass


def speak(text: str, phrase_key: str | None = None,
          callback: Callable[[bool], None] | None = None) -> None:
    """Queue text for speech synthesis and playback.

    Args:
        text: The text to speak.
        phrase_key: Optional key for phrase tracking (unused in Piper backend).
        callback: Optional callback(result) where result is True on success,
            False on failure/cancellation.
    """
    if not USE_TTS:
        # TTS отключён полностью: никакого legacy-Silero fallback.
        # Callback не вызывается — вызывающий код при USE_TTS=0 не ждёт его.
        return
    _tts_queue.put((text, callback))


def speak_phrase(phrase_key: str, callback: Callable[[bool], None] | None = None) -> None:
    """Speak a predefined phrase by key."""
    if not USE_TTS:
        # TTS отключён: готовые WAV-фразы тоже не воспроизводятся.
        return
    phrases = {
        "welcome": "К вашим услугам",
        "listening": "Слушаю",
        "thinking": "Думаю",
        "done": "Готово",
        "error": "Произошла ошибка",
        "not_listened": "Не расслышал",
        "opening": "Открываю",
    }
    text = phrases.get(phrase_key, phrase_key)
    speak(text, phrase_key, callback)

def stop_speaking() -> None:
    """Physically stop Piper's speech and clear the queue.

    - Cancels active synthesis: terminate → wait → kill the Piper process.
    - Stops active playback: the worker aborts the OutputStream between chunks.
    - Clears pending queue elements: each callback receives False.
    - Does NOT affect other audio backends (Silero/mpv).
    - Idempotent and thread-safe.
    """
    if not USE_TTS:
        # TTS отключён: чистить нечего, legacy-бэкенды не запускались.
        return

    global _stop_generation
    pending: list[tuple[str, Callable[[bool], None] | None]] = []
    proc_to_stop: subprocess.Popen | None = None

    with _lock:
        _stop_generation += 1
        job = _current_job

        # Drain pending queue items
        while True:
            try:
                pending.append(_tts_queue.get_nowait())
            except queue.Empty:
                break

        # Mark the current job as cancelled and grab its process
        if job is not None:
            job.cancel_event.set()
            job.cancelled = True
            if job.popen is not None and job.popen.poll() is None:
                proc_to_stop = job.popen
                job.popen = None  # mark as "stopped by stop_speaking"

    # Reap the process outside the lock (blocking wait with timeouts)
    if proc_to_stop is not None:
        _stop_piper_process(proc_to_stop)

    # Notify callbacks of drained items
    for _text, callback in pending:
        if callback:
            callback(False)


def is_speaking() -> bool:
    """Check if Piper is actively speaking or has queued items."""
    if not USE_TTS:
        # TTS отключён: речи нет никогда.
        return False
    with _lock:
        return _current_job is not None or not _tts_queue.empty()


def init_tts() -> None:
    """Initialize the TTS worker thread."""
    global _tts_thread
    if not USE_TTS:
        return
    if _tts_thread is not None and _tts_thread.is_alive():
        return
    _tts_thread = threading.Thread(
        target=_piper_tts_worker,
        daemon=True,
        name="piper-tts-worker",
    )
    _tts_thread.start()
    # Warmup
    speak_phrase("welcome")


def shutdown_tts() -> None:
    """Shutdown the TTS worker thread."""
    global _tts_thread
    if not USE_TTS:
        return
    stop_speaking()
    _tts_queue.put((None, None))
    if _tts_thread is not None:
        _tts_thread.join(timeout=5.0)
        _tts_thread = None

