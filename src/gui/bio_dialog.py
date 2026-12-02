"""Minimal PyQt6 dialog for biography answers (uses main thread QApplication)."""
from __future__ import annotations

import os
import queue
import sys
import threading
from typing import Optional

from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject, pyqtSlot
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
)

# Thread-safe request queue
_request_queue: queue.Queue[tuple[str, queue.Queue[Optional[str]]]] = queue.Queue()
_processing = False


class _DialogProcessor(QObject):
    """Helper to process dialog requests in main thread."""
    process_requested = pyqtSignal()

    @pyqtSlot()
    def process(self):
        """Process pending dialog requests (call from main thread)."""
        global _processing
        if _processing:
            return
        try:
            while True:
                question, result_queue = _request_queue.get_nowait()
                _processing = True
                dialog = BioDialog(question)
                
                def on_submitted(text: str):
                    result_queue.put(text)
                    dialog.close()
                    _processing = False
                
                def on_cancelled():
                    result_queue.put(None)
                    dialog.close()
                    _processing = False
                
                dialog.answer_submitted.connect(on_submitted)
                dialog.answer_cancelled.connect(on_cancelled)
                dialog.show()
                dialog.raise_()
                dialog.activateWindow()
                QApplication.processEvents()
                return
        except queue.Empty:
            pass
        except Exception:
            _processing = False
            raise


# Global processor instance (created in main thread)
_processor: Optional[_DialogProcessor] = None


def _ensure_processor():
    """Ensure processor exists and is in main thread."""
    global _processor
    if _processor is None:
        _processor = _DialogProcessor()
        _processor.process_requested.connect(_processor.process)


def _is_gui_available() -> bool:
    """Check if a display server is available for GUI."""
    if os.environ.get("DISPLAY"):
        return True
    # Also check WAYLAND_DISPLAY
    if os.environ.get("WAYLAND_DISPLAY"):
        return True
    return False


def _headless_voice_input(question: str) -> Optional[str]:
    """Fallback: record voice answer using sounddevice + Vosk STT."""
    import time
    import json as json_mod

    try:
        import sounddevice as sd
        import numpy as np
    except ImportError:
        print("[Bio] sounddevice не установлен — голосовой ввод недоступен")
        return None

    try:
        from vosk import Model, KaldiRecognizer
        from config import SAMPLE_RATE, VOSK_MODEL
    except ImportError:
        print("[Bio] vosk не установлен — голосовой ввод недоступен")
        return None

    print(f"\n🎤 [Bio] Вопрос: {question}")
    print("🗣️  Говорите ответ...")

    sr = SAMPLE_RATE
    rec = None
    stream = None
    recording = threading.Event()
    recorded_text = [None]

    def _record():
        nonlocal rec, stream
        try:
            model = Model(VOSK_MODEL)
        except Exception:
            print(f"[Bio] Модель Vosk не найдена: {VOSK_MODEL}")
            return
        rec = KaldiRecognizer(model, sr)
        stream = sd.InputStream(
            samplerate=sr, channels=1, blocksize=int(sr * 0.1),
            dtype="int16", latency="low"
        )
        stream.start()
        speech_started = False
        silence_frames = 0
        max_silence = int(3.0 / 0.1)  # 3 сек тишины
        while not recording.is_set():
            data, overflowed = stream.read(int(sr * 0.1))
            if overflowed:
                continue
            rec.AcceptWaveform(data.tobytes())
            prob = _vad_simple(data, sr)
            if prob > 0.5:
                speech_started = True
                silence_frames = 0
            elif speech_started:
                silence_frames += 1
                if silence_frames >= max_silence:
                    break
        if rec:
            text = rec.FinalResult()
            if text:
                parsed = json_mod.loads(text)
                recorded_text[0] = parsed.get("text", "").strip()

    def _vad_simple(audio: np.ndarray, sr: int) -> float:
        """Simple energy-based VAD."""
        rms = np.sqrt(np.mean(audio.astype(np.float32) ** 2))
        threshold = 300.0
        return min(rms / threshold, 1.0)

    t = threading.Thread(target=_record, daemon=True)
    t.start()

    # Wait for user input in terminal
    try:
        input("\nНажмите Enter когда закончите говорить... ")
    except EOFError:
        pass
    finally:
        recording.set()
        t.join(timeout=5)
        if stream:
            stream.stop()
            stream.close()

    answer = recorded_text[0]
    if answer:
        print(f"✅ Распознано: {answer}")
        return answer
    else:
        print("❌ Не расслышал ответ")
        return None


def show_bio_dialog(question: str) -> Optional[str]:
    """
    Show bio dialog and return answer or None if cancelled.
    Thread-safe: can be called from any thread.

    Falls back to headless voice input if no display is available.
    """
    # Try GUI first
    if _is_gui_available():
        _ensure_processor()
        result_queue: queue.Queue[Optional[str]] = queue.Queue()
        _request_queue.put((question, result_queue))

        # Wake up main thread to process request
        _processor.process_requested.emit()

        # Wait for result (blocking)
        return result_queue.get()

    # Headless fallback: voice input
    print("[Bio] GUI недоступен — использую голосовой ввод")
    return _headless_voice_input(question)


# ─── Dialog UI ───

class BioDialog(QDialog):
    """Minimal dialog for answering biography questions."""

    answer_submitted = pyqtSignal(str)
    answer_cancelled = pyqtSignal()

    def __init__(self, question: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Jarvis — Био-вопрос")
        self.setModal(True)
        self.setWindowFlags(
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.Dialog
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMinimumWidth(500)
        self.setMinimumHeight(300)

        container = QWidget()
        container.setObjectName("container")
        container.setStyleSheet("""
            #container { background: #1e1e2e; border-radius: 12px; border: 1px solid #313244; }
            QLabel { color: #cdd6f4; font-size: 14px; }
            QTextEdit { background: #181825; border: 1px solid #313244; border-radius: 8px; color: #cdd6f4; font-size: 14px; padding: 12px; }
            QTextEdit:focus { border: 1px solid #89b4fa; }
            QPushButton { background: #313244; color: #cdd6f4; border: none; border-radius: 6px; padding: 10px 20px; font-size: 13px; font-weight: 500; }
            QPushButton:hover { background: #45475a; }
            QPushButton#submitBtn { background: #89b4fa; color: #1e1e2e; }
            QPushButton#submitBtn:hover { background: #74c7ec; }
        """)

        layout = QVBoxLayout(container)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        question_label = QLabel(question)
        question_label.setWordWrap(True)
        question_label.setFont(QFont("Inter", 13, QFont.Weight.Medium))
        layout.addWidget(question_label)

        self.answer_edit = QTextEdit()
        self.answer_edit.setPlaceholderText("Ваш ответ... (Enter — сохранить, Esc — отмена)")
        self.answer_edit.setMinimumHeight(120)
        layout.addWidget(self.answer_edit, 1)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        self.cancel_btn = QPushButton("Отмена")
        self.cancel_btn.clicked.connect(self._on_cancel)
        btn_layout.addWidget(self.cancel_btn)

        self.submit_btn = QPushButton("Сохранить")
        self.submit_btn.setObjectName("submitBtn")
        self.submit_btn.clicked.connect(self._on_submit)
        self.submit_btn.setDefault(True)
        btn_layout.addWidget(self.submit_btn)

        layout.addLayout(btn_layout)

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(container)

        QTimer.singleShot(0, self._center_and_focus)

    def _center_and_focus(self):
        screen = self.screen().availableGeometry()
        self.move((screen.width() - self.width()) // 2, (screen.height() - self.height()) // 2)
        self.answer_edit.setFocus()

    def _on_submit(self):
        text = self.answer_edit.toPlainText().strip()
        if text:
            self.answer_submitted.emit(text)
        self.close()

    def _on_cancel(self):
        self.answer_cancelled.emit()
        self.close()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Return and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self._on_submit()
        elif event.key() == Qt.Key.Key_Escape:
            self._on_cancel()
        else:
            super().keyPressEvent(event)
