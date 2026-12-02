"""Minimal PyQt6 process for Jarvis biography questions."""
from __future__ import annotations

import json
import sys

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class BioDialog(QDialog):
    """Minimal dialog for answering biography questions."""

    answer_submitted = pyqtSignal(str)
    answer_cancelled = pyqtSignal()

    def __init__(self, question: str, parent: QWidget | None = None):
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


def main():
    # 1. Read question from stdin
    try:
        line = sys.stdin.readline()
        if not line:
            return
        data = json.loads(line)
        question = data.get("question", "")
    except Exception as e:
        print(f"Error reading question: {e}", file=sys.stderr)
        return

    # 2. Start Qt
    app = QApplication(sys.argv)
    app.setApplicationName("Jarvis Bio GUI")

    dialog = BioDialog(question)

    result = {"status": "cancelled", "answer": None}

    def on_submitted(text: str):
        result["status"] = "ok"
        result["answer"] = text

    dialog.answer_submitted.connect(on_submitted)

    # 3. Inform parent we are ready
    print("ready", flush=True)

    dialog.show()
    dialog.raise_()
    dialog.activateWindow()

    app.exec()

    # 4. Print result to stdout
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
