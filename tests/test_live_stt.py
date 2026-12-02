"""Unit-тесты scripts.live_stt: без микрофона, сети, моделей и пользовательских WAV.

Все «внешние» объекты — детерминированные заглушки: Vosk, Faster-Whisper,
VAD, подписчик микрофона и часы. Циклы распознавания завершаются через
``should_stop``, а заглушка подписчика падает с AssertionError, если цикл
читает после конца данных, — поэтому тест не может повиснуть.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from scripts import live_stt
from scripts.live_stt import (
    DEFAULT_FINAL_DELAY_SEC,
    DEFAULT_UPDATE_INTERVAL_SEC,
    DEFAULT_WINDOW_SIZE_SEC,
    FasterWindower,
    VoskStreamer,
    _parse_args,
    main,
    run_faster,
    run_vosk,
)

SR = 16000
FRAME = 512


# ─── Заглушки и защита от обращения к «железу» ──────────────────────────────


class FakeKaldiRecognizer:
    """Сценарий: accepts[i] — ответ AcceptWaveform на i-й блок."""

    script_accepts: list[bool] = []
    script_partials: list[str] = []
    final_text = "привет мир"

    def __init__(self, model: object, sample_rate: int) -> None:
        self.model = model
        self.sample_rate = sample_rate
        self.calls = 0

    def AcceptWaveform(self, data: bytes) -> bool:  # noqa: N802 — API Vosk
        i = self.calls
        self.calls += 1
        return self.script_accepts[i] if i < len(self.script_accepts) else False

    def PartialResult(self) -> str:  # noqa: N802
        i = max(self.calls - 1, 0)
        text = self.script_partials[i] if i < len(self.script_partials) else ""
        return json.dumps({"partial": text})

    def Result(self) -> str:  # noqa: N802
        return json.dumps({"text": self.final_text})

    def FinalResult(self) -> str:  # noqa: N802
        return json.dumps({"text": ""})


class FakeWhisperModel:
    """Запоминает аргументы и вызовы transcribe; сети и диска не касается."""

    instances: list[FakeWhisperModel] = []

    def __init__(self, path: str, **kwargs: Any) -> None:
        self.path = path
        self.kwargs = kwargs
        self.calls: list[dict[str, Any]] = []
        FakeWhisperModel.instances.append(self)

    def transcribe(self, audio: np.ndarray, **kwargs: Any):
        self.calls.append({"samples": len(audio), **kwargs})
        text = "предварительный текст" if kwargs.get("beam_size") == 1 else "финальный текст"
        return [SimpleNamespace(text=f" {text} ")], SimpleNamespace(language="ru")


@pytest.fixture(autouse=True)
def fake_backends(monkeypatch: pytest.MonkeyPatch) -> type[FakeWhisperModel]:
    FakeWhisperModel.instances = []
    FakeKaldiRecognizer.script_accepts = []
    FakeKaldiRecognizer.script_partials = []
    FakeKaldiRecognizer.final_text = "привет мир"

    vosk = ModuleType("vosk")
    vosk.KaldiRecognizer = FakeKaldiRecognizer  # type: ignore[attr-defined]
    fw = ModuleType("faster_whisper")
    fw.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vosk", vosk)
    monkeypatch.setitem(sys.modules, "faster_whisper", fw)

    def _no_real_vosk_model() -> None:
        raise AssertionError("тест пытается загрузить реальную модель Vosk")

    def _no_real_mic(*_a: object, **_kw: object) -> None:
        raise AssertionError("тест пытается открыть реальный микрофон")

    monkeypatch.setattr("src.vosk_model.get_vosk_model", _no_real_vosk_model)
    monkeypatch.setattr("src.audio.Microphone.start", _no_real_mic)
    return FakeWhisperModel


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    d = tmp_path / "whisper-model"
    d.mkdir()
    (d / "model.bin").write_bytes(b"")  # пустой файл-маркер, модель не читается
    return d


class FakeSub:
    """Подписчик микрофона: выдаёт заданные блоки, после них — ошибка теста."""

    def __init__(self, chunks: list[np.ndarray], *, timeouts_first: int = 0) -> None:
        self._chunks = list(chunks)
        self._i = 0
        self._timeouts = timeouts_first
        self.closed = False
        self.check_calls = 0
        self.check_error: Exception | None = None

    @property
    def exhausted(self) -> bool:
        return self._i >= len(self._chunks)

    def read(self, n: int, timeout: float | None = None) -> np.ndarray:
        if self._timeouts:
            self._timeouts -= 1
            raise TimeoutError
        assert not self.exhausted, "цикл читает после конца данных — нет условия остановки"
        chunk = self._chunks[self._i]
        self._i += 1
        return chunk

    def check(self) -> None:
        self.check_calls += 1
        if self.check_error is not None:
            raise self.check_error

    def close(self) -> None:
        self.closed = True


def frames(n: int, size: int = FRAME) -> list[np.ndarray]:
    return [np.zeros(size, dtype=np.int16) for _ in range(n)]


def counter_clock(step: float) -> Callable[[], float]:
    state = {"t": -step}

    def clock() -> float:
        state["t"] += step
        return state["t"]

    return clock


# ─── Парсер аргументов ──────────────────────────────────────────────────────


def test_parse_args_vosk_defaults() -> None:
    args = _parse_args(["--backend", "vosk"])
    assert args.backend == "vosk"
    assert args.model is None
    assert args.update_interval == DEFAULT_UPDATE_INTERVAL_SEC
    assert args.window_size == DEFAULT_WINDOW_SIZE_SEC
    assert args.final_delay == DEFAULT_FINAL_DELAY_SEC


def test_parse_args_faster_requires_model(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        _parse_args(["--backend", "faster"])
    assert exc.value.code == 2
    assert "--model" in capsys.readouterr().err


def test_parse_args_faster_with_model(tmp_path: Path) -> None:
    args = _parse_args(["--backend", "faster", "--model", str(tmp_path)])
    assert args.backend == "faster"
    assert args.model == tmp_path


def test_parse_args_custom_intervals(tmp_path: Path) -> None:
    args = _parse_args(
        [
            "--backend", "faster", "--model", str(tmp_path),
            "--update-interval", "3.5", "--window-size", "7.0", "--final-delay", "0.5",
        ]
    )  # fmt: skip
    assert (args.update_interval, args.window_size, args.final_delay) == (3.5, 7.0, 0.5)


@pytest.mark.parametrize("option", ["--update-interval", "--window-size", "--final-delay"])
def test_parse_args_rejects_non_positive(option: str, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _parse_args(["--backend", "faster", "--model", str(tmp_path), option, "0"])


def test_parse_args_rejects_invalid_or_missing_backend() -> None:
    with pytest.raises(SystemExit):
        _parse_args(["--backend", "sherpa"])
    with pytest.raises(SystemExit):
        _parse_args([])


def test_help_explains_faster_is_not_native_streaming(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        _parse_args(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "НЕ нативный стриминг" in out
    assert "предварительный" in out
    assert "--model" in out


# ─── main: ошибки до открытия микрофона/модели ──────────────────────────────


def test_main_faster_without_model_exits_before_hardware(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Реальный Microphone.start() защищён заглушкой: при обращении тест упадёт.
    with pytest.raises(SystemExit) as exc:
        main(["--backend", "faster"])
    assert exc.value.code == 2
    assert "--model" in capsys.readouterr().err
    assert FakeWhisperModel.instances == []


def test_main_faster_missing_dir_returns_2_without_mic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["--backend", "faster", "--model", str(tmp_path / "нет-такой")])
    assert rc == 2
    assert "не найдена" in capsys.readouterr().err
    assert FakeWhisperModel.instances == []


def test_main_faster_dir_without_model_bin_returns_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(["--backend", "faster", "--model", str(tmp_path)])
    assert rc == 2
    assert "model.bin" in capsys.readouterr().err
    assert FakeWhisperModel.instances == []


class FakeMic:
    def __init__(self) -> None:
        self.device = 7
        self.started = False
        self.stopped = False
        self.sub = FakeSub([])

    def start(self) -> FakeMic:
        self.started = True
        return self

    def subscribe(self) -> FakeSub:
        return self.sub

    def stop(self) -> None:
        self.stopped = True


def test_main_ctrl_c_stops_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mic = FakeMic()
    monkeypatch.setattr("src.audio.Microphone", lambda: mic)
    monkeypatch.setattr(live_stt, "VoskStreamer", lambda _sr: object())

    def interrupted(*_a: object, **_kw: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(live_stt, "run_vosk", interrupted)
    assert main(["--backend", "vosk"]) == 0
    assert mic.started and mic.stopped and mic.sub.closed
    assert "Остановлено" in capsys.readouterr().out


def test_main_mic_failure_returns_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class BrokenMic(FakeMic):
        def start(self) -> FakeMic:
            raise RuntimeError("нет устройства")

    monkeypatch.setattr("src.audio.Microphone", BrokenMic)
    monkeypatch.setattr(live_stt, "VoskStreamer", lambda _sr: object())
    assert main(["--backend", "vosk"]) == 1
    assert "нет устройства" in capsys.readouterr().err


# ─── VoskStreamer ───────────────────────────────────────────────────────────


def test_vosk_streamer_partial_and_result() -> None:
    FakeKaldiRecognizer.script_accepts = [False, True]
    FakeKaldiRecognizer.script_partials = ["при", ""]
    streamer = VoskStreamer(SR, model=object())
    chunk = np.zeros(FRAME, dtype=np.int16).tobytes()
    assert streamer.accept(chunk) is False
    assert streamer.partial_text() == "при"
    assert streamer.accept(chunk) is True
    assert streamer.result_text() == "привет мир"


def test_vosk_streamer_bad_json_gives_empty_text() -> None:
    streamer = VoskStreamer(SR, model=object())
    streamer._rec.Result = lambda: "не json"  # type: ignore[method-assign]
    assert streamer.result_text() == ""


# ─── FasterWindower ─────────────────────────────────────────────────────────


def test_windower_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="не найдена"):
        FasterWindower(tmp_path / "no-such-dir")
    assert FakeWhisperModel.instances == []


def test_windower_rejects_dir_without_model_bin(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="model.bin"):
        FasterWindower(tmp_path)
    assert FakeWhisperModel.instances == []


def test_windower_loads_only_local_files(model_dir: Path) -> None:
    FasterWindower(model_dir)
    (model,) = FakeWhisperModel.instances
    assert model.path == str(model_dir)
    assert model.kwargs["local_files_only"] is True
    assert model.kwargs["device"] == "cpu"


def test_windower_first_call_only_starts_timer(model_dir: Path) -> None:
    w = FasterWindower(model_dir)
    chunks = [np.zeros(SR, dtype=np.int16)]
    assert w.recognize_lagged(chunks, now=100.0) is None
    assert FakeWhisperModel.instances[0].calls == []


def test_faster_windower_returns_text_after_interval(model_dir: Path) -> None:
    w = FasterWindower(model_dir, update_interval_sec=2.0)
    chunks = [np.zeros(SR, dtype=np.int16)]  # 1 с аудио, больше минимума
    assert w.recognize_lagged(chunks, now=0.0) is None  # старт отсчёта
    assert w.recognize_lagged(chunks, now=2.1) == "предварительный текст"


def test_windower_throttles_between_intervals(model_dir: Path) -> None:
    w = FasterWindower(model_dir, update_interval_sec=2.0)
    model = FakeWhisperModel.instances[0]
    chunks = [np.zeros(SR, dtype=np.int16)]
    w.reset(0.0)

    assert w.recognize_lagged(chunks, now=1.0) is None  # рано
    assert len(model.calls) == 0
    assert w.recognize_lagged(chunks, now=2.0) is not None  # ровно интервал
    assert len(model.calls) == 1
    assert w.recognize_lagged(chunks, now=2.5) is None  # снова рано
    assert w.recognize_lagged(chunks, now=3.9) is None
    assert len(model.calls) == 1
    assert w.recognize_lagged(chunks, now=4.0) is not None
    assert len(model.calls) == 2


def test_windower_skips_too_short_audio(model_dir: Path) -> None:
    w = FasterWindower(model_dir, update_interval_sec=1.0)
    w.reset(0.0)
    short = [np.zeros(SR // 10, dtype=np.int16)]  # 0.1 с < минимума
    assert w.recognize_lagged(short, now=5.0) is None
    assert FakeWhisperModel.instances[0].calls == []


def test_windower_uses_only_last_window(model_dir: Path) -> None:
    w = FasterWindower(model_dir, update_interval_sec=1.0, window_size_sec=2.0)
    w.reset(0.0)
    chunks = [np.zeros(SR, dtype=np.int16) for _ in range(10)]  # 10 с накоплено
    w.recognize_lagged(chunks, now=1.0)
    (call,) = FakeWhisperModel.instances[0].calls
    assert call["samples"] == 2 * SR
    assert call["beam_size"] == 1  # предварительный проход быстрый


def test_windower_transcribe_is_unthrottled_full_pass(model_dir: Path) -> None:
    w = FasterWindower(model_dir, update_interval_sec=1000.0)
    chunks = [np.zeros(SR, dtype=np.int16) for _ in range(3)]
    assert w.transcribe(chunks) == "финальный текст"
    (call,) = FakeWhisperModel.instances[0].calls
    assert call["samples"] == 3 * SR
    assert call["beam_size"] == 5
    assert w.transcribe([]) == ""


# ─── Цикл Vosk ──────────────────────────────────────────────────────────────


def test_run_vosk_shows_partial_then_final(capsys: pytest.CaptureFixture[str]) -> None:
    FakeKaldiRecognizer.script_accepts = [False, False, True]
    FakeKaldiRecognizer.script_partials = ["при", "привет", ""]
    sub = FakeSub(frames(3, live_stt.VOSK_CHUNK))
    run_vosk(sub, VoskStreamer(SR, model=object()), should_stop=lambda: sub.exhausted)

    out = capsys.readouterr().out
    assert "vosk промежуточный" in out
    assert "привет" in out
    assert out.rstrip().endswith("привет мир")
    assert "vosk финал" in out


def test_run_vosk_does_not_repeat_identical_partial(
    capsys: pytest.CaptureFixture[str],
) -> None:
    FakeKaldiRecognizer.script_partials = ["привет"] * 4
    sub = FakeSub(frames(4, live_stt.VOSK_CHUNK))
    run_vosk(sub, VoskStreamer(SR, model=object()), should_stop=lambda: sub.exhausted)
    assert capsys.readouterr().out.count("привет") == 1


def test_run_vosk_does_not_spin_on_dead_microphone() -> None:
    """Раньше TimeoutError глотался вечно; теперь проверяется живость потока."""
    sub = FakeSub([], timeouts_first=3)
    sub.check_error = RuntimeError("поток микрофона умер")
    with pytest.raises(RuntimeError, match="умер"):
        run_vosk(sub, VoskStreamer(SR, model=object()))
    assert sub.check_calls == 1


# ─── Цикл Faster-Whisper ────────────────────────────────────────────────────


def _speech_script(*parts: tuple[float, int]) -> list[float]:
    return [p for prob, count in parts for p in [prob] * count]


def _run_faster_case(
    model_dir: Path, probs: list[float], final_delay: float = 0.1
) -> FakeSub:
    sub = FakeSub(frames(len(probs)))
    it = iter(probs)
    w = FasterWindower(model_dir, update_interval_sec=2.0)
    run_faster(
        sub,
        w,
        vad_prob=lambda _chunk: next(it),
        final_delay_sec=final_delay,
        should_stop=lambda: sub.exhausted,
        clock=counter_clock(0.5),
    )
    return sub


def test_run_faster_shows_preliminary_then_final(
    model_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 2 кадра тишины, 40 кадров речи (≈1.3 с), 4 кадра тишины -> одна финализация.
    _run_faster_case(model_dir, _speech_script((0.0, 2), (1.0, 40), (0.0, 4)))
    out = capsys.readouterr().out
    assert "faster предварит." in out and "предварительный текст" in out
    assert out.count("faster финал") == 1
    assert out.rstrip().endswith("финальный текст")


def test_run_faster_handles_two_phrases(
    model_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    probs = _speech_script((1.0, 40), (0.0, 4), (1.0, 40), (0.0, 4))
    _run_faster_case(model_dir, probs)
    assert capsys.readouterr().out.count("faster финал") == 2


def test_run_faster_terminates_on_silence_only(
    model_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Сценарий прежнего зависания: речи нет, данные кончились."""
    sub = _run_faster_case(model_dir, [0.0] * 50)
    assert sub.exhausted
    assert capsys.readouterr().out == ""
    assert FakeWhisperModel.instances[0].calls == []


def test_run_faster_does_not_transcribe_before_interval(model_dir: Path) -> None:
    # Всего 10 кадров речи (0.3 с) и часы +0.5 с/кадр: аудио < минимума.
    _run_faster_case(model_dir, _speech_script((1.0, 10)))
    assert FakeWhisperModel.instances[0].calls == []


# ─── Приватность: ни файлов, ни логов с текстом ─────────────────────────────


def test_run_does_not_write_files_or_log_transcripts(
    model_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    caplog.set_level("DEBUG")

    FakeKaldiRecognizer.script_accepts = [False, True]
    FakeKaldiRecognizer.script_partials = ["секретная фраза", ""]
    FakeKaldiRecognizer.final_text = "секретная фраза"
    sub = FakeSub(frames(2, live_stt.VOSK_CHUNK))
    run_vosk(sub, VoskStreamer(SR, model=object()), should_stop=lambda: sub.exhausted)
    _run_faster_case(model_dir, _speech_script((1.0, 40), (0.0, 4)))

    assert list(work.iterdir()) == []
    assert "секретная" not in caplog.text
    assert "текст" not in caplog.text
