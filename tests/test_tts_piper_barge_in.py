"""Детерминированные тесты сценариев отмены (barge-in) для `src.tts_piper` (A–H).

Проверяется РЕАЛЬНАЯ логика отмены модуля: worker-поток, очередь, stop_generation,
cancel_event, терминирование опубликованного Popen и жизненный цикл OutputStream.
Без реальных аудиоустройств, микрофона, сети и бинарника Piper: синтез
(``_run_piper``) заменяется управляемыми фейками, воспроизведение для сценария E
использует настоящий ``_play_wav`` с подменой ``sounddevice.OutputStream``.

Сценарии:
  A. счастливый путь: speak -> синтез -> воспроизведение -> callback(True);
  B. stop_speaking() при занятом worker'е и элементе в очереди: очередь
     очищается, callback'и получают False;
  C. отмена во время синтеза: опубликованный Popen терминируется и reap'ится,
     callback(False);
  D. отмена между завершением синтеза и стартом воспроизведения: воспроизведение
     не запускается (проверка generation в ``_start_job``);
  E. отмена, пока ``OutputStream.write()`` заблокирован: stop_speaking() не
     блокируется, callback срабатывает (с False) только после возврата из
     write(), поток abort/close'ится воркером;
  F. повторные вызовы stop_speaking(): идемпотентны, генерация +1 за вызов;
  G. конкурентные speak()/stop_speaking() из нескольких потоков: без зависаний;
  H. shutdown_tts() во время активного синтеза: воркер завершается, поток чистый.
"""
from __future__ import annotations

import os
import queue
import tempfile
import threading
import time
import wave

import pytest

import src.tts_piper as tts
from src.tts_piper import _PiperJob


# ── Фейки для subprocess.Popen и sounddevice.OutputStream ──────────────────


class _FakeStdin:
    """Фейк stdin-трубы Piper: накапливает текст и фиксирует close()."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.closed = False

    def write(self, payload: bytes) -> int:
        self.data.extend(payload)
        return len(payload)

    def close(self) -> None:
        self.closed = True


class _FakePopen:
    """Фейк Popen процесса Piper: учитывает poll/terminate/kill/wait.

    ``returncode = None`` означает «процесс ещё жив» (как у реального Popen
    до завершения); terminate()/kill() фиксируют факт вызова и завершают процесс.
    """

    def __init__(self) -> None:
        self.stdin = _FakeStdin()
        self.returncode: int | None = None
        self._terminate_called = False
        self._kill_called = False
        self._wait_called = False

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self._wait_called = True
        return int(self.returncode or 0)

    def terminate(self) -> None:
        self._terminate_called = True
        self.returncode = -15

    def kill(self) -> None:
        self._kill_called = True
        self.returncode = -9


class _FakeOutputStream:
    """Фейк sounddevice.OutputStream с блокируемым write().

    Моделирует реальный конвейер: пока write() заблокирован, worker-поток
    не может проверить отмену; abort() немедленно освобождает write().
    """

    def __init__(self, samplerate: int = 22050, channels: int = 1, dtype: str = "int16") -> None:
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.started = False
        self.stopped = False
        self.aborted = False
        self.closed = False
        self.write_calls = 0
        self.write_started = threading.Event()
        self._blocked = False
        self._unblock = threading.Event()

    def start(self) -> None:
        self.started = True

    def write(self, data: bytes) -> None:
        self.write_calls += 1
        self.write_started.set()
        if self._blocked:
            self._unblock.wait(timeout=5.0)
            self._unblock.clear()

    def unblock_write(self) -> None:
        """Освобождает заблокированный write() (имитация завершения/прерывания чанка)."""
        self._unblock.set()

    def abort(self) -> None:
        self.aborted = True
        self.unblock_write()

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


def _make_wav(path: str) -> None:
    """Создаёт минимальный mono int16 WAV: 22050 Гц, 100 мс тишины."""
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(22050)
        wf.writeframes(b"\x00\x00" * 2205)


def _attach_wav(job: _PiperJob) -> str:
    """Генерирует WAV и связывает его с заданием (аналог реального `_run_piper`)."""
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    _make_wav(path)
    job.wav_path = path
    return path


def _drain_queue() -> None:
    """Полностью очищает очередь TTS. Вызывать только с удерживаемым `tts._lock`."""
    while True:
        try:
            tts._tts_queue.get_nowait()
        except queue.Empty:
            break


# ── Служебные фикстуры и хелперы ───────────────────────────────────────────


@pytest.fixture(autouse=True)
def _clean_tts_module():
    """Каждый тест стартует со сброшенного состояния модуля и завершает воркер.

    Также восстанавливаем оригинальные `_run_piper` / `_play_wav`, чтобы тесты
    не загрязняли друг друга (функции — атрибуты модуля, а не locals в коде).
    """
    original_run, original_play = tts._run_piper, tts._play_wav
    tts.shutdown_tts()
    with tts._lock:
        _drain_queue()
        tts._current_job = None
        tts._stop_generation = 0
        tts._tts_thread = None
        tts.USE_TTS = True
    try:
        yield
    finally:
        tts.shutdown_tts()
        with tts._lock:
            _drain_queue()
            tts._current_job = None
            tts._stop_generation = 0
            tts._tts_thread = None
            tts.USE_TTS = False
        # Восстанавливаем оригинальные функции модуля
        tts._run_piper = original_run
        tts._play_wav = original_play


def _drain_warmup() -> None:
    """Стартует воркер и детерминированно дожидается warmup-задания 'welcome'.

    ``init_tts()`` выставляет warmup-фразу в очередь; пока она не завершилась,
    любые следующие задания ждут. Заменяем синтез/воспроизведение no-op'ами и
    ждём событие завершения warmup'а — без произвольных sleep'ов.
    """
    warmup_done = threading.Event()
    original_run, original_play = tts._run_piper, tts._play_wav
    tts._run_piper = lambda job: None
    tts._play_wav = lambda job: warmup_done.set()
    tts.init_tts()
    assert warmup_done.wait(3.0), "warmup-задание не завершилось за 3 с"
    tts._run_piper = original_run
    tts._play_wav = original_play


# ── Сценарий A: счастливый путь ────────────────────────────────────────────


def test_A_happy_path_callback_true() -> None:
    """A: speak -> синтез -> воспроизведение -> callback(True), затем модуль свободен."""
    _drain_warmup()
    results: list[bool] = []
    finished = threading.Event()
    fake_proc = _FakePopen()

    def mock_run(job: _PiperJob) -> None:
        _attach_wav(job)
        with tts._lock:
            job.popen = fake_proc
        fake_proc.wait()
        with tts._lock:
            job.popen = None

    def mock_play(_job: _PiperJob) -> None:
        pass

    tts._run_piper = mock_run
    tts._play_wav = mock_play
    tts.speak("привет, мир", callback=lambda ok: (results.append(ok), finished.set()))

    assert finished.wait(3.0), "callback счастливой тропы не вызван за 3 с"
    assert results == [True]
    assert fake_proc._wait_called
    assert not tts.is_speaking()


# ── Сценарий B: stop_speaking() с занятым worker'ом и очередью ────────────


def test_B_stop_drains_queued_jobs_with_false_callbacks() -> None:
    """B: активное задание отменяется, элемент в очереди стравливается с callback(False)."""
    _drain_warmup()
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    results: list[bool] = []

    def mock_run(job: _PiperJob) -> None:
        started.set()
        release.wait(3.0)
        if tts._is_cancelled(job):
            raise tts._JobCancelled()
        _attach_wav(job)

    tts._run_piper = mock_run
    tts._play_wav = lambda job: None
    tts.speak("первый", callback=lambda ok: (results.append(ok), finished.set()))
    tts.speak("второй", callback=lambda ok: results.append(ok))

    assert started.wait(2.0), "первое задание не началось"
    tts.stop_speaking()
    release.set()

    assert finished.wait(3.0), "callback отменённого задания не вызван"
    assert results.count(False) == 2, f"оба callback должны получить False, получено: {results}"


# ── Сценарий C: отмена во время синтеза с опубликованным Popen ────────────


def test_C_stop_terminates_published_popen() -> None:
    """C: stop_speaking() забирает job.popen и терминирует процесс Piper."""
    _drain_warmup()
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    results: list[bool] = []
    fake_proc = _FakePopen()

    def mock_run(job: _PiperJob) -> None:
        with tts._lock:
            job.popen = fake_proc
        started.set()
        release.wait(3.0)
        if tts._is_cancelled(job):
            with tts._lock:
                job.popen = None
            raise tts._JobCancelled()
        _attach_wav(job)

    tts._run_piper = mock_run
    tts._play_wav = lambda job: None
    tts.speak("долгий синтез", callback=lambda ok: (results.append(ok), finished.set()))

    assert started.wait(2.0), "синтез не начался"
    assert fake_proc.poll() is None, "процесс должен быть «живым» до отмены"
    tts.stop_speaking()
    assert fake_proc._terminate_called, "stop_speaking не вызвал terminate() у Piper"
    release.set()

    assert finished.wait(3.0), "callback отменённого синтеза не вызван"
    assert results == [False]


# ── Сценарий D: отмена между синтезом и воспроизведением ──────────────────


def test_D_stop_between_synthesis_and_playback_skips_playback() -> None:
    """D: отмена после синтеза, до воспроизведения -> воспроизведение не стартует."""
    _drain_warmup()
    synth_done = threading.Event()
    stop_done = threading.Event()
    playback_started = threading.Event()
    finished = threading.Event()
    results: list[bool] = []

    def mock_run(job: _PiperJob) -> None:
        _attach_wav(job)
        synth_done.set()
        stop_done.wait(3.0)  # гарантируем, что stop_speaking() уже выполнен
        if tts._is_cancelled(job):
            raise tts._JobCancelled()

    def mock_play(_job: _PiperJob) -> None:
        playback_started.set()

    tts._run_piper = mock_run
    tts._play_wav = mock_play
    tts.speak("гонка", callback=lambda ok: (results.append(ok), finished.set()))

    assert synth_done.wait(2.0), "синтез не завершился"
    tts.stop_speaking()
    stop_done.set()

    assert finished.wait(3.0), "задание не завершилось после отмены"
    assert results == [False]
    assert not playback_started.is_set(), "воспроизведение запустилось после отмены"


# ── Сценарий E: отмена пока OutputStream.write() заблокирован ──────────────


@pytest.mark.hw
def test_E_cancel_while_stream_write_blocked() -> None:
    """E: stop_speaking() не блокируется; callback (False) срабатывает только после
    возврата из write(); abort()/close() вызываются воркером в finally-блоке.
    Требует реального PulseAudio — на CI (без звукового сервера) deselect-ится
    через -m "not hw".
    """
    _drain_warmup()
    import sounddevice as sd

    stream = _FakeOutputStream()
    stream._blocked = True
    finished = threading.Event()
    results: list[bool] = []
    original_out = sd.OutputStream

    def mock_run(job: _PiperJob) -> None:
        _attach_wav(job)

    # Подменяем OutputStream, но оставляем настоящий _play_wav (из модуля)
    sd.OutputStream = lambda *args, **kwargs: stream
    tts._run_piper = mock_run
    try:
        tts.speak("воспроизведение", callback=lambda ok: (results.append(ok), finished.set()))

        # Ждём либо вызов write(), либо вызов callback (на случай ошибки до write)
        write_or_cb = threading.Event()
        def check_done():
            if stream.write_started.is_set() or finished.is_set():
                write_or_cb.set()
        # poll-based wait
        deadline = time.time() + 3.0
        while time.time() < deadline:
            check_done()
            if write_or_cb.is_set():
                break
            time.sleep(0.01)

        # Если callback сработал без write -> ошибка в _play_wav до write()
        if finished.is_set() and not stream.write_started.is_set():
            pytest.fail(f"_play_wav завершился с ошибкой до write(): callback={results}")

        assert stream.write_started.wait(3.0), "write() не был вызван"
        tts.stop_speaking()
        # worker внутри заблокированного write() -> callback ещё не вызван
        assert not finished.is_set(), "callback сработал до освобождения write()"
        # освобождаем write()
        stream.unblock_write()

        assert finished.wait(3.0), "callback не вызван после освобождения write()"
        assert results == [False]
        assert stream.aborted, "OutputStream не был aborted при отмене"
        assert stream.closed, "OutputStream не был закрыт"
    finally:
        sd.OutputStream = original_out
        tts._run_piper = lambda job: None  # восстановится в следующем тесте через fixture


# ── Сценарий F: повторные stop_speaking() ───────────────────────────────────


def test_F_repeated_stop_speaking_increments_generation() -> None:
    """F: идемпотентность, генерация растёт на 1 за каждый вызов."""
    _drain_warmup()
    base = tts._stop_generation
    tts.stop_speaking()
    g1 = tts._stop_generation
    tts.stop_speaking()
    tts.stop_speaking()
    g3 = tts._stop_generation
    assert g1 == base + 1
    assert g3 == base + 3
    assert not tts.is_speaking(), "после остановки модуль должен быть свободен"


# ── Сценарий G: конкурентные speak/stop ─────────────────────────────────────


def test_G_concurrent_speak_and_stop_are_safe() -> None:
    """G: параллельные speak()/stop_speaking() из потоков не дают зависаний."""
    _drain_warmup()
    barrier = threading.Barrier(5)
    tts._run_piper = lambda job: _attach_wav(job)
    tts._play_wav = lambda job: None

    def speak_worker(index: int) -> None:
        barrier.wait(timeout=5.0)
        tts.speak(f"сообщение {index}")

    def stop_worker() -> None:
        barrier.wait(timeout=5.0)
        tts.stop_speaking()

    threads = [
        threading.Thread(target=speak_worker, args=(1,)),
        threading.Thread(target=speak_worker, args=(2,)),
        threading.Thread(target=stop_worker),
        threading.Thread(target=stop_worker),
    ]
    for t in threads:
        t.start()
    barrier.wait(timeout=5.0)
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive(), "один из потоков завис (deadlock)"

    # финальное задание гарантирует, что воркер всё обработал
    final_done = threading.Event()
    tts.speak("финальное", callback=lambda ok: final_done.set())
    assert final_done.wait(5.0), "воркер не обработал финальное задание (deadlock?)"
    assert not tts.is_speaking()


# ── Сценарий H: shutdown_tts() во время активного синтеза ──────────────────


def test_H_shutdown_during_active_synthesis() -> None:
    """H: shutdown_tts() корректно завершает воркер и обнуляет _tts_thread."""
    _drain_warmup()
    started = threading.Event()
    release = threading.Event()
    results: list[bool] = []

    def mock_run(job: _PiperJob) -> None:
        started.set()
        release.wait(5.0)
        if tts._is_cancelled(job):
            raise tts._JobCancelled()
        _attach_wav(job)

    tts._run_piper = mock_run
    tts._play_wav = lambda job: None
    tts.speak("завершение", callback=lambda ok: results.append(ok))

    assert started.wait(2.0), "синтез не начался"
    worker = tts._tts_thread
    assert worker is not None and worker.is_alive()

    shutdown_done = threading.Event()

    def do_shutdown() -> None:
        tts.shutdown_tts()
        shutdown_done.set()

    st = threading.Thread(target=do_shutdown, daemon=True)
    st.start()
    release.set()  # освобождаем синтез, чтобы воркер мог дойти до sentinel
    assert st.join(timeout=5.0) is None and not st.is_alive(), "shutdown_tts завис"
    worker.join(timeout=5.0)
    assert not worker.is_alive(), "воркер не завершился после shutdown"
    assert tts._tts_thread is None
    assert results == [False], "задание должно быть помечено отменённым"
