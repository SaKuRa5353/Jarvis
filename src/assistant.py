"""Оркестратор — главный цикл ассистента с прерыванием.

Режим диалога: после первого обращения (wake word + команда) ассистент
остаётся «на связи» и слушает следующие 15 секунд без повторного «Джарвис».
Если за это время пользователь скажет «Джарвис» — диалог прерывается.

Фразы-филлеры не тормозят обработку: LLM-запрос стартует немедленно,
а «Секунду» / «К вашим услугам» играют параллельно размышлению.
Длинные ответы озвучиваются по предложениям во время генерации LLM.
"""
import atexit
import re
import threading
import time
import traceback
from collections.abc import Callable

from config import CONVERSATION_TIMEOUT_SEC, USE_TTS
from src.audio import Microphone, MicrophoneError
from src.brief_scheduler import check_and_dispatch_briefs
from src.commands import LLM_MARKER, REJECTED_MARKER, plan_command
from src.fuzzy import correct
from src.llm import JarvisLLM
from src.logger import get_logger
from src.metrics import metrics
from src.tts_piper import init_tts, shutdown_tts, speak, speak_phrase, stop_speaking
from src.vad import SpeechRecorder
from src.wakeword import WakewordDetector
from src.window_context import get_window_context

logger = get_logger("assistant")


def _is_false_positive(text: str) -> bool:
    """Отсекает ложные срабатывания: распознали только обращение."""
    normalized = text.lower().strip()
    # Совпадает только если строка состоит из "джарвис" и возможных знаков препинания/пробелов
    return bool(re.match(r'^джарвис[,\.\s]*$', normalized))


# ──────────────────── РАЗМЫШЛЕНИЕ И ВЫДАЧА ────────────────────


def _plan_reply(
    text: str,
    llm: JarvisLLM,
    plan_command_func: Callable,
) -> tuple[str, str, Callable | None, str | None] | None:
    """Размышление над репликой: фильтр, fuzzy-correct, поиск по правилам.

    Возвращает (corrected, response, action, phrase_key) или None,
    если реплика отброшена как ложное срабатывание.
    """
    if _is_false_positive(text):
        logger.warning("[ложное срабатывание — игнор]")
        return None

    corrected = correct(text)
    if corrected != text:
        logger.debug("🔧 ИИ исправил: %r → %r", text, corrected)

    response, action, phrase_key = plan_command_func(corrected, llm)
    return corrected, response, action, phrase_key


def _run_plan(
    response: str | None,
    action: Callable | None,
    phrase_key: str | None,
    detector: WakewordDetector,
    _speak_fn: Callable,
    recorder: SpeechRecorder | None = None,
    mic: "Microphone | None" = None,
) -> None:
    """Исполняет готовый план: реплика + действие."""
    if response is None and action is None:
        return

    # Специальный кейс: био-вопрос через GUI IPC — озвучиваем вопрос,
    # ставим ввод на паузу (не останавливаем RawInputStream), ждём ответа в GUI,
    # гарантированно возобновляем обработку и чистим буферы.
    if isinstance(action, tuple) and action and action[0] == "__BIO_GUI_IPC__":
        _, question = action
        # 1. Озвучиваем вопрос
        _speak_fn(detector, response, phrase_key)

        # 2. Пауза ввода: перестаём раздавать блоки подписчикам (защита от эха).
        # RawInputStream продолжает работать, reader thread жив — это быстро и безопасно.
        from src.audio import pause_input, resume_input
        pause_input()

        # 3. Синхронный GUI IPC (блокирующий; окно может висеть долго).
        # Ограничиваем общее время ожидания, чтобы не зависнуть навсегда.
        try:
            from src.commands import study
            result = study.run_bio_gui_sync(question)
            if result.get("status") == "ok":
                logger.info("✅ Био-ответ сохранён: %s", result.get("detail", ""))
            elif result.get("status") == "cancelled":
                logger.info("❌ Био-диалог отменён пользователем: %s", result.get("detail", ""))
            else:
                logger.error("⚠️ Ошибка био-GUI: %s", result.get("detail", ""))
        finally:
            try:
                if mic is not None:
                    try:
                        mic.drain()
                    except Exception:
                        # Очищаем очереди потребителей отдельно: после bio-GUI
                        # следующим может быть режим диалога, до wait().drain().
                        logger.error(
                            "⚠️ Не удалось очистить общий аудиобуфер после био-диалога; "
                            "повторяю очистку очередей распознавания"
                        )
                        for subscriber in (
                            getattr(detector, "sub", None),
                            getattr(recorder, "sub", None),
                        ):
                            drain = getattr(subscriber, "drain", None)
                            if drain is None:
                                continue
                            try:
                                drain()
                            except Exception:
                                logger.error(
                                    "⚠️ Не удалось очистить очередь распознавания "
                                    "после био-диалога"
                                )
            finally:
                # Вход возобновляется даже при ошибке общей или резервной очистки.
                resume_input()
        return

    if response is not None:
        _speak_fn(detector, response, phrase_key)
    if action is not None:
        try:
            action()
        except Exception as e:
            logger.error("[action error] %s", e)


def _speak_llm_answer(
    ask: "_AskHandle",
    detector: WakewordDetector,
    _speak_fn: Callable,
) -> None:
    """Озвучивает результат LLM-запроса (handle завершён или брошен).

    Длинные ответы уже озвучены стримингом — остаётся хвост (finish).
    Короткие и мусорные идут обычным путём: готовая фраза или speak().
    """
    if ask.abandoned:
        return
    result = ask.result()
    if not result:
        ask.speaker.stop()
        return
    answer, phrase_key = result

    already = ask.speaker.started()
    ask.speaker.finish()  # договаривает хвост, если озвучка началась
    if already:
        return

    if phrase_key == "not_listened":
        logger.info("🔹 Мусорный ответ — играю фразу: %s", phrase_key)
    _speak_fn(detector, answer, phrase_key)


def _process_command(
    text: str,
    llm: JarvisLLM,
    detector: WakewordDetector,
    plan_command_func: Callable,
    _ask_fn: Callable,
    _speak_fn: Callable,
    _get_window_ctx: Callable,
    recorder: SpeechRecorder | None = None,
    mic: "Microphone | None" = None,
) -> None:
    """Обрабатывает одну команду: правила → LLM → ответ."""
    plan = _plan_reply(text, llm, plan_command_func)
    if plan is None:
        return
    corrected, response, action, phrase_key = plan

    if response == REJECTED_MARKER:
        logger.info("Команда отклонена классификатором")
        return

    if response == LLM_MARKER:
        logger.info("🤔 Думаю (LLM)...")
        context = _get_window_ctx()
        if context:
            logger.debug("📎 %s", context)
        # Запрос стартует сразу; фраза «Секунду» играет параллельно ему.
        ask = _ask_fn(llm, detector, corrected, context)
        _speak_llm_answer(ask, detector, _speak_fn)
        return

    _run_plan(response, action, phrase_key, detector, _speak_fn, recorder, mic)


def _process_tail_command(
    text: str,
    llm: JarvisLLM,
    detector: WakewordDetector,
    plan_command_func: Callable,
    _get_window_ctx: Callable,
    recorder: SpeechRecorder | None = None,
    mic: "Microphone | None" = None,
) -> None:
    """Команда, сказанная вместе с обращением («Джарвис, открой код»).

    Правила и LLM-запрос стартуют немедленно и идут параллельно
    приветствию — ответ готов почти сразу после «К вашим услугам».
    """
    box: dict = {}

    def _think() -> None:
        try:
            plan = _plan_reply(text, llm, plan_command_func)
            if plan is None:
                return
            corrected, response, *_ = plan
            if response == LLM_MARKER:
                context = _get_window_ctx()
                if context:
                    logger.debug("📎 %s", context)
                logger.info("🤔 Думаю (LLM)...")
                box["ask"] = _AskHandle(llm, corrected, context)
            box["plan"] = plan
        except Exception:
            logger.error("⚠️ Ошибка размышления: %s", traceback.format_exc())

    thread = threading.Thread(target=_think, daemon=True)
    thread.start()

    # Приветствие играет, пока в фоне идут правила и LLM.
    speak_phrase("welcome")
    thread.join(timeout=15.0)
    if thread.is_alive():
        logger.error("⚠️ _think завис, прерываем принудительно")

    plan = box.get("plan")
    if plan is None:
        return
    corrected, response, action, phrase_key = plan

    if response == LLM_MARKER:
        ask: _AskHandle | None = box.get("ask")
        if ask is None:
            return
        # LLM ещё думает после приветствия — заполняем паузу фразой.
        if detector.wait_or_done(lambda: ask.done, timeout=30.0):
            logger.info("🛑 LLM прервана — начинаем заново")
            ask.cancelled.set()
            ask.abandoned = True
            ask.stop_audio()      # гасит SentenceSpeaker (Silero/mpv)
            stop_speaking()       # гасит Piper TTS (barge-in)
            return
        _speak_llm_answer(ask, detector, _speak_with_interrupt)
        return

    _run_plan(response, action, phrase_key, detector, _speak_with_interrupt, recorder, mic)


# ──────────────────── LLM-ЗАПРОСЫ ────────────────────


class _AskHandle:
    """Запущенный LLM-запрос: стартует немедленно, результат забирают позже.

    Длинный ответ озвучивается по предложениям прямо во время генерации
    (SentenceSpeaker). Пока модель думает, можно играть фразу-филлер
    или приветствие — воспроизведение выстроено в общую очередь.
    """

    def __init__(self, llm: JarvisLLM, text: str, context: str | None = None):
        self._answer: tuple[str, str | None] | None = None
        self._error: Exception | None = None
        self.done = False
        self.abandoned = False  # прерван по wakeword — озвучку погасить
        self.cancelled = threading.Event()
        from src.tts import SentenceSpeaker
        self.speaker = SentenceSpeaker()

        def _do_ask() -> None:
            try:
                self._answer = llm.ask(
                    text,
                    context=context,
                    on_delta=self.speaker.feed,
                    cancel=self.cancelled,
                )
            except Exception as e:
                self._error = e
            finally:
                self.done = True

        self.thread = threading.Thread(target=_do_ask, daemon=True)
        self.thread.start()

    def result(self) -> tuple[str, str | None] | None:
        """Ответ LLM; None при ошибке (ошибка логируется здесь же)."""
        if self._error is not None:
            logger.error("[LLM error] %s", self._error)
            return None
        return self._answer

    def stop_audio(self) -> None:
        """Гасит стриминговую озвучку (прерывание по wakeword)."""
        self.speaker.stop()


def _ask_with_interrupt(
    llm: JarvisLLM,
    detector: WakewordDetector,
    text: str,
    context: str | None = None,
    thinking_phrase: str | None = None,
) -> "_AskHandle":
    """LLM-запрос с прерыванием по wakeword.

    Запрос стартует немедленно; фраза-филлер играет параллельно ожиданию.
    Возвращает handle — завершённый или брошенный (abandoned, озвучку
    которого уже погасили).
    """
    ask = _AskHandle(llm, text, context)
    if detector.wait_or_done(lambda: ask.done, timeout=30.0):
        logger.info("🛑 LLM прервана — начинаем заново")
        ask.cancelled.set()   # сначала отмена, потом гасим звук
        ask.stop_audio()      # гасит SentenceSpeaker (Silero/mpv)
        stop_speaking()       # гасит Piper TTS (barge-in)
        ask.abandoned = True
    return ask


def _ask_no_interrupt(
    llm: JarvisLLM,
    _detector: WakewordDetector,
    text: str,
    context: str | None = None,
    thinking_phrase: str | None = None,
) -> "_AskHandle":
    """LLM-запрос без прерывания (для режима диалога). Фраза — параллельно."""
    ask = _AskHandle(llm, text, context)
    # Ждём максимум 30 секунд. Если LLM завис, помечаем как ошибку и идём дальше.
    ask.thread.join(timeout=30.0)
    if ask.thread.is_alive():
        logger.error("⚠️ LLM-запрос в диалоге завис, прерываем")
        ask.cancelled.set()
        ask.abandoned = True
        ask.stop_audio()
        
    return ask


# ──────────────────── ОЗВУЧКА ────────────────────


def _speak_with_interrupt(
    detector: WakewordDetector,
    text: str,
    phrase_key: str | None = None,
) -> None:
    """Говорит текст через Piper, но если услышит 'Джарвис' — физически прерывает.

    Barge-in: микрофон НЕ ставится на паузу во время Piper TTS,
    поэтому wakeword-детектор продолжает работать. При обнаружении
    'Джарвис' вызывается stop_speaking(), который терминирует
    процесс Piper и abort-ит аудио-поток.
    """
    done_event = threading.Event()

    def _on_complete(_success: bool) -> None:
        done_event.set()

    speak(text, phrase_key, callback=_on_complete)

    if not USE_TTS:
        # TTS полностью отключён: callback не будет вызван — не ждём события,
        # ассистент сразу продолжает работу без звука.
        return

    interrupted = detector.wait_or_done(
        done_event.is_set,
        timeout=60.0,
    )

    if interrupted:
        stop_speaking()
        done_event.wait(timeout=3.0)  # ждём, пока worker обработает отмену
        logger.info("🛑 TTS прерван — начинаем заново")
        detector.sub.drain()  # чистим хвост эха, чтобы не распознать себя


def _speak_no_interrupt(
    _detector: WakewordDetector,
    text: str,
    phrase_key: str | None = None,
) -> None:
    """Говорит текст без прерывания (для режима диалога, где один читатель ww_sub).

    Блокирует до завершения Piper TTS, чтобы следующий чанк
    не начался, пока предыдущий ещё звучит.
    """
    done_event = threading.Event()

    def _on_complete(_success: bool) -> None:
        done_event.set()

    speak(text, phrase_key, callback=_on_complete)

    if not USE_TTS:
        # Piper отключён: speak() не вызывает callback — ждать нечего.
        return
    done_event.wait(timeout=60.0)


# ──────────────────── РЕЖИМ ДИАЛОГА ────────────────────


def _run_conversation(
    llm: JarvisLLM,
    detector: WakewordDetector,
    recorder: SpeechRecorder,
    plan_command_func: Callable,
    mic: "Microphone | None" = None,
) -> bool:
    """Режим диалога: 15 сек без «Джарвис».

    Слушает фразы через wakeword-детектор. Если видит wakeword —
    прерывает диалог. Если видит команда — обрабатывает.

    ВАЖНО: используем версии без прерывания (_speak_no_interrupt /
    _ask_no_interrupt), чтобы не создавать второй читатель на ww_sub —
    внешний цикл и так ловит «Джарвис» и выходит из диалога.
    """
    logger.info("💬 Режим диалога: %d сек", CONVERSATION_TIMEOUT_SEC)
    deadline = time.monotonic() + CONVERSATION_TIMEOUT_SEC

    while time.monotonic() < deadline:
        # Ждём следующую фразу через phrases() — он использует VAD-гейт
        interrupted = False
        for text in detector.phrases(deadline=deadline):
            # Если это wakeword — прерываем диалог и физически
            # останавливаем фоновую Piper-озвучку (barge-in).
            if detector.is_match(text):
                logger.info("🎯 Wakeword в диалоге — выход")
                stop_speaking()
                detector.sub.drain()
                interrupted = True
                break

            # Обработка команды (без прерывания по wakeword)
            _process_command(
                text, llm, detector, plan_command_func,
                _ask_no_interrupt, _speak_no_interrupt,
                get_window_context,
                recorder,
                mic,
            )

        if interrupted:
            return True  # wakeword → начинаем новый цикл с «К вашим услугам»

    logger.info("⏰ Режим диалога завершён (таймаут)")
    return False  # таймаут → начинаем новый цикл с «К вашим услугам»


# ──────────────────── ГЛАВНЫЙ ЦИКЛ ────────────────────


def _warmup_llm(llm: JarvisLLM) -> None:
    """Прогревает модель без записи в историю."""
    logger.info("Прогреваю LLM...")
    try:
        history = llm.history
        llm.history = []
        llm.ask("привет")
        llm.history = history
        logger.info("LLM готова")
    except Exception as e:
        logger.warning("[LLM] прогрев не удался: %s", e)


def _check_briefs() -> None:
    """Check and dispatch scheduled briefs (non-blocking, once per day)."""
    # Use speak() which has signature (text, phrase_key=None, callback=None)
    # compatible with TtsSpeakFunc = Callable[[str, object], None]
    check_and_dispatch_briefs(speak)


def run() -> None:
    # ── Ядро ──
    llm = JarvisLLM()
    mic = Microphone()

    # Подписки: wakeword и VAD слушают ОДИН поток одновременно.
    ww_sub = mic.subscribe()
    vad_sub = mic.subscribe()

    detector = WakewordDetector(ww_sub)
    recorder = SpeechRecorder(vad_sub)

    # ── Прогрев ──
    if USE_TTS:
        logger.info("Прогреваю TTS (Piper)...")
        init_tts()
        logger.info("TTS готов")
    else:
        logger.info("TTS отключён (USE_TTS=0) — headless-режим, без синтеза речи")

    _warmup_llm(llm)

    logger.info("=" * 50)
    logger.info("         ДЖАРВИС ЗАПУЩЕН")
    logger.info("=" * 50)

    # Check briefs on startup (non-blocking)
    _check_briefs()

    # Отчёт метрик при любом выходе из процесса (в т.ч. SIGTERM, SystemExit).
    atexit.register(lambda: metrics.log_report(reset=False))

    # ── Главный цикл ──
    with mic:
        while True:
            try:
                # Check briefs periodically (non-blocking, O(1))
                _check_briefs()

                # 1. Ждём обращения
                wake_text = detector.wait()

                # 2. Если пользователь сказал «Джарвис, открой код» —
                #    команда уже здесь: размышление и LLM-запрос стартуют
                #    сразу, параллельно приветствию (VAD не нужен).
                raw_command = detector.strip_wakeword(wake_text).strip()
                command_text = re.sub(r'^\s*джарвис[,\s]*', '', raw_command, flags=re.IGNORECASE).strip()

                if command_text:
                    logger.info("🗣️ Получена команда после wakeword")
                    logger.debug("🗣️ Команда из хвоста wakeword: %s", command_text)
                    _process_tail_command(
                        command_text, llm, detector, plan_command,
                        get_window_context,
                        recorder,
                        mic,
                    )
                else:
                    # 3. Приветствие УБРАНО — говорим только когда есть команда
                    # speak_phrase("welcome")
                    audio, text = recorder.record()
                    if not text:
                        continue

                    # 4. Обрабатываем команду
                    _process_command(
                        text, llm, detector, plan_command,
                        _ask_with_interrupt, _speak_with_interrupt,
                        get_window_context,
                        recorder,
                        mic,
                    )

                # 5. Режим диалога — слушаем следующие 15 сек без «Джарвис».
                _run_conversation(
                    llm, detector, recorder, plan_command,
                    mic,
                )

            except MicrophoneError as e:
                logger.error("⚠️ Микрофон: %s — перезапуск через 3 сек", e)
                time.sleep(3)
                break
            except KeyboardInterrupt:
                metrics.log_report()
                logger.info("\n👋 Выход")
                break
            except Exception:
                logger.error("⚠️ Ошибка цикла: %s", traceback.format_exc())
                time.sleep(1)

    shutdown_tts()
