"""
Все константы проекта в одном месте.
Меняй здесь — не трогая код модулей.
"""

import os
from pathlib import Path

# .env рядом с проектом: JARVIS_DEVICE_NAME, JARVIS_HOSTAPI, JARVIS_DEVICE,
# JARVIS_LOG_LEVEL, JARVIS_LOG_DIR.
# Файл в .gitignore — значения у каждого свои. Создать: python main.py --setup
try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv есть в requirements.txt, но вдруг
    def load_dotenv(*_a, **_kw) -> bool:
        return False

load_dotenv()


def _env_int(name: str, default: int) -> int:
    """Целое из окружения; при мусоре — default с предупреждением."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        print(f"[config] {name}={raw!r} — не число, беру {default}")
        return default


def _env_bool(name: str, default: bool) -> bool:
    """Логическое из окружения; при мусоре — default с предупреждением.

    True:  1/true/yes/on  (без учёта регистра и пробелов);
    False: 0/false/no/off (без учёта регистра и пробелов);
    другое/пустое/не задано — default.
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    print(f"[config] {name}={raw!r} — не распознано, беру {default}")
    return default

# ──────────────────────── АУДИО ────────────────────────
# Единый микрофон на весь цикл ассистента.
# Один InputStream -> буфер -> потребители (wakeword / VAD).

SAMPLE_RATE = 16000
# Имя устройства устойчивее числового индекса: индекс меняется после
# переподключения USB-карты. Если имя не задано, используется legacy-индекс,
# а при его отсутствии — системный default input.
DEVICE_NAME = os.getenv("JARVIS_DEVICE_NAME", "").strip() or None
HOSTAPI = os.getenv("JARVIS_HOSTAPI", "").strip() or None
DEVICE = _env_int("JARVIS_DEVICE", -1)
AUDIO_BLOCK_SIZE = 1280             # 80 мс при 16 kHz
AUDIO_BUFFER_SEC = 10               # сколько секунд аудио держать в буфере

# ──────────────────────── МОДЕЛИ ────────────────────────

VAD_MODEL = "models/silero_vad.onnx"
VOSK_MODEL = "models/vosk"          # одна модель и на wakeword, и на STT

# ──────────────────────── WAKE WORD ────────────────────────
# Только фонетически близкие к «Джарвис» варианты.
# Дальние слова («гараж» и т.п.) не добавлять — ложные срабатывания.

WAKE_WORDS = (
    "джарвис",
    "джервис",
    "джарвис,",
    "джарви",
    "джарвись",
    "джарис",
    "жарвис",
    "jarvis",
)

# ──────────────────────── VAD ────────────────────────

VAD_FRAME = 512                     # 32 мс при 16 kHz
VAD_SPEECH_THRESHOLD = float(os.getenv("JARVIS_VAD_SPEECH_THRESHOLD", "0.4"))
VAD_SILENCE_THRESHOLD = 0.3
VAD_MIN_SILENCE_SEC = 0.8
VAD_MAX_RECORD_SEC = 6
VAD_MIN_SPEECH_SEC = 0.3

# ──────────────────────── МИКРОФОН ────────────────────────

# Программный усилитель (умножает int16 перед отдачей всем потребителям).
# Полезен, если железо не даёт достаточное усиление.
# Значение 1.0 = без изменений. Пример: 5.0 = 20× в амплитуде (~26 дБ).
MIC_GAIN = float(os.getenv("JARVIS_MIC_GAIN", "1.0"))

# ──────────────────────── WAKEWORD VAD-GATE ────────────────────────
# В тишине работает только дешёвый Silero VAD; тяжёлый Vosk включается
# на речь. Pre-roll — сколько тишины до начала речи отдать распознавателю,
# чтобы не обрезать первое слово.

WW_PREROLL_SEC = 0.4
WW_MAX_UTTERANCE_SEC = 8.0          # длиннее — принудительный FinalResult

# ──────────────────────── TTS ────────────────────────

# Вкл/выкл синтез речи (Piper). Читаем из переменной окружения USE_TTS
# (можно задать в .env): 1/true/yes/on -> True; 0/false/no/off -> False;
# не задано или нераспознано -> False (безопасный headless-дефолт).
# При выключенном TTS воркер не стартует и аудиозависимости
# (sounddevice, numpy) не импортируются — режим для CI/сервера без звуковой карты.
USE_TTS = _env_bool("USE_TTS", False)

SILERO_MODEL = "v5_ru"
SILERO_SPEAKER = "eugene"
SILERO_SAMPLE_RATE = 48000

# Кэш синтеза: hash(текст) → WAV в data/tts_cache. Повторный ответ
# играет мгновенно, без синтеза. Ограничен числом файлов (старые удаляются).
TTS_CACHE_DIR = Path("data/tts_cache")
TTS_CACHE_MAX_FILES = 200

# Стриминг ответа LLM: с какого объёма готового текста начинать озвучку
# по предложениям, не дожидаясь конца генерации. Ответы короче порога
# озвучиваются целиком после (мусорные при этом заменяются готовой фразой).
TTS_STREAM_MIN_CHARS = 30

# ──────────────────────── СЕНСОРЫ ────────────────────────

SENSORS_CMD = "sensors"           # lm_sensors
SENSORS_TIMEOUT_SEC = 3

# ──────────────────────── ОКНА (kdotool) ────────────────────────
# Только чтение: какое окно активно. Управление окнами — не здесь.

KDTOOL_PATH = "kdotool"
WINDOW_CONTEXT_ENABLED = True     # добавлять активное окно в промпт LLM
WINDOW_CONTEXT_TIMEOUT = 2.0
WINDOW_CONTEXT_CACHE_SEC = 2.0

# ──────────────────────── DIALOG ────────────────────────
# После первого обращения (wake word + команда) ассистент остаётся
# «на связи» и слушает следующие команды без повторного «Джарвис».
# Если тишина длится дольше этого времени — режим диалога завершается.
CONVERSATION_TIMEOUT_SEC = 15.0

# ──────────────────────── LLM ────────────────────────

OLLAMA_BASE_URL = "http://localhost:11434/v1"
# Модель берётся из .env (JARVIS_LLM_MODEL), чтобы переключаться без правки кода.
# qwen3-jarvis для голосового ассистента не годится: thinking.values=[true]
# (отключить нельзя), при reasoning_effort="none" в content течёт цепочка
# рассуждений, а 9.1 tok/s на i7-7700HQ не дают уложиться в голосовой диалог.
# qwen2.5:3b — не reasoning, 1.9 ГБ, уже скачана. Откат:
#   JARVIS_LLM_MODEL=qwen3-jarvis:latest  в .env
LLM_MODEL = os.getenv("JARVIS_LLM_MODEL", "qwen2.5:3b")
# Бюджет текстового ответа. ВНИМАНИЕ: до quick wins эта константа была
# объявлена, но НЕ использовалась — llm.py всегда брал LLM_TOOLS_MAX_TOKENS.
# Теперь лимит = LLM_TOOLS_MAX_TOKENS при включённых tools, иначе этот.
LLM_MAX_TOKENS = 30               # обычный текстовый ответ
LLM_TOOLS_MAX_TOKENS = 128        # tool_call требует больше токенов
# Отдельный бюджет для thinking-моделей: рассуждение съедает десятки токенов
# ДО ответа, поэтому 128 всегда заканчивалось finish_reason='length'.
# Применяется только при LLM_THINKING = True.
LLM_THINKING_MAX_TOKENS = 512
LLM_TEMPERATURE = 0.3
LLM_NUM_THREADS = 8
LLM_TIMEOUT_SEC = 30
MAX_HISTORY_MESSAGES = 6          # лимит сообщений в контексте (и в файле истории)
LLM_TOOLS_HINT = (
    "Если просят что-то открыть, запустить, найти или изменить — "
    "вызови подходящую функцию (tool). Для точного математического "
    "вычисления всегда вызывай calculate и передавай выражение, не считай "
    "в уме. Для приветствий, ответов на вопросы и болтовни функция не нужна "
    "— просто ответь текстом."
)
# Thinking/reasoning у Qwen3. Модель qwen3-jarvis собрана с thinking.default=true,
# поэтому Ollama отдаёт текст в поле reasoning/thinking, а content приходит ПУСТЫМ.
# Текстом промпта это не отключается — только полем `think` в запросе.
#   think  -> extra_body={'think': False}   (основной способ)
#   effort -> reasoning_effort='none'
#   none   -> запрос не меняется
# Что работает на вашей Ollama — покажет  python tests/check_llm.py
LLM_THINKING = False
# Замер 2026-10-25 показал: поле think у этой сборки игнорируется
# (thinking.values = [true]), работает только reasoning_effort="none".
LLM_THINK_MODE = "effort"

# Чем заменять пустой/оборванный ответ LLM (ключ готовой фразы).
LLM_EMPTY_FALLBACK = "not_listened"

LLM_SYSTEM_PROMPT = (
    "Ты — Джарвис, голосовой ассистент. "
    "Отвечай по-русски коротко: 1-5 слов, сразу по делу. "
    "Отвечай на все понятные вопросы и команды. "
    "Если запрос бессмысленный или состоит из случайных звуков — "
    "ответь ровно: Не расслышал. "
    "Примеры хороших ответов: "
    "«сколько будет два плюс два» → сначала вызови calculate("
    "с выражением «2+2»); "
    "«привет» → «Привет! Чем помочь?»; "
    "«какая погода» → «Сейчас проверю погоду»; "
    "«расскажи анекдот» → «Коллега, я робот, у меня нет чувства юмора»; "
    "«дбвщта» → «Не расслышал»."
)

# ──────────────────────── ЛОГИРОВАНИЕ ────────────────────────
# Файл: logs/jarvis.log. Ротация по РАЗМЕРУ (предсказуемо на диске),
# уровень файла JARVIS_FILE_LOG_LEVEL, консоль JARVIS_LOG_LEVEL.

LOG_DIR = Path(os.getenv("JARVIS_LOG_DIR", "logs"))
LOG_FILE_NAME = "jarvis.log"
LOG_MAX_BYTES = 5 * 1024 * 1024     # 5 МБ на файл
LOG_BACKUP_COUNT = 5                # хранить 5 архивов
LOG_LEVEL = os.getenv("JARVIS_LOG_LEVEL", "INFO").upper()
LOG_FILE_LEVEL = os.getenv("JARVIS_FILE_LOG_LEVEL", "INFO").upper()

# ──────────────────────── ЗВУКИ ПОДТВЕРЖДЕНИЯ ────────────────────────
# voice   — готовые речевые фразы из src/phrases/ (текущее поведение)
# earcon  — короткий «динь» 180 мс: быстрее на ~0.5 с и меньше эха в микрофон
# off     — тишина
# Создать earcon-WAV:  python tests/generate_earcons.py

CONFIRM_SOUND = os.getenv("JARVIS_CONFIRM_SOUND", "voice").lower()
EARCON_TAIL_SEC = 0.03              # пауза после короткого звука (эхо-хвост)

# ──────────────────────── ИСТОРИЯ ДИАЛОГА ────────────────────────
# Персистентность истории LLM: файл хранит пары user/assistant и
# восстанавливается при старте процесса. Очистка — clear_history()
# (голосовая команда «забудь всё»).
HISTORY_DIR = Path(os.getenv("JARVIS_HISTORY_DIR", "data/history"))
LLM_HISTORY_PATH = Path(os.getenv(
    "JARVIS_LLM_HISTORY_PATH", str(HISTORY_DIR / "llm_history.json")
))

# ──────────────────────── FUZZY (математическое ядро) ────────────────────────
FUZZY_THRESHOLD = 0.70          # прежний порог, пока не подобран по ROC (T10)
FUZZY_LAMBDA = 0.5              # вес символьного расстояния против фонетического
FUZZY_BAND = 4                  # полоса Укконена; None = полная матрица
FUZZY_ENGINE = "wdl"            # "wdl" | "difflib"

# ──────────────────────── INTENT (математическое ядро) ────────────────────────
INTENT_TAU = 0.55               # минимальная P(top1) для выполнения действия
INTENT_DELTA = 0.15             # минимальная маржа P(top1) - P(top2)
INTENT_TAU_DANGEROUS = 0.75     # для действий с побочным эффектом
INTENT_DELTA_DANGEROUS = 0.25
INTENT_ENABLED = True           # False -> прежняя цепочка try_handle
INTENT_NGRAM_MIN = 2
INTENT_NGRAM_MAX = 4

# ──────────────────────── VAD-HMM (математическое ядро) ────────────────────────
VAD_DECODER = "threshold"   # "threshold" | "viterbi"; по умолчанию прежняя логика
VAD_HMM_MODEL = "data/vad_hmm.npz"

# ──────────────────────── WAKEWORD-DTW (математическое ядро) ────────────────────────
WAKEWORD_MODE = "text"          # "text" | "dtw"; по умолчанию прежнее распознавание
WAKEWORD_DTW_THRESHOLD = 0.35   # максимальное нормированное DTW-расстояние
WAKEWORD_DTW_WINDOW = 5         # окно Сако-Чибуры для выравнивания
DATA_WAKEWORD_DIR = Path("data/wakeword")   # эталоны MFCC для DTW-режима

# ──────────────────────── PETRSU ────────────────────────
PETRSU_LOGIN: str = os.getenv("PETRSU_LOGIN", "")
PETRSU_PASSWORD: str = os.getenv("PETRSU_PASSWORD", "")

# ──────────────────────── PATHS ────────────────────────
OBSIDIAN_VAULT_PATH: str = os.getenv("OBSIDIAN_VAULT_PATH", str(Path.home() / "Obsidian" / "Study"))
BIO_ROOT: str = os.getenv("BIO_ROOT", "/mnt/hdd_storage/УЧЁБА/Биография")
STUDY_CORE_ROOT: str = os.getenv("STUDY_CORE_ROOT", str(Path.home() / ".local/share/study-core"))

# ──────────────────────── MODELS ────────────────────────
PIPER_MODEL_PATH: str = os.getenv("PIPER_MODEL_PATH", str(Path(__file__).parent / "models" / "ru_RU-jarvis-medium.onnx"))
PIPER_CONFIG_PATH: str = os.getenv("PIPER_CONFIG_PATH", str(Path(__file__).parent / "models" / "ru_RU-jarvis-medium.onnx.json"))
WHISPER_MODEL_PATH: str = os.getenv("WHISPER_MODEL_PATH", str(Path.home() / ".local/share/jarvis/whisper/ggml-base.bin"))

# ──────────────────────── CACHE ────────────────────────
JARVIS_CACHE_DIR: str = os.getenv("JARVIS_CACHE_DIR", str(Path.home() / ".cache/jarvis"))
SCHEDULE_CACHE_TTL_HOURS: int = int(os.getenv("SCHEDULE_CACHE_TTL_HOURS", "24"))

# ──────────────────────── AGE ENCRYPTION ────────────────────────
AGE_KEY_PATH: str = os.getenv("AGE_KEY_PATH", str(Path.home() / ".local/share/jarvis/age.key"))

# ──────────────────────── MODE ────────────────────────
JARVIS_MODE: str = os.getenv("JARVIS_MODE", "study")  # study | work | rest

# ──────────────────────── BRIEF ────────────────────────
BRIEF_MORNING_HOUR: int = int(os.getenv("BRIEF_MORNING_HOUR", "7"))
BRIEF_EVENING_HOUR: int = int(os.getenv("BRIEF_EVENING_HOUR", "20"))
BRIEF_ADAPTIVE: bool = os.getenv("BRIEF_ADAPTIVE", "true").lower() == "true"