"""Проверка импорта голосового контура без runtime-зависимостей."""

import os
import subprocess
import sys
from pathlib import Path


def test_voice_modules_import_without_runtime_dependencies() -> None:
    """Импорт голосовых модулей не должен запускать runtime-зависимости."""
    code = """
import importlib.abc
import sys


class BlockRuntimeAudio(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ("silero_tts", "vosk", "sounddevice", "onnxruntime")
        if any(fullname == name or fullname.startswith(name + ".") for name in blocked):
            raise ModuleNotFoundError("runtime-зависимость заблокирована тестом", name=fullname)
        return None


sys.meta_path.insert(0, BlockRuntimeAudio())
import src.audio
import src.tts
import src.vad
import src.wakeword
import src.stt
import src.assistant
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_vad_reports_missing_onnxruntime_only_when_used() -> None:
    """VAD импортируется без ONNX, а при создании сессии сообщает о зависимости."""
    code = """
import importlib.abc
import sys


class BlockOnnxRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "onnxruntime" or fullname.startswith("onnxruntime."):
            raise ModuleNotFoundError("onnxruntime заблокирован тестом", name=fullname)
        return None


sys.meta_path.insert(0, BlockOnnxRuntime())
import src.silero_vad

try:
    src.silero_vad.SileroVAD()
except RuntimeError as exc:
    assert "onnxruntime" in str(exc)
else:
    raise AssertionError("ожидалась ясная ошибка об отсутствующем onnxruntime")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_vad_loads_onnxruntime_when_used() -> None:
    """При наличии runtime ONNX-сессия создаётся только при создании VAD."""
    code = """
import sys
import types


class FakeSession:
    def __init__(self, model, providers):
        assert model
        assert providers == ["CPUExecutionProvider"]

    def run(self, *args, **kwargs):
        return None


onnxruntime = types.ModuleType("onnxruntime")
onnxruntime.InferenceSession = FakeSession
sys.modules["onnxruntime"] = onnxruntime

import src.silero_vad

vad = src.silero_vad.SileroVAD()
assert isinstance(vad.session, FakeSession)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_tts_piper_imports_headless_when_tts_disabled() -> None:
    """USE_TTS=0: импорт tts_piper не подтягивает numpy/sounddevice; функции - no-op."""
    code = """
import importlib.abc
import os
import sys

os.environ["USE_TTS"] = "0"


class BlockAudio(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ("sounddevice", "numpy", "silero_tts", "vosk", "onnxruntime")
        if any(fullname == n or fullname.startswith(n + ".") for n in blocked):
            raise ModuleNotFoundError("Dependency blocked by test", name=fullname)
        return None


sys.meta_path.insert(0, BlockAudio())
import config
import src.tts_piper as tts

assert config.USE_TTS is False
assert "sounddevice" not in sys.modules
assert "numpy" not in sys.modules

# No-op: nothing goes into the queue, worker is not started
tts.speak("test")
tts.speak_phrase("welcome")
tts.init_tts()
assert tts._tts_queue.empty()
assert tts._tts_thread is None
assert tts.is_speaking() is False
tts.stop_speaking()
tts.shutdown_tts()
"""
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_tts_piper_worker_starts_when_tts_enabled() -> None:
    """USE_TTS=1: config включает TTS; воркер стартует; аудиозависимости подгружаются лениво."""
    code = """
import importlib.abc
import os
import sys

os.environ["USE_TTS"] = "1"


class BlockSounddevice(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "sounddevice" or fullname.startswith("sounddevice."):
            raise ModuleNotFoundError("sounddevice blocked by test", name=fullname)
        return None


sys.meta_path.insert(0, BlockSounddevice())
import config
import src.tts_piper as tts

assert config.USE_TTS is True
assert "sounddevice" not in sys.modules

# Stub out synthesis + playback (CI has no piper binary / audio device)
tts._run_piper = lambda _job: None
tts._play_wav = lambda _job: None
tts.init_tts()
thread = tts._tts_thread
assert thread is not None and thread.is_alive()
tts.shutdown_tts()
thread.join(timeout=5)
assert not thread.is_alive()
"""
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
def test_env_bool_parses_use_tts_values(monkeypatch) -> None:
    """USE_TTS parse: 1/true/yes/on (any case) -> True; 0/false/no/off -> False; garbage -> default."""
    from config import _env_bool

    for value in ("1", "true", "True", "TRUE", "yes", "YES", "on", "On", "ON", " on "):
        monkeypatch.setenv("USE_TTS", value)
        assert _env_bool("USE_TTS", False) is True, value
    for value in ("0", "false", "FALSE", "no", "NO", "off", "Off", " OFF "):
        monkeypatch.setenv("USE_TTS", value)
        assert _env_bool("USE_TTS", True) is False, value
    monkeypatch.setenv("USE_TTS", "maybe")
    assert _env_bool("USE_TTS", False) is False
    assert _env_bool("USE_TTS", True) is True
    monkeypatch.delenv("USE_TTS", raising=False)
    assert _env_bool("USE_TTS", False) is False
    assert _env_bool("USE_TTS", True) is True


def test_config_use_tts_reflects_environment(tmp_path, monkeypatch) -> None:
    """USE_TTS из окружения отражается в config при импорте.

    Явные значения окружения проверяются в чистом каталоге без .env —
    чтобы тест не зависел от локальных настроек (в CI .env нет).
    Случай «переменная не задана» проверяется отдельно: без .env
    безопасный дефолт — False.
    """
    def _run(code: str, cwd: Path) -> str:
        env = os.environ.copy()
        env.pop("USE_TTS", None)
        # config.py лежит в корне проекта — добавляем его в путь,
        # иначе subprocess в пустом tmp-каталоге не найдёт модуль.
        project_root = Path(__file__).resolve().parent.parent
        env["PYTHONPATH"] = str(project_root) + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-c", code],
            check=False, capture_output=True, text=True, env=env, cwd=cwd,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout

    # Явные значения — детерминированы независимо от .env,
    # потому что переменная окружения имеет приоритет над dotenv.
    explicit_cases = [
        ("os.environ['USE_TTS'] = '0'", False),
        ("os.environ['USE_TTS'] = 'true'", True),
        ("os.environ['USE_TTS'] = 'on'", True),
        ("os.environ['USE_TTS'] = 'off'", False),
    ]
    for env_line, expected in explicit_cases:
        code = (
            "import os\n"
            f"{env_line}\n"
            "import config\n"
            f"assert config.USE_TTS is {expected}, f'USE_TTS={{config.USE_TTS!r}}'\n"
        )
        _run(code, tmp_path)

    # Переменная не задана и .env нет → безопасный дефолт False
    code = (
        "import os\n"
        "os.environ.pop('USE_TTS', None)\n"
        "import config\n"
        "assert config.USE_TTS is False, f'USE_TTS={config.USE_TTS!r}'\n"
    )
    _run(code, tmp_path)


def test_entrypoint_import_chain_headless() -> None:
    """main.py - официальная точка входа; тяжёлые импорты после разбора аргументов.

    Прямой запуск `python src/assistant.py` падает: sys.path[0] = src/ и
    `config` (в корне проекта) невидим. Правильный запуск - из корня проекта:
    `python main.py` или `PYTHONPATH=. python src/assistant.py`.
    """
    code = """
import importlib.abc
import os
import sys

os.environ["USE_TTS"] = "0"


class BlockAudio(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ("silero_tts", "vosk", "sounddevice", "onnxruntime")
        if any(fullname == n or fullname.startswith(n + ".") for n in blocked):
            raise ModuleNotFoundError("Dependency blocked by test", name=fullname)
        return None


sys.meta_path.insert(0, BlockAudio())
# Те же импорты, что делает main.py после парсинга аргументов для обычного режима
from src.logger import setup_logging  # noqa: F401
from src.assistant import run
from src.metrics import metrics  # noqa: F401

assert callable(run)
assert "sounddevice" not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_direct_script_launch_documents_sys_path_issue() -> None:
    """`python src/assistant.py` без корня в sys.path - 'config' не найден.

    Регрессионный контракт: причина ошибки - sys.path, а не сломанный config.py.
    """
    import os
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["USE_TTS"] = "0"
    result = subprocess.run(
        [sys.executable, "src/assistant.py"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    assert result.returncode != 0
    assert "No module named 'config'" in result.stderr
