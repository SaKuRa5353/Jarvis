"""Единый реестр команд — источник истины для intent.py и llm_tools.py.

Раньше данные о сайтах/приложениях/действиях дублировались в трёх местах:
CATALOG (intent.py), TOOLS + белые списки (llm_tools.py) и сами модули
commands/. Теперь описание живёт здесь, а потребители импортируют его.

Добавление новой команды:
  1. запись в этом файле (данные);
  2. логика исполнения — в соответствующем src/commands/<модуль>.py;
  3. при необходимости — особая логика supports() в intent.py.
"""

from __future__ import annotations

from dataclasses import dataclass


# ── Сайты: ключ → (url, фраза для озвучки, триггеры для Байеса) ──

@dataclass(frozen=True)
class SiteTarget:
    url: str
    phrase: str          # «Открываю {phrase}»
    patterns: tuple[str, ...]  # триггерные подстроки для intent-каталога


SITES: dict[str, SiteTarget] = {
    "vk": SiteTarget("https://vk.com/feed", "вконтакт",
                     ("вк", "вконтакте", "вэ ка", "века", "vk", "в вк", "в контакте")),
    "youtube": SiteTarget("https://www.youtube.com/", "ютуб",
                          ("ютуб", "youtube", "ютубе")),
    "deepseek": SiteTarget("https://chat.deepseek.com/", "дипсик",
                           ("дипсик", "дипсика", "дип сик", "дикси", "deepseek", "deep sick", "депсик")),
    "avito": SiteTarget("https://www.avito.ru/", "авито", ("авито",)),
    "github": SiteTarget("https://github.com/", "гитхаб", ("гитхаб", "github")),
    "music": SiteTarget("https://music.yandex.ru/", "музыку", ("музыка", "музыку")),
    "schedule": SiteTarget("https://petrsu.ru/schedule/term?group=22404", "расписание",
                           ("расписание",)),
    "mail": SiteTarget("https://mail.google.com/mail/u/0/#inbox", "почту",
                       ("почта", "почту")),
    "moodle": SiteTarget("https://moodle2.petrsu.ru/", "мудл", ("мудл",)),
}


# ── Приложения: ключ → (команда запуска, фраза, триггеры) ──

@dataclass(frozen=True)
class AppTarget:
    cmd: list[str]
    phrase: str
    patterns: tuple[str, ...]


APPS: dict[str, AppTarget] = {
    "проводник": AppTarget(["dolphin"], "проводник",
                           ("проводник", "файлы", "документы", "папк")),
    "vscode": AppTarget(["code"], "редактор кода",
                        ("vscode", "вс код", "вс-код", "vs code", "visual studio", "вс студия", "код")),
    "браузер": AppTarget(["brave"], "браузер", ("браузер", "brave", "брейв")),
    "терминал": AppTarget(["konsole"], "терминал", ("терминал", "консоль", "konsole")),
    "telegram": AppTarget(["Telegram"], "телеграм", ("телеграм", "telegram", "тг", "телега")),
}


# ── Системные действия: ключ → (команда, ответ, ключ фразы) ──

@dataclass(frozen=True)
class SystemAction:
    cmd: list[str] | None   # None — исполнение особое (скриншот)
    answer: str
    phrase_key: str | None
    dangerous: bool = True


SYSTEM_ACTIONS: dict[str, SystemAction] = {
    "screenshot": SystemAction(None, "Делаю скриншот", "screenshot"),
    "lock": SystemAction(["loginctl", "lock-session"], "Блокирую экран", "lock_screen"),
    "volume_up": SystemAction(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "+10%"],
                              "Делаю громче", "volume_up"),
    "volume_down": SystemAction(["pactl", "set-sink-volume", "@DEFAULT_SINK@", "-10%"],
                                "Делаю тише", "volume_down"),
    "volume_mute": SystemAction(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "1"],
                                "Выключаю звук", "volume_mute"),
    "volume_unmute": SystemAction(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"],
                                  "Включаю звук", "volume_unmute"),
}