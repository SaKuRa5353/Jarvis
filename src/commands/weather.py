"""Команда: погода через wttr.in (бесплатно, без API-ключей)."""

import json
import re
import subprocess
from urllib.parse import quote

from src.logger import get_logger

logger = get_logger("commands.weather")


# ──────────────────────── КОНСТАНТЫ ────────────────────────

_WTTR_URL = "https://wttr.in/{city}?format=j1&lang=ru&m"
_TIMEOUT = 10
DEFAULT_CITY = "Петрозаводск"


# Словарь переводов английских описаний погоды
_WEATHER_TRANSLATIONS = {
    "sunny": "солнечно",
    "clear": "ясно",
    "partly cloudy": "переменная облачность",
    "cloudy": "облачно",
    "overcast": "пасмурно",
    "mist": "туман",
    "fog": "туман",
    "freezing fog": "ледяной туман",
    "patchy rain nearby": "местами небольшой дождь",
    "patchy rain possible": "возможен небольшой дождь",
    "light rain": "небольшой дождь",
    "light rain shower": "небольшой ливень",
    "moderate rain": "умеренный дождь",
    "moderate rain at times": "временами умеренный дождь",
    "heavy rain": "сильный дождь",
    "heavy rain at times": "временами сильный дождь",
    "light drizzle": "слабая морось",
    "freezing drizzle": "ледяная морось",
    "light freezing rain": "небольшой ледяной дождь",
    "moderate or heavy freezing rain": "умеренный или сильный ледяной дождь",
    "light snow": "небольшой снег",
    "moderate snow": "умеренный снег",
    "heavy snow": "сильный снег",
    "patchy snow possible": "возможен небольшой снег",
    "blowing snow": "метель",
    "blizzard": "метель",
    "sleet": "мокрый снег",
    "light sleet": "небольшой мокрый снег",
    "moderate or heavy sleet": "умеренный или сильный мокрый снег",
    "thundery outbreaks possible": "возможны грозы",
    "patchy light rain with thunder": "местами небольшой дождь с грозой",
    "moderate or heavy rain with thunder": "умеренный или сильный дождь с грозой",
    "torrential rain shower": "ливень",
    "light rain with thunder": "небольшой дождь с грозой",
}


# ──────────────────────── ЗАПРОС ────────────────────────

# Словарь известных падежных форм популярных городов в Именительный падеж
_KNOWN_CITIES_CASES: dict[str, str] = {
    "москве": "Москва",
    "москву": "Москва",
    "питере": "Санкт-Петербург",
    "петербурге": "Санкт-Петербург",
    "санкт-петербурге": "Санкт-Петербург",
    "самаре": "Самара",
    "самару": "Самара",
    "казани": "Казань",
    "казань": "Казань",
    "петрозаводске": "Петрозаводск",
    "петрозаводск": "Петрозаводск",
    "новосибирске": "Новосибирск",
    "сочи": "Сочи",
}


def normalize_city_name(raw_city: str) -> str:
    """Нормализует название города из предложного/другого падежа в именительный."""
    if not raw_city:
        return ""
    clean = raw_city.strip().lower()
    if clean in _KNOWN_CITIES_CASES:
        return _KNOWN_CITIES_CASES[clean]
    # Если город оканчивается на «е» (например, «Перми»/«Воронеже»), аккуратный fallback
    if len(clean) > 4 and clean.endswith("е"):
        return (clean[:-1] + "ъ").replace("ъ", "").capitalize()
    return raw_city.strip().capitalize()


def _fetch_weather(city: str) -> dict | None:
    encoded_city = quote(city)
    url = _WTTR_URL.format(city=encoded_city)
    command = ["curl", "-s", "--max-time", str(_TIMEOUT), url]
    for attempt in range(2):
        try:
            result = subprocess.run(
                command,
                capture_output=True, text=True, timeout=_TIMEOUT + 2, check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                data = json.loads(result.stdout)
                if isinstance(data, dict):
                    return data
            logger.warning("wttr.in вернул пустой или неполный ответ")
            logger.debug("wttr.in: неполный ответ для города '%s'", city)
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
            logger.warning("Ошибка запроса погоды (попытка %d)", attempt + 1)
            logger.debug("Ошибка запроса погоды: %s", exc)
        if attempt == 0:
            logger.info("Повторяю запрос погоды")
            logger.debug("Повторяю запрос погоды для города '%s'", city)
    return None


# ──────────────────────── ПАРСИНГ ────────────────────────

def _get_city(data: dict, fallback: str) -> str:
    try:
        return data["nearest_area"][0]["areaName"][0]["value"]
    except (KeyError, IndexError):
        return fallback


def _translate_description(desc: str) -> str:
    """Переводит английское описание в русское через словарь."""
    if not desc:
        return ""
    key = desc.strip().lower()
    # Точное совпадение
    if key in _WEATHER_TRANSLATIONS:
        return _WEATHER_TRANSLATIONS[key]
    # Частичное совпадение
    for eng, rus in _WEATHER_TRANSLATIONS.items():
        if eng in key:
            return rus
    # Не нашли — возвращаем как есть
    return desc.strip()


def _get_description(condition: dict) -> str:
    """Берёт русское описание из lang_ru, если оно кириллицей. Иначе переводит."""
    try:
        ru = condition.get("lang_ru")
        if ru and ru[0].get("value"):
            val = ru[0]["value"].strip()
            if val and val.isascii():
                # lang_ru пустой — перевести английский
                pass
            else:
                return val
    except (KeyError, IndexError, TypeError):
        pass

    # Fallback — перевод английского
    try:
        eng = condition["weatherDesc"][0]["value"].strip()
        return _translate_description(eng)
    except (KeyError, IndexError):
        return ""


def _format_wind(kmph: str) -> str:
    try:
        ms = round(int(kmph) / 3.6)
        return f"{ms} метра в секунду"
    except (ValueError, TypeError):
        return ""


def _format_current(data: dict, fallback_city: str) -> str:
    try:
        cur = data["current_condition"][0]
    except (KeyError, IndexError):
        return "Не удалось получить данные о погоде"

    city = _get_city(data, fallback_city)
    temp = cur.get("temp_C", "?")
    feels = cur.get("FeelsLikeC", temp)
    desc = _get_description(cur)
    wind = _format_wind(cur.get("windspeedKmph", ""))
    humidity = cur.get("humidity", "")

    parts = [f"Погода, {city}: сейчас {temp} градусов"]
    if desc:
        parts.append(desc.lower())
    if feels and feels != temp:
        parts.append(f"ощущается как {feels}")
    if wind:
        parts.append(f"ветер {wind}")
    if humidity:
        parts.append(f"влажность {humidity} процентов")

    return ", ".join(parts) + "."


def _format_tomorrow(data: dict, fallback_city: str) -> str:
    try:
        tomorrow = data["weather"][1]
    except (KeyError, IndexError):
        return "Не удалось получить прогноз на завтра"

    city = _get_city(data, fallback_city)
    min_t = tomorrow.get("mintempC", "?")
    max_t = tomorrow.get("maxtempC", "?")

    desc = ""
    try:
        hours = tomorrow.get("hourly", [])
        if len(hours) > 4:
            desc = _get_description(hours[4])
    except (KeyError, IndexError):
        pass

    parts = [f"Завтра в {city} от {min_t} до {max_t} градусов"]
    if desc:
        parts.append(desc.lower())

    return ", ".join(parts) + "."


# ──────────────────────── HANDLER ────────────────────────

_TRIGGERS = ["погод", "температур", "дожд", "солнечн", "ветер", "прогноз"]


def _extract_city(text: str) -> str:
    """Извлекает город из фразы 'погода в Москве' → 'Москва'."""
    raw = ""
    # Ищем "в <Город>" после слова погода/прогноз
    match = re.search(
        r"(?:погод\w*|прогноз\w*)\s+в\s+([а-яёa-z\-]+)",
        text, re.IGNORECASE,
    )
    if match:
        raw = match.group(1).strip()

    if not raw:
        # Общий паттерн "в <Город>"
        match = re.search(r"\bв\s+([А-ЯЁа-яё\-]+)", text)
        if match:
            raw = match.group(1).strip()

    return normalize_city_name(raw) if raw else ""


def try_handle(text: str) -> tuple[str, None, None] | None:
    if not any(w in text for w in _TRIGGERS):
        return None

    is_tomorrow = any(w in text for w in ["завтра", "прогноз"])
    city = _extract_city(text) or DEFAULT_CITY

    logger.info("Запрашиваю погоду (прогноз на завтра: %s)", is_tomorrow)
    logger.debug("Запрашиваю погоду для города: %s", city)

    data = _fetch_weather(city)
    if data is None:
        return "Не могу получить данные о погоде. Проверь интернет.", None, None

    response = _format_tomorrow(data, city) if is_tomorrow else _format_current(data, city)

    # Если форматирование вернуло обрывочную строку (редкий кейс неполного JSON),
    # возвращаем понятный отказ, чтобы ассистент не озвучил случайный осколок.
    if not response or len(response.split()) < 3:
        logger.warning("Запрос погоды вернул неполный ответ")
        logger.debug("Запрос погоды для '%s' вернул неполный ответ", city)
        return "Не могу получить данные о погоде. Проверь интернет.", None, None

    return response, None, None

def get_current_weather_text(city: str = DEFAULT_CITY) -> str:
    """Публичная точка входа: текущая погода текстом (для брифов и команд)."""
    data = _fetch_weather(city)
    if data is None:
        return ""
    return _format_current(data, city)