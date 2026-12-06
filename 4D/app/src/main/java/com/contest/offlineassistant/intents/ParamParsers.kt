package com.contest.offlineassistant.intents

import java.time.LocalDate
import java.time.LocalTime
import java.time.DayOfWeek

object ParamParsers {

    // Нормализация текста: lowercase, замена ё на е, удаление лишних знаков препинания
    fun normalize(text: String): String {
        return text.lowercase()
            .replace('ё', 'е')
            .replace(Regex("[^a-zа-я0-9\\s:]"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
    }

    // Словарь числительных для времени и таймеров
    private val wordToNumber = mapOf(
        "ноль" to 0, "один" to 1, "одна" to 1, "два" to 2, "две" to 2,
        "три" to 3, "четыре" to 4, "пять" to 5, "шесть" to 6,
        "семь" to 7, "восемь" to 8, "девять" to 9, "десять" to 10,
        "одиннадцать" to 11, "двенадцать" to 12, "тринадцать" to 13,
        "четырнадцать" to 14, "пятнадцать" to 15, "шестнадцать" to 16,
        "семнадцать" to 17, "восемнадцать" to 18, "девятнадцать" to 19,
        "двадцать" to 20, "тридцать" to 30, "сорок" to 40, "пятьдесят" to 50
    )

    fun parseTime(text: String): LocalTime? {
        val norm = normalize(text)

        if (norm.contains("полдень")) return LocalTime.of(12, 0)
        if (norm.contains("полночь")) return LocalTime.of(0, 0)

        // Поиск цифрового времени формата HH:mm или H:mm (например, 7:30, 07:30, 21:00, 1:24)
        val timeRegex = Regex("(\\d{1,2}):(\\d{2})")
        val match = timeRegex.find(norm)
        if (match != null) {
            val hour = match.groups[1]?.value?.toIntOrNull() ?: return null
            val minute = match.groups[2]?.value?.toIntOrNull() ?: return null
            if (hour in 0..23 && minute in 0..59) {
                return LocalTime.of(hour, minute)
            }
        }

        // Поиск текстового времени (например, "семь тридцать", "семь часов", "на семь")
        val tokens = norm.split(" ")
        var hour: Int? = null
        var minute = 0
        var isPM = false
        var isAM = false

        for (i in tokens.indices) {
            val token = tokens[i]
            if (wordToNumber.containsKey(token)) {
                val num = wordToNumber[token]!!
                if (hour == null) {
                    hour = num
                } else {
                    minute = num
                }
            } else if (token.toIntOrNull() != null) {
                val num = token.toInt()
                if (hour == null) hour = num
                else minute = num
            }

            if (token == "утра" || token == "ночи") isAM = true
            if (token == "дня" || token == "вечера") isPM = true
        }

        if (hour == null) return null

        if (isPM && hour < 12) {
            hour += 12
        } else if (isAM && hour == 12) {
            hour = 0
        }

        if (hour !in 0..23 || minute !in 0..59) return null
        return LocalTime.of(hour, minute)
    }

    // Парсинг длительности таймера в миллисекундах и форматированной строке (секунды или минуты)
    fun parseDurationInSeconds(text: String): Pair<Long, String>? {
        val norm = normalize(text)

        // Секунды: "на 30 секунд", "10 секунд", "на 15 сек"
        val secRegex = Regex("(\\d+)\\s*(сек|секунд|секунды|секунду)")
        val secMatch = secRegex.find(norm)
        if (secMatch != null) {
            val sec = secMatch.groups[1]?.value?.toLongOrNull() ?: return null
            return Pair(sec * 1000L, "$sec сек")
        }

        // Минуты: "на 2 минуты", "5 минут", "1 минуту"
        val minRegex = Regex("(\\d+)\\s*(мин|минут|минуты|минуту)")
        val minMatch = minRegex.find(norm)
        if (minMatch != null) {
            val min = minMatch.groups[1]?.value?.toLongOrNull() ?: return null
            return Pair(min * 60 * 1000L, "$min мин")
        }

        // Слова-числительные
        val tokens = norm.split(" ")
        for (i in tokens.indices) {
            val token = tokens[i]
            if (wordToNumber.containsKey(token)) {
                val num = wordToNumber[token]!!.toLong()
                val isSec = norm.contains("сек") || norm.contains("секунд")
                return if (isSec) {
                    Pair(num * 1000L, "$num сек")
                } else {
                    Pair(num * 60 * 1000L, "$num мин")
                }
            }
        }

        return null
    }

    fun parseMinutes(text: String): Int? {
        val duration = parseDurationInSeconds(text) ?: return null
        return (duration.first / 60000L).toInt().coerceAtLeast(1)
    }

    fun parseDate(text: String): LocalDate? {
        val norm = normalize(text)
        val today = LocalDate.now()

        when {
            norm.contains("послезавтра") -> return today.plusDays(2)
            norm.contains("сегодня") -> return today
            norm.contains("завтра") -> return today.plusDays(1)
        }

        val dayOfWeekMap = mapOf(
            "понедельник" to DayOfWeek.MONDAY,
            "вторник" to DayOfWeek.TUESDAY,
            "среда" to DayOfWeek.WEDNESDAY,
            "четверг" to DayOfWeek.THURSDAY,
            "пятница" to DayOfWeek.FRIDAY,
            "суббота" to DayOfWeek.SATURDAY,
            "воскресенье" to DayOfWeek.SUNDAY
        )

        for ((dayName, targetDow) in dayOfWeekMap) {
            if (norm.contains(dayName)) {
                var candidate = today.plusDays(1)
                while (candidate.dayOfWeek != targetDow) {
                    candidate = candidate.plusDays(1)
                }
                return candidate
            }
        }

        return null
    }

    fun extractAfter(text: String, triggers: List<String>): String? {
        val norm = normalize(text)
        for (trigger in triggers) {
            val trigNorm = normalize(trigger)
            val idx = norm.indexOf(trigNorm)
            if (idx != -1) {
                val after = norm.substring(idx + trigNorm.length).trim()
                if (after.isNotBlank()) {
                    return after
                }
            }
        }
        return null
    }
}
