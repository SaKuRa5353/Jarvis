package com.contest.offlineassistant.intents

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.time.LocalDate
import java.time.LocalTime

class ParamParsersTest {

    @Test
    fun testParseTimeValid() {
        assertEquals(LocalTime.of(7, 0), ParamParsers.parseTime("на семь утра"))
        assertEquals(LocalTime.of(7, 30), ParamParsers.parseTime("на 7:30"))
        assertEquals(LocalTime.of(12, 0), ParamParsers.parseTime("в полдень"))
        assertEquals(LocalTime.of(21, 0), ParamParsers.parseTime("на девять вечера"))
        assertEquals(LocalTime.of(14, 15), ParamParsers.parseTime("14:15"))
    }

    @Test
    fun testParseTimeEdgeCases() {
        assertNull(ParamParsers.parseTime("на 25 часов"))
        assertNull(ParamParsers.parseTime(""))
        assertNull(ParamParsers.parseTime("просто текст без времени"))
    }

    @Test
    fun testParseDurationInSeconds() {
        val secResult = ParamParsers.parseDurationInSeconds("на 30 секунд")
        assertEquals(30000L, secResult?.first)
        assertEquals("30 сек", secResult?.second)

        val minResult = ParamParsers.parseDurationInSeconds("на 2 минуты")
        assertEquals(120000L, minResult?.first)
        assertEquals("2 мин", minResult?.second)
    }

    @Test
    fun testParseDateValid() {
        val today = LocalDate.now()
        assertEquals(today, ParamParsers.parseDate("сегодня"))
        assertEquals(today.plusDays(1), ParamParsers.parseDate("завтра"))
        assertEquals(today.plusDays(2), ParamParsers.parseDate("послезавтра"))
    }

    @Test
    fun testParseDateEdgeCases() {
        assertNull(ParamParsers.parseDate("в неведомый день"))
        assertNull(ParamParsers.parseDate(""))
        assertNull(ParamParsers.parseDate("просто текст"))
    }

    @Test
    fun testExtractAfterValid() {
        assertEquals("купить хлеб", ParamParsers.extractAfter("создай заметку купить хлеб", listOf("создай заметку")))
        assertEquals("москвы", ParamParsers.extractAfter("проложи маршрут до москвы", listOf("проложи маршрут до")))
    }

    @Test
    fun testExtractAfterEdgeCases() {
        assertNull(ParamParsers.extractAfter("привет", listOf("создай заметку")))
        assertNull(ParamParsers.extractAfter("", listOf("создай заметку")))
    }
}
