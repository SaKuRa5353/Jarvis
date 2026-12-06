package com.contest.offlineassistant.metrics

import org.junit.Assert.assertEquals
import org.junit.Test

class WordErrorRateTest {

    @Test
    fun testPerfectMatch() {
        val ref = listOf("поставь", "будильник", "на", "семь", "утра")
        val hyp = listOf("поставь", "будильник", "на", "семь", "утра")
        val wer = WordErrorRate.calculate(ref, hyp)
        assertEquals(0.0, wer, 0.001)
    }

    @Test
    fun testEmptyHypothesis() {
        val ref = listOf("создай", "заметку")
        val hyp = emptyList<String>()
        val wer = WordErrorRate.calculate(ref, hyp)
        assertEquals(1.0, wer, 0.001)
    }

    @Test
    fun testInsertion() {
        val ref = listOf("который", "час")
        val hyp = listOf("скажи", "который", "час")
        val wer = WordErrorRate.calculate(ref, hyp)
        // 1 вставка на 2 слова эталона = 0.5
        assertEquals(0.5, wer, 0.001)
    }

    @Test
    fun testDeletion() {
        val ref = listOf("проложи", "маршрут", "до", "москвы")
        val hyp = listOf("маршрут", "до", "москвы")
        val wer = WordErrorRate.calculate(ref, hyp)
        // 1 удаление на 4 слова эталона = 0.25
        assertEquals(0.25, wer, 0.001)
    }

    @Test
    fun testSubstitution() {
        val ref = listOf("какая", "дата")
        val hyp = listOf("какое", "время")
        val wer = WordErrorRate.calculate(ref, hyp)
        // 2 замены на 2 слова эталона = 1.0
        assertEquals(1.0, wer, 0.001)
    }
}
