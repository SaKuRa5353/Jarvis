package com.contest.offlineassistant.metrics

import android.content.Context
import android.os.BatteryManager
import android.os.Debug
import android.util.Log
import java.io.File
import java.io.FileWriter

data class CommandMetric(
    val command: String,
    val sttMs: Long,
    val routeMs: Long,
    val ttsStartMs: Long,
    val totalMs: Long,
    val timestamp: Long = System.currentTimeMillis()
)

data class WerItem(
    val reference: String,
    val hypothesis: String,
    val wer: Double
)

object MetricsManager {
    private lateinit var appContext: Context
    private val commandMetrics = mutableListOf<CommandMetric>()
    private val werHistory = mutableListOf<WerItem>()
    private var startBatteryLevel = -1

    fun init(context: Context) {
        appContext = context.applicationContext
        startBatteryLevel = getBatteryLevel()
    }

    fun logCommandMetric(command: String, sttMs: Long, routeMs: Long, ttsStartMs: Long, totalMs: Long) {
        val metric = CommandMetric(command, sttMs, routeMs, ttsStartMs, totalMs)
        synchronized(commandMetrics) {
            commandMetrics.add(0, metric)
            if (commandMetrics.size > 20) {
                commandMetrics.removeAt(commandMetrics.size - 1)
            }
        }
        Log.d("Metrics", "command=\"$command\" stt=${sttMs}ms route=${routeMs}ms tts_start=${ttsStartMs}ms total=${totalMs}ms")
        saveMetricsToCsv()
    }

    fun getCommandMetrics(): List<CommandMetric> {
        synchronized(commandMetrics) {
            return commandMetrics.toList()
        }
    }

    fun getAverageTotalTime(): Double {
        val list = getCommandMetrics()
        if (list.isEmpty()) return 0.0
        return list.map { it.totalMs }.average()
    }

    fun getCurrentMemoryUsageMb(): Long {
        val runtime = Runtime.getRuntime()
        return (runtime.totalMemory() - runtime.freeMemory()) / (1024 * 1024)
    }

    fun getNativeHeapMemoryMb(): Long {
        return Debug.getNativeHeapAllocatedSize() / (1024 * 1024)
    }

    fun getModelAssetSizeMb(): Double {
        try {
            val afd = appContext.assets.openFd("model-small.zip")
            val size = afd.length
            afd.close()
            return size.toDouble() / (1024 * 1024)
        } catch (e: Exception) {
            return 45.0 // ~45 MB estimated
        }
    }

    fun getApkSizeMb(): Double {
        try {
            val appInfo = appContext.applicationInfo
            val file = File(appInfo.sourceDir)
            if (file.exists()) {
                return file.length().toDouble() / (1024 * 1024)
            }
        } catch (_: Exception) {}
        return 15.0
    }

    fun getBatteryLevel(): Int {
        try {
            val bm = appContext.getSystemService(Context.BATTERY_SERVICE) as BatteryManager
            return bm.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
        } catch (_: Exception) {}
        return 100
    }

    val referencePhrases = listOf(
        "поставь будильник на семь утра",
        "создай заметку купить хлеб",
        "покажи заметки",
        "который час",
        "какая дата",
        "проложи маршрут до центра",
        "где я",
        "найди заметку хлеб",
        "отмени будильник",
        "привет"
    )

    fun evaluateWer(reference: String, hypothesis: String): Double {
        val wer = WordErrorRate.calculate(reference, hypothesis)
        synchronized(werHistory) {
            werHistory.add(WerItem(reference, hypothesis, wer))
        }
        return wer
    }

    fun getWerHistory(): List<WerItem> {
        synchronized(werHistory) {
            return werHistory.toList()
        }
    }

    fun getAverageWer(): Double {
        val history = getWerHistory()
        if (history.isEmpty()) return 0.0
        return history.map { it.wer }.average()
    }

    private fun saveMetricsToCsv() {
        try {
            val file = File(appContext.filesDir, "metrics_report.csv")
            FileWriter(file, false).use { writer ->
                writer.append("Command,STT_ms,Route_ms,TTS_Start_ms,Total_ms,Timestamp\n")
                for (m in getCommandMetrics()) {
                    writer.append("\"${m.command}\",${m.sttMs},${m.routeMs},${m.ttsStartMs},${m.totalMs},${m.timestamp}\n")
                }
            }
        } catch (e: Exception) {
            Log.e("MetricsManager", "Failed to save metrics CSV", e)
        }
    }
}
