package com.contest.offlineassistant.metrics

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp

@Composable
fun MetricsScreen(onBack: () -> Unit) {
    var selectedTab by remember { mutableStateOf(0) }
    val tabs = listOf("⏱️ Время и Память", "🎯 Тест WER")

    Surface(modifier = Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
        Column(modifier = Modifier.fillMaxSize().padding(16.dp)) {
            // Top Bar
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "📊 Метрики контеста 4D",
                    style = MaterialTheme.typography.headlineSmall.copy(fontWeight = FontWeight.Bold)
                )
                OutlinedButton(onClick = onBack) {
                    Text("Назад")
                }
            }

            Spacer(modifier = Modifier.height(12.dp))

            TabRow(selectedTabIndex = selectedTab) {
                tabs.forEachIndexed { index, title ->
                    Tab(
                        selected = selectedTab == index,
                        onClick = { selectedTab = index },
                        text = { Text(title) }
                    )
                }
            }

            Spacer(modifier = Modifier.height(16.dp))

            when (selectedTab) {
                0 -> PerformanceMetricsTab()
                1 -> WerTestTab()
            }
        }
    }
}

@Composable
fun PerformanceMetricsTab() {
    val metrics = MetricsManager.getCommandMetrics()
    val avgTime = MetricsManager.getAverageTotalTime()
    val ramMb = MetricsManager.getCurrentMemoryUsageMb()
    val nativeMb = MetricsManager.getNativeHeapMemoryMb()
    val modelMb = MetricsManager.getModelAssetSizeMb()
    val apkMb = MetricsManager.getApkSizeMb()
    val battery = MetricsManager.getBatteryLevel()

    LazyColumn(modifier = Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        item {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(16.dp)) {
                    Text("🔋 Системные ресурсы", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    Spacer(modifier = Modifier.height(8.dp))
                    Text("• RAM (JVM): $ramMb MB")
                    Text("• Native Heap: $nativeMb MB")
                    Text("• Модель Vosk (в assets): ${String.format("%.1f", modelMb)} MB")
                    Text("• Размер APK: ${String.format("%.1f", apkMb)} MB")
                    Text("• Уровень батареи: $battery %")
                }
            }
        }

        item {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(16.dp)) {
                    Text("⏱️ Время ответа (Цель: < 2000 мс)", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    Spacer(modifier = Modifier.height(8.dp))
                    Text("Среднее время ответа: ${String.format("%.0f", avgTime)} мс", color = if (avgTime <= 2000) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.error)
                    Text("Всего замеров: ${metrics.size}")
                }
            }
        }

        item {
            Text("Последние команды:", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
        }

        items(metrics) { m ->
            Card(modifier = Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)) {
                Column(modifier = Modifier.padding(12.dp)) {
                    Text("Команда: «${m.command}»", fontWeight = FontWeight.Bold)
                    Spacer(modifier = Modifier.height(4.dp))
                    Text("STT: ${m.sttMs}ms | Route: ${m.routeMs}ms | TTS: ${m.ttsStartMs}ms | Total: ${m.totalMs}ms")
                }
            }
        }
    }
}

@Composable
fun WerTestTab() {
    var selectedPhrase by remember { mutableStateOf(MetricsManager.referencePhrases.first()) }
    var hypothesis by remember { mutableStateOf("") }
    var lastWer by remember { mutableStateOf<Double?>(null) }
    val werHistory = MetricsManager.getWerHistory()
    val avgWer = MetricsManager.getAverageWer()

    LazyColumn(modifier = Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        item {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(16.dp)) {
                    Text("🎯 Тест качества распознавания (WER)", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    Spacer(modifier = Modifier.height(8.dp))
                    Text("Эталонная фраза:")
                    Text(selectedPhrase, fontWeight = FontWeight.SemiBold, color = MaterialTheme.colorScheme.primary)

                    Spacer(modifier = Modifier.height(8.dp))
                    OutlinedTextField(
                        value = hypothesis,
                        onValueChange = { hypothesis = it },
                        label = { Text("Распознанный текст (гипотеза)") },
                        modifier = Modifier.fillMaxWidth()
                    )

                    Spacer(modifier = Modifier.height(8.dp))
                    Button(
                        onClick = {
                            val wer = MetricsManager.evaluateWer(selectedPhrase, hypothesis)
                            lastWer = wer
                        },
                        modifier = Modifier.align(Alignment.End)
                    ) {
                        Text("Оценить WER")
                    }

                    if (lastWer != null) {
                        Spacer(modifier = Modifier.height(8.dp))
                        Text("WER для фразы: ${String.format("%.2f", lastWer!! * 100)}%", fontWeight = FontWeight.Bold)
                    }
                }
            }
        }

        item {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(16.dp)) {
                    Text("Средний WER по сессии: ${String.format("%.2f", avgWer * 100)}%", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                    Text("Замеров WER: ${werHistory.size}")
                }
            }
        }

        item {
            Text("Выберите тестовую фразу:", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
        }

        items(MetricsManager.referencePhrases) { phrase ->
            OutlinedButton(
                onClick = {
                    selectedPhrase = phrase
                    hypothesis = phrase
                },
                modifier = Modifier.fillMaxWidth()
            ) {
                Text(phrase)
            }
        }
    }
}
