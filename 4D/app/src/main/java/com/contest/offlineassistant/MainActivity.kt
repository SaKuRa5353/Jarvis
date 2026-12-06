package com.contest.offlineassistant

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import com.contest.offlineassistant.intents.IntentRouter
import com.contest.offlineassistant.metrics.MetricsManager
import com.contest.offlineassistant.metrics.MetricsScreen
import com.contest.offlineassistant.stt.VoskRecognizerManager
import com.contest.offlineassistant.tts.TtsManager
import com.contest.offlineassistant.ui.ChatMessage
import com.contest.offlineassistant.ui.ChatMessageListSaver
import com.contest.offlineassistant.ui.MainScreen
import com.contest.offlineassistant.ui.MessageSender
import com.contest.offlineassistant.utils.NameManager

class MainActivity : ComponentActivity() {

    private lateinit var ttsManager: TtsManager
    private lateinit var voskManager: VoskRecognizerManager

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { permissions ->
        if (permissions[Manifest.permission.RECORD_AUDIO] == true) {
            Log.d(TAG, "RECORD_AUDIO permission granted")
            voskManager.initModel(lifecycleScope)
        } else {
            Log.w(TAG, "RECORD_AUDIO permission denied")
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        ttsManager = TtsManager(this)
        voskManager = VoskRecognizerManager(this)
        IntentRouter.init(this)
        MetricsManager.init(this)

        // Check required audio & location permissions
        val requiredPermissions = arrayOf(
            Manifest.permission.RECORD_AUDIO,
            Manifest.permission.ACCESS_FINE_LOCATION,
            Manifest.permission.ACCESS_COARSE_LOCATION
        )
        val missing = requiredPermissions.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isEmpty()) {
            voskManager.initModel(lifecycleScope)
        } else {
            requestPermissionLauncher.launch(requiredPermissions)
        }

        setContent {
            val isModelLoaded by voskManager.isModelLoaded.collectAsState()
            val isListening by voskManager.isListening.collectAsState()
            val statusMessage by voskManager.statusMessage.collectAsState()
            val recognizedText by voskManager.recognizedText.collectAsState()

            var showMetricsScreen by rememberSaveable { mutableStateOf(false) }
            var userName by rememberSaveable { mutableStateOf(NameManager.getUserName(this) ?: "") }

            val chatMessages = rememberSaveable(saver = ChatMessageListSaver) {
                mutableStateListOf(
                    ChatMessage(
                        sender = MessageSender.ASSISTANT,
                        text = if (userName.isNotBlank()) {
                            "Привет, $userName! Я офлайн голосовой помощник. Напишите или скажите «помоги» для списка всех команд."
                        } else {
                            "Привет! Я офлайн голосовой помощник. Напишите или скажите «помоги» для списка всех команд."
                        }
                    )
                )
            }

            // Listener for countdown timer completion
            LaunchedEffect(Unit) {
                IntentRouter.onTimerFinishedListener = { message ->
                    chatMessages.add(ChatMessage(sender = MessageSender.ASSISTANT, text = message))
                    ttsManager.speak(message)
                }
            }

            if (showMetricsScreen) {
                MetricsScreen(onBack = { showMetricsScreen = false })
            } else {
                // Handle recognized speech via IntentRouter with Metrics timing & Messenger Chat Feed
                val handleCommand: (String) -> Unit = { command ->
                    val startTime = SystemClock.elapsedRealtime()
                    Log.d(TAG, "Command received: $command")

                    // Добавляем сообщение пользователя в чат
                    chatMessages.add(ChatMessage(sender = MessageSender.USER, text = command))

                    val routeStart = SystemClock.elapsedRealtime()
                    val commandResult = IntentRouter.route(command)
                    val routeEnd = SystemClock.elapsedRealtime()

                    // Добавляем ответ ассистента в чат
                    chatMessages.add(ChatMessage(sender = MessageSender.ASSISTANT, text = commandResult.screenText))

                    val ttsStart = SystemClock.elapsedRealtime()
                    ttsManager.speak(commandResult.speech)
                    val ttsEnd = SystemClock.elapsedRealtime()

                    val totalTime = ttsEnd - startTime
                    val routeTime = routeEnd - routeStart
                    val sttTime = routeStart - startTime
                    val ttsStartTime = ttsStart - startTime

                    MetricsManager.logCommandMetric(command, sttTime, routeTime, ttsStartTime, totalTime)

                    commandResult.action?.invoke()
                }

                MainScreen(
                    isModelLoaded = isModelLoaded,
                    isListening = isListening,
                    statusMessage = statusMessage,
                    chatMessages = chatMessages,
                    userName = userName,
                    onSaveName = { name ->
                        NameManager.saveUserName(this, name)
                        userName = name
                        IntentRouter.saveUserName(name)
                        val greeting = "Привет, $name! Я офлайн голосовой помощник. Напишите или скажите «помоги» для списка всех команд."
                        if (chatMessages.isNotEmpty() && chatMessages[0].sender == MessageSender.ASSISTANT) {
                            chatMessages[0] = ChatMessage(id = chatMessages[0].id, sender = MessageSender.ASSISTANT, text = greeting)
                        }
                        ttsManager.speak("Привет, $name! Я офлайн ассистент.")
                    },
                    onStartListening = {
                        voskManager.startListening { result ->
                            handleCommand(result)
                        }
                    },
                    onStopListening = {
                        voskManager.stopListening()
                    },
                    onSendCommand = { command ->
                        handleCommand(command)
                    },
                    onOpenMetrics = {
                        showMetricsScreen = true
                    }
                )
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        voskManager.cleanup()
        ttsManager.shutdown()
    }

    companion object {
        private const val TAG = "MainActivity"
    }
}
