package com.contest.offlineassistant.stt

import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.vosk.Model
import org.vosk.Recognizer
import java.io.File
import java.util.zip.ZipInputStream

class VoskRecognizerManager(private val context: Context) {

    private var model: Model? = null
    private var recognizer: Recognizer? = null
    private var audioRecord: AudioRecord? = null
    private var recordingJob: Job? = null

    private val _isModelLoaded = MutableStateFlow(false)
    val isModelLoaded: StateFlow<Boolean> = _isModelLoaded.asStateFlow()

    private val _isListening = MutableStateFlow(false)
    val isListening: StateFlow<Boolean> = _isListening.asStateFlow()

    private val _recognizedText = MutableStateFlow("")
    val recognizedText: StateFlow<String> = _recognizedText.asStateFlow()

    private val _statusMessage = MutableStateFlow("Загрузка модели Vosk...")
    val statusMessage: StateFlow<String> = _statusMessage.asStateFlow()

    private val sampleRate = 16000
    private val channelConfig = AudioFormat.CHANNEL_IN_MONO
    private val audioFormat = AudioFormat.ENCODING_PCM_16BIT

    fun initModel(scope: CoroutineScope) {
        scope.launch(Dispatchers.IO) {
            try {
                _statusMessage.value = "Распаковка модели в память..."
                val modelDir = unpackModelFromAssets(context, "model-small.zip", "model")
                model = Model(modelDir.absolutePath)
                recognizer = Recognizer(model, sampleRate.toFloat())
                _isModelLoaded.value = true
                _statusMessage.value = "Модель готова. Нажмите и удерживайте для записи."
                Log.d(TAG, "Vosk model unpacked and initialized successfully from ${modelDir.absolutePath}")
            } catch (e: Exception) {
                _statusMessage.value = "Ошибка распаковки модели: ${e.localizedMessage}"
                Log.e(TAG, "Failed to unpack Vosk model", e)
            }
        }
    }

    private fun unpackModelFromAssets(context: Context, zipAssetName: String, targetDirName: String): File {
        val destDir = File(context.filesDir, targetDirName)
        val uuidFile = File(destDir, "uuid")
        if (!uuidFile.exists()) {
            destDir.deleteRecursively()
            destDir.mkdirs()
            context.assets.open(zipAssetName).use { inputStream ->
                ZipInputStream(inputStream).use { zis ->
                    var zipEntry = zis.nextEntry
                    while (zipEntry != null) {
                        val fileName = zipEntry.name
                        val idx = fileName.indexOf('/')
                        val relativePath = if (idx != -1 && idx < fileName.length - 1) {
                            fileName.substring(idx + 1)
                        } else {
                            ""
                        }
                        if (relativePath.isNotBlank()) {
                            val newFile = File(destDir, relativePath)
                            if (zipEntry.isDirectory) {
                                newFile.mkdirs()
                            } else {
                                newFile.parentFile?.mkdirs()
                                newFile.outputStream().use { fos ->
                                    zis.copyTo(fos)
                                }
                            }
                        }
                        zipEntry = zis.nextEntry
                    }
                }
            }
        }
        return destDir
    }

    fun startListening(onResult: (String) -> Unit) {
        if (!_isModelLoaded.value || model == null) {
            _statusMessage.value = "Модель еще не загружена"
            return
        }
        if (_isListening.value) return

        val currentRecognizer = recognizer ?: run {
            Recognizer(model, sampleRate.toFloat()).also { recognizer = it }
        }

        val minBufferSize = AudioRecord.getMinBufferSize(sampleRate, channelConfig, audioFormat)
        val bufferSize = maxOf(minBufferSize, sampleRate * 2) // 1 second buffer

        try {
            audioRecord = AudioRecord(
                MediaRecorder.AudioSource.MIC,
                sampleRate,
                channelConfig,
                audioFormat,
                bufferSize
            )

            if (audioRecord?.state != AudioRecord.STATE_INITIALIZED) {
                _statusMessage.value = "Ошибка инициализации AudioRecord"
                return
            }

            audioRecord?.startRecording()
            _isListening.value = true
            _statusMessage.value = "Слушаю... Говорите команду"

            recordingJob = CoroutineScope(Dispatchers.IO).launch {
                val buffer = ShortArray(2048)
                try {
                    while (_isListening.value) {
                        val readSamples = audioRecord?.read(buffer, 0, buffer.size) ?: 0
                        if (readSamples > 0) {
                            if (currentRecognizer.acceptWaveForm(buffer, readSamples)) {
                                val resultJson = currentRecognizer.result
                                parseAndEmitResult(resultJson, onResult)
                            } else {
                                val partialJson = currentRecognizer.partialResult
                                parsePartialResult(partialJson)
                            }
                        }
                    }
                    // Stop recording reached, get final result
                    val finalJson = currentRecognizer.finalResult
                    parseAndEmitResult(finalJson, onResult)
                } catch (e: Exception) {
                    Log.e(TAG, "Error during audio recording/recognition", e)
                    withContext(Dispatchers.Main) {
                        _statusMessage.value = "Ошибка записи: ${e.localizedMessage}"
                    }
                }
            }
        } catch (e: SecurityException) {
            _statusMessage.value = "Нет разрешения на запись аудио"
            Log.e(TAG, "Audio recording permission denied", e)
        } catch (e: Exception) {
            _statusMessage.value = "Ошибка старта записи: ${e.localizedMessage}"
            Log.e(TAG, "Failed to start recording", e)
        }
    }

    fun stopListening() {
        if (!_isListening.value) return
        _isListening.value = false

        try {
            audioRecord?.stop()
            audioRecord?.release()
        } catch (e: Exception) {
            Log.e(TAG, "Error stopping AudioRecord", e)
        }
        audioRecord = null
        _statusMessage.value = "Обработка команды..."
    }

    private suspend fun parseAndEmitResult(json: String, onResult: (String) -> Unit) {
        val text = extractTextFromJson(json)
        Log.d(TAG, "parseAndEmitResult: json=$json, extractedText=$text")
        withContext(Dispatchers.Main) {
            if (text.isNotBlank()) {
                _recognizedText.value = text
                _statusMessage.value = "Распознано: $text"
                onResult(text)
            } else {
                _statusMessage.value = "Не удалось распознать речь. Попробуйте еще раз."
            }
        }
    }

    private suspend fun parsePartialResult(json: String) {
        val text = extractPartialTextFromJson(json)
        if (text.isNotBlank()) {
            Log.d(TAG, "partial: $text")
            withContext(Dispatchers.Main) {
                _recognizedText.value = text
            }
        }
    }

    private fun extractTextFromJson(json: String): String {
        val regex = "\"text\"\\s*:\\s*\"([^\"]*)\"".toRegex()
        val match = regex.find(json)
        return match?.groups?.get(1)?.value?.trim() ?: ""
    }

    private fun extractPartialTextFromJson(json: String): String {
        val regex = "\"partial\"\\s*:\\s*\"([^\"]*)\"".toRegex()
        val match = regex.find(json)
        return match?.groups?.get(1)?.value?.trim() ?: ""
    }

    fun cleanup() {
        suppressUnused()
    }

    private fun suppressUnused() {
        stopListening()
        try {
            model?.close()
        } catch (_: Exception) {}
        model = null
        recognizer = null
    }

    companion object {
        private const val TAG = "VoskRecognizerManager"
    }
}
