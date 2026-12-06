package com.contest.offlineassistant.tts

import android.content.Context
import android.speech.tts.TextToSpeech
import android.util.Log
import java.util.Locale

class TtsManager(context: Context) : TextToSpeech.OnInitListener {
    private var tts: TextToSpeech? = TextToSpeech(context.applicationContext, this)
    private var isInitialized = false

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val result = tts?.setLanguage(Locale("ru", "RU"))
            if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                Log.e("TtsManager", "Русский язык не поддерживается в системном TTS")
            } else {
                isInitialized = true
                Log.d("TtsManager", "TTS успешно инициализирован")
            }
        } else {
            Log.e("TtsManager", "Ошибка инициализации TTS: $status")
        }
    }

    fun speak(text: String) {
        if (!isInitialized) {
            Log.w("TtsManager", "TTS еще не инициализирован")
            return
        }
        tts?.speak(text, TextToSpeech.QUEUE_FLUSH, null, null)
    }

    fun shutdown() {
        tts?.stop()
        tts?.shutdown()
        tts = null
        isInitialized = false
    }
}
