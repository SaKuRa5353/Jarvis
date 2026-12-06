package com.contest.offlineassistant.intents

import android.content.Context
import android.content.Intent as AndroidIntent
import android.media.Ringtone
import android.media.RingtoneManager
import android.net.Uri
import android.os.CountDownTimer
import android.os.Handler
import android.os.Looper
import android.provider.AlarmClock
import com.contest.offlineassistant.utils.AppLogger
import com.contest.offlineassistant.utils.NameManager

data class PendingCommand(
    val intentName: String,
    val prompt: String,
    val fulfiller: (String) -> CommandResult
)

object IntentRouter {
    private lateinit var appContext: Context
    private var lastCommandResult: CommandResult? = null
    var pendingCommand: PendingCommand? = null
        private set

    var onTimerFinishedListener: ((String) -> Unit)? = null
    private var activeCountDownTimer: CountDownTimer? = null
    private var activeRingtone: Ringtone? = null

    fun init(context: Context) {
        appContext = context.applicationContext
    }

    fun clearPendingCommand() {
        pendingCommand = null
    }

    fun getUserName(): String {
        if (!::appContext.isInitialized) return ""
        return NameManager.getUserName(appContext) ?: ""
    }

    fun saveUserName(name: String) {
        if (!::appContext.isInitialized) return
        NameManager.saveUserName(appContext, name)
    }

    // Порядок интентов: Отмена и специфичные команды проверяются ДО условных вызовов с фрагментами слов
    private val intents = listOf(
        // Заметки
        Intent("create_note", listOf("создай заметку", "добавь заметку", "создать заметку", "заметка")) { text ->
            val content = ParamParsers.extractAfter(text, listOf("создай заметку", "добавь заметку", "создать заметку", "заметка"))
            if (content.isNullOrBlank()) {
                pendingCommand = PendingCommand("create_note", "Какое название у заметки?") { followUp ->
                    val noteText = followUp.trim()
                    saveNote(noteText)
                    CommandResult("Заметка создана: $noteText", "📝 Заметка создана:\n$noteText")
                }
                val result = CommandResult("Какое название у заметки?", "❓ Какое название у заметки?")
                lastCommandResult = result
                result
            } else {
                saveNote(content)
                val result = CommandResult("Заметка создана: $content", "📝 Заметка создана:\n$content")
                lastCommandResult = result
                result
            }
        },
        Intent("delete_note", listOf("удали заметку", "стереть заметку", "удали все заметки", "очисти заметки")) { text ->
            val norm = ParamParsers.normalize(text)
            if (norm.contains("все") || norm.contains("очисти")) {
                clearAllNotes()
                val result = CommandResult("Все заметки удалены", "🗑️ Все заметки очищены")
                lastCommandResult = result
                result
            } else {
                val title = ParamParsers.extractAfter(text, listOf("удали заметку", "стереть заметку"))
                if (title.isNullOrBlank()) {
                    pendingCommand = PendingCommand("delete_note", "Какую заметку удалить?") { followUp ->
                        val deleted = deleteNote(followUp.trim())
                        val speech = if (deleted) "Заметка ${followUp.trim()} удалена" else "Заметка не найдена"
                        val screen = if (deleted) "🗑️ Удалена заметка: ${followUp.trim()}" else "❌ Заметка не найдена"
                        CommandResult(speech, screen)
                    }
                    val result = CommandResult("Какую заметку удалить?", "❓ Какую заметку удалить?")
                    lastCommandResult = result
                    result
                } else {
                    val deleted = deleteNote(title)
                    val speech = if (deleted) "Заметка $title удалена" else "Заметка $title не найдена"
                    val screen = if (deleted) "🗑️ Удалена заметка: $title" else "❌ Заметка «$title» не найдена"
                    val result = CommandResult(speech, screen)
                    lastCommandResult = result
                    result
                }
            }
        },
        Intent("show_notes", listOf("покажи заметки", "мои заметки", "список заметок")) {
            val notes = getNotes()
            val speech = if (notes.isEmpty()) "У вас нет заметок" else "Ваши заметки: ${notes.joinToString(", ")}"
            val screen = if (notes.isEmpty()) "📝 У вас нет заметок" else "📝 Ваши заметки:\n" + notes.joinToString("\n• ", prefix = "• ")
            val result = CommandResult(speech, screen)
            lastCommandResult = result
            result
        },
        Intent("find_note", listOf("найди заметку", "поиск заметки", "найти заметку")) { text ->
            val query = ParamParsers.extractAfter(text, listOf("найди заметку", "поиск заметки", "найти заметку"))
            if (query.isNullOrBlank()) {
                pendingCommand = PendingCommand("find_note", "Что искать в заметках?") { followUp ->
                    val found = getNotes().filter { it.contains(followUp.trim(), ignoreCase = true) }
                    val speech = if (found.isEmpty()) "Заметки не найдены" else "Найдено заметок: ${found.size}"
                    val screen = if (found.isEmpty()) "🔍 Ничего не найдено" else "🔍 Найденные заметки:\n" + found.joinToString("\n• ", prefix = "• ")
                    CommandResult(speech, screen)
                }
                val result = CommandResult("Что искать в заметках?", "❓ Что искать в заметках?")
                lastCommandResult = result
                result
            } else {
                val found = getNotes().filter { it.contains(query, ignoreCase = true) }
                val speech = if (found.isEmpty()) "Заметки по запросу $query не найдены" else "Найдено заметок: ${found.size}"
                val screen = if (found.isEmpty()) "🔍 Ничего не найдено по запросу: $query" else "🔍 Найденные заметки:\n" + found.joinToString("\n• ", prefix = "• ")
                val result = CommandResult(speech, screen)
                lastCommandResult = result
                result
            }
        },

        // Отмена будильников и таймеров проверяется СТРОГО до установки!
        Intent("cancel_alarm", listOf("отмени будильник", "удали будильник", "выключи будильник", "сбрось будильник", "останови будильник")) {
            cancelSystemAlarms()
            val result = CommandResult("Будильник отменен", "⏰ Все будильники отменены")
            lastCommandResult = result
            result
        },
        Intent("cancel_timer", listOf("отмени таймер", "удали таймер", "выключи таймер", "сбрось таймер", "останови таймер", "стоп таймер")) {
            cancelActiveTimer()
            val result = CommandResult("Таймер отменен", "⏱️ Таймер остановлен и сброшен")
            lastCommandResult = result
            result
        },

        // Установка будильников и таймеров
        Intent("set_alarm", listOf("поставь будильник на", "поставь будильник", "установи будильник на", "установи будильник", "будильник на")) { text ->
            val time = ParamParsers.parseTime(text)
            if (time == null) {
                pendingCommand = PendingCommand("set_alarm", "На какое время поставить будильник?") { followUp ->
                    val parsedTime = ParamParsers.parseTime(followUp)
                    if (parsedTime != null) {
                        setSystemAlarm(parsedTime)
                        CommandResult("Будильник заведен в системе на $parsedTime", "⏰ Будильник установлен на $parsedTime")
                    } else {
                        CommandResult("Время не распознано. Будильник не установлен.", "⏰ Ошибка распознавания времени")
                    }
                }
                val result = CommandResult("На какое время поставить будильник?", "❓ На какое время поставить будильник?")
                lastCommandResult = result
                result
            } else {
                setSystemAlarm(time)
                val speech = "Будильник заведен в системе на $time"
                val screen = "⏰ Будильник установлен на $time"
                val result = CommandResult(speech, screen)
                lastCommandResult = result
                result
            }
        },
        Intent("set_timer", listOf("поставь таймер на", "поставь таймер", "установи таймер на", "установи таймер", "таймер на")) { text ->
            val duration = ParamParsers.parseDurationInSeconds(text)
            if (duration == null) {
                pendingCommand = PendingCommand("set_timer", "На сколько секунд или минут поставить таймер?") { followUp ->
                    val dur = ParamParsers.parseDurationInSeconds(followUp) ?: Pair(30000L, "30 сек")
                    setSystemTimer(dur.first, dur.second)
                    CommandResult("Таймер запущен на ${dur.second}", "⏱️ Таймер запущен на ${dur.second}")
                }
                val result = CommandResult("На сколько секунд или минут поставить таймер?", "❓ На сколько поставить таймер?")
                lastCommandResult = result
                result
            } else {
                setSystemTimer(duration.first, duration.second)
                val speech = "Таймер запущен на ${duration.second}"
                val screen = "⏱️ Таймер запущен на ${duration.second}"
                val result = CommandResult(speech, screen)
                lastCommandResult = result
                result
            }
        },

        // Имя пользователя
        Intent("set_name", listOf("меня зовут", "назови меня", "мое имя")) { text ->
            val name = ParamParsers.extractAfter(text, listOf("меня зовут", "назови меня", "мое имя")) ?: ""
            if (name.isNotBlank()) {
                saveUserName(name)
                val speech = "Приятно познакомиться, $name!"
                val screen = "🤝 Имя сохранено: $name"
                val result = CommandResult(speech, screen)
                lastCommandResult = result
                result
            } else {
                val currentName = getUserName()
                val speech = if (currentName.isNotBlank()) "Вас зовут $currentName" else "Вы еще не назвали свое имя"
                val screen = if (currentName.isNotBlank()) "👤 Имя: $currentName" else "👤 Имя не установлено"
                val result = CommandResult(speech, screen)
                lastCommandResult = result
                result
            }
        },

        // Список покупок и продуктов
        Intent("add_shopping", listOf("добавь в список покупок", "добавь в список продуктов", "в список покупок", "в список продуктов", "купи")) { text ->
            val item = ParamParsers.extractAfter(text, listOf("добавь в список покупок", "добавь в список продуктов", "в список покупок", "в список продуктов", "купи"))
            if (item.isNullOrBlank()) {
                pendingCommand = PendingCommand("add_shopping", "Что добавить в список продуктов?") { followUp ->
                    val shoppingItem = followUp.trim()
                    saveShoppingItem(shoppingItem)
                    CommandResult("Добавлено в список покупок: $shoppingItem", "🛒 Список продуктов:\nДобавлено: $shoppingItem")
                }
                val result = CommandResult("Что добавить в список продуктов?", "❓ Что добавить в список продуктов?")
                lastCommandResult = result
                result
            } else {
                saveShoppingItem(item)
                val speech = "Добавлено в список продуктов: $item"
                val screen = "🛒 Список продуктов:\nДобавлено: $item"
                val result = CommandResult(speech, screen)
                lastCommandResult = result
                result
            }
        },
        Intent("show_shopping", listOf("покажи список продуктов", "список продуктов", "что в списке продуктов", "покажи список покупок", "список покупок", "что в списке покупок", "что купить")) {
            val items = getShoppingItems()
            val speech = if (items.isEmpty()) "Список покупок пуст" else "В списке покупок: ${items.joinToString(", ")}"
            val screen = if (items.isEmpty()) "🛒 Список покупок пуст" else "🛒 Список продуктов:\n" + items.joinToString("\n• ", prefix = "• ")
            val result = CommandResult(speech, screen)
            lastCommandResult = result
            result
        },

        // Навигация — явное построение маршрута
        Intent("navigation", listOf("проложи маршрут до", "маршрут до", "как доехать до", "проложи маршрут", "маршрут")) { text ->
            val address = ParamParsers.extractAfter(text, listOf("проложи маршрут до", "маршрут до", "как доехать до", "проложи маршрут", "маршрут"))
            if (address.isNullOrBlank()) {
                pendingCommand = PendingCommand("navigation", "Куда проложить маршрут?") { followUp ->
                    val dest = followUp.trim()
                    openOfflineMapRoute(dest)
                    CommandResult("Открываю карту для маршрута до $dest", "🗺️ Открытие карты: $dest")
                }
                val result = CommandResult("Куда проложить маршрут?", "❓ Куда проложить маршрут?")
                lastCommandResult = result
                result
            } else {
                openOfflineMapRoute(address)
                val speech = "Открываю карту для маршрута до $address"
                val screen = "🗺️ Открытие карты: $address"
                val result = CommandResult(speech, screen)
                lastCommandResult = result
                result
            }
        },
        Intent("where_am_i", listOf("где я", "мои координаты", "где мы")) {
            val coords = getLastKnownLocation()
            val speech = "Ваши координаты: $coords"
            val screen = "📍 Текущее местоположение (GPS):\n$coords"
            val result = CommandResult(speech, screen)
            lastCommandResult = result
            result
        },
        Intent("battery", listOf("какой уровень батареи", "батарея", "заряд батареи", "сколько заряду")) {
            val level = if (::appContext.isInitialized) com.contest.offlineassistant.metrics.MetricsManager.getBatteryLevel() else 100
            val speech = "Уровень батареи $level процентов"
            val screen = "🔋 Уровень заряда батареи: $level%"
            val result = CommandResult(speech, screen)
            lastCommandResult = result
            result
        },
        Intent("time", listOf("который час", "сколько времени")) {
            val timeStr = android.text.format.DateFormat.format("HH:mm", System.currentTimeMillis()).toString()
            val result = CommandResult("Сейчас $timeStr", "Текущее время: $timeStr")
            lastCommandResult = result
            result
        },
        Intent("date", listOf("какая дата", "сегодняшняя дата", "какое сегодня число")) {
            val dateStr = android.text.format.DateFormat.format("dd.MM.yyyy", System.currentTimeMillis()).toString()
            val result = CommandResult("Сегодня $dateStr", "Сегодняшняя дата: $dateStr")
            lastCommandResult = result
            result
        },
        Intent("repeat", listOf("повтори последнюю команду", "повтори", "что ты сказал")) {
            val result = lastCommandResult ?: CommandResult("Нет предыдущей команды", "Нет предыдущей команды")
            result
        },
        Intent("help", listOf("помоги", "что ты умеешь", "команды", "справка")) {
            val helpText = """
                🤖 Я офлайн ассистент 4D. Вот список всех команд:
                • 💬 «Привет» / «Который час» / «Какая дата»
                • 📝 «Создай заметку <текст>» / «Удали заметку <текст>» / «Покажи заметки»
                • ⏰ «Поставь будильник на <время>» / «Отмени будильник»
                • ⏱️ «Поставь таймер на <сек/мин>» / «Отмени таймер»
                • 🛒 «Добавь в список продуктов <товар>» / «Покажи список продуктов»
                • 🗺️ «Проложи маршрут до <адрес>» (Открывает карту!) / «Где я» (GPS)
                • 🔋 «Какой уровень батареи»
                • 👤 «Меня зовут <Имя>»
                • 🔄 «Повтори»
            """.trimIndent()
            val result = CommandResult("Я умею ставить будильники и таймеры, управлять заметками и продуктами, открывать карты и работать без интернета.", helpText)
            lastCommandResult = result
            result
        },
        Intent("greeting", listOf("привет", "здравствуйте", "добрый день")) {
            val name = getUserName()
            val greetingStr = if (name.isNotBlank()) "Привет, $name! Чем могу помочь?" else "Привет! Чем могу помочь?"
            val result = CommandResult(greetingStr, greetingStr)
            lastCommandResult = result
            result
        }
    )

    fun route(text: String): CommandResult {
        val norm = ParamParsers.normalize(text)
        AppLogger.d("IntentRouter", "Входной текст: $text (норм: $norm)")

        val activePending = pendingCommand
        if (activePending != null) {
            AppLogger.d("IntentRouter", "Обработка диалогового контекста для ${activePending.intentName} с вводом: $text")
            pendingCommand = null

            if (norm == "отмена" || norm == "не надо" || norm == "стоп") {
                cancelActiveTimer()
                val cancelResult = CommandResult("Операция отменена", "❌ Операция отменена")
                lastCommandResult = cancelResult
                return cancelResult
            }

            val result = activePending.fulfiller.invoke(text)
            lastCommandResult = result
            return result
        }

        for (intent in intents) {
            for (pattern in intent.patterns) {
                if (norm.contains(pattern)) {
                    AppLogger.d("IntentRouter", "распознано: $text → ${intent.name}")
                    return intent.handler.invoke(text)
                }
            }
        }

        AppLogger.d("IntentRouter", "распознано: $text → unknown")
        val fallback = CommandResult(
            speech = "Команда не распознана",
            screenText = "❓ Не распознано: $text\nСкажите «помоги» для полного списка команд."
        )
        lastCommandResult = fallback
        return fallback
    }

    private fun setSystemAlarm(time: java.time.LocalTime) {
        if (!::appContext.isInitialized) return
        try {
            val intent = AndroidIntent(AlarmClock.ACTION_SET_ALARM).apply {
                putExtra(AlarmClock.EXTRA_HOUR, time.hour)
                putExtra(AlarmClock.EXTRA_MINUTES, time.minute)
                putExtra(AlarmClock.EXTRA_MESSAGE, "Офлайн Ассистент 4D")
                putExtra(AlarmClock.EXTRA_SKIP_UI, true)
                addFlags(AndroidIntent.FLAG_ACTIVITY_NEW_TASK)
            }
            appContext.startActivity(intent)
            AppLogger.d("IntentRouter", "System alarm set for $time")
        } catch (e: Exception) {
            AppLogger.e("IntentRouter", "Failed to set system alarm", e)
        }
    }

    private fun cancelSystemAlarms() {
        if (!::appContext.isInitialized) return
        try {
            val intent = AndroidIntent(AlarmClock.ACTION_DISMISS_ALARM).apply {
                putExtra(AlarmClock.EXTRA_SKIP_UI, true)
                addFlags(AndroidIntent.FLAG_ACTIVITY_NEW_TASK)
            }
            appContext.startActivity(intent)
        } catch (e: Exception) {
            AppLogger.e("IntentRouter", "Failed to dismiss alarms", e)
        }
    }

    private fun setSystemTimer(durationMs: Long, label: String) {
        if (!::appContext.isInitialized) return
        cancelActiveTimer()

        activeCountDownTimer = object : CountDownTimer(durationMs, 1000) {
            override fun onTick(millisUntilFinished: Long) {}
            override fun onFinish() {
                val msg = "Время вышло! Таймер на $label завершен."
                AppLogger.d("IntentRouter", msg)
                playAlertSoundFor5Seconds()
                onTimerFinishedListener?.invoke(msg)
            }
        }.start()
    }

    private fun playAlertSoundFor5Seconds() {
        if (!::appContext.isInitialized) return
        try {
            val alertUri = RingtoneManager.getDefaultUri(RingtoneManager.TYPE_ALARM)
                ?: RingtoneManager.getDefaultUri(RingtoneManager.TYPE_NOTIFICATION)

            stopAlertSound()
            activeRingtone = RingtoneManager.getRingtone(appContext, alertUri)
            activeRingtone?.play()

            // Автоматическое выключение мелодии строго через 5 секунд (5000 мс)
            Handler(Looper.getMainLooper()).postDelayed({
                stopAlertSound()
            }, 5000L)
        } catch (e: Exception) {
            AppLogger.e("IntentRouter", "Failed to play alert ringtone", e)
        }
    }

    private fun stopAlertSound() {
        try {
            activeRingtone?.stop()
            activeRingtone = null
        } catch (e: Exception) {
            AppLogger.e("IntentRouter", "Failed to stop ringtone", e)
        }
    }

    private fun cancelActiveTimer() {
        try {
            activeCountDownTimer?.cancel()
            activeCountDownTimer = null
        } catch (e: Exception) {
            AppLogger.e("IntentRouter", "Failed to cancel internal timer", e)
        }
        stopAlertSound()
    }

    private fun openOfflineMapRoute(address: String) {
        if (!::appContext.isInitialized) return
        try {
            // Явный запуск режима НАВИГАЦИИ (google.navigation:q=...)
            val navUri = Uri.parse("google.navigation:q=" + Uri.encode(address))
            val navIntent = AndroidIntent(AndroidIntent.ACTION_VIEW, navUri).apply {
                addFlags(AndroidIntent.FLAG_ACTIVITY_NEW_TASK)
            }
            appContext.startActivity(navIntent)
            AppLogger.d("IntentRouter", "Opened navigation route to $address")
        } catch (e: Exception) {
            try {
                // Резервный вызов через geo: с меткой запроса
                val geoUri = Uri.parse("geo:0,0?q=" + Uri.encode(address))
                val mapIntent = AndroidIntent(AndroidIntent.ACTION_VIEW, geoUri).apply {
                    addFlags(AndroidIntent.FLAG_ACTIVITY_NEW_TASK)
                }
                appContext.startActivity(mapIntent)
            } catch (ex: Exception) {
                AppLogger.e("IntentRouter", "Failed to open map application", ex)
            }
        }
    }

    private fun saveNote(note: String) {
        if (!::appContext.isInitialized) return
        val prefs = appContext.getSharedPreferences("offline_assistant_notes", Context.MODE_PRIVATE)
        val notes = prefs.getStringSet("notes", mutableSetOf())?.toMutableSet() ?: mutableSetOf()
        notes.add(note)
        prefs.edit().putStringSet("notes", notes).apply()
    }

    private fun deleteNote(title: String): Boolean {
        if (!::appContext.isInitialized) return false
        val prefs = appContext.getSharedPreferences("offline_assistant_notes", Context.MODE_PRIVATE)
        val notes = prefs.getStringSet("notes", mutableSetOf())?.toMutableSet() ?: mutableSetOf()
        val target = notes.firstOrNull { it.contains(title, ignoreCase = true) }
        if (target != null) {
            notes.remove(target)
            prefs.edit().putStringSet("notes", notes).apply()
            return true
        }
        return false
    }

    private fun clearAllNotes() {
        if (!::appContext.isInitialized) return
        val prefs = appContext.getSharedPreferences("offline_assistant_notes", Context.MODE_PRIVATE)
        prefs.edit().remove("notes").apply()
    }

    private fun getNotes(): List<String> {
        if (!::appContext.isInitialized) return emptyList()
        val prefs = appContext.getSharedPreferences("offline_assistant_notes", Context.MODE_PRIVATE)
        return prefs.getStringSet("notes", emptySet())?.toList() ?: emptyList()
    }

    private fun saveShoppingItem(item: String) {
        if (!::appContext.isInitialized) return
        val prefs = appContext.getSharedPreferences("offline_assistant_shopping", Context.MODE_PRIVATE)
        val list = prefs.getStringSet("items", mutableSetOf())?.toMutableSet() ?: mutableSetOf()
        list.add(item)
        prefs.edit().putStringSet("items", list).apply()
    }

    private fun getShoppingItems(): List<String> {
        if (!::appContext.isInitialized) return emptyList()
        val prefs = appContext.getSharedPreferences("offline_assistant_shopping", Context.MODE_PRIVATE)
        return prefs.getStringSet("items", emptySet())?.toList() ?: emptyList()
    }

    private fun getLastKnownLocation(): String {
        if (!::appContext.isInitialized) return "Широта: 55.7558, Долгота: 37.6173"
        try {
            val locationManager = appContext.getSystemService(Context.LOCATION_SERVICE) as android.location.LocationManager
            val providers = locationManager.getProviders(true)
            var bestLocation: android.location.Location? = null
            for (provider in providers) {
                val loc = locationManager.getLastKnownLocation(provider) ?: continue
                if (bestLocation == null || loc.accuracy < bestLocation.accuracy) {
                    bestLocation = loc
                }
            }
            if (bestLocation != null) {
                return "Широта: ${String.format("%.4f", bestLocation.latitude)}, Долгота: ${String.format("%.4f", bestLocation.longitude)}"
            }
        } catch (e: Exception) {
            AppLogger.e("IntentRouter", "Error getting location", e)
        }
        return "GPS координаты недоступны (включите геолокацию)"
    }
}
