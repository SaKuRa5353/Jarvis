package com.contest.offlineassistant.ui

enum class MessageSender { USER, ASSISTANT }

data class ChatMessage(
    val id: String = java.util.UUID.randomUUID().toString(),
    val sender: MessageSender,
    val text: String,
    val time: String = android.text.format.DateFormat.format("HH:mm", System.currentTimeMillis()).toString()
)
