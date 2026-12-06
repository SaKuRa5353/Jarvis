package com.contest.offlineassistant.ui

import androidx.compose.animation.core.*
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.collectIsPressedAsState
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.BarChart
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.MicNone
import androidx.compose.material.icons.filled.SettingsVoice
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.Saver
import androidx.compose.runtime.snapshots.SnapshotStateList
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch

// ВАЖНО: Классы ChatMessage и MessageSender удалены, так как они уже есть в вашем проекте.
// Если их нет, раскомментируйте их:
/*
enum class MessageSender { USER, ASSISTANT }
data class ChatMessage(
    val id: String = java.util.UUID.randomUUID().toString(),
    val sender: MessageSender,
    val text: String,
    val time: String = java.time.LocalTime.now().toString().take(5)
)
*/

val ChatMessageListSaver = Saver<SnapshotStateList<ChatMessage>, List<String>>(
    save = { list -> list.flatMap { listOf(it.id, it.sender.name, it.text, it.time) } },
    restore = { saved ->
        val list = mutableStateListOf<ChatMessage>()
        var i = 0
        while (i + 3 < saved.size) {
            val id = saved[i]
            val sender = MessageSender.valueOf(saved[i + 1])
            val text = saved[i + 2]
            val time = saved[i + 3]
            list.add(ChatMessage(id, sender, text, time))
            i += 4
        }
        list
    }
)

@Composable
fun MainScreen(
    isModelLoaded: Boolean,
    isListening: Boolean,
    statusMessage: String,
    chatMessages: List<ChatMessage>,
    userName: String,
    onSaveName: (String) -> Unit,
    onStartListening: () -> Unit,
    onStopListening: () -> Unit,
    onSendCommand: (String) -> Unit,
    onOpenMetrics: () -> Unit
) {
    val interactionSource = remember { MutableInteractionSource() }
    val isPressed by interactionSource.collectIsPressedAsState()
    val haptic = LocalHapticFeedback.current
    val listState = rememberLazyListState()
    val coroutineScope = rememberCoroutineScope()

    var showOnboardingDialog by remember { mutableStateOf(userName.isBlank()) }

    LaunchedEffect(chatMessages.size) {
        if (chatMessages.isNotEmpty()) {
            coroutineScope.launch {
                listState.animateScrollToItem(chatMessages.size - 1)
            }
        }
    }

    LaunchedEffect(isPressed) {
        if (isPressed) {
            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
            onStartListening()
        } else {
            onStopListening()
        }
    }

    val darkColorScheme = darkColorScheme(
        background = Color(0xFF0B0F19),
        surface = Color(0xFF161F33),
        surfaceVariant = Color(0xFF1E293B),
        primary = Color(0xFF00F0FF),
        secondary = Color(0xFF8B5CF6),
        tertiary = Color(0xFF38BDF8),
        onBackground = Color(0xFFF8FAFC),
        onSurface = Color(0xFFF8FAFC),
        onPrimary = Color(0xFF0B0F19)
    )

    MaterialTheme(colorScheme = darkColorScheme) {
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(
                    Brush.verticalGradient(
                        colors = listOf(
                            Color(0xFF0B0F19),
                            Color(0xFF111827),
                            Color(0xFF0F172A)
                        )
                    )
                )
        ) {
            BoxWithConstraints(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(16.dp)
            ) {
                val isWideScreen = maxWidth >= 600.dp

                if (isWideScreen) {
                    Row(
                        modifier = Modifier.fillMaxSize(),
                        horizontalArrangement = Arrangement.spacedBy(24.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Column(
                            modifier = Modifier
                                .weight(1.3f)
                                .fillMaxHeight()
                        ) {
                            HeaderSection(statusMessage = statusMessage, onOpenMetrics = onOpenMetrics)
                            Spacer(modifier = Modifier.height(16.dp))
                            ChatFeed(
                                messages = chatMessages,
                                listState = listState,
                                modifier = Modifier.weight(1f)
                            )
                        }

                        Column(
                            modifier = Modifier
                                .weight(0.9f)
                                .fillMaxHeight(),
                            verticalArrangement = Arrangement.SpaceBetween,
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Spacer(modifier = Modifier.height(20.dp))
                            PttButtonWithVisualizer(
                                isModelLoaded = isModelLoaded,
                                isListening = isListening,
                                interactionSource = interactionSource
                            )
                            Spacer(modifier = Modifier.height(20.dp))
                            InputArea(onSendCommand = onSendCommand)
                        }
                    }
                } else {
                    Column(
                        modifier = Modifier.fillMaxSize(),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        HeaderSection(statusMessage = statusMessage, onOpenMetrics = onOpenMetrics)

                        Spacer(modifier = Modifier.height(12.dp))

                        ChatFeed(
                            messages = chatMessages,
                            listState = listState,
                            modifier = Modifier
                                .fillMaxWidth()
                                .weight(1f)
                        )

                        Spacer(modifier = Modifier.height(16.dp))

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            PttButtonCompact(
                                isModelLoaded = isModelLoaded,
                                isListening = isListening,
                                interactionSource = interactionSource
                            )
                            Box(modifier = Modifier.weight(1f)) {
                                InputArea(onSendCommand = onSendCommand)
                            }
                        }
                    }
                }

                if (showOnboardingDialog) {
                    OnboardingNameDialog(
                        onConfirm = { name ->
                            if (name.isNotBlank()) {
                                onSaveName(name)
                                showOnboardingDialog = false
                            }
                        }
                    )
                }
            }
        }
    }
}

@Composable
fun OnboardingNameDialog(onConfirm: (String) -> Unit) {
    var inputName by remember { mutableStateOf("") }

    AlertDialog(
        onDismissRequest = { },
        title = {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(
                    imageVector = Icons.Default.SettingsVoice,
                    contentDescription = null,
                    tint = Color(0xFF00F0FF),
                    modifier = Modifier.size(28.dp)
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = "Добро пожаловать",
                    style = MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.Bold),
                    color = Color(0xFF00F0FF)
                )
            }
        },
        text = {
            Column {
                Text(
                    text = "Я офлайн-ассистент 4D. Как к вам обращаться?",
                    style = MaterialTheme.typography.bodyMedium,
                    color = Color(0xFFF8FAFC)
                )
                Spacer(modifier = Modifier.height(16.dp))
                OutlinedTextField(
                    value = inputName,
                    onValueChange = { inputName = it },
                    label = { Text("Ваше имя") },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = Color(0xFF00F0FF),
                        unfocusedBorderColor = Color(0xFF334155),
                        focusedLabelColor = Color(0xFF00F0FF)
                    ),
                    modifier = Modifier.fillMaxWidth()
                )
            }
        },
        confirmButton = {
            Button(
                onClick = {
                    if (inputName.isNotBlank()) {
                        onConfirm(inputName.trim())
                    }
                },
                enabled = inputName.isNotBlank(),
                colors = ButtonDefaults.buttonColors(
                    containerColor = Color(0xFF00F0FF),
                    contentColor = Color(0xFF0B0F19)
                )
            ) {
                Text("Начать", fontWeight = FontWeight.Bold)
            }
        },
        containerColor = Color(0xFF161F33),
        shape = RoundedCornerShape(24.dp)
    )
}

@Composable
fun HeaderSection(statusMessage: String, onOpenMetrics: () -> Unit) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(
                imageVector = Icons.Default.SettingsVoice,
                contentDescription = null,
                tint = Color(0xFF00F0FF),
                modifier = Modifier.size(32.dp)
            )
            Spacer(modifier = Modifier.width(10.dp))
            Column {
                Text(
                    text = "Ассистент 4D",
                    style = MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.Bold),
                    color = Color(0xFFF8FAFC)
                )
                Text(
                    text = statusMessage,
                    style = MaterialTheme.typography.labelMedium,
                    color = Color(0xFF94A3B8)
                )
            }
        }

        IconButton(
            onClick = onOpenMetrics,
            modifier = Modifier
                .clip(CircleShape)
                .background(Color(0xFF1E293B).copy(alpha = 0.5f))
        ) {
            Icon(
                imageVector = Icons.Default.BarChart,
                contentDescription = "Метрики",
                tint = Color(0xFF00F0FF)
            )
        }
    }
}

@Composable
fun ChatFeed(
    messages: List<ChatMessage>,
    listState: androidx.compose.foundation.lazy.LazyListState,
    modifier: Modifier = Modifier
) {
    Card(
        modifier = modifier,
        shape = RoundedCornerShape(24.dp),
        colors = CardDefaults.cardColors(
            containerColor = Color(0xFF121826).copy(alpha = 0.8f)
        ),
        border = BorderStroke(1.dp, Color(0xFF334155).copy(alpha = 0.5f))
    ) {
        LazyColumn(
            state = listState,
            modifier = Modifier
                .fillMaxSize()
                .padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            items(messages, key = { it.id }) { msg ->
                ChatBubble(message = msg)
            }
        }
    }
}

@Composable
fun ChatBubble(message: ChatMessage) {
    val isUser = message.sender == MessageSender.USER

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = if (isUser) Arrangement.End else Arrangement.Start
    ) {
        Surface(
            shape = if (isUser) {
                RoundedCornerShape(20.dp, 20.dp, 4.dp, 20.dp)
            } else {
                RoundedCornerShape(20.dp, 20.dp, 20.dp, 4.dp)
            },
            color = if (isUser) Color(0xFF1E3A8A).copy(alpha = 0.8f) else Color(0xFF1E293B).copy(alpha = 0.8f),
            border = BorderStroke(
                1.dp,
                if (isUser) Color(0xFF3B82F6).copy(alpha = 0.4f) else Color(0xFF475569).copy(alpha = 0.4f)
            ),
            modifier = Modifier.widthIn(max = 300.dp)
        ) {
            Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp)) {
                Text(
                    text = message.text,
                    style = MaterialTheme.typography.bodyLarge,
                    color = Color(0xFFF8FAFC)
                )
                Spacer(modifier = Modifier.height(6.dp))
                Text(
                    text = message.time,
                    style = MaterialTheme.typography.labelSmall,
                    color = Color(0xFF94A3B8),
                    modifier = Modifier.align(Alignment.End)
                )
            }
        }
    }
}

@Composable
fun PttButtonCompact(
    isModelLoaded: Boolean,
    isListening: Boolean,
    interactionSource: MutableInteractionSource
) {
    val infiniteTransition = rememberInfiniteTransition(label = "wave")
    val waveScale by infiniteTransition.animateFloat(
        initialValue = 1f,
        targetValue = if (isListening) 1.4f else 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(700, easing = LinearEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "waveScale"
    )

    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier.size(72.dp)
    ) {
        if (isListening) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val radius = (size.minDimension / 2) * waveScale
                drawCircle(
                    color = Color(0xFFFF0055).copy(alpha = 0.3f),
                    radius = radius,
                    style = Stroke(width = 4.dp.toPx())
                )
            }
        }

        val buttonGradient = Brush.linearGradient(
            colors = if (isListening) listOf(Color(0xFFFF0055), Color(0xFF8B5CF6))
            else listOf(Color(0xFF00F0FF), Color(0xFF38BDF8))
        )

        Box(
            modifier = Modifier
                .size(64.dp)
                .clip(CircleShape)
                .background(buttonGradient)
                .clickable(
                    interactionSource = interactionSource,
                    indication = null,
                    enabled = isModelLoaded,
                    onClick = {}
                ),
            contentAlignment = Alignment.Center
        ) {
            Icon(
                imageVector = if (isListening) Icons.Filled.Mic else Icons.Filled.MicNone,
                contentDescription = "Микрофон",
                tint = if (isListening) Color.White else Color(0xFF0B0F19),
                modifier = Modifier.size(28.dp)
            )
        }
    }
}

@Composable
fun PttButtonWithVisualizer(
    isModelLoaded: Boolean,
    isListening: Boolean,
    interactionSource: MutableInteractionSource
) {
    val infiniteTransition = rememberInfiniteTransition(label = "wave")
    val waveScale by infiniteTransition.animateFloat(
        initialValue = 1f,
        targetValue = if (isListening) 1.8f else 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(1000, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "waveScale"
    )

    val waveAlpha by infiniteTransition.animateFloat(
        initialValue = 0.5f,
        targetValue = if (isListening) 0f else 0.5f,
        animationSpec = infiniteRepeatable(
            animation = tween(1000, easing = LinearEasing),
            repeatMode = RepeatMode.Restart
        ),
        label = "waveAlpha"
    )

    val buttonGradient = Brush.linearGradient(
        colors = if (isListening) listOf(Color(0xFFFF0055), Color(0xFF8B5CF6))
        else listOf(Color(0xFF00F0FF), Color(0xFF38BDF8))
    )

    Box(
        contentAlignment = Alignment.Center,
        modifier = Modifier.size(180.dp)
    ) {
        if (isListening) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val radius = (size.minDimension / 2) * waveScale
                drawCircle(
                    color = Color(0xFFFF0055).copy(alpha = waveAlpha),
                    radius = radius
                )
            }
        }

        Box(
            modifier = Modifier
                .size(110.dp)
                .clip(CircleShape)
                .background(buttonGradient)
                .clickable(
                    interactionSource = interactionSource,
                    indication = null,
                    enabled = isModelLoaded,
                    onClick = {}
                ),
            contentAlignment = Alignment.Center
        ) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Icon(
                    imageVector = if (isListening) Icons.Filled.Mic else Icons.Filled.MicNone,
                    contentDescription = "Микрофон",
                    tint = if (isListening) Color.White else Color(0xFF0B0F19),
                    modifier = Modifier.size(36.dp)
                )
                Spacer(modifier = Modifier.height(4.dp))
                Text(
                    text = if (isListening) "Слушаю" else "Удерживай",
                    style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Bold),
                    color = if (isListening) Color.White else Color(0xFF0B0F19)
                )
            }
        }
    }
}

@Composable
fun InputArea(onSendCommand: (String) -> Unit) {
    var typedCommand by remember { mutableStateOf("") }

    OutlinedTextField(
        value = typedCommand,
        onValueChange = { typedCommand = it },
        placeholder = { Text("Введите команду...", color = Color(0xFF64748B)) },
        modifier = Modifier.fillMaxWidth(),
        singleLine = true,
        shape = RoundedCornerShape(28.dp),
        colors = OutlinedTextFieldDefaults.colors(
            focusedBorderColor = Color(0xFF00F0FF),
            unfocusedBorderColor = Color(0xFF334155),
            focusedContainerColor = Color(0xFF161F33).copy(alpha = 0.9f),
            unfocusedContainerColor = Color(0xFF161F33).copy(alpha = 0.9f),
        ),
        keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
        keyboardActions = KeyboardActions(
            onSend = {
                if (typedCommand.isNotBlank()) {
                    onSendCommand(typedCommand)
                    typedCommand = ""
                }
            }
        ),
        trailingIcon = {
            IconButton(
                onClick = {
                    if (typedCommand.isNotBlank()) {
                        onSendCommand(typedCommand)
                        typedCommand = ""
                    }
                }
            ) {
                Icon(
                    imageVector = Icons.AutoMirrored.Filled.Send,
                    contentDescription = "Отправить",
                    tint = Color(0xFF00F0FF)
                )
            }
        }
    )
}

@Preview(name = "Dark Messenger Theme", device = "spec:width=411dp,height=891dp", showBackground = true)
@Composable
fun MainScreenPreview() {
    val sampleMessages = remember {
        mutableStateListOf(
            ChatMessage(sender = MessageSender.ASSISTANT, text = "Привет, Алексей! Чем могу помочь?"),
            ChatMessage(sender = MessageSender.USER, text = "помоги"),
            ChatMessage(sender = MessageSender.ASSISTANT, text = "Я офлайн-ассистент 4D.\n• «Привет»\n• «Создай заметку»\n• «Поставь будильник»")
        )
    }
    MainScreen(
        isModelLoaded = true,
        isListening = false,
        statusMessage = "Модель готова к работе",
        chatMessages = sampleMessages,
        userName = "Алексей",
        onSaveName = {},
        onStartListening = {},
        onStopListening = {},
        onSendCommand = {},
        onOpenMetrics = {}
    )
}