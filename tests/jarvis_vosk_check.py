import json

import numpy as np
import sounddevice as sd
import vosk

import config


vosk.SetLogLevel(-1)
model = vosk.Model("models/vosk")
recognizer = vosk.KaldiRecognizer(model, config.SAMPLE_RATE)

print(
    f"Устройство: {config.DEVICE_NAME}; "
    f"частота: {config.SAMPLE_RATE}; gain: {config.MIC_GAIN}"
)
print("Сначала 2 секунды тишины, затем скажите «Джарвис» несколько раз.")

overflows = 0

with sd.InputStream(
    device=config.DEVICE,
    samplerate=config.SAMPLE_RATE,
    channels=1,
    dtype="int16",
    blocksize=1280,
) as stream:
    # Две секунды тишины; эти блоки не отправляем в Vosk.
    for _ in range(25):
        _, overflowed = stream.read(1280)
        overflows += int(overflowed)

    print("Теперь говорите — запись продлится 8 секунд.")
    previous_partial = ""

    for _ in range(100):
        data, overflowed = stream.read(1280)
        overflows += int(overflowed)

        samples = data.reshape(-1).astype(np.float32)
        samples = np.clip(
            samples * config.MIC_GAIN,
            -32768,
            32767,
        ).astype("<i2")

        if recognizer.AcceptWaveform(samples.tobytes()):
            text = json.loads(recognizer.Result()).get("text", "")
            if text:
                print("Распознано:", text)
            previous_partial = ""
        else:
            partial = json.loads(recognizer.PartialResult()).get("partial", "")
            if partial and partial != previous_partial:
                print("Промежуточно:", partial)
                previous_partial = partial

final_text = json.loads(recognizer.FinalResult()).get("text", "")
if final_text:
    print("Финальный фрагмент:", final_text)

print("Переполнения аудиопотока:", overflows)
print("Проверка завершена; аудио в файл не сохранялось.")