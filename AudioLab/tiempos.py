from faster_whisper import WhisperModel

model = WhisperModel("small", device="cpu", compute_type="int8")
segments, _ = model.transcribe("prueba.mp3", language="es", word_timestamps=True)
for s in segments:
    for w in s.words:
        print(f"{w.start:.2f} -> {w.end:.2f}  {w.word}")
