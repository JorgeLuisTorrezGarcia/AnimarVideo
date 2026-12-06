# AudioLab - Laboratorio de audio para videos
Este repositorio contiene herramientas para crear voces y medir los tiempos de cada palabra, para que la boca y los subtítulos queden sincronizados en tus videos.

| Tipo | Qué hace | Ejemplos |
|---|---|---|
| TTS | Texto → voz | Edge TTS, Piper, ElevenLabs |
| STT | Voz → texto (con tiempos) | Whisper |

Para tu video los dos sirven: el TTS crea la voz y Whisper mide cuándo se dice cada palabra, para que la boca y los subtítulos queden exactos.

## Ruta A: probar sin instalar nada
Entra a [huggingface.co/spaces](https://huggingface.co/spaces) y busca "text to speech" o "TTS español". Cada Space es una página donde escribes texto y escuchas el resultado. Es la forma más rápida de comparar voces. Los Spaces aparecen y desaparecen seguido, así que prueba varios.

## Ruta B: voz boliviana con un comando
`edge-tts` usa las voces de Microsoft y tiene dos de Bolivia: `es-BO-MarceloNeural` (hombre) y `es-BO-SofiaNeural` (mujer).

1. Instala Python desde python.org. En Windows, marca "Add Python to PATH".
2. Abre una terminal y escribe:
   ```bash
   pip install edge-tts
   edge-tts --list-voices        # lista todas las voces
   ```
3. Genera la voz:
   ```bash
   edge-tts --voice es-BO-SofiaNeural --text "¡Hola! Te presento SIMU, una web app interactiva y de alto rendimiento para consultar las líneas y recorridos de micros de Santa Cruz de la Sierra, Bolivia." --write-media prueba.mp3
   ```
4. Escucha `prueba.mp3` y cambia `Sofia` por `Marcelo` para comparar. Con `--rate=-10%` hablas más lento.

Este servicio usa internet y no es una API oficial, así que revisa sus condiciones si el video será comercial. Para algo 100% offline existe **Piper**, que es más robótico pero corre en tu computadora.

## Ruta C: Whisper para sacar los tiempos de cada palabra
```bash
pip install faster-whisper
```
Guarda esto como `tiempos.py`:
```python
from faster_whisper import WhisperModel

model = WhisperModel("small", device="cpu", compute_type="int8")
segments, _ = model.transcribe("prueba.mp3", language="es", word_timestamps=True)
for s in segments:
    for w in s.words:
        print(f"{w.start:.2f} -> {w.end:.2f}  {w.word}")
```
Ejecútalo con `python tiempos.py`. La primera vez descarga el modelo. `small` rinde bien en español; `tiny` es más rápido y menos preciso.

