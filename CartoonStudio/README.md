# CartoonStudio v0.1 — AnimeGANv3 + FFmpeg

Motor local Python de estilización de imágenes y videos. Primera versión de consola: no requiere PyTorch, Diffusers ni OpenCV. Reutiliza los dos modelos ONNX Hayao y Shinkai de AnimeGANv3 que funcionaron en el laboratorio. No entrena modelos ni descarga pesos automáticamente.

## Arquitectura

- `main.py`: argumentos, rutas, selección de modelo y dispositivo.
- `cartoonstudio/engine.py`: carga ONNX, preparación CUDA/cuDNN para Windows, normalización, padding e inferencia.
- `cartoonstudio/media.py`: Pillow para imágenes; FFprobe para metadatos y FFmpeg para decodificar, codificar H.264 y añadir audio AAC.
- `models/`: archivos ONNX aportados por el usuario.
- `input/`, `output/`: medios locales.
- `tests/`: pruebas de procesamiento y flujo multimedia.
- `ANIMEGAN-LAB.md`: documentación histórica del laboratorio.

## 1. Preparación en Windows (PowerShell)

Descomprime el ZIP y abre PowerShell dentro de `CartoonStudio`. Necesitas Python 3.12 de 64 bits, FFmpeg con `libx264`, FFprobe y, para GPU, el controlador NVIDIA y las bibliotecas CUDA 12/cuDNN 9. Comprueba:

```powershell
py -3.12 --version
ffmpeg -version
ffprobe -version
ffmpeg -encoders | Select-String libx264
nvidia-smi
```

Si no tienes FFmpeg, utiliza una distribución de Windows enlazada en https://ffmpeg.org/download.html, descomprímela y agrega su directorio `bin` al PATH. Abre una terminal nueva. No es necesario instalar un paquete Python llamado ffmpeg. Para GPU puede ser necesario Microsoft Visual C++ Redistributable x64: https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist.

### Reutilizar el entorno ya comprobado (recomendado)

Puedes activar el entorno de AnimeGAN-Lab mediante su ruta real, por ejemplo:

```powershell
& "C:\ruta\AnimeGAN-Lab\.venv\Scripts\Activate.ps1"
python -m pip check
python -m pip show onnxruntime-gpu
```

No cambies sus dependencias si funciona. El proyecto nuevo no exige que el entorno virtual esté dentro de su carpeta. Guarda un `pip freeze` de tu entorno probado para reproducir sus versiones exactas.

### Alternativa: entorno nuevo

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-gpu.txt
python -m pip check
```

Para una instalación exclusivamente CPU, utiliza `requirements-cpu.txt` en lugar del de GPU. No instales ambos paquetes ONNX Runtime simultáneamente. El paquete GPU también admite `--device cpu`. Las versiones transitivas del archivo de requisitos no están congeladas; la instalación nueva puede diferir de la que ya funcionó. El motor registra los directorios NVIDIA en PATH antes de iniciar CUDA, tal como solucionamos en el laboratorio. Si falla una DLL, revisa la documentación histórica.

## 2. Modelos

Copia los archivos que ya descargaste a `models/`:

```text
models/
  AnimeGANv3_Hayao_36.onnx
  AnimeGANv3_Shinkai_37.onnx
```

Fuente: https://github.com/TachibanaYoshino/AnimeGANv3/releases/tag/v1.1.0 . No se redistribuyen los pesos en este ZIP. Revisa las condiciones del autor; el uso comercial requiere autorización. El adaptador está diseñado para estos modelos con entrada NHWC RGB float32, rango [-1,1]; no todos los archivos ONNX son intercambiables.

## 3. Uso

Copia `foto.jpg` y `video.mp4` a `input/` (o utiliza tus propias rutas).

```powershell
# Imagen en GPU
python main.py image --input input/foto.jpg --model hayao --device cuda --max-size 768
# Video en GPU, con audio si existe
python main.py video --input input/video.mp4 --model hayao --device cuda --max-size 512
# Otro estilo
python main.py video --input input/video.mp4 --model shinkai --device cuda --max-size 512
# Comparación CPU
python main.py video --input input/video.mp4 --model hayao --device cpu --max-size 512
# Aumentar resolución gradualmente
python main.py video --input input/video.mp4 --model hayao --device cuda --max-size 1280
# Sin audio y con ruta propia
python main.py video --input input/video.mp4 --device cuda --no-audio --output output/sin_audio.mp4
# Ayuda
python main.py --help
```

Las imágenes se guardan en PNG, los videos en MP4 H.264/AAC. Los nombres automáticos distinguen modelo, dispositivo y tamaño. Se rechazan salidas existentes para no sobrescribir resultados. `--max-size` limita el lado mayor sin ampliar la entrada; los videos tienen dimensiones pares. `--crf` (18 por defecto) controla la compresión H.264, no la calidad de la inferencia. Aumentar resolución aumenta la memoria; prueba primero 512, luego 768 y 1280. Si aparece falta de memoria, reduce tamaño. Para monitorear GPU: `nvidia-smi -l 1`.

## 4. Flujo interno

1. FFprobe detecta tamaño, FPS y presencia de audio.
2. FFmpeg decodifica el video a RGB24 por una tubería, ajustando la resolución y la cadencia a FPS constantes.
3. El motor convierte los píxeles a float32 [-1,1], añade padding para múltiplos de 8 y mínimo 256, ejecuta el modelo y elimina el padding.
4. FFmpeg recibe los fotogramas RGB resultantes y crea el MP4 temporal con libx264.
5. Si existe audio, FFmpeg incorpora la primera pista original recodificada en AAC, sin recodificar el video, limitando la salida a la duración de los fotogramas. El audio corto no debe recortar el video.
6. Se publica el archivo final al completar la operación; los temporales se eliminan. El archivo fuente no se modifica.

No se guardan todos los fotogramas como imágenes. La aceleración CUDA se utiliza para inferencia ONNX, no para codificación H.264. Algunas operaciones ONNX pueden asignarse a CPU. El progreso muestra FPS globales de procesamiento, no necesariamente FPS de inferencia.

## 5. Pruebas y límites

```powershell
python -m unittest discover -s tests -v
```

Las pruebas unitarias validan normalización inversa, dimensiones, lectura y rechazo de valores inválidos. La prueba de integración FFmpeg usa una función identidad en lugar de AnimeGAN para verificar el transporte de fotogramas y audio. No constituye un benchmark de IA. En el entorno de creación se comprobaron sintaxis, pruebas unitarias y conversiones FFmpeg con/sin audio. No estaban disponibles los pesos ONNX ni una GPU CUDA para probar esta versión completa. Debes validar con tus propios modelos en Windows.

Limitaciones: salida CFR (los videos VFR se convierten a FPS constantes); primera pista de audio únicamente; no mantiene pistas de subtítulos, HDR, metadatos completos ni múltiples audios. Se admiten rotaciones ortogonales comunes; se presupone relación de píxel cuadrada. Videos con timestamps especiales pueden requerir ajustes de sincronía. No garantiza ausencia de parpadeo. El proceso es local y no usa APIs externas. La primera instalación de dependencias requiere red.

## 6. Próximo hito

Validar una imagen y un video con ambos modelos, comparar CPU/GPU y resoluciones usando el mismo archivo, verificar audio y registrar tiempos reales. Después añadir procesamiento por lotes y una interfaz web local con selección de modelos y archivos. No se incorpora todavía Stable Diffusion ni modelos nuevos.

## Referencias

- https://github.com/TachibanaYoshino/AnimeGANv3
- https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
- https://ffmpeg.org/ffmpeg.html
- https://ffmpeg.org/ffmpeg-formats.html
- https://ffmpeg.org/ffmpeg-filters.html
