# CartoonStudio v0.3 — AnimeGANv3 + FFmpeg

Motor local Python de estilización de imágenes y videos. Versión de consola con benchmark y procesamiento por lotes: no requiere PyTorch, Diffusers ni OpenCV. Reutiliza los dos modelos ONNX Hayao y Shinkai de AnimeGANv3 que funcionaron en el laboratorio. No entrena modelos ni descarga pesos automáticamente.

## Arquitectura

- `main.py`: argumentos, rutas, selección de modelo y dispositivo.
- `batch.py` y `cartoonstudio/batch.py`: cola de videos, cortes por segundos y manifiesto JSON.
- `benchmark.py` y `cartoonstudio/benchmark.py`: matriz de rendimiento con CSV.
- `benchmarks/`: informes locales.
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

## 6. Benchmark (v0.2)

No reinstales CUDA ni ONNX Runtime si ya funcionan. Copia `benchmark.py` y `cartoonstudio/benchmark.py` a tu instalación v0.1 y sustituye `cartoonstudio/media.py` (solo se extrajo una función de decodificación compartida). Alternativamente, extrae esta versión a otra carpeta, copia los modelos y medios, y activa el entorno virtual existente por su ruta real. No sobrescribas tus videos ni pesos.

Primera comparación, con el mismo video y 30 fotogramas:

```powershell
python benchmark.py --input input/ensayo.mp4 --models hayao --devices cpu cuda --sizes 512 --frames 30
```

Comparar modelos y resoluciones en GPU:

```powershell
python benchmark.py --input input/ensayo.mp4 --models hayao shinkai --devices cuda --sizes 512 768 1280 --frames 30
```

Usa `--sizes 1920` solo después de validar tamaños menores. `--max-size` de `main.py` y `--sizes` del benchmark indican el lado mayor, no la altura fija. No amplían el original. `--warmup 3` ejecuta tres inferencias de calentamiento (incluida la primera) fuera de las métricas principales. `--no-vram` desactiva el muestreo de GPU. `--report benchmarks/mi_prueba.csv` elige una ruta nueva. Ejecuta `python benchmark.py --help` para ver opciones.

Cada tamaño se decodifica una vez con FFmpeg. Los primeros N fotogramas RGB (o todos si el video es más corto) se mantienen en RAM y se reutilizan para comparar modelos/dispositivos. Se limita la muestra a 512 MiB calculados en RGB; reduce `--frames` para resoluciones grandes. Cada combinación crea una sesión separada de ONNX Runtime. No se generan videos ni se altera la entrada. Los errores de inferencia se guardan en el CSV y se continúa con la siguiente combinación; el programa termina con código 1 si hubo errores. Las filas ya completadas se conservan ante cancelación. Errores de lectura o configuración general pueden detener la matriz.

### Interpretación del CSV

| Columna | Significado |
|---|---|
| `load_s` | Tiempo de inicialización de la sesión, incluida la preparación del proveedor. |
| `first_frame_ms` | Latencia de la primera inferencia (calentamiento). |
| `mean_ms`, `median_ms`, `p95_ms` | Estadísticos de latencia por fotograma, en milisegundos. |
| `inference_fps` | Fotogramas medidos / suma de latencias. |
| `inference_total_s` | Suma de los tiempos de los fotogramas medidos. |
| `vram_baseline_mib`, `vram_peak_sampled_mib` | VRAM total de GPU 0 antes y pico observado durante el caso, en MiB. |
| `vram_samples` | Cantidad de muestras válidas (intervalo nominal de 0,5 s más tiempo del comando). |
| `providers`, `model_sha256`, `ort_version`, `python_version` | Datos para reproducibilidad. |
| `status`, `error` | Estado y mensaje de fallo. |

Las latencias incluyen normalización, padding, `session.run()` y posprocesamiento; excluyen decodificación, codificación y audio. Los FPS globales de `main.py` incluyen el flujo de video y audio, pero no la inicialización previa del modelo. El pico de VRAM se obtiene de `nvidia-smi`, es del dispositivo completo y puede perder picos breves; no mide memoria exclusiva de CartoonStudio. Si no hay datos, los campos quedan vacíos. Cierra otros procesos intensivos para reducir interferencias. La presencia de CUDA como proveedor no implica que todos los nodos se ejecuten en GPU. Las cifras de una primera prueba no garantizan rendimiento en otros videos.

Para comparar, divide los FPS de GPU entre los FPS de CPU para el mismo modelo, video y dimensiones. Repite las pruebas si quieres estimar variabilidad. Para medir calidad visual y tiempo global, ejecuta `main.py` con el mismo archivo, modelo, tamaño, CRF y audio; conserva cada salida por separado. CRF afecta la codificación, no la inferencia.

### Estado y siguientes pasos

El usuario confirmó la conversión de v0.1 con audio en su equipo. En v0.2 se pasaron siete pruebas automatizadas (incluyen un motor simulado en las pruebas del benchmark y multimedia). Los pesos reales y CUDA no estaban disponibles para medir rendimiento en el entorno de creación. No hay resultados reales de CPU/GPU todavía. Próximo paso: analizar el CSV y la calidad visual para decidir si conviene optimizar ONNX o la codificación FFmpeg. No se añadieron dependencias nuevas.

## 7. Procesamiento por lotes (v0.3)

**Actualización desde v0.2:** copia los nuevos archivos `batch.py`, `cartoonstudio/batch.py` y `tests/test_batch.py`, y actualiza este README. No necesitas reinstalar paquetes ni sustituir `engine.py`, `media.py`, `main.py` o `benchmark.py`. Mantén tu entorno virtual, modelos y archivos multimedia existentes.

Procesa todos los videos de una carpeta (sin recorrer subcarpetas):

```powershell
python batch.py --input input --model hayao --device cuda --max-size 512
```

Procesa varios archivos explícitos, en el orden indicado:

```powershell
python batch.py --input "input/video1.mp4" "input/video2.mp4" --model shinkai --device cuda --max-size 512
```

Procesa un video por cortes de 60 segundos:

```powershell
python batch.py --input "input/video.mp4" --model hayao --device cuda --max-size 512 --segment-seconds 60
```

Combina ambos modos:

```powershell
python batch.py --input input --model hayao --device cuda --max-size 512 --segment-seconds 60
```

`--segment-seconds` acepta enteros positivos (al menos un fotograma por intervalo); el último segmento puede ser más corto. Omitirlo produce un MP4 por archivo. `--no-audio` omite el audio; `--crf 18` controla la compresión H.264; `--output-dir` cambia la carpeta de lotes. Consulta `python batch.py --help`. El modelo y el dispositivo son comunes a todo el lote. Se eliminan entradas duplicadas; las carpetas se recorren por nombre. Los archivos explícitos se verifican con FFprobe durante el procesamiento.

Ejemplo: video de 180 segundos a 30 FPS y cortes de 60 segundos:

```text
output/batches/lote_<id>/
  manifest.json
  001_video/
    segmento_001.mp4  # 0–60 s, 1800 fotogramas
    segmento_002.mp4  # 60–120 s, 1800 fotogramas
    segmento_003.mp4  # 120–180 s, 1800 fotogramas
```

El identificador del lote es único; no se sobrescriben resultados anteriores. `manifest.json` registra configuración, fuentes, estados, tiempos, rutas, errores y, para cada segmento completado, límites de fotogramas (inicio incluido, fin excluido), duración e intervalos de tiempo. Se actualiza tras cada segmento y cada archivo. Si falla un archivo, se registra el error y se intenta el siguiente; código de salida 1 si hubo algún fallo, 130 por Ctrl+C. Los segmentos finalizados se conservan; se limpia el temporal incompleto en errores manejados. No existe reanudación automática ni unión de segmentos en esta versión. Ante una interrupción abrupta, el manifiesto puede quedar en `running` y quedar temporales.

### Decisiones técnicas

- Una sesión ONNX por lote, con inferencia secuencial. Esto evita recargas; no es inferencia neuronal con dimensión batch mayor que uno y no reduce por sí mismo la VRAM por fotograma.
- Cada video segmentado se decodifica una sola vez con el filtro CFR de v0.2. Se rota el codificador al alcanzar el primer fotograma en o después de cada múltiplo de la duración. Los límites se calculan con fracciones exactas: con FPS fraccionales, los cortes pueden diferir del tiempo solicitado hasta un fotograma, sin acumular un error de redondeo por segmento. No se crean archivos vacíos al llegar al fin exacto de un intervalo.
- Los segmentos se codifican como MP4 H.264 independientes. FFmpeg busca el intervalo correspondiente en el audio original, lo recodifica en AAC y lo incorpora sin recodificar el video. El audio puede presentar desfases en fuentes con timestamps especiales; se mantiene la limitación CFR y primera pista de audio de v0.2. No conserva subtítulos.
- No se crean copias del video fuente por segmento ni miles de fotogramas en disco. Se mantienen los archivos de salida completados. La codificación separada y la extracción de audio pueden añadir sobrecarga. No se garantiza una aceleración por segmentar.

### Validación

```powershell
python -m unittest discover -s tests -v
```

En el entorno de creación pasaron 13 pruebas: las siete existentes y seis nuevas. Se verificó el reparto de un video de 2,5 s en 12, 12 y 6 fotogramas a 12 FPS, el audio correcto por intervalo mediante tonos diferentes, un final exacto sin segmento vacío, cálculo de límites fraccionales, detección de archivos sin duplicados y conservación de resultados ante errores. Las pruebas multimedia usan videos sintéticos y función identidad (o un fallo simulado), no AnimeGANv3 real. Pendiente: probar CUDA y videos reales en Windows. No se modificaron las dependencias. Los pesos ONNX no se incluyen.

Siguiente versión propuesta: persistencia de trabajos y reanudación de segmentos pendientes; unión opcional de segmentos con audio continuo; configuración independiente por trabajo. La optimización del motor permanece pendiente de mediciones reales.

## Referencias

- https://github.com/TachibanaYoshino/AnimeGANv3
- https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
- https://ffmpeg.org/ffmpeg.html
- https://ffmpeg.org/ffmpeg-formats.html
- https://ffmpeg.org/ffmpeg-filters.html
