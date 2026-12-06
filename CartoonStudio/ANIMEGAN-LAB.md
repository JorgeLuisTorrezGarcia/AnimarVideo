# AnimeGAN-Lab — Bitácora técnica y guía de reproducción

**Fecha de corte:** 5 de diciembre de 2026  
**Estado:** conversión de imágenes y videos en CPU y conversión de video en GPU confirmadas por el usuario.  
**Entorno:** Windows, Python, ejecución local.  
**Propósito:** aprender a utilizar modelos preentrenados para transformar fotografías y videos en ilustraciones estilo anime, conservando en lo posible los objetos, la composición y los movimientos originales.

> Este documento consolida el trabajo realizado durante las sesiones de experimentación. Los scripts reproducen el procedimiento de las sesiones, con formato compacto para facilitar su lectura. No constituyen una aplicación final. Los resultados funcionales fueron comunicados por el usuario; no se dispone de mediciones completas ni de una ejecución independiente de los scripts de esta bitácora.

## 1. Objetivo y alcance

El laboratorio busca evaluar modelos de transformación de imágenes (image-to-image) que puedan ejecutarse localmente sin entrenar una red neuronal desde cero.

- Convertir una fotografía RGB en una imagen estilo anime.
- Comparar diferentes estilos utilizando modelos preentrenados.
- Procesar un video fotograma a fotograma y reconstruirlo con sus FPS originales (para fuentes de FPS constantes).
- Ejecutar la inferencia primero en CPU y después en una GPU NVIDIA.
- Comprender el preprocesamiento, posprocesamiento, dependencias y errores del entorno.
- Conservar la posibilidad de recuperar el audio original.

A largo plazo, el laboratorio podría convertirse en una herramienta independiente o un módulo de generación de recursos de FrameCode Studio. La integración no forma parte de las pruebas realizadas.

## 2. Conceptos fundamentales

### 2.1. Modelos preentrenados, entrenamiento e inferencia

Una red neuronal tiene una **arquitectura** (estructura y operaciones) y **pesos** (valores numéricos aprendidos durante el entrenamiento). La configuración describe cómo construir o utilizar sus componentes.

- **Entrenamiento:** proceso de ajuste de los pesos utilizando datos y una función objetivo.
- **Inferencia:** ejecución de una red ya entrenada sobre datos nuevos. En este laboratorio hacemos inferencia, no entrenamiento.
- **Image-to-image:** transformación de una imagen de entrada en otra imagen.
- **GAN:** red generativa adversaria. Durante el entrenamiento participan generador y discriminador; para nuestra inferencia de AnimeGAN se utiliza el generador exportado.
- **Difusión:** familia de modelos que generan imágenes mediante un proceso iterativo de eliminación de ruido. Stable Diffusion Img2Img parte de una representación de la imagen original y utiliza un prompt como condicionamiento.

### 2.2. Safetensors y ONNX

| Concepto | `.safetensors` | `.onnx` |
|---|---|---|
| Propósito | Almacenar tensores de forma segura | Representar un grafo de operaciones y sus parámetros |
| Arquitectura | No se describe por sí sola | Se describe mediante el grafo |
| Pesos | Sí; pueden ser completos o parciales | Habitualmente incluidos; algunos modelos usan datos externos |
| Ejecución en este laboratorio | PyTorch + Diffusers | ONNX Runtime |

Un archivo `.safetensors` no identifica por sí mismo la arquitectura: puede contener un checkpoint, un LoRA, un VAE u otros pesos. Un archivo ONNX tampoco se ejecuta solo: requiere un motor de inferencia compatible. Los ONNX de AnimeGANv3 empleados aquí se distribuyen como archivos individuales.

### 2.3. Píxeles, canales y tensores

Una imagen RGB convencional de 8 bits por canal tiene tres valores enteros por píxel, entre 0 y 255: rojo, verde y azul. Por ejemplo, rojo puro = `(255, 0, 0)`.

Una matriz de NumPy representa una imagen mediante su altura, anchura y número de canales. Los modelos ONNX Hayao y Shinkai seleccionados utilizan un tensor de entrada con disposición NHWC:

```text
(1, H, W, 3)
 │  │  │  └─ canales RGB
 │  │  └──── ancho
 │  └─────── alto
 └────────── batch: una imagen
```

Pillow utiliza RGB para estas imágenes. OpenCV normalmente lee y escribe imágenes en BGR; por eso se convierte BGR a RGB antes de inferir y RGB a BGR antes de escribir el video.

### 2.4. Normalización y desnormalización

AnimeGANv3 espera valores de entrada en el intervalo `[-1, 1]` y precisión `float32`. La transformación utilizada es:

```text
normalizado = pixel / 127.5 - 1
pixel = (normalizado + 1) * 127.5
```

| Píxel de 8 bits | Valor normalizado aproximado |
|---:|---:|
| 0 | -1 |
| 64 | -0.4980 |
| 127 | -0.0039 |
| 128 | 0.0039 |
| 192 | 0.5059 |
| 255 | 1 |

Normalizar cambia la representación numérica, no el contenido de la fotografía. Se usa la escala que espera este modelo por su entrenamiento. Otros modelos pueden exigir otra escala o distribución de canales.

```python
tensor = pixels.astype(np.float32) / 127.5 - 1.0
tensor = np.expand_dims(tensor, axis=0)
```

Para volver a una imagen de 8 bits, limitamos los valores al rango válido y convertimos a enteros:

```python
result = np.clip((result + 1.0) * 127.5, 0, 255).astype(np.uint8)
```

`np.isfinite(result).all()` permite detectar infinitos y NaN antes de guardar una imagen inválida.

### 2.5. Dimensiones compatibles y padding

Los modelos de AnimeGAN seleccionados se utilizan con ancho y alto múltiplos de 8 para evitar desajustes durante las operaciones de reducción y reconstrucción espacial de la red. Esto no exige que las imágenes sean cuadradas.

```python
target_w = max(256, ((width + 7) // 8) * 8)
target_h = max(256, ((height + 7) // 8) * 8)
```

La guía utiliza además 256 como mínimo por dimensión, siguiendo el criterio conservador de la prueba. No se ha determinado experimentalmente el mínimo de cada modelo.

Ejemplo: una fotografía de 501 × 703 se amplía temporalmente a 504 × 704. Se repiten los píxeles del borde mediante `np.pad(..., mode="edge")`; después se recorta la salida para recuperar 501 × 703.

El padding no es lo mismo que redimensionar: el primero añade píxeles alrededor de la imagen, mientras que el segundo cambia su resolución. Nuestro código limita primero la resolución conservando aproximadamente las proporciones y luego aplica padding. Para el video se usan dimensiones de salida pares por compatibilidad con el codificador.

### 2.6. CPU, GPU, CUDA y cuDNN

| Tecnología | Función |
|---|---|
| CPU | Procesador de propósito general |
| GPU | Procesador especializado en operaciones paralelas |
| VRAM | Memoria de la GPU; contiene pesos, tensores intermedios y espacios de trabajo |
| Driver NVIDIA | Comunicación entre Windows y la GPU |
| CUDA Runtime | Bibliotecas para ejecutar operaciones CUDA |
| cuDNN | Bibliotecas NVIDIA para operaciones de redes neuronales, como convoluciones |
| ONNX Runtime | Motor de inferencia que ejecuta el grafo ONNX |
| Execution Provider | Mecanismo que asigna operaciones a CPU, CUDA u otro backend |
| DLL | Biblioteca dinámica de Windows que se carga cuando un programa la necesita |

La cadena de ejecución es: Python → ONNX Runtime → CUDA Execution Provider → CUDA/cuDNN → driver NVIDIA → GPU.

Un modelo de 4 MB no necesita solamente 4 MB de VRAM. Los tensores intermedios y las convoluciones pueden utilizar mucha más memoria, especialmente a resoluciones elevadas.

**FP32 y FP16:** representan números de 32 y 16 bits, respectivamente. FP16 reduce memoria, pero puede presentar problemas numéricos o no estar soportado de la misma forma en todos los dispositivos y modelos. En AnimeGAN se mantuvo FP32 durante todo el experimento.

## 3. Antecedente: Stable Diffusion 1.5

Antes de utilizar AnimeGAN, se probó Stable Diffusion 1.5 con Diffusers. Este antecedente explica el cambio de enfoque: se buscaba mantener la estructura de la imagen original, no generar una reinterpretación abstracta.

### 3.1. Entorno inicial

En PowerShell, desde una carpeta de trabajo (por ejemplo, `CartoonStudio`):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

PyTorch con CUDA se instaló siguiendo su selector oficial: <https://pytorch.org/get-started/locally/>. La versión observada fue `2.5.1+cu121`. El comando exacto utilizado en aquella instalación no quedó registrado. No es necesario volver a instalarlo para AnimeGAN.

```powershell
python -m pip install diffusers transformers accelerate safetensors pillow
python -c "import torch, diffusers; print(torch.__version__); print(diffusers.__version__); print(torch.cuda.is_available())"
nvidia-smi
```

### 3.2. Descarga del modelo

Repositorio: <https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/main>.

`StableDiffusionImg2ImgPipeline.from_pretrained()` descarga los componentes necesarios del pipeline, no necesariamente todo el repositorio. Entre ellos están UNet, VAE, text encoder, tokenizer, scheduler, safety checker y configuraciones.

En Windows, la caché predeterminada de Hugging Face se encuentra habitualmente en:

```powershell
explorer "$env:USERPROFILE\.cache\huggingface\hub"
```

Una vez descargados todos los archivos necesarios, `local_files_only=True` permite cargar el pipeline sin consultar internet. `torch_dtype=torch.float16` selecciona la precisión de carga, pero no equivale necesariamente a descargar la variante FP16; `variant="fp16"` selecciona esa variante cuando está disponible.

### 3.3. Primer error y corrección

La primera inferencia produjo `RuntimeWarning: invalid value encountered in cast` y un mensaje del safety checker que devolvía una imagen negra. Se cambió la precisión a FP32, se incorporó CPU offloading y se validó el resultado antes de guardarlo. La inferencia posterior produjo una imagen, pero el usuario indicó que los objetos no se conservaban y el estilo parecía pintura abstracta. No se confirmó la causa exacta del primer error.

Fragmento de la configuración corregida:

```python
import torch
from diffusers import StableDiffusionImg2ImgPipeline

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float32,
    use_safetensors=True,
    local_files_only=True,
)
if torch.cuda.is_available():
    pipe.enable_model_cpu_offload()
else:
    pipe.to("cpu")
```

En Img2Img, `strength` controla la intensidad del cambio. Se propuso comparar `0.20`, `0.35`, `0.45` y `0.55` con la misma semilla y el mismo prompt. También se propuso ControlNet para mejorar el control estructural. No consta que se hayan ejecutado esas comparaciones. No se desactivó el safety checker como solución al error.

### 3.4. ¿Por qué cambiar a AnimeGAN?

| Característica | Stable Diffusion Img2Img | AnimeGANv3 |
|---|---|---|
| Objetivo | Generación y edición de propósito general | Estilización especializada |
| Inferencia | Iterativa | Paso directo por el generador |
| Prompt | Sí | No, para los modelos utilizados |
| Estilo | Configurable mediante texto | Aprendido en los pesos |
| Consistencia estructural | Variable | Favorable según nuestra primera observación subjetiva |
| Video | Costoso si se aplica cuadro a cuadro | Candidato más práctico, todavía puede parpadear |

No se ha hecho un benchmark equivalente entre ambos modelos. La elección de AnimeGAN se fundamentó en la especialización, facilidad de ejecución y satisfacción del usuario con las imágenes generadas.

## 4. AnimeGANv2 frente a AnimeGANv3 y selección de pesos

Se eligió comenzar directamente con AnimeGANv3 en lugar de v2. La v2 queda como referencia futura, no como experimento ya realizado. Los dos modelos seleccionados de v3 están orientados a escenas y paisajes:

| Archivo | Tamaño publicado aproximado | Estilo |
|---|---:|---|
| `AnimeGANv3_Hayao_36.onnx` | 4.04 MB | Hayao |
| `AnimeGANv3_Shinkai_37.onnx` | 4.04 MB | Shinkai |

Descargas de la release oficial v1.1.0:

- [Hayao](https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.1.0/AnimeGANv3_Hayao_36.onnx)
- [Shinkai](https://github.com/TachibanaYoshino/AnimeGANv3/releases/download/v1.1.0/AnimeGANv3_Shinkai_37.onnx)
- [Release completa](https://github.com/TachibanaYoshino/AnimeGANv3/releases/tag/v1.1.0)

No es necesario clonar el repositorio ni descargar datasets o TensorFlow para ejecutar los pesos ONNX.

**Licencia:** el código y los modelos de AnimeGANv2/v3 tienen condiciones de uso no comercial según los repositorios consultados durante la planificación. Disponibilidad pública no equivale a licencia permisiva. Antes de producir publicidad, monetizar resultados o redistribuir los pesos, revisar los términos aplicables y obtener autorización cuando sea necesaria. No se ha realizado una auditoría jurídica ni se dispone de autorización comercial.

## 5. Primera versión: laboratorio con CPU

### 5.1. Crear el entorno independiente

```powershell
mkdir AnimeGAN-Lab
cd AnimeGAN-Lab
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install onnxruntime numpy pillow
mkdir models, input, output
```

Para video se añadió posteriormente:

```powershell
python -m pip install opencv-python
```

Dependencias: ONNX Runtime ejecuta el modelo; NumPy maneja matrices; Pillow carga y guarda imágenes; OpenCV decodifica y codifica fotogramas.

### 5.2. Organización de archivos

```text
AnimeGAN-Lab/
├── .venv/
├── models/
│   ├── AnimeGANv3_Hayao_36.onnx
│   └── AnimeGANv3_Shinkai_37.onnx
├── input/
│   ├── foto.jpg
│   └── video.mp4
├── output/
├── main.py
├── video.py
├── check_gpu.py          # añadido después
├── benchmark.py          # propuesto después
└── requirements-cpu.txt # snapshot de dependencias
```

### 5.3. Conversión de imágenes: `main.py`

El programa original procesaba la misma imagen con ambos modelos mediante CPU. Mantener únicamente los ONNX compatibles en la carpeta `models/`, ya que no todos los modelos ONNX utilizan NHWC y normalización `[-1, 1]`.

```python
from pathlib import Path
from time import perf_counter
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

INPUT = Path("input/foto.jpg")
OUTPUT = Path("output")
MODELS = Path("models")
OUTPUT.mkdir(exist_ok=True)

image = ImageOps.exif_transpose(Image.open(INPUT)).convert("RGB")
image.thumbnail((768, 768))
width, height = image.size

target_w = max(256, ((width + 7) // 8) * 8)
target_h = max(256, ((height + 7) // 8) * 8)
pixels = np.pad(
    np.asarray(image),
    ((0, target_h - height), (0, target_w - width), (0, 0)),
    mode="edge",
)
tensor = np.expand_dims(pixels.astype(np.float32) / 127.5 - 1.0, axis=0)
image.save(OUTPUT / "original.png")

for model_path in sorted(MODELS.glob("*.onnx")):
    print(f"\nCargando: {model_path.name}")
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    print("Entrada:", session.get_inputs()[0].shape)
    print("Motor:", session.get_providers())
    start = perf_counter()
    result = session.run(None, {input_name: tensor})[0]
    elapsed = perf_counter() - start
    if not np.isfinite(result).all():
        print("El modelo produjo valores inválidos.")
        continue
    result = np.clip((result[0] + 1.0) * 127.5, 0, 255).astype(np.uint8)
    result = result[:height, :width]
    output_path = OUTPUT / f"{model_path.stem}.png"
    Image.fromarray(result).save(output_path)
    print(f"Tiempo de inferencia: {elapsed:.3f} s")
    print(f"Imagen guardada: {output_path}")
```

Ejecución:

```powershell
python main.py
```

Resultados esperados: `output/original.png`, `output/AnimeGANv3_Hayao_36.png` y `output/AnimeGANv3_Shinkai_37.png`. La imagen `original.png` es la imagen preprocesada, no una copia intacta del archivo original.

**Resultado observado:** el usuario confirmó que le agradaron las imágenes generadas. No se registraron los tiempos exactos de inferencia.

### 5.4. Conversión de video con CPU: `video.py` inicial

Un video contiene fotogramas. Si tiene 30 FPS y dura 5 segundos, contiene aproximadamente 150 fotogramas. La sesión del modelo se crea una sola vez y se reutiliza para cada cuadro. OpenCV permite procesar el video en streaming, sin almacenar todos los cuadros simultáneamente.

```python
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import onnxruntime as ort

MODEL = "models/AnimeGANv3_Hayao_36.onnx"
INPUT = "input/video.mp4"
OUTPUT = "output/video_anime.mp4"
MAX_SIZE = 512
Path("output").mkdir(exist_ok=True)

session = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
cap = cv2.VideoCapture(INPUT)
if not cap.isOpened():
    raise RuntimeError("No se pudo abrir el video.")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
original_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
original_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if fps <= 0 or min(original_w, original_h) <= 0:
    cap.release()
    raise RuntimeError("Metadatos de video inválidos.")

scale = min(1.0, MAX_SIZE / max(original_w, original_h))
width = max(2, int(original_w * scale) // 2 * 2)
height = max(2, int(original_h * scale) // 2 * 2)
target_w = max(256, ((width + 7) // 8) * 8)
target_h = max(256, ((height + 7) // 8) * 8)

writer = cv2.VideoWriter(OUTPUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
if not writer.isOpened():
    cap.release()
    raise RuntimeError("No se pudo crear el video.")

print("FPS:", fps, "Fotogramas:", total_frames, "Resolución:", width, height)
start = perf_counter()
count = 0
try:
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame = cv2.resize(frame, (width, height))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = np.pad(rgb, ((0, target_h - height), (0, target_w - width), (0, 0)), mode="edge")
        tensor = np.expand_dims(rgb.astype(np.float32) / 127.5 - 1.0, axis=0)
        result = session.run(None, {input_name: tensor})[0][0]
        if not np.isfinite(result).all():
            raise RuntimeError("Fotograma inválido.")
        result = np.clip((result + 1.0) * 127.5, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(result[:height, :width], cv2.COLOR_RGB2BGR)
        writer.write(result)
        count += 1
        print(f"Procesando: {count}/{total_frames}", end="\r")
finally:
    cap.release()
    writer.release()

elapsed = perf_counter() - start
print(f"\nTiempo total: {elapsed:.2f} s")
print(f"FPS de procesamiento: {count / elapsed:.2f}")
print("Fotogramas procesados:", count)
print("Video guardado:", OUTPUT)
```

```powershell
python video.py
```

Para probar Shinkai, cambiar `MODEL` al ONNX correspondiente y `OUTPUT` a un nombre distinto para no sobrescribir Hayao. El primer video se procesa con el lado mayor limitado a 512 px, manteniendo los FPS del original. Esta versión genera video sin audio y presupone FPS constantes.

**Resultado observado:** el usuario confirmó que se generaron los videos de ambos modelos mediante CPU. No se conservaron en la conversación los tiempos ni las mediciones de memoria.

## 6. Migración de CPU a GPU NVIDIA

### 6.1. Hardware y versiones observados

| Componente | Valor registrado |
|---|---|
| Sistema operativo | Windows |
| GPU | NVIDIA GeForce GTX 1650 |
| VRAM total | 4096 MiB |
| Driver | 592.82 |
| CUDA anunciada por `nvidia-smi` | 13.1 |
| PyTorch (entorno de Stable Diffusion) | 2.5.1+cu121 |
| CUDA de PyTorch | 12.1 |
| Diffusers | 0.39.0 |
| Python | 3.12, versión utilizada en las instrucciones |
| ONNX Runtime GPU seleccionado | 1.22.0 |
| CUDA Runtime seleccionada | 12.x |
| cuDNN seleccionada | 9.x |
| cuDNN reportada durante el error | 9.29.0 |

`nvidia-smi` muestra la versión de CUDA admitida por el controlador, no la versión de un CUDA Toolkit instalado. No se instaló el Toolkit completo como requisito del procedimiento. El entorno AnimeGAN es independiente del entorno de PyTorch.

### 6.2. Instalación de ONNX Runtime GPU

En el entorno virtual de AnimeGAN-Lab:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip freeze > requirements-cpu.txt
python -m pip show onnxruntime
python -m pip uninstall onnxruntime -y
python -m pip install "onnxruntime-gpu[cuda,cudnn]==1.22.0"
```

No instalar al mismo tiempo `onnxruntime` y `onnxruntime-gpu` en el mismo entorno: comparten el módulo `onnxruntime`. La distribución GPU también permite ejecutar modelos mediante CPU.

El extra `[cuda,cudnn]` instala dependencias NVIDIA de ejecución a través de pip. Dependiendo de sus versiones incluye CUDA runtime, cuDNN, cuBLAS, NVRTC y otras bibliotecas. Se necesita también el Microsoft Visual C++ Redistributable x64 si Windows no lo tiene instalado.

Para futuras reproducciones, guardar las versiones realmente instaladas después de confirmar el funcionamiento:

```powershell
python -m pip freeze > requirements-gpu.txt
python -m pip check
```

No se dispone todavía del contenido de esos archivos `requirements`; no se deben inventar versiones de las dependencias transitivas. La selección de ONNX Runtime 1.22.0 corresponde al experimento, no a una recomendación de instalar siempre esa versión en cualquier equipo.

### 6.3. Comprobar proveedores: `check_gpu.py`

```python
import onnxruntime as ort

ort.preload_dlls(directory="")
print("ONNX Runtime:", ort.__version__)
for provider in ort.get_available_providers():
    print("-", provider)
ort.print_debug_info()
```

```powershell
python check_gpu.py
```

`CUDAExecutionProvider` indica que la distribución ofrece ese proveedor. `session.get_providers()` indica los proveedores activos de una sesión, pero no demuestra por sí solo que todas las operaciones se ejecutan en GPU ni que todas las bibliotecas se cargarán al inferir.

## 7. Error encontrado: cuDNN no puede cargar una DLL

En la primera prueba de video con CUDA se obtuvo:

```text
Proveedores: ['CUDAExecutionProvider', 'CPUExecutionProvider']
FPS: 30.0
Fotogramas: 663
Resolución: 288 512
Could not locate cudnn_engines_tensor_ir64_9.dll.
CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED
Failed to initialize CUDNN Frontend
```

El error se produjo al ejecutar `session.run()` sobre la primera convolución. Esto significa que reconocer CUDA e inicializar una sesión no era suficiente: cuDNN necesitaba cargar una subbiblioteca adicional durante la inferencia.

Causas posibles identificadas: biblioteca instalada pero fuera de la ruta de búsqueda de Windows, o instalación incompleta/incompatible de cuDNN. El registro de rutas resolvió el problema en la ejecución posterior reportada por el usuario; no consta si además fue necesario reinstalar cuDNN.

### 7.1. Diagnóstico de la DLL

Con el entorno virtual activado:

```powershell
Get-ChildItem "$env:VIRTUAL_ENV\Lib\site-packages\nvidia" -Recurse -Filter "cudnn_engines_tensor_ir64_9.dll"
```

La ruta esperada es similar a:

```text
.venv/Lib/site-packages/nvidia/cudnn/bin/cudnn_engines_tensor_ir64_9.dll
```

Si la DLL falta, la instrucción de diagnóstico que se propuso fue:

```powershell
python -m pip install --force-reinstall --no-deps nvidia-cudnn-cu12
```

Para reproducir un entorno ya funcional, es preferible reinstalar la misma versión registrada en `requirements-gpu.txt` en lugar de actualizar indiscriminadamente. No descargar DLL sueltas de sitios no oficiales.

### 7.2. Solución aplicada en Python

Registrar los directorios `bin` de los paquetes NVIDIA del entorno virtual, conservar sus handles, añadirlos al `PATH` del proceso y precargar las DLL mediante ONNX Runtime. Esto no modifica permanentemente el PATH del sistema.

```python
import os
from pathlib import Path
import onnxruntime as ort

NVIDIA_DIR = Path(ort.__file__).resolve().parent.parent / "nvidia"
dll_handles = []
if os.name == "nt" and NVIDIA_DIR.exists():
    for package in NVIDIA_DIR.iterdir():
        bin_dir = package / "bin"
        if bin_dir.is_dir():
            dll_handles.append(os.add_dll_directory(str(bin_dir)))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            print(f"DLL registrado: {bin_dir}")
ort.preload_dlls(directory="")
```

`os.add_dll_directory` registra rutas para la carga de DLL desde Python en Windows; conservar los objetos evita que se cierren sus registros anticipadamente. El `PATH` del proceso permite encontrar dependencias durante cargas dinámicas internas. La precarga ayuda a cargar las bibliotecas CUDA y cuDNN.

## 8. Versión GPU de `video.py`

Esta es la versión consolidada del script corregido de la sesión. Mantiene el procesamiento FP32, registra las DLL, comprueba una inferencia real antes de abrir el archivo de salida y muestra el progreso. Se puede guardar con el nombre `video_gpu.py` para conservar el script CPU.

```python
import os
from pathlib import Path
from time import perf_counter
import onnxruntime as ort

# 1. Configurar bibliotecas NVIDIA antes de iniciar CUDA.
NVIDIA_DIR = Path(ort.__file__).resolve().parent.parent / "nvidia"
dll_handles = []
if os.name == "nt" and NVIDIA_DIR.exists():
    for package in NVIDIA_DIR.iterdir():
        bin_dir = package / "bin"
        if bin_dir.is_dir():
            dll_handles.append(os.add_dll_directory(str(bin_dir)))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            print(f"DLL registrado: {bin_dir}")
ort.preload_dlls(directory="")

import cv2
import numpy as np

# 2. Configuración.
BASE_DIR = Path(__file__).resolve().parent
MODEL = BASE_DIR / "models/AnimeGANv3_Hayao_36.onnx"
INPUT = BASE_DIR / "input/video.mp4"
OUTPUT = BASE_DIR / "output/video_anime_gpu.mp4"
MAX_SIZE = 512
GPU_ID = 0
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
if not MODEL.is_file():
    raise FileNotFoundError(MODEL)
if not INPUT.is_file():
    raise FileNotFoundError(INPUT)

# 3. Inicializar modelo.
providers = [
    ("CUDAExecutionProvider", {
        "device_id": GPU_ID,
        "cudnn_conv_algo_search": "HEURISTIC",
        "cudnn_conv_use_max_workspace": "0",
    }),
    "CPUExecutionProvider",
]
session = ort.InferenceSession(str(MODEL), providers=providers)
active_providers = session.get_providers()
if "CUDAExecutionProvider" not in active_providers:
    raise RuntimeError("No se pudo inicializar CUDA.")
session.disable_fallback()
input_name = session.get_inputs()[0].name
print("ONNX Runtime:", ort.__version__)
print("Modelo:", MODEL.name)
print("Proveedores:", active_providers)

# 4. Abrir video.
cap = cv2.VideoCapture(str(INPUT))
if not cap.isOpened():
    raise RuntimeError("No se pudo abrir el video.")
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
original_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
original_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
if fps <= 0 or min(original_w, original_h) <= 0:
    cap.release()
    raise RuntimeError("Metadatos de video inválidos.")

# 5. Resolución y padding.
scale = min(1.0, MAX_SIZE / max(original_w, original_h))
width = max(2, int(original_w * scale) // 2 * 2)
height = max(2, int(original_h * scale) // 2 * 2)
target_w = max(256, ((width + 7) // 8) * 8)
target_h = max(256, ((height + 7) // 8) * 8)
print("FPS:", fps)
print("Fotogramas:", total_frames)
print("Resolución original:", original_w, original_h)
print("Resolución de salida:", width, height)
print("Resolución del tensor:", target_w, target_h)

# 6. Inferencia de un fotograma.
def process_frame(frame):
    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb = np.pad(rgb, ((0, target_h - height), (0, target_w - width), (0, 0)), mode="edge")
    tensor = rgb.astype(np.float32) / 127.5 - 1.0
    tensor = np.ascontiguousarray(np.expand_dims(tensor, axis=0))
    result = session.run(None, {input_name: tensor})[0][0]
    if not np.isfinite(result).all():
        raise RuntimeError("El modelo produjo valores inválidos.")
    result = np.clip((result + 1.0) * 127.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(result[:height, :width], cv2.COLOR_RGB2BGR)

# 7. Procesar y escribir.
writer = None
count = 0
start = perf_counter()
try:
    print("\nProbando inferencia CUDA...")
    success, frame = cap.read()
    if not success:
        raise RuntimeError("No se pudo leer el primer fotograma.")
    first_result = process_frame(frame)
    print("Primera inferencia completada.")

    writer = cv2.VideoWriter(str(OUTPUT), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("No se pudo crear el video de salida.")
    writer.write(first_result)
    count = 1
    start = perf_counter()
    while True:
        success, frame = cap.read()
        if not success:
            break
        writer.write(process_frame(frame))
        count += 1
        elapsed = perf_counter() - start
        processing_fps = (count - 1) / max(elapsed, 0.001)
        progress = count / total_frames * 100 if total_frames > 0 else 0
        print(f"\rFotograma: {count}/{total_frames} | {progress:.1f}% | {processing_fps:.2f} FPS",
              end="", flush=True)
finally:
    cap.release()
    if writer is not None:
        writer.release()

elapsed = perf_counter() - start
print("\n\n--- RESULTADOS ---")
print("Modelo:", MODEL.name)
print("Fotogramas procesados:", count)
print(f"Tiempo de procesamiento: {elapsed:.2f} s")
print(f"FPS de procesamiento: {(count - 1) / max(elapsed, 0.001):.2f}")
print("Video guardado:", OUTPUT)
```

```powershell
python video.py
# O, si se guardó como una versión separada:
python video_gpu.py
```

`HEURISTIC` configura la búsqueda del algoritmo de convolución y `cudnn_conv_use_max_workspace=0` restringe el espacio de trabajo máximo empleado por esa búsqueda/operación según el proveedor. No es un límite global de VRAM. Se conserva CPU como proveedor para operaciones que ONNX Runtime no asigna a CUDA. `disable_fallback()` evita ciertos cambios automáticos de proveedor ante errores de ejecución, pero no evita esa asignación inicial.

**Resultado confirmado:** el usuario informó que el video se generó correctamente después de aplicar la corrección. No se dispone del log final, FPS de procesamiento, uso máximo de VRAM ni modelo específico de esa ejecución exitosa. Por ello no se afirma que ambos modelos hayan sido probados en GPU ni que todas las operaciones hayan ocurrido exclusivamente allí.

## 9. Audio original y exportación

OpenCV no conserva el audio en los videos generados por estos scripts. En las sesiones se propuso recuperar la primera pista de audio del archivo original con FFmpeg. No está confirmado que este paso se haya ejecutado.

Comprobar disponibilidad:

```powershell
ffmpeg -version
ffprobe -version
```

Si no está disponible, consultar <https://ffmpeg.org/download.html> para instalar una distribución Windows y agregar su carpeta `bin` al PATH. No hace falta instalar el paquete Python `ffmpeg` para ejecutar la CLI.

```powershell
ffmpeg -i output/video_anime_gpu.mp4 -i input/video.mp4 -map 0:v:0 -map "1:a:0?" -c:v copy -c:a aac output/video_anime_audio.mp4
```

- `-map 0:v:0`: selecciona el video estilizado.
- `-map "1:a:0?"`: incorpora la primera pista de audio original si existe.
- `-c:v copy`: no recodifica el video.
- `-c:a aac`: codifica el audio a AAC.

No garantiza conservar todos los metadatos, pistas o tiempos originales. Para fuentes de FPS variable (VFR) habrá que mantener los timestamps reales o convertir a FPS constantes de forma explícita y comprobar la sincronía. El codificador `mp4v` de las primeras pruebas tampoco es la opción final de exportación; H.264 puede evaluarse por compatibilidad.

## 10. Medición de rendimiento y verificación

### 10.1. Monitorizar NVIDIA

En otra terminal, mientras se convierte el video:

```powershell
nvidia-smi -l 1
```

Detener con `Ctrl+C`. Observar `GPU-Util`, `Memory-Usage`, temperatura y consumo. En Windows WDDM puede no aparecer el consumo individual de memoria de todos los procesos. La actividad de GPU es un indicador complementario, no una prueba de que cada nodo ONNX se ejecutó en CUDA.

### 10.2. Benchmark CPU frente a GPU

Se propuso comparar la misma entrada y el mismo modelo, con 3 inferencias de calentamiento y 10 mediciones, tomando la mediana. El benchmark no ha sido reportado como ejecutado. Después del error de cuDNN, debe incluir el mismo registro de DLL que el script GPU.

Guardar como `benchmark.py` (ejemplo de reproducción actualizado con el arreglo de DLL; no ejecutado independientemente):

```python
import os
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import onnxruntime as ort

root = Path(ort.__file__).resolve().parent.parent / "nvidia"
handles = []
if os.name == "nt" and root.exists():
    for package in root.iterdir():
        directory = package / "bin"
        if directory.is_dir():
            handles.append(os.add_dll_directory(str(directory)))
            os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
ort.preload_dlls(directory="")

MODEL = "models/AnimeGANv3_Hayao_36.onnx"
tensor = np.random.default_rng(42).uniform(-1, 1, (1, 512, 512, 3)).astype(np.float32)

def benchmark(provider):
    if provider == "CUDAExecutionProvider":
        providers = [(provider, {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC",
                                "cudnn_conv_use_max_workspace": "0"}), "CPUExecutionProvider"]
    else:
        providers = [provider]
    session = ort.InferenceSession(MODEL, providers=providers)
    if provider not in session.get_providers():
        raise RuntimeError(f"No se pudo activar {provider}")
    session.disable_fallback()
    feed = {session.get_inputs()[0].name: tensor}
    for _ in range(3):
        session.run(None, feed)
    times = []
    for _ in range(10):
        start = perf_counter()
        result = session.run(None, feed)[0]
        times.append(perf_counter() - start)
        if not np.isfinite(result).all():
            raise RuntimeError("Resultado inválido")
    seconds = median(times)
    print(f"{provider}: {seconds:.4f} s | {1 / seconds:.2f} FPS")
    return seconds

cpu = benchmark("CPUExecutionProvider")
gpu = benchmark("CUDAExecutionProvider")
print(f"Aceleración: {cpu / gpu:.2f}x")
```

```powershell
python benchmark.py
```

Este benchmark incluye la llamada de inferencia con entrada y salida en CPU, pero no incluye decodificación, conversión de color, padding ni codificación del video. El video real tiene una resolución de 288 × 512, diferente de la entrada cuadrada de este benchmark; no se deben confundir las dos medidas.

### 10.3. FPS del video frente a FPS de procesamiento

- FPS del video: velocidad con la que se reproduce el resultado (30 FPS en la prueba).
- FPS de procesamiento: cantidad de cuadros que el programa convierte por segundo de trabajo.
- Factor de aceleración: `tiempo_CPU / tiempo_GPU` para la misma carga de trabajo.
- Duración aproximada de la conversión: `fotogramas / FPS_de_procesamiento`.

El registro de error indica 663 fotogramas a 30 FPS, equivalentes a 22.1 segundos de contenido si los metadatos son correctos. La resolución de inferencia/salida de aquella prueba fue 288 × 512. No se dispone del tiempo total de la ejecución exitosa.

## 11. Estado real de los experimentos

| ID | Experimento | Estado |
|---|---|---|
| EXP-01 | Stable Diffusion 1.5 Img2Img | Realizado; calidad estructural insuficiente según el usuario |
| EXP-02 | AnimeGANv3 Hayao y Shinkai, imágenes CPU | Realizado; valoración favorable |
| EXP-03 | AnimeGANv3 Hayao y Shinkai, videos CPU | Realizado; ambos videos generados |
| EXP-04 | Inicialización CUDA | Realizado; proveedores detectados |
| EXP-05 | Primer video CUDA | Error de carga de DLL cuDNN |
| EXP-06 | Video CUDA con registro de DLL | Generación exitosa confirmada |
| EXP-07 | Benchmark controlado CPU/GPU | Pendiente de registrar resultados |
| EXP-08 | Video con audio original integrado | Propuesto; no confirmado |
| EXP-09 | Consistencia temporal, resoluciones superiores y consumo de VRAM | Pendiente |
| EXP-10 | AnimeGANv2, ControlNet y otros modelos | Pendiente |

### Resultados cuantitativos disponibles

| Indicador | Valor |
|---|---|
| Fotogramas reportados | 663 |
| FPS del video | 30 |
| Resolución de salida reportada | 288 × 512 |
| Duración nominal | 22.1 s |
| Tiempo CPU | No registrado |
| Tiempo GPU | No registrado |
| VRAM máxima | No registrada |
| Calidad de imágenes AnimeGAN | Satisfactoria según el usuario |
| Calidad temporal de videos | No evaluada formalmente |

## 12. Siguiente fase: calidad, rendimiento y motor reutilizable

La siguiente etapa no necesita nuevos modelos ni una interfaz gráfica. Primero hay que aprovechar y medir el motor que ya funciona.

1. **Congelar el entorno:** guardar `requirements-gpu.txt` y registrar versiones, modelos y hashes de los archivos ONNX.
2. **Benchmark reproducible:** procesar el mismo video con Hayao y Shinkai en CPU y CUDA, conservando entradas, preprocesamiento, resolución, opciones del modelo y codificador idénticos. Los scripts históricos tienen diferencias en interpolación y cronometraje; unificar esos detalles antes de comparar. Medir la mediana de varias ejecuciones y separar inicialización, inferencia y codificación.
3. **Resolución y calidad:** probar, de forma incremental, lado mayor 512, 768, 1280 y, si la memoria lo permite, 1920. Para un video vertical 9:16, aproximadamente 288×512, 432×768, 720×1280 y 1080×1920 (el padding del modelo puede cambiar temporalmente la resolución interna). Registrar errores de memoria y detenerse cuando una configuración resulte inestable. Comparar contornos, detalle, parpadeo y fidelidad.
4. **Audio y exportación:** validar que el audio original se conserva y que la duración coincide. Probar H.264/AAC como salida final y preparar una estrategia para videos VFR.
5. **Refactorizar:** extraer el registro de DLL, la carga de modelos, el preprocesamiento, la inferencia y el procesamiento de medios en módulos reutilizables. Crear una CLI con selección de modelo, entrada, salida, resolución y dispositivo. Después evaluar una API o interfaz web local.

Registro sugerido de un experimento (sin valores simulados):

| Modelo | Dispositivo | Resolución | Cuadros | Tiempo total (s) | FPS proc. | VRAM máx. (MiB) | Observaciones |
|---|---|---|---|---|---|---|---|
| Hayao | CPU | 288×512 | 663 | Pendiente | Pendiente | N/A | |
| Hayao | CUDA | 288×512 | 663 | Pendiente | Pendiente | Pendiente | |
| Shinkai | CPU | 288×512 | 663 | Pendiente | Pendiente | N/A | |
| Shinkai | CUDA | 288×512 | 663 | Pendiente | Pendiente | Pendiente | |

Para guardar hashes de los modelos:

```powershell
Get-ChildItem .\models\*.onnx | Get-FileHash -Algorithm SHA256
```

La transformación de fotogramas independientes no garantiza consistencia temporal. No se debe afirmar que el video está libre de parpadeo sin revisar escenas con movimientos, cambios de iluminación y objetos pequeños. Tampoco se debe confundir aumentar la resolución de salida con mejorar el detalle aprendido por el modelo.

## 13. Referencias técnicas

Enlaces oficiales utilizados o mencionados a lo largo de las sesiones; esta bitácora no es una nueva auditoría de versiones ni licencias.

- AnimeGANv2: <https://github.com/TachibanaYoshino/AnimeGANv2>
- AnimeGANv3: <https://github.com/TachibanaYoshino/AnimeGANv3>
- AnimeGANv3, pesos ONNX: <https://github.com/TachibanaYoshino/AnimeGANv3/releases/tag/v1.1.0>
- Inferencia ONNX de referencia: <https://github.com/TachibanaYoshino/AnimeGANv3/blob/master/deploy/test_by_onnx.py>
- Video de referencia: <https://github.com/TachibanaYoshino/AnimeGANv3/blob/master/tools/video2anime.py>
- ONNX: <https://onnx.ai/>
- ONNX Runtime, instalación: <https://onnxruntime.ai/docs/install/>
- ONNX Runtime, CUDA EP (compatibilidad CUDA/cuDNN, preload de DLL y opciones): <https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html>
- Python, búsqueda de DLL en Windows: <https://docs.python.org/3/library/os.html#os.add_dll_directory>
- NVIDIA cuDNN: <https://docs.nvidia.com/deeplearning/cudnn/>
- Microsoft Visual C++ Redistributable: <https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist>
- Stable Diffusion 1.5: <https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5>
- Diffusers Img2Img: <https://huggingface.co/docs/diffusers/using-diffusers/img2img>
- Safetensors: <https://huggingface.co/docs/safetensors/>
- PyTorch: <https://pytorch.org/get-started/locally/>
- OpenCV: <https://docs.opencv.org/>
- NumPy: <https://numpy.org/doc/>
- Pillow: <https://pillow.readthedocs.io/>
- FFmpeg: <https://ffmpeg.org/documentation.html>

---

**Conclusión:** ya se ha completado un ciclo funcional de estilización de imágenes y videos mediante modelos AnimeGANv3 en CPU, y se ha logrado generar un video con ONNX Runtime configurado para CUDA después de resolver el error de carga de cuDNN. La prioridad ahora es medir, conservar el audio y consolidar el procesamiento en un motor configurable antes de añadir una interfaz o nuevas tecnologías.
