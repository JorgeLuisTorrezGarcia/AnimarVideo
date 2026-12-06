# Cambios

## v0.3
- Cola secuencial de varios videos o carpetas, sin recargas del modelo por archivo.
- Segmentos de duración configurable con audio del intervalo correspondiente.
- Manifiesto JSON incremental y resultados parciales conservados.
- Seis pruebas nuevas; 13 pruebas en total, verificadas con motor simulado y FFmpeg.
- Sin cambios en dependencias, inferencia ni comandos previos.
- Pendientes: validación real CUDA, reanudación, unión opcional de segmentos y optimización basada en benchmark.

## v0.2
- Benchmark CPU/CUDA, modelos, resoluciones, CSV y muestreo de VRAM.

## v0.1
- Motor local ONNX + FFmpeg para imágenes y videos con audio.
