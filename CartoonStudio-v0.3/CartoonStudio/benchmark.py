"""Benchmark de inferencia sobre fotogramas reales, sin medir codificación."""
import csv
import gc
import hashlib
import platform
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from .engine import AnimeGAN
from .media import decode_command, probe, read_frame, size_for, stop, tools

FIELDS = ['source', 'model', 'model_sha256', 'device', 'providers', 'ort_version',
          'python_version', 'max_size', 'width', 'height', 'source_fps', 'warmup',
          'frames', 'load_s', 'first_frame_ms', 'mean_ms', 'median_ms', 'p95_ms',
          'inference_fps', 'inference_total_s', 'vram_baseline_mib',
          'vram_peak_sampled_mib', 'vram_samples', 'status', 'error']


def model_hash(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sample_frames(source, meta, max_size, limit):
    w, h, fps, index, _ = meta
    w, h = size_for(w, h, max_size, even=True)
    frames = []
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(decode_command(source, index, w, h, fps, limit),
                                   stdout=subprocess.PIPE, stderr=log)
        try:
            while True:
                raw = read_frame(process.stdout, w*h*3)
                if raw is None:
                    break
                frames.append(np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3))
            if process.wait() != 0:
                log.seek(0)
                raise RuntimeError('FFmpeg: ' + log.read().decode(errors='replace'))
        finally:
            stop(process)
    if not frames:
        raise RuntimeError('No se encontraron fotogramas.')
    return frames


def read_vram():
    """Memoria total usada en GPU 0 (no solo este proceso)."""
    if not shutil.which('nvidia-smi'):
        return None
    try:
        result = subprocess.run(['nvidia-smi', '-i', '0', '--query-gpu=memory.used',
                                 '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, check=True, timeout=3)
        return int(result.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class VramSampler:
    def __init__(self, enabled):
        self.enabled = enabled
        self.baseline = None
        self.samples = []
        self.event = threading.Event()
        self.thread = None

    def __enter__(self):
        if self.enabled:
            self.baseline = read_vram()
            if self.baseline is not None:
                self.thread = threading.Thread(target=self.poll, daemon=True)
                self.thread.start()
        return self

    def poll(self):
        while not self.event.is_set():
            value = read_vram()
            if value is not None:
                self.samples.append(value)
            self.event.wait(0.5)

    def __exit__(self, *args):
        self.event.set()
        if self.thread:
            self.thread.join()

    def values(self):
        return dict(vram_baseline_mib=self.baseline,
                    vram_peak_sampled_mib=max(self.samples, default=None),
                    vram_samples=len(self.samples))


def measure(frames, engine, warmup):
    start = perf_counter()
    engine(frames[0])
    first = perf_counter() - start
    for i in range(warmup-1):
        engine(frames[(i+1) % len(frames)])
    durations = []
    for frame in frames:
        start = perf_counter()
        engine(frame)
        durations.append(perf_counter()-start)
    total = sum(durations)
    return dict(first_frame_ms=first*1000, frames=len(frames),
                mean_ms=mean(durations)*1000, median_ms=median(durations)*1000,
                p95_ms=float(np.percentile(durations,95))*1000,
                inference_fps=len(frames)/total, inference_total_s=total)


def run(source, models, devices, sizes, frames, warmup, report, monitor_vram=True):
    import onnxruntime as ort
    tools()
    meta = probe(source)
    for size in sizes:
        w, h = size_for(meta[0], meta[1], size, even=True)
        if w*h*3*frames > 512*1024**2:
            raise ValueError(f"Muestra superior a 512 MiB ({w}x{h}); reduce --frames.")
    report.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with report.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader(); stream.flush()
        for size in sizes:
            w,h = size_for(meta[0],meta[1],size,even=True)
            samples = sample_frames(source, meta, size, frames)
            for name,path in models.items():
                for device in devices:
                    row = dict(source=str(source), model=name, model_sha256=model_hash(path),
                               device=device, ort_version=ort.__version__,
                               python_version=platform.python_version(), max_size=size,
                               width=w, height=h, source_fps=str(meta[2]), warmup=warmup,
                               status='error')
                    engine = None
                    print(f'\n{name} | {device} | {w}x{h} | {len(samples)} frames', flush=True)
                    with VramSampler(monitor_vram and device == 'cuda') as sampler:
                        try:
                            start=perf_counter()
                            engine=AnimeGAN(path, device)
                            row['load_s']=perf_counter()-start
                            row['providers']=';'.join(engine.session.get_providers())
                            row.update(measure(samples, engine, warmup))
                            row['status']='ok'
                            print(f"{row['inference_fps']:.2f} FPS | mediana {row['median_ms']:.2f} ms", flush=True)
                        except Exception as exc:
                            failures += 1
                            row['error']=str(exc)
                            print(f'Error en este caso: {exc}', flush=True)
                        finally:
                            del engine
                            gc.collect()
                    row.update(sampler.values())
                    writer.writerow(row); stream.flush()
            del samples
    return failures
