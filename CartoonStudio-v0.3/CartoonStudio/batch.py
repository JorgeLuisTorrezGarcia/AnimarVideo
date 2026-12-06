"""Cola secuencial y cortes sobre la línea temporal CFR del conversor."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import numpy as np

from .media import tools, probe, size_for, decode_command, read_frame, stop, convert_video

VIDEO_EXTENSIONS = {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v', '.ts', '.mts', '.m2ts', '.mpg', '.mpeg'}


def collect_videos(inputs):
    result = []
    seen = set()
    for item in inputs:
        path = Path(item).resolve()
        if path.is_dir():
            candidates = sorted((p for p in path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS), key=lambda p: p.name.casefold())
        elif path.is_file():
            candidates = [path]
        else:
            raise FileNotFoundError(path)
        for candidate in candidates:
            candidate = candidate.resolve()
            if candidate not in seen:
                seen.add(candidate)
                result.append(candidate)
    if not result:
        raise ValueError('No se encontraron videos.')
    return result


def boundary(number, seconds, fps):
    """Primer índice de fotograma en o después de number * seconds."""
    value = number * seconds * fps
    return -(-value.numerator // value.denominator)


def timestamp(value):
    return f'{float(value):.9f}'


def segment_video(source, directory, engine, max_size, seconds, keep_audio=True, crf=18, on_segment=None):
    """Decodifica una vez; rota el codificador en límites de fotogramas.

    Los segmentos terminados se publican de forma independiente. No se
    escriben fotogramas intermedios en disco ni se reinicia el modelo.
    """
    tools()
    source, directory = Path(source), Path(directory)
    seconds = Fraction(seconds)
    if seconds <= 0:
        raise ValueError('Duración de segmento inválida.')
    ow, oh, fps, index, has_audio = probe(source)
    if seconds * fps < 1:
        raise ValueError('Cada segmento debe durar al menos un fotograma.')
    w, h = size_for(ow, oh, max_size, even=True)
    directory.mkdir(parents=True, exist_ok=True)
    count = 0
    segments = []
    decoder = encoder = None
    with tempfile.TemporaryDirectory(prefix='.work-', dir=directory) as temp:
        root = Path(temp)
        with (root / 'decode.log').open('w+b') as dl, (root / 'encode.log').open('w+b') as el:
            try:
                decoder = subprocess.Popen(decode_command(source, index, w, h, fps), stdout=subprocess.PIPE, stderr=dl)
                eof = False
                while not eof:
                    number = len(segments) + 1
                    first = count
                    end = boundary(number, seconds, fps)
                    silent = root / 'silent.mp4'
                    final = root / 'final.mp4'
                    destination = directory / f'segmento_{number:03d}.mp4'
                    if destination.exists():
                        raise FileExistsError(destination)
                    started = perf_counter()
                    while count < end:
                        raw = read_frame(decoder.stdout, w*h*3)
                        if raw is None:
                            eof = True
                            break
                        rgb = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
                        result = engine(rgb)
                        if result.shape != (h, w, 3) or result.dtype != np.uint8:
                            raise ValueError('Fotograma de salida incompatible.')
                        if encoder is None:
                            el.seek(0); el.truncate()
                            encode = ['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{w}x{h}','-framerate',str(fps),'-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf',str(crf),'-pix_fmt','yuv420p','-movflags','+faststart',str(silent)]
                            encoder = subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=el)
                        encoder.stdin.write(result.tobytes())
                        count += 1
                        if count % 30 == 0:
                            print(f'\rSegmento {number:03d}: {count-first}/{end-first} fotogramas', end='', flush=True)
                    if eof and decoder.wait() != 0:
                        raise RuntimeError('Falló la decodificación.')
                    if encoder is None:
                        break  # EOF justo en un límite: no crear un segmento vacío.
                    encoder.stdin.close()
                    if encoder.wait() != 0:
                        raise RuntimeError('Falló la codificación H.264.')
                    stop(encoder); encoder = None
                    duration = Fraction(count-first, 1) / fps
                    start_time = Fraction(first, 1) / fps
                    if keep_audio and has_audio:
                        # Se corta la pista original en el mismo intervalo CFR.
                        # Audio AAC recodificado; video H.264 sin recodificar.
                        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y','-i',str(silent),'-ss',timestamp(start_time),'-i',str(source),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','192k','-t',timestamp(duration),'-movflags','+faststart',str(final)],check=True)
                        silent.unlink()
                    else:
                        silent.rename(final)
                    final.replace(destination)
                    record = {'segment':number, 'path':str(destination), 'start_frame':first, 'end_frame_exclusive':count, 'frames':count-first, 'start_seconds':float(start_time), 'end_seconds':float(Fraction(count,1)/fps), 'duration_seconds':float(duration), 'processing_seconds':round(perf_counter()-started, 4)}
                    segments.append(record)
                    print(f'\nGuardado: {destination.name} ({float(duration):.3f} s)',flush=True)
                    if on_segment:
                        on_segment(record)
                if count == 0:
                    raise RuntimeError('Video sin fotogramas.')
            except Exception as exc:
                stop(decoder); stop(encoder)
                dl.seek(0); el.seek(0)
                details = (dl.read()+el.read()).decode(errors='replace').strip()
                if details:
                    raise RuntimeError(f'{exc}\nFFmpeg: {details}') from exc
                raise
            finally:
                stop(decoder); stop(encoder)
    return segments


def run_batch(sources, output_dir, engine, *, model, device, max_size=512, segment_seconds=None, keep_audio=True, crf=18):
    """Un directorio nuevo por lote; errores por archivo sin borrar resultados."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix='lote_', dir=output_dir))
    report = {'model':model, 'device':device, 'max_size':max_size, 'segment_seconds':segment_seconds, 'keep_audio':keep_audio, 'crf':crf, 'jobs':[{'source':str(p), 'status':'pending', 'segments':[]} for p in sources]}
    manifest = root / 'manifest.json'
    def save():
        temp = root / 'manifest.tmp'
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        temp.replace(manifest)
    save()
    print('Lote:', root, flush=True)
    for i, job in enumerate(report['jobs'], 1):
        source = Path(job['source'])
        job_dir = root / f'{i:03d}_{source.stem}'
        job_dir.mkdir()
        job['status'] = 'running'
        start = perf_counter()
        save()
        print(f'\n[{i}/{len(sources)}] {source.name}',flush=True)
        try:
            if segment_seconds is None:
                dest = job_dir / 'video.mp4'
                convert_video(source, dest, engine, max_size, keep_audio, crf)
                job['output'] = str(dest)
            else:
                def completed(record):
                    job['segments'].append(record)
                    save()
                segment_video(source, job_dir, engine, max_size, segment_seconds, keep_audio, crf, completed)
            job['status'] = 'completed'
        except KeyboardInterrupt:
            job['status'] = 'interrupted'
            raise
        except Exception as exc:
            job['status'] = 'failed'
            job['error'] = str(exc)
            print(f'Error: {exc}',flush=True)
        finally:
            job['processing_seconds'] = round(perf_counter()-start, 4)
            save()
    return root, report
