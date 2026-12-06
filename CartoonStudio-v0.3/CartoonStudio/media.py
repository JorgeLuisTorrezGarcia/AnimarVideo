"""Lectura y codificación FFmpeg, sin almacenar fotogramas en disco."""
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import perf_counter
import numpy as np
from PIL import Image, ImageOps


def size_for(w, h, max_size, even=False):
    scale = min(1, max_size/max(w,h))
    unit = 2 if even else 1
    return tuple(max(unit, int(d*scale)//unit*unit) for d in (w,h))


def convert_image(source, destination, engine, max_size):
    with Image.open(source) as raw:
        image = ImageOps.exif_transpose(raw).convert('RGB')
    image = image.resize(size_for(*image.size,max_size), Image.Resampling.LANCZOS)
    start = perf_counter()
    result = engine(np.asarray(image))
    Image.fromarray(result).save(destination, format='PNG')
    print(f'Imagen: {image.width}x{image.height} | {perf_counter()-start:.3f} s')


def tools():
    for name in ('ffmpeg', 'ffprobe'):
        if not shutil.which(name):
            raise RuntimeError(f'{name} no encontrado en PATH.')


def probe(source):
    p = subprocess.run(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(source)], capture_output=True, text=True, check=True)
    data = json.loads(p.stdout)
    v = next((s for s in data['streams'] if s['codec_type']=='video' and not s.get('disposition',{}).get('attached_pic')), None)
    if v is None:
        raise ValueError('No se encontró una pista de video.')
    fps = next((Fraction(v[k]) for k in ('avg_frame_rate','r_frame_rate') if v.get(k) not in (None,'0/0','0','N/A')), None)
    if fps is None or fps <= 0:
        raise ValueError('FPS inválidos.')
    w,h = v['width'],v['height']
    rotation = next((float(x['rotation']) for x in v.get('side_data_list',[]) if 'rotation' in x), float(v.get('tags',{}).get('rotate',0)))
    if abs(rotation)%180 == 90:
        w,h = h,w
    elif rotation%180 != 0:
        raise ValueError('Rotación no ortogonal no soportada.')
    return w,h,fps,v['index'],any(s['codec_type']=='audio' for s in data['streams'])


def read_frame(stream, n):
    chunks = bytearray()
    while len(chunks)<n:
        part=stream.read(n-len(chunks))
        if not part:
            if chunks:
                raise RuntimeError('FFmpeg entregó un fotograma incompleto.')
            return None
        chunks.extend(part)
    return chunks


def stop(process):
    if process is not None:
        if process.poll() is None:
            process.terminate()
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
        for stream in (process.stdin,process.stdout):
            if stream is not None and not stream.closed: stream.close()


def decode_command(source, index, w, h, fps, limit=None):
    command = ['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-i',str(source),'-map',f'0:{index}','-an','-sn','-dn','-vf',f'fps={fps}:start_time=0,scale={w}:{h}:flags=lanczos,setsar=1','-pix_fmt','rgb24']
    if limit is not None:
        command += ['-frames:v',str(limit)]
    return command + ['-f','rawvideo','pipe:1']


def convert_video(source, destination, engine, max_size, keep_audio=True, crf=18):
    tools()
    w,h,fps,index,has_audio=probe(source)
    w,h=size_for(w,h,max_size,even=True)
    rate=str(fps)
    print(f'Video: {w}x{h} | {rate} FPS (CFR)', flush=True)
    with tempfile.TemporaryDirectory(prefix='cartoon-',dir=destination.parent) as temp:
        root=Path(temp); silent=root/'silent.mp4'; final=root/'final.mp4'
        # fps filter uses source timestamps; start_time=0 aligns video to input timeline.
        decode=decode_command(source, index, w, h, fps)
        encode=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{w}x{h}','-framerate',rate,'-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf',str(crf),'-pix_fmt','yuv420p','-movflags','+faststart',str(silent)]
        decoder=encoder=None; count=0; start=perf_counter()
        with (root/'decode.log').open('w+b') as dl, (root/'encode.log').open('w+b') as el:
            try:
                decoder=subprocess.Popen(decode,stdout=subprocess.PIPE,stderr=dl)
                while True:
                    raw=read_frame(decoder.stdout,w*h*3)
                    if raw is None: break
                    rgb=np.frombuffer(raw,dtype=np.uint8).reshape(h,w,3)
                    result=engine(rgb)
                    if encoder is None: encoder=subprocess.Popen(encode,stdin=subprocess.PIPE,stderr=el)
                    encoder.stdin.write(result.tobytes())
                    count+=1
                    if count%30==0:
                        print(f'\r{count} fotogramas | {count/max(perf_counter()-start,.001):.2f} FPS',end='',flush=True)
                if decoder.wait()!=0: raise RuntimeError('Falló la decodificación.')
                if encoder is None: raise RuntimeError('Video sin fotogramas.')
                encoder.stdin.close()
                if encoder.wait()!=0: raise RuntimeError('Falló la codificación H.264.')
            except Exception as e:
                stop(decoder); stop(encoder)
                dl.seek(0); el.seek(0)
                details=(dl.read()+el.read()).decode(errors='replace').strip()
                if details: raise RuntimeError(f'{e}\nFFmpeg: {details}') from e
                raise
            finally:
                stop(decoder); stop(encoder)
        if keep_audio and has_audio:
            duration=f'{float(count/fps):.9f}'
            subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y','-i',str(silent),'-i',str(source),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','192k','-t',duration,'-movflags','+faststart',str(final)],check=True)
        else:
            silent.rename(final)
        final.replace(destination)
    elapsed=perf_counter()-start
    print(f'\n{count} fotogramas | {elapsed:.2f} s | {count/elapsed:.2f} FPS globales')
