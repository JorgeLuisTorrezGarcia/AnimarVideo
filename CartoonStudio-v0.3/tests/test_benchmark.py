import csv
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys
from types import SimpleNamespace

import numpy as np
from cartoonstudio.benchmark import measure, sample_frames, run
from cartoonstudio.media import probe

class FakeEngine:
    def __init__(self, path, device):
        if device == 'cuda': raise RuntimeError('GPU de prueba no disponible')
        self.session=SimpleNamespace(get_providers=lambda: ['CPUExecutionProvider'])
    def __call__(self, x): return x.copy()

class BenchmarkTests(unittest.TestCase):
    def test_measure(self):
        frames=[np.zeros((32,32,3),dtype=np.uint8)]*4
        calls=[]
        result=measure(frames, lambda x: calls.append(x), 3)
        self.assertEqual(len(calls),7)
        self.assertEqual(result['frames'],4)
        self.assertGreater(result['inference_fps'],0)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg no instalado')
    def test_matrix_and_error(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/'sample.mp4'; model=root/'fake.onnx'; report=root/'report.csv'
            model.write_bytes(b'fake')
            subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=96x64:rate=12:duration=1','-c:v','libx264','-pix_fmt','yuv420p',str(source)],check=True)
            samples=sample_frames(source,probe(source),96,4)
            self.assertEqual(len(samples),4)
            self.assertEqual(samples[0].shape,(64,96,3))
            with patch('cartoonstudio.benchmark.AnimeGAN',FakeEngine),patch.dict(sys.modules,{'onnxruntime':SimpleNamespace(__version__='test')}):
                run(source,{'test':model},['cpu','cuda'],[96],4,2,report,False)
            with report.open(encoding='utf-8-sig',newline='') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual([r['status'] for r in rows],['ok','error'])
            self.assertEqual(rows[0]['frames'],'4')
            self.assertIn('GPU de prueba',rows[1]['error'])
