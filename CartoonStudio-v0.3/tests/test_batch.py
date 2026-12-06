import json
from fractions import Fraction
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from cartoonstudio.batch import boundary, collect_videos, run_batch, segment_video
from cartoonstudio.media import probe


class BatchPlanningTests(unittest.TestCase):
    def test_fractional_boundaries(self):
        fps = Fraction(30000, 1001)
        self.assertEqual([boundary(i, 60, fps) for i in range(4)], [0, 1799, 3597, 5395])

    def test_discovery(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a = root / 'a.mp4'; b = root / 'B.MOV'
            for p in (a, b, root / 'photo.png'):
                p.touch()
            self.assertEqual(collect_videos([root, a]), [a, b])


def make_video(path, duration='2.5', audio=True):
    cmd = ['ffmpeg','-v','error','-y','-f','lavfi','-i',f'testsrc2=size=96x64:rate=12:duration={duration}']
    if audio:
        # Distintas frecuencias en cada segundo: permite verificar el corte de audio.
        cmd += ['-f','lavfi','-i',f'aevalsrc=sin(2*PI*(440+220*floor(t))*t):s=44100:d={duration}','-c:a','aac']
    cmd += ['-c:v','libx264','-pix_fmt','yuv420p',str(path)]
    subprocess.run(cmd,check=True)


def frame_count(path):
    return int(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(path)],text=True).strip())


def dominant_frequency(path):
    raw = subprocess.check_output(['ffmpeg','-v','error','-i',str(path),'-vn','-ac','1','-ar','8000','-f','f32le','pipe:1'])
    samples = np.frombuffer(raw,dtype='<f4')[800:2400]
    return np.argmax(np.abs(np.fft.rfft(samples))) * 8000 / len(samples)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg no instalado')
class BatchIntegrationTests(unittest.TestCase):
    def test_segments_frames_and_audio_offsets(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/'in.mp4'
            make_video(source)
            records=segment_video(source,root/'out',lambda x:x,96,1)
            self.assertEqual([r['frames'] for r in records],[12,12,6])
            self.assertEqual([r['start_frame'] for r in records],[0,12,24])
            self.assertEqual([r['end_frame_exclusive'] for r in records],[12,24,30])
            for r, frequency in zip(records,[440,660,880]):
                path=Path(r['path'])
                self.assertTrue(probe(path)[-1])
                self.assertEqual(frame_count(path),r['frames'])
                self.assertAlmostEqual(dominant_frequency(path),frequency,delta=10)

    def test_exact_boundary_no_empty_output(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/'in.mp4'
            make_video(source,'2',False)
            records=segment_video(source,root/'out',lambda x:x,96,1)
            self.assertEqual(len(records),2)
            self.assertFalse(probe(Path(records[0]['path']))[-1])

    def test_batch_continue_after_failed_input(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); a=root/'a.mp4'; b=root/'b.mp4'; bad=root/'bad.mp4'
            make_video(a,'1'); make_video(b,'1',False); bad.write_bytes(b'bad')
            out, report=run_batch([a,bad,b],root/'out',lambda x:x,model='test',device='cpu',max_size=96)
            self.assertEqual([j['status'] for j in report['jobs']],['completed','failed','completed'])
            self.assertEqual(json.loads((out/'manifest.json').read_text()),report)
            self.assertTrue(probe(Path(report['jobs'][0]['output']))[-1])

    def test_partial_segment_survives_inference_error(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/'in.mp4'; make_video(source,'2')
            calls=0
            def engine(x):
                nonlocal calls
                calls+=1
                if calls==14: raise RuntimeError('fallo simulado')
                return x
            out, report=run_batch([source],root/'out',engine,model='test',device='cpu',max_size=96,segment_seconds=1)
            job=report['jobs'][0]
            self.assertEqual(job['status'],'failed')
            self.assertEqual(len(job['segments']),1)
            self.assertEqual(frame_count(Path(job['segments'][0]['path'])),12)
            self.assertEqual(len(list(out.rglob('segmento_*.mp4'))),1)


if __name__=='__main__':
    unittest.main()
