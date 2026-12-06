import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from cartoonstudio.media import convert_video,probe

@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg no instalado')
class FFmpegTests(unittest.TestCase):
    def test_with_and_without_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for audio in (True,False):
                with self.subTest(audio=audio):
                    source=root/f'in_{audio}.mp4'; dest=root/f'out_{audio}.mp4'
                    cmd=['ffmpeg','-v','error','-y','-f','lavfi','-i','testsrc2=size=96x64:rate=12:duration=1']
                    if audio: cmd+=['-f','lavfi','-i','sine=frequency=440:duration=1','-c:a','aac']
                    cmd+=['-c:v','libx264','-pix_fmt','yuv420p',str(source)]
                    subprocess.run(cmd,check=True)
                    convert_video(source,dest,lambda x:x,96)
                    w,h,fps,index,has_audio=probe(dest)
                    self.assertEqual((w,h,fps,has_audio),(96,64,12,audio))
