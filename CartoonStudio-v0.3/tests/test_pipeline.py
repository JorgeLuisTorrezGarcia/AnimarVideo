import unittest
import numpy as np
from cartoonstudio.engine import preprocess,postprocess
from cartoonstudio.media import size_for,read_frame
from io import BytesIO

class Tests(unittest.TestCase):
    def test_roundtrip(self):
        rgb=np.random.default_rng(42).integers(0,256,(703,501,3),dtype=np.uint8)
        t=preprocess(rgb)
        self.assertEqual(t.shape,(1,704,504,3))
        self.assertTrue(np.array_equal(postprocess(t,703,501),rgb))
    def test_size(self):
        self.assertEqual(size_for(1080,1920,512,True),(288,512))
    def test_read(self):
        stream=BytesIO(b'abcdef')
        self.assertEqual(read_frame(stream,3),b'abc')
        self.assertEqual(read_frame(stream,3),b'def')
        self.assertIsNone(read_frame(stream,3))
        with self.assertRaises(RuntimeError): read_frame(BytesIO(b'a'),3)
    def test_invalid(self):
        with self.assertRaises(ValueError): postprocess(np.full((1,8,8,3),np.nan),8,8)

if __name__=='__main__': unittest.main()
