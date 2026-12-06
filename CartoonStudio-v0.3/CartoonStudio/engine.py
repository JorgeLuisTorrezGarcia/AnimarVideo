"""AnimeGANv3 Hayao/Shinkai: NHWC RGB float32 [-1, 1]."""
import os
from pathlib import Path
import numpy as np

_DLL_HANDLES = []


def prepare_cuda(ort):
    if os.name == 'nt':
        nvidia = Path(ort.__file__).resolve().parent.parent / 'nvidia'
        dirs = sorted(p for p in nvidia.glob('*/bin') if p.is_dir())
        for directory in dirs:
            _DLL_HANDLES.append(os.add_dll_directory(str(directory)))
        if dirs:
            os.environ['PATH'] = os.pathsep.join([*(str(p) for p in dirs), os.environ.get('PATH', '')])
    ort.preload_dlls(directory='')


def preprocess(rgb):
    h, w = rgb.shape[:2]
    th, tw = max(256, (h+7)//8*8), max(256, (w+7)//8*8)
    padded = np.pad(rgb, ((0, th-h), (0, tw-w), (0, 0)), mode='edge')
    return np.ascontiguousarray((padded.astype(np.float32) / 127.5 - 1)[None])


def postprocess(output, h, w):
    if output.ndim != 4 or output.shape[0] != 1 or output.shape[-1] != 3 or output.shape[1] < h or output.shape[2] < w:
        raise ValueError(f'Salida ONNX incompatible: {output.shape}')
    if not np.isfinite(output).all():
        raise ValueError('El modelo produjo valores inválidos.')
    return np.ascontiguousarray(np.clip((output[0, :h, :w] + 1)*127.5, 0, 255).round().astype(np.uint8))


class AnimeGAN:
    def __init__(self, model, device):
        import onnxruntime as ort
        if device == 'cuda':
            prepare_cuda(ort)
            if 'CUDAExecutionProvider' not in ort.get_available_providers():
                raise RuntimeError('CUDA no disponible. Revisa la instalación GPU.')
            providers = [('CUDAExecutionProvider', {'device_id': 0, 'cudnn_conv_algo_search': 'HEURISTIC', 'cudnn_conv_use_max_workspace': '0'}), 'CPUExecutionProvider']
        else:
            providers = ['CPUExecutionProvider']
        self.session = ort.InferenceSession(str(model), providers=providers)
        if device == 'cuda' and 'CUDAExecutionProvider' not in self.session.get_providers():
            raise RuntimeError('No se pudo inicializar CUDA; no se continuará en CPU.')
        self.session.disable_fallback()
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].type != 'tensor(float)' or len(inputs[0].shape) != 4:
            raise ValueError('Modelo incompatible con el adaptador AnimeGANv3.')
        shape = inputs[0].shape
        if isinstance(shape[-1], int) and shape[-1] != 3:
            raise ValueError('Se requiere una entrada NHWC RGB.')
        self.input_name = inputs[0].name
        print('Proveedores:', self.session.get_providers(), flush=True)

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        output = self.session.run(None, {self.input_name: preprocess(rgb)})[0]
        return postprocess(output, h, w)
