"""Ejecutar matriz de rendimiento local; no genera ni modifica videos."""
import argparse
from datetime import datetime
from pathlib import Path
import sys
from main import MODELS, ROOT
from cartoonstudio.benchmark import run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--models', nargs='+', choices=MODELS, default=['hayao','shinkai'])
    p.add_argument('--devices', nargs='+', choices=['cpu','cuda'], default=['cpu','cuda'])
    p.add_argument('--sizes', nargs='+', type=int, default=[512])
    p.add_argument('--frames', type=int, default=30, help='Primeros N fotogramas del video por tamaño.')
    p.add_argument('--warmup', type=int, default=3, help='Inferencias no contabilizadas (incluye primera).')
    p.add_argument('--report', type=Path)
    p.add_argument('--no-vram', action='store_true')
    a=p.parse_args()
    if not 1<=a.frames<=300 or not 1<=a.warmup<=100 or any(not 32<=s<=4096 for s in a.sizes):
        p.error('frames: 1–300; warmup: 1–100; sizes: 32–4096.')
    if not a.input.is_file(): p.error('Video no encontrado.')
    models={n:ROOT/'models'/MODELS[n] for n in a.models}
    for model in models.values():
        if not model.is_file(): p.error(f'Modelo no encontrado: {model}')
    report=(a.report or ROOT/'benchmarks'/f"benchmark_{datetime.now():%Y%m%d_%H%M%S_%f}.csv").resolve()
    if report.suffix.lower()!='.csv' or report.exists(): p.error('Elige una nueva ruta CSV.')
    print('Informe:',report,flush=True)
    failures=run(a.input.resolve(), models, list(dict.fromkeys(a.devices)), list(dict.fromkeys(a.sizes)),
        a.frames,a.warmup,report,not a.no_vram)
    print('Informe guardado:',report)
    if failures:
        print(f'{failures} casos fallaron; consulta la columna error.',file=sys.stderr)
        sys.exit(1)

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt:
        print('\nCancelado. Se conservan filas CSV completadas.',file=sys.stderr); sys.exit(130)
    except Exception as e:
        print(f'Error: {e}',file=sys.stderr); sys.exit(1)
