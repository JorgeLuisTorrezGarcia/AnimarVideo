"""CartoonStudio v0.3: procesamiento secuencial de videos y segmentos."""
import argparse
from pathlib import Path
import sys
from main import ROOT, MODELS
from CartoonStudio.engine import AnimeGAN
from CartoonStudio.batch import collect_videos, run_batch
from CartoonStudio.media import tools

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs='+', required=True, type=Path, help='Uno o varios videos o carpetas (no recursivas).')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'output'/'batches')
    parser.add_argument('--model', choices=MODELS, default='hayao')
    parser.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    parser.add_argument('--max-size', type=int, default=512)
    parser.add_argument('--segment-seconds', type=int, help='Duración de cada corte, en segundos enteros. Omitir para videos completos.')
    parser.add_argument('--crf', type=int, default=18)
    parser.add_argument('--no-audio', action='store_true')
    args = parser.parse_args()
    if not 32 <= args.max_size <= 4096 or not 0 <= args.crf <= 51:
        parser.error('max-size: 32 a 4096; crf: 0 a 51.')
    if args.segment_seconds is not None and args.segment_seconds <= 0:
        parser.error('segment-seconds debe ser un entero positivo.')
    sources = collect_videos(args.input)
    tools()
    path = ROOT/'models'/MODELS[args.model]
    if not path.is_file():
        raise FileNotFoundError(path)
    engine = AnimeGAN(path,args.device)
    root, report = run_batch(sources,args.output_dir,engine,model=args.model,device=args.device,max_size=args.max_size,segment_seconds=args.segment_seconds,keep_audio=not args.no_audio,crf=args.crf)
    successes = sum(j['status']=='completed' for j in report['jobs'])
    print(f'\nCompletados: {successes}/{len(sources)} | Informe: {root / "manifest.json"}')
    return 0 if successes == len(sources) else 1


if __name__=='__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nLote cancelado. Los segmentos terminados se conservan.',file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f'Error: {exc}',file=sys.stderr)
        sys.exit(1)
