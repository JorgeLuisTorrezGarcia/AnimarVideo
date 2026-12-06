"""CLI local de CartoonStudio."""
import argparse
from datetime import datetime
from pathlib import Path
import sys
from cartoonstudio.engine import AnimeGAN
from cartoonstudio.media import convert_image, convert_video

ROOT=Path(__file__).resolve().parent
MODELS = {
    "hayao": "AnimeGANv3_Hayao_36.onnx",
    "shinkai": "AnimeGANv3_Shinkai_37.onnx",
    "ghibli": "AnimeGANv3_large_Ghibli_c1_e299.onnx",
}


def main():
    parser=argparse.ArgumentParser(description='Convierte imágenes y videos con AnimeGANv3 ONNX.')
    parser.add_argument('kind', choices=['image','video'])
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--model',choices=MODELS,default='hayao')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--max-size',type=int,default=512,help='Lado mayor máximo en píxeles, sin ampliar.')
    parser.add_argument('--crf',type=int,default=18,help='Calidad H.264: menor valor, mayor calidad.')
    parser.add_argument('--no-audio',action='store_true')
    args=parser.parse_args()
    if not 32<=args.max_size<=4096 or not 0<=args.crf<=51:
        parser.error('max-size debe estar entre 32 y 4096; crf entre 0 y 51.')
    source=args.input.resolve()
    key = datetime.now().timestamp()
    ext='.png' if args.kind=='image' else '.mp4'
    destination=(args.output or ROOT/'output'/f'{source.stem}_{key}_{args.model}_{args.device}_{args.max_size}{ext}').resolve()
    if destination.suffix.lower()!=ext: parser.error(f'La salida debe ser {ext}.')
    if destination==source or destination.exists(): parser.error('La salida ya existe o coincide con la entrada. Elige otra ruta.')
    model=ROOT/'models'/MODELS[args.model]
    for path in (source,model):
        if not path.is_file(): parser.error(f'Archivo no encontrado: {path}')
    destination.parent.mkdir(parents=True,exist_ok=True)
    engine=AnimeGAN(model,args.device)
    if args.kind=='image': convert_image(source,destination,engine,args.max_size)
    else: convert_video(source,destination,engine,args.max_size,not args.no_audio,args.crf)
    print('Guardado:',destination)


if __name__=='__main__':
    try: main()
    except KeyboardInterrupt:
        print('\nCancelado.',file=sys.stderr); sys.exit(130)
    except Exception as e:
        print(f'Error: {e}',file=sys.stderr); sys.exit(1)
