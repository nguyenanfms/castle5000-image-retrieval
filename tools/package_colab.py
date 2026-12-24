"""Create a portable Colab bundle without credentials, logs, or model caches."""
from pathlib import Path
import argparse,json,zipfile
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'output/castle5000_colab_input.zip')
    args=p.parse_args();ids=json.loads((ROOT/'data/ids.json').read_text())
    missing=[name for name in ids if not (args.images_dir/name).is_file()]
    if missing:raise ValueError(f'Missing {len(missing)} images: {missing[:3]}')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.output.with_suffix('.tmp'),'w',compression=zipfile.ZIP_STORED,allowZip64=True) as archive:
        for rel in ['tools/build_region_index.py','backend/__init__.py','backend/app/__init__.py','backend/app/regions.py']:
            path=ROOT/rel
            if path.exists():archive.write(path,rel)
        archive.write(ROOT/'data/ids.json','data/ids.json')
        for i,name in enumerate(ids,1):
            archive.write(args.images_dir/name,'images/'+name)
            if i%500==0:print(f'{i}/{len(ids)} images packed',flush=True)
        seeds={}
        seed_config=None
        seed_config_path=None
        # Prefer the full run if it has a newer checkpoint for the same image.
        for directory in [ROOT/'data/regions-pilot',ROOT/'data/regions']:
            if (directory/'build_config.json').exists():
                config_path=directory/'build_config.json'
                config=json.loads(config_path.read_text(encoding='utf-8'))
                if config.get('detector') != 'IDEA-Research/grounding-dino-tiny':
                    continue
                portable={k:v for k,v in config.items() if k not in ('ids','source')}
                if seed_config is not None and portable != seed_config:
                    raise ValueError('Cannot combine checkpoints with different model/proposal configurations')
                seed_config=portable
                seed_config_path=config_path
                for cp in (directory/'checkpoints').glob('*.npz'):seeds[cp.name]=cp
        if seeds:
            archive.write(seed_config_path,'seed/build_config.json')
            for name,path in seeds.items():archive.write(path,'seed/checkpoints/'+name)
        archive.writestr('bundle.json',json.dumps({'images':len(ids),'checkpoints':len(seeds)}))
    args.output.with_suffix('.tmp').replace(args.output)
    print(f'Ready: {args.output.resolve()} ({args.output.stat().st_size/1e9:.2f} GB), {len(seeds)} checkpoints')

if __name__=='__main__':main()
