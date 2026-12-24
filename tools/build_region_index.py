"""Legacy offline Grounding DINO -> CLIP crop index (not RegionCLIP).

YOLO detectors, custom vocabularies and static object priors have been retired.
"""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'))
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse, json, time, sys, hashlib

import psutil
import numpy as np
import torch
import faiss
import open_clip
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
sys.path.insert(0,str(ROOT))
from backend.app.regions import propose_regions, crop_region

PROMPT='person. refrigerator. sink. faucet. table. stove. cup. bowl. plate. bottle. pot. pan.'
DETECTOR='IDEA-Research/grounding-dino-tiny'
def atomic_json(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images-dir',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,default=ROOT/'data/regions')
    p.add_argument('--global-dir',type=Path,default=ROOT/'data')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--seed-checkpoints',type=Path)
    p.add_argument('--retry-errors',action='store_true')
    args=p.parse_args(); torch.set_num_threads(args.threads);faiss.omp_set_num_threads(1)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is unavailable. Select a GPU runtime in Colab.')
    ids=json.loads((args.global_dir/'ids.json').read_text())
    if args.limit:
        groups={}
        for name in ids: groups.setdefault(name.split('_')[0],[]).append(name)
        selected=[]
        # Round-robin over prefix groups, spread across each group's frame range.
        queues=[list(np.array(names)[np.linspace(0,len(names)-1,min(len(names),args.limit),dtype=int)]) for names in groups.values()]
        while len(selected)<min(args.limit,len(ids)):
            for queue in queues:
                if queue and len(selected)<args.limit: selected.append(str(queue.pop(0)))
        ids=sorted(selected)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    checkpoints=args.out_dir/'checkpoints';checkpoints.mkdir(exist_ok=True)
    config={'detector':DETECTOR,'prompt':PROMPT,'threshold':.3,'text_threshold':.25,'model':'ViT-B-32','pretrained':'laion2b_s34b_b79k','preprocess':'square-pad-clip-mean-v1','proposal_version':1,'ids':ids,'source':str(args.images_dir.resolve())}
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    config_path=args.out_dir/'build_config.json'
    def portable_config(value):
        return {k:v for k,v in value.items() if k != 'source'}
    if config_path.exists() and portable_config(json.loads(config_path.read_text())) != portable_config(config):
        raise RuntimeError('Different build configuration; use a separate output folder')
    atomic_json(config_path,config)
    if args.seed_checkpoints:
        import shutil
        previous=json.loads((args.seed_checkpoints.parent/'build_config.json').read_text())
        if {k:v for k,v in previous.items() if k not in ('ids','source')} != {k:v for k,v in config.items() if k not in ('ids','source')}:
            raise RuntimeError('Seed checkpoints use different models or preprocessing')
        for name in ids:
            src=args.seed_checkpoints/(name+'.npz');dst=checkpoints/(name+'.npz')
            if src.exists() and not dst.exists(): shutil.copy2(src,dst)
    print(f'Loading Grounding DINO Tiny and CLIP on {device}...',flush=True)
    processor=AutoProcessor.from_pretrained(DETECTOR)
    detector=AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR, disable_custom_kernels=True).to(device).eval()
    clip,_,preprocess=open_clip.create_model_and_transforms(config['model'],pretrained=config['pretrained'],device=device);clip.eval()
    start=time.perf_counter();records=[];arrays=[];errors=[];timings=[];peak_rss=0
    for number,name in enumerate(ids,1):
        cache=checkpoints/(name+'.npz'); began=time.perf_counter()
        if cache.exists() and args.retry_errors:
            with np.load(cache,allow_pickle=False) as saved:
                retry = bool(json.loads(str(saved['info'])).get('error'))
            if retry: cache.unlink()
        if cache.exists():
            with np.load(cache,allow_pickle=False) as saved:
                info=json.loads(str(saved['info'])); features=saved['vectors']
        else:
            info={'id':name,'regions':[],'error':None}
            features=np.empty((0,512),dtype='float32')
            try:
                with Image.open(args.images_dir/name) as source: image=source.convert('RGB')
                inputs=processor(images=image,text=config['prompt'],return_tensors='pt').to(device)
                with torch.inference_mode(): outputs=detector(**inputs)
                found=processor.post_process_grounded_object_detection(outputs,inputs.input_ids,threshold=.3,text_threshold=.25,target_sizes=[(image.height,image.width)])[0]
                detections=[{'box':[float(b[0])/image.width,float(b[1])/image.height,float(b[2])/image.width,float(b[3])/image.height],'label':str(label),'score':float(score)} for b,label,score in zip(found['boxes'],found['text_labels'],found['scores'])]
                info['regions']=propose_regions(detections)
                if info['regions']:
                    batch=torch.stack([preprocess(crop_region(image,r['box'])) for r in info['regions']]).to(device)
                    with torch.inference_mode():
                        features=clip.encode_image(batch);features=features/features.norm(dim=-1,keepdim=True)
                    features=features.cpu().numpy().astype('float32')
                if number<=12:
                    preview=image.copy();draw=ImageDraw.Draw(preview)
                    for r in info['regions']: draw.rectangle([r['box'][0]*image.width,r['box'][1]*image.height,r['box'][2]*image.width,r['box'][3]*image.height],outline='red',width=3)
                    preview.thumbnail((960,540));preview.save(args.out_dir/(name+'.preview.jpg'))
            except Exception as exc:
                info['error']=f'{type(exc).__name__}: {exc}';info['regions']=[];features=np.empty((0,512),dtype='float32')
            if device == 'cuda': torch.cuda.synchronize()
            info['elapsed_s']=time.perf_counter()-began
            with cache.with_suffix('.tmp').open('wb') as stream: np.savez_compressed(stream,info=json.dumps(info),vectors=features)
            cache.with_suffix('.tmp').replace(cache)
        if info['error']: errors.append({'id':name,'error':info['error']})
        timings.append(info['elapsed_s'])
        peak_rss=max(peak_rss,psutil.Process().memory_info().rss)
        records.extend([{**r,'id':name} for r in info['regions']]);arrays.append(features)
        atomic_json(args.out_dir/'progress.json',{'processed':number,'total':len(ids),'regions':len(records),'errors':errors,'elapsed_s':time.perf_counter()-start})
        print(f'{number}/{len(ids)} images | {len(records)} regions | {len(errors)} errors | {info["elapsed_s"]:.2f}s/image',flush=True)
    matrix=np.concatenate(arrays) if arrays else np.empty((0,512),dtype='float32')
    index=faiss.IndexFlatIP(512);index.add(matrix)
    faiss.write_index(index,str(args.out_dir/'index.faiss.tmp'));(args.out_dir/'index.faiss.tmp').replace(args.out_dir/'index.faiss')
    atomic_json(args.out_dir/'regions.json',records)
    atomic_json(args.out_dir/'manifest.json',{**config,'version':signature,'complete':True,'device':device,'gpu_name':torch.cuda.get_device_name(0) if device=='cuda' else None,'num_images':len(ids),'num_regions':len(records),'errors':errors,'peak_rss_bytes':peak_rss,'mean_image_s':float(np.mean(timings)),'estimated_5000_s':float(np.mean(timings)*5000),'elapsed_s':time.perf_counter()-start})
    print('Index complete',flush=True)

if __name__=='__main__': main()
