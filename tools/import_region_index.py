"""Validate a Colab result then install it, keeping the old directory as a backup."""
from pathlib import Path
import argparse,json,zipfile,uuid,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.app.regions import RegionIndex

FILES={'index.faiss','regions.json','manifest.json'}

def install(archive_path, data_dir):
    data_dir=data_dir.resolve();data_dir.mkdir(parents=True,exist_ok=True)
    stage=data_dir/('regions-import-'+uuid.uuid4().hex)
    stage.mkdir()
    with zipfile.ZipFile(archive_path) as archive:
        names=archive.namelist()
        if set(names)!=FILES or len(names)!=3:raise ValueError('Expected exactly index.faiss, regions.json and manifest.json')
        for name in FILES:
            with archive.open(name) as source,(stage/name).open('wb') as target:
                import shutil
                shutil.copyfileobj(source,target)
    ids=json.loads((data_dir/'ids.json').read_text())
    loaded=RegionIndex.load(stage,ids,'ViT-B-32','laion2b_s34b_b79k',512)
    target=data_dir/'regions';backup=data_dir/('regions-backup-'+uuid.uuid4().hex)
    # Check absolute destinations before moving directory trees on Windows.
    if any(path.resolve().parent!=data_dir for path in [stage,target,backup]):raise ValueError('Destination escapes data directory')
    if target.exists():target.rename(backup)
    try:stage.rename(target)
    except Exception:
        if backup.exists():backup.rename(target)
        raise
    print(f'Installed {len(loaded.records)} regions for {len(ids)} images. Previous data kept at {backup}')
    return target

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);args=p.parse_args()
    install(args.archive,ROOT/'data')
if __name__=='__main__':main()
