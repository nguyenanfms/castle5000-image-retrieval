"""Validate a RegionCLIP full-build ZIP before atomic activation."""
import argparse,json,shutil,sys,uuid,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from backend.app.regionclip import RegionClipIndex, sha256

def install(archive,data):
    data=Path(data).resolve();stage=data/('regionclip-import-'+uuid.uuid4().hex)
    stage.mkdir();target=data/'regions';backup=data/('regions-backup-'+uuid.uuid4().hex)
    assert all(p.resolve().parent==data for p in [stage,target,backup])
    try:
        with zipfile.ZipFile(archive) as z:
            names=z.namelist()
            if len(names)!=len(set(names)):raise ValueError('Duplicate archive entries')
            for name in names:
                path=Path(name)
                if '\\' in name or path.is_absolute() or '..' in path.parts or not (stage/path).resolve().is_relative_to(stage):raise ValueError('Unsafe ZIP path')
                if name.endswith('/'):continue
                if z.getinfo(name).file_size>2_000_000_000:raise ValueError('Oversized index member')
                dest=stage/path;dest.parent.mkdir(parents=True,exist_ok=True)
                with z.open(name) as source,dest.open('wb') as output:shutil.copyfileobj(source,output)
        ids=json.loads((data/'ids.json').read_text());index=RegionClipIndex.load(stage,ids)
        if index.manifest.get('image_checksums_sha256') != sha256(data/'image_checksums.json'):
            raise ValueError('Index image checksums differ from this Castle5000 corpus')
        count = len(index.records)
        del index  # Release the context mapping before moving the directory on Windows.
        if target.exists():target.rename(backup)
        try:stage.rename(target)
        except Exception:
            if backup.exists():backup.rename(target)
            raise
        print(f'Installed {count} RegionCLIP regions. Restart the application.')
    finally:
        if stage.exists():shutil.rmtree(stage)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);a=p.parse_args();install(a.archive,ROOT/'data')
