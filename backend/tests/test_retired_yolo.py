"""Retired detectors must not leak labels/boxes back through saved indexes."""
import importlib.util
import json
from pathlib import Path
import zipfile

import faiss
import numpy as np
import pytest

from app.config import Settings
from app.regions import RegionIndex
from app.search import SearchEngine


def write_global(directory):
    index = faiss.IndexFlatIP(2)
    index.add(np.eye(2, dtype='float32'))
    faiss.write_index(index, str(directory / 'index.faiss'))
    (directory / 'ids.json').write_text('["a.jpg", "b.jpg"]')


@pytest.mark.parametrize('detector', ['yolo-world:yolov8s-worldv2.pt', 'YOLOv8', 'ultralytics/YOLO'])
def test_retired_manifest_rejected_before_vectors_are_loaded(tmp_path, detector):
    (tmp_path / 'manifest.json').write_text(json.dumps({'detector': detector}))
    with pytest.raises(ValueError, match='retired'):
        RegionIndex.load(tmp_path, [], 'm', 'p', 2)


@pytest.mark.asyncio
async def test_startup_reload_and_search_fall_back_without_yolo_boxes(tmp_path, monkeypatch):
    write_global(tmp_path)
    regions = tmp_path / 'regions'
    regions.mkdir()
    # Simulate an old index being restored to the configured active directory.
    (regions / 'manifest.json').write_text(json.dumps({'detector': 'yolo-world:old.pt'}))
    settings = Settings(_env_file=None, index_path=tmp_path/'index.faiss',
                        ids_path=tmp_path/'ids.json', region_index_dir=regions)
    monkeypatch.setattr(SearchEngine, '_load_model', lambda self: None)
    engine = SearchEngine(settings)
    assert engine.region_index is None and engine.region_notice
    engine.refresh_regions()
    assert engine.region_index is None
    async def encode(text):
        return np.tile(np.array([[1, 0]], dtype='float32'), (1 if isinstance(text, str) else len(text), 1))
    engine.encode_text = encode
    original, _ = await engine.search('a person', 2)
    assert original[0]['id'] == 'a.jpg'
    for query in ('a person', ''):
        results, _ = await engine.search(query, 2, ['washing dishes'])
        assert results[0]['id'] == 'a.jpg'
        assert len({r['id'] for r in results}) == 2
        for result in results:
            for match in result['matches']:
                assert match['source'] == 'whole_image'
                assert match['box'] is None and match['objects'] == []
        cached, _ = await engine.search(query, 2, ['washing dishes'])
        assert cached == results


def test_import_rejects_yolo_and_preserves_active_index(tmp_path):
    script = Path(__file__).resolve().parents[2]/'tools/import_region_index.py'
    spec = importlib.util.spec_from_file_location('retired_index_importer', script)
    importer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(importer)
    (tmp_path/'ids.json').write_text('["a.jpg"]')
    active = tmp_path/'regions'
    active.mkdir()
    (active/'keep.txt').write_text('existing index')
    archive = tmp_path/'old.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('manifest.json', json.dumps({'detector': 'yolo-world:old.pt'}))
        z.writestr('index.faiss', b'unread')
        z.writestr('regions.json', '[]')
    with pytest.raises(ValueError, match='retired'):
        importer.install(archive, tmp_path)
    assert (active/'keep.txt').read_text() == 'existing index'


def test_colab_bundle_excludes_retired_labels_and_checkpoints(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[2]/'tools/package_colab.py'
    spec = importlib.util.spec_from_file_location('retired_bundle_test', script)
    packager = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packager)
    monkeypatch.setattr(packager, 'ROOT', tmp_path)
    data = tmp_path/'data'
    data.mkdir()
    (data/'ids.json').write_text('["a.jpg"]')
    images = tmp_path/'images'
    images.mkdir()
    (images/'a.jpg').write_bytes(b'image')
    regions = data/'regions'
    (regions/'checkpoints').mkdir(parents=True)
    (regions/'build_config.json').write_text(json.dumps({'detector': 'yolo-world:old.pt'}))
    (regions/'checkpoints/a.jpg.npz').write_bytes(b'old features')
    (data/'prompts').mkdir()
    (data/'prompts/coco_vocab.txt').write_text('person\nnapkin')
    output = tmp_path/'bundle.zip'
    monkeypatch.setattr('sys.argv', ['package', '--images-dir', str(images), '--output', str(output)])
    packager.main()
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == {'data/ids.json', 'images/a.jpg', 'bundle.json'}
        assert json.loads(archive.read('bundle.json'))['checkpoints'] == 0
