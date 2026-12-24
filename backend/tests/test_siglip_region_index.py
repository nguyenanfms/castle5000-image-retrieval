import hashlib
import json

import numpy as np
import pytest

from app.regionclip import SigLipRegionIndex


def build_index(path):
    records = [{'id': 'one.jpg', 'kind': 'person', 'box': [.1, .1, .5, .9]},
               {'id': 'two.jpg', 'kind': 'object', 'box': [.2, .1, .6, .7]}]
    (path / 'regions.json').write_text(json.dumps(records), encoding='utf-8')
    vectors = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float16)
    np.save(path / 'regions.npy', vectors)
    np.save(path / 'context.npy', vectors)
    (path / 'text_parity.json').write_text('{}', encoding='utf-8')
    digest = lambda name: hashlib.sha256((path / name).read_bytes()).hexdigest()
    manifest = {'schema': 'siglip-regions-v1', 'complete': True, 'model': 'model',
                'pretrained': 'weights', 'num_regions': 2, 'num_images': 2, 'dim': 3,
                'regions_sha256': digest('regions.json'),
                'files': {name: digest(name) for name in ('regions.npy', 'context.npy', 'text_parity.json')}}
    (path / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return manifest


def test_siglip_index_loads_and_uses_injected_text_encoder(tmp_path):
    build_index(tmp_path)
    calls = []
    def encode(texts):
        calls.append(texts)
        return [[2, 0, 0]]
    index = SigLipRegionIndex.load(tmp_path, ['one.jpg', 'two.jpg'], encode, 'model', 'weights')
    np.testing.assert_allclose(index.encode(['person']), [[1, 0, 0]])
    assert calls == [['person']] and index.rows_by_image['one.jpg'] == [0]
    assert index.context_vectors.shape == (2, 3)


def test_siglip_index_rejects_mismatched_model_and_checksum(tmp_path):
    build_index(tmp_path)
    with pytest.raises(ValueError, match='incompatible'):
        SigLipRegionIndex.load(tmp_path, ['one.jpg', 'two.jpg'], None, 'wrong', 'weights')
    (tmp_path / 'text_parity.json').write_text('changed', encoding='utf-8')
    with pytest.raises(ValueError, match='Checksum mismatch'):
        SigLipRegionIndex.load(tmp_path, ['one.jpg', 'two.jpg'], None, 'model', 'weights')
