import json
from pathlib import Path
import zipfile
import numpy as np
import pytest
from app.regionclip import RegionClipIndex


def test_rrf_independent_space_and_missing_region_fallback():
    ids=['a','b','c']
    vectors=np.array([[1,0],[0,1],[1,0]],dtype='float32')
    records=[{'id':n,'box':[0,0,1,1],'kind':'object'} for n in ['a','a','b']]
    index=RegionClipIndex(vectors,records,ids,'v1')
    index.encode=lambda texts:np.eye(2,dtype='float32')
    results=index.rank_fused(['x','y'],np.array([.5,.9,.1]),ids,3)
    by_id={r['id']:r for r in results}
    assert by_id['a']['score']==pytest.approx(.5/62+.5/61)
    assert by_id['b']['score']==pytest.approx(.5/61+.5/62)
    assert by_id['c']['score']==pytest.approx(.5/63)
    assert by_id['c']['matches'][0]['source']=='whole_image'
    assert by_id['c']['matches'][0]['box'] is None
    assert by_id['a']['matches'][0]['box']==by_id['a']['matches'][1]['box']
    assert len({r['id'] for r in results})==3


def test_pilot_index_cannot_replace_full_corpus(tmp_path):
    (tmp_path/'manifest.json').write_text(json.dumps({'schema':'regionclip-v1','complete':True,'ids':['a'],'dim':1024}))
    with pytest.raises(ValueError,match='pilot'):
        RegionClipIndex.load(tmp_path,['a','b'])


def test_notebooks_are_valid_and_preview_has_no_full_flag():
    root=Path(__file__).resolve().parents[2]
    for name in ['Preview','Build','Diagnostic']:
        nb=json.loads((root/f'notebooks/Castle5000_RegionCLIP_{name}.ipynb').read_text())
        code='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
        compile(code,name,'exec')
        assert ("'--full'" in code)==(name=='Build')
        if name == 'Build':
            assert code.index("'--tile-preview'") < code.index("'--full'")
            assert "'--encode-tiles'" in code
        assert ("'--diagnostic-annotations'" in code)==(name=='Diagnostic')
        assert 'kaggle kernels push' not in code
        assert 'dres' not in code.lower()


def test_import_traversal_is_rejected_without_activation(tmp_path):
    import importlib.util
    root=Path(__file__).resolve().parents[2]
    spec=importlib.util.spec_from_file_location('rcimport',root/'tools/import_regionclip_index.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    archive=tmp_path/'bad.zip'
    with zipfile.ZipFile(archive,'w') as z:z.writestr('../escape','bad')
    with pytest.raises(ValueError,match='Unsafe'):
        module.install(archive,tmp_path)
    assert not (tmp_path/'regions').exists()
    assert not list(tmp_path.glob('regionclip-import-*'))


@pytest.mark.asyncio
async def test_search_uses_separate_512_and_1024_dim_encoders(tmp_path,monkeypatch):
    import faiss
    from app.search import SearchEngine
    from app.config import Settings
    global_vectors=np.zeros((2,512),dtype='float32');global_vectors[0,0]=1;global_vectors[1,1]=1
    idx=faiss.IndexFlatIP(512);idx.add(global_vectors)
    faiss.write_index(idx,str(tmp_path/'index.faiss'));(tmp_path/'ids.json').write_text('["a","b"]')
    settings=Settings(_env_file=None,index_path=tmp_path/'index.faiss',ids_path=tmp_path/'ids.json',
                      region_index_dir=tmp_path/'absent',search_candidate_k=1)
    monkeypatch.setattr(SearchEngine,'_load_model',lambda self:None)
    engine=SearchEngine(settings)
    vectors=np.zeros((2,1024),dtype='float32');vectors[:,800]=1
    regions=RegionClipIndex(vectors,[{'id':n,'box':[0,0,1,1],'kind':'person'} for n in ['a','b']],['a','b'],'rc1')
    texts=[]
    def region_encode(queries):texts.extend(queries);return vectors[:len(queries)]
    regions.encode=region_encode;engine.region_index=regions
    async def encode(query):return global_vectors[:1]
    engine.encode_text=encode
    results,_=await engine.search('people',2,['a person washing dishes'])
    assert texts==['a person washing dishes']
    assert results[0]['ranking']['method']=='rrf'
    await engine.search('people',2,['a person washing dishes']);assert len(texts)==1
    regions.version='rc2';await engine.search('people',2,['a person washing dishes']);assert len(texts)==2

    baseline = engine.vector_index.search_vector(global_vectors[:1], 2)
    shortlist, details = 1, ['person']
    expected = regions.rank_shortlist(baseline, details, shortlist, 0.2, 0.25)
    assert await engine.retrieve_shortlist('people', 2, details, shortlist, 0.2, 0.25) == expected
    demo, _, mode, version, checked = await engine.search_demo('people', 2, details, 'clip_region')
    assert (mode, version) == ('clip_region', 'rc2')
    assert checked == shortlist
    assert demo[0]['matches'][0]['box'] == expected[0]['matches'][0]['box']
    assert [r['clip_rank'] for r in demo] == [1, 2]
    assert [r['region_evaluated'] for r in demo] == [True, False]
    assert [r['final_rank'] for r in demo] == [1, 2]
    _, _, mode, _, _ = await engine.search_demo('people', 2, [], 'clip_region')
    assert mode == 'clip'
    engine.region_index = None
    assert await engine.retrieve_shortlist('people', 2, details, shortlist, 0.2, 0.25) == baseline
    fallback, _, mode, version, checked = await engine.search_demo('people', 2, details, 'clip_region')
    assert (mode, version) == ('clip', None)
    assert checked is None
    assert [r['id'] for r in fallback] == [r['id'] for r in baseline]
