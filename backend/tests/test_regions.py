import numpy as np
import pytest
from app.regions import RegionIndex, propose_regions, crop_region, expand, iou
from app.schemas import SearchRequest
from PIL import Image


def test_interaction_geometry_and_dedup():
    detections=[{'label':'person','score':.9,'box':[.1,.1,.4,.8]}, {'label':'sink','score':.8,'box':[.35,.3,.6,.6]}, {'label':'sink','score':.7,'box':[.35,.3,.6,.6]}, {'label':'cup','score':.7,'box':[.9,.9,1,1]}]
    regions=propose_regions(detections)
    assert regions[0]['kind']=='interaction_candidate'
    assert {o['label'] for o in regions[0]['objects']}=={'person','sink'}
    assert len(regions)<=12
    assert all(0<=n<=1 for r in regions for n in r['box'])
    assert all(iou(a['box'],b['box'])<=.85 for i,a in enumerate(regions) for b in regions[i+1:])


def test_empty_bad_boxes_and_square_crop():
    assert propose_regions([])==[]
    assert propose_regions([{'label':'person','score':.8,'box':[1,1,0,0]}])==[]
    image=Image.new('RGB',(100,50),'red'); crop=crop_region(image,[0,0,1,1])
    assert crop.size==(100,100)
    assert crop.getpixel((50,50))==(255,0,0)


def test_fusion_per_image_and_fallback():
    ids=['a','b','c']; whole=np.array([[1,0],[0,1],[1,0]],dtype='float32')
    vectors=np.array([[1,0],[0,1],[0,1]],dtype='float32')
    records=[{'id':name,'box':[0,0,1,1],'kind':'object'} for name in ['a','a','b']]
    region=RegionIndex(vectors,records,ids,'v1')
    details=np.eye(2,dtype='float32')
    results=region.rank(details,whole,ids,3,queries=['x','y'])
    assert results[0]['id']=='a'
    assert results[0]['score']==pytest.approx(1)
    c=next(r for r in results if r['id']=='c')
    assert all(m['source']=='whole_image' for m in c['matches'])
    assert len({r['id'] for r in results})==3
    fused=region.rank(details,whole,ids,3,np.array([0,1],dtype='float32'))
    scores={r['id']:r['score'] for r in fused}
    assert scores['a']==pytest.approx(.5)
    assert scores['b']==pytest.approx(.75)


def test_search_validation_compatibility():
    assert SearchRequest(query=' hello ').query=='hello'
    assert SearchRequest(detail_queries=[' ',' opening fridge ']).detail_queries==['opening fridge']
    with pytest.raises(ValueError): SearchRequest(query='  ')
    with pytest.raises(ValueError): SearchRequest(detail_queries=['x']*6)
    with pytest.raises(ValueError): SearchRequest(detail_queries=['x'*1201])


def test_load_rejects_partial_or_wrong_corpus(tmp_path):
    import json
    (tmp_path/'manifest.json').write_text(json.dumps({'complete':False,'ids':['a']}))
    with pytest.raises(ValueError): RegionIndex.load(tmp_path,['a'],'m','p',2)


@pytest.mark.asyncio
async def test_cache_includes_details_and_version():
    import asyncio,threading
    from collections import OrderedDict
    from app.search import SearchEngine, VectorIndex
    import faiss
    engine=SearchEngine.__new__(SearchEngine)
    engine._cache_lock=threading.Lock();engine._cache=OrderedDict()
    engine.settings=type('Settings',(),{'search_cache_size':10})()
    index=faiss.IndexFlatIP(2);index.add(np.eye(2,dtype='float32'))
    engine.vector_index=VectorIndex(index,['a','b']);engine._global_vectors=np.eye(2,dtype='float32')
    engine.region_index=RegionIndex(np.eye(2,dtype='float32'),[{'id':n,'box':[0,0,1,1],'kind':'person'} for n in ['a','b']],['a','b'],'v1')
    calls=[]
    async def encode(texts):
        calls.append(texts)
        return np.array([[1,0] if t=='x' else [0,1] for t in texts],dtype='float32')
    engine.encode_text=encode
    a,_=await engine.search('',2,['x']);b,_=await engine.search('',2,['y'])
    assert a[0]['id']=='a' and b[0]['id']=='b'
    await engine.search('',2,['x']);assert len(calls)==2
    engine.region_index.version='v2';await engine.search('',2,['x']);assert len(calls)==3

def test_region_api_response_and_detail_only_request(monkeypatch):
    from fastapi.testclient import TestClient
    from app import main
    from types import SimpleNamespace
    class Engine:
        region_index=object()
        region_notice=None
        async def search(self,query,k,details):
            assert query=='' and details==['opening fridge']
            return [{'id':'a.jpg','score':.9,'matches':[{'query':details[0],'score':.9,'source':'region','box':[0,0,1,1],'kind':'interaction_candidate'}]}],10
    monkeypatch.setattr(main.app.state,'search_engine',Engine(),raising=False)
    monkeypatch.setattr(main.app.state,'gateway',SimpleNamespace(require_session=lambda _:SimpleNamespace(username='test')),raising=False)
    monkeypatch.setattr(main.app.state,'search_limiter',SimpleNamespace(allow=lambda _:True),raising=False)
    client=TestClient(main.app)
    response=client.post('/api/search',json={'detail_queries':['opening fridge'],'k':1})
    assert response.status_code==200
    body=response.json()
    assert body['region_ready'] and body['results'][0]['matches'][0]['box']==[0,0,1,1]
    assert body['results'][0]['thumb']=='/thumbs/a.jpg'
    assert client.post('/api/search',json={}).status_code==422

def test_complete_index_roundtrip_and_unknown_id(tmp_path):
    import json,faiss
    ids=['a','b']
    manifest={'complete':True,'ids':ids,'model':'m','pretrained':'p','version':'v1'}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    records=[{'id':'a','box':[.1,.2,.9,.8],'kind':'person'}]
    (tmp_path/'regions.json').write_text(json.dumps(records))
    index=faiss.IndexFlatIP(2);index.add(np.array([[1,0]],dtype='float32'))
    faiss.write_index(index,str(tmp_path/'index.faiss'))
    loaded=RegionIndex.load(tmp_path,ids,'m','p',2)
    assert loaded.version=='v1' and loaded.owners.tolist()==[0]
    with pytest.raises(ValueError):RegionIndex.load(tmp_path,['b','a'],'m','p',2)
    with pytest.raises(ValueError):RegionIndex.load(tmp_path,ids,'wrong','p',2)
    records[0]['id']='missing'
    (tmp_path/'regions.json').write_text(json.dumps(records))
    with pytest.raises(KeyError):RegionIndex.load(tmp_path,ids,'m','p',2)

def test_builder_resume_and_retry_errors(tmp_path,monkeypatch):
    import importlib.util,json,sys,torch
    from pathlib import Path
    script=Path(__file__).resolve().parents[2]/'tools/build_region_index.py'
    spec=importlib.util.spec_from_file_location('region_builder_test',script)
    builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    images=tmp_path/'images';images.mkdir()
    Image.new('RGB',(100,50)).save(images/'a.jpg')
    (images/'b.jpg').write_text('corrupt')
    global_dir=tmp_path/'global';global_dir.mkdir();(global_dir/'ids.json').write_text(json.dumps(['a.jpg','b.jpg']))
    calls=[]
    class Inputs(dict):
        def to(self,device): return self
        input_ids=torch.tensor([[1]])
    class Processor:
        def __call__(self,**kwargs): calls.append('detect');return Inputs(pixel_values=torch.zeros(1))
        def post_process_grounded_object_detection(self,*a,**k):
            return [{'boxes':torch.tensor([[10,5,50,45]]),'text_labels':['person'],'scores':torch.tensor([.9])}]
    class Detector:
        def to(self,device): return self
        def eval(self):return self
        def __call__(self,**kwargs):return None
    class Clip:
        def eval(self):return self
        def encode_image(self,batch):return torch.ones((len(batch),512))
    monkeypatch.setattr(builder.AutoProcessor,'from_pretrained',lambda *a,**k:Processor())
    monkeypatch.setattr(builder.AutoModelForZeroShotObjectDetection,'from_pretrained',lambda *a,**k:Detector())
    monkeypatch.setattr(builder.open_clip,'create_model_and_transforms',lambda *a,**k:(Clip(),None,lambda image:torch.zeros((3,2,2))))
    out=tmp_path/'out'
    argv=['build','--images-dir',str(images),'--global-dir',str(global_dir),'--out-dir',str(out),'--threads','1']
    monkeypatch.setattr(sys,'argv',argv);builder.main()
    manifest=json.loads((out/'manifest.json').read_text())
    assert manifest['complete'] and len(manifest['errors'])==1 and len(calls)==1
    builder.main();assert len(calls)==1
    Image.new('RGB',(100,50)).save(images/'b.jpg')
    monkeypatch.setattr(sys,'argv',argv+['--retry-errors']);builder.main()
    assert len(calls)==2 and not json.loads((out/'manifest.json').read_text())['errors']
    loaded=RegionIndex.load(out,['a.jpg','b.jpg'],'ViT-B-32','laion2b_s34b_b79k',512)
    assert len(loaded.records)==2

def test_gpu_device_routing_without_real_gpu(tmp_path,monkeypatch):
    import importlib.util,json,sys,torch
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('gpu_builder_test',Path(__file__).resolve().parents[2]/'tools/build_region_index.py')
    builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
    images=tmp_path/'images';images.mkdir();Image.new('RGB',(10,10)).save(images/'a.jpg')
    glob=tmp_path/'global';glob.mkdir();(glob/'ids.json').write_text('["a.jpg"]')
    moved=[]
    class Inputs(dict):
        input_ids=torch.tensor([[1]])
        def to(self,device):moved.append(('inputs',device));return self
    class Processor:
        def __call__(self,**kwargs):return Inputs()
        def post_process_grounded_object_detection(self,*a,**k):return [{'boxes':[],'text_labels':[],'scores':[]}]
    class Detector:
        def to(self,device):moved.append(('detector',device));return self
        def eval(self):return self
        def __call__(self,**kwargs):return None
    class Clip:
        def eval(self):return self
    def load_clip(*a,**kwargs):moved.append(('clip',kwargs['device']));return Clip(),None,None
    monkeypatch.setattr(builder.torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(builder.torch.cuda,'synchronize',lambda:None)
    monkeypatch.setattr(builder.torch.cuda,'get_device_name',lambda i:'mock-gpu')
    monkeypatch.setattr(builder.AutoProcessor,'from_pretrained',lambda *a,**k:Processor())
    monkeypatch.setattr(builder.AutoModelForZeroShotObjectDetection,'from_pretrained',lambda *a,**k:Detector())
    monkeypatch.setattr(builder.open_clip,'create_model_and_transforms',load_clip)
    out=tmp_path/'out'
    monkeypatch.setattr(sys,'argv',['build','--images-dir',str(images),'--global-dir',str(glob),'--out-dir',str(out),'--device','cuda'])
    builder.main()
    assert set(moved)=={('inputs','cuda'),('detector','cuda'),('clip','cuda')}
    assert json.loads((out/'manifest.json').read_text())['device']=='cuda'


def test_import_archive_preserves_previous_index_and_rejects_traversal(tmp_path):
    import importlib.util,json,zipfile,faiss
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('region_import_test',Path(__file__).resolve().parents[2]/'tools/import_region_index.py')
    importer=importlib.util.module_from_spec(spec);spec.loader.exec_module(importer)
    data=tmp_path/'data';data.mkdir();(data/'ids.json').write_text('["a.jpg"]')
    old=data/'regions';old.mkdir();(old/'checkpoint.txt').write_text('keep me')
    index=faiss.IndexFlatIP(512);vector=np.zeros((1,512),dtype='float32');vector[0,0]=1;index.add(vector)
    idx=tmp_path/'index.faiss';faiss.write_index(index,str(idx))
    archive=tmp_path/'valid.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.write(idx,'index.faiss')
        z.writestr('regions.json',json.dumps([{'id':'a.jpg','box':[0,0,1,1],'kind':'person'}]))
        z.writestr('manifest.json',json.dumps({'ids':['a.jpg'],'model':'ViT-B-32','pretrained':'laion2b_s34b_b79k','complete':True,'version':'gpu'}))
    importer.install(archive,data)
    assert (data/'regions/manifest.json').exists()
    assert next(data.glob('regions-backup-*')).joinpath('checkpoint.txt').read_text()=='keep me'
    bad=tmp_path/'bad.zip'
    with zipfile.ZipFile(bad,'w') as z:z.writestr('../escape.txt','bad')
    with pytest.raises(ValueError):importer.install(bad,data)
    assert not (tmp_path/'escape.txt').exists()

def test_region_inspector_auth_dedup_and_missing_image(monkeypatch):
    from fastapi.testclient import TestClient
    from types import SimpleNamespace
    from app import main
    from app.gateway import GatewayError
    obj={'label':'person','score':.8,'box':[.1,.1,.5,.9]}
    records=[{'id':'a.jpg','box':[0,0,1,1],'kind':'interaction_candidate','confidence':.7,'objects':[obj]},
             {'id':'a.jpg','box':[.1,.1,.5,.9],'kind':'person','confidence':.8,'objects':[obj]},
             {'id':'b.jpg','box':[0,0,1,1],'kind':'person','confidence':.9,'objects':[]}]
    engine=SimpleNamespace(has_id=lambda name:name in ['a.jpg','b.jpg'],refresh_regions=lambda:None,region_index=SimpleNamespace(records=records))
    monkeypatch.setattr(main.app.state,'search_engine',engine,raising=False)
    monkeypatch.setattr(main.app.state,'gateway',SimpleNamespace(require_session=lambda _:SimpleNamespace(username='test')),raising=False)
    client=TestClient(main.app)
    result=client.get('/api/regions/a.jpg')
    assert result.status_code==200
    body=result.json()
    assert len(body['regions'])==2 and len(body['objects'])==1
    assert body['objects'][0]['label']=='person'
    assert client.get('/api/regions/missing.jpg').status_code==404
    engine.region_index=None
    assert client.get('/api/regions/a.jpg').status_code==409
    def no_session(_):raise GatewayError(401,'unauthorized','Login required')
    main.app.state.gateway.require_session=no_session
    assert client.get('/api/regions/a.jpg').status_code==401
