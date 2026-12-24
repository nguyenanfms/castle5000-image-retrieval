from app.query_parser import split_query


def test_split_explicit_subjects_preserving_attributes():
    assert split_query('A man wearing a blue sweater opens the refrigerator while another man washes dishes.') == [
        'A man wearing a blue sweater opens the refrigerator', 'another man washes dishes']
    assert split_query('A man wears a blue sweater and black pants.') == ['A man wears a blue sweater and black pants']


def test_pronouns_and_negation_stay_with_subject():
    result=split_query('A man opens the refrigerator. He wears a striped sweater. Its upper part is light while the lower part is black. Other people are not washing dishes.')
    assert len(result)==2
    assert 'striped sweater' in result[0] and 'lower part is black' in result[0]
    assert result[1]=='Other people are not washing dishes'


def test_titles_duplicates_and_limit_preserve_facts():
    assert split_query('Mr. Linh wears blue. Another man is cooking.')==['Mr. Linh wears blue','Another man is cooking']
    assert split_query('People cook. People cook.')==['People cook']
    result=split_query('; '.join(f'A man holds {i} cups' for i in range(7)))
    assert len(result)==5 and '6 cups' in result[-1]
    assert split_query('  ')==[]


def test_auto_split_api_and_legacy(monkeypatch):
    from fastapi.testclient import TestClient
    from types import SimpleNamespace
    from app import main
    calls=[]
    class Engine:
        region_index=object();region_notice=None
        async def search(self,q,k,details):calls.append(details);return [],1
    monkeypatch.setattr(main.app.state,'search_engine',Engine(),raising=False)
    monkeypatch.setattr(main.app.state,'gateway',SimpleNamespace(require_session=lambda _:SimpleNamespace(username='test')),raising=False)
    monkeypatch.setattr(main.app.state,'search_limiter',SimpleNamespace(allow=lambda _:True),raising=False)
    client=TestClient(main.app);query='A man opens the fridge while another man washes dishes'
    parsed=client.post('/api/parse-query',json={'query':query})
    assert len(parsed.json()['detail_queries'])==2
    response=client.post('/api/search',json={'query':query,'auto_split':True})
    assert response.status_code==200 and calls[-1]==parsed.json()['detail_queries']
    assert response.json()['detail_queries']==calls[-1]
    client.post('/api/search',json={'query':query})
    assert calls[-1]==[]
    client.post('/api/search',json={'query':query,'auto_split':True,'detail_queries':['manual']})
    assert calls[-1]==['manual']
