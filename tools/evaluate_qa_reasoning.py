"""Compare reviewed QA cases against both implementations via the local API.
No calls are made unless --run is explicitly supplied; corpus questions are sent to
configured Gemini only when this command is invoked by the dataset owner.
"""
import argparse
import asyncio
import json
import statistics
from pathlib import Path
import httpx


def validate(cases):
    if len(cases) != 60:
        raise ValueError('Benchmark must have exactly 60 cases')
    for group in ('single_image','scene_search','multi_image','temporal'):
        if sum(x['question_type']==group for x in cases) != 15:
            raise ValueError('Each question type must contain 15 cases')
    for x in cases:
        if x.get('review_status') != 'approved' or not x.get('reviewer'):
            raise ValueError(f"Case {x['id']} needs human review")
        if x.get('expected_status','answered') == 'answered' and (not x.get('accepted_answers') or not x.get('required_evidence_groups')):
            raise ValueError(f"Case {x['id']} needs answers and evidence groups")
        if x['question_type']=='single_image' and not x.get('image_id'):
            raise ValueError('Single-image case needs image_id')


def score(case, response):
    groups=[set(x) for x in case['required_evidence_groups']]
    examined=set(response.get('examined_scope',{}).get('image_ids',[]))
    cited={x['image_id'] for x in response.get('evidence',[])}
    allowed=set().union(*groups) if groups else set()
    normalized=lambda x: ' '.join((x or '').casefold().split()).strip(' .!?')
    return dict(answer_correct=(response.get('status') == case.get('expected_status','answered') and (case.get('expected_status','answered') != 'answered' or normalized(response.get('answer')) in {normalized(x) for x in case['accepted_answers']})),
        evidence_complete=all(bool(g & cited) for g in groups),
        retrieval_complete=all(bool(g & examined) for g in groups) if examined else None,
        citation_precision=len(cited & allowed)/len(cited) if cited else 0,
        took_ms=response.get('took_ms',0), api_calls=response.get('api_calls') if 'auto' in response.get('_mode','') else None)


async def run(args,cases):
    rows=[]
    async with httpx.AsyncClient(base_url=args.url,timeout=70) as client:
        for case in cases:
            for mode in ('baseline','auto'):
                payload=dict(question=case['question'],answer_language='vi',mode='auto' if mode=='auto' else 'retrieval_qa')
                if case['question_type']=='single_image':
                    payload.update(mode='selected_image',image_id=case['image_id'])
                if case.get('scope') and mode=='auto': payload['scope']=case['scope']
                response=await client.post('/api/qa',json=payload)
                if response.status_code==429:
                    await asyncio.sleep(min(60,float(response.headers.get('Retry-After','10'))))
                    response=await client.post('/api/qa',json=payload)
                body=response.json()
                rows.append(dict(id=case['id'],mode=mode,question_type=case['question_type'],http=response.status_code,
                                 metrics=score(case,dict(body,_mode=mode)) if response.status_code==200 else None,response=body))
                # Respect the default six requests/minute limit.
                await asyncio.sleep(10)
    summary={}
    for mode in ('baseline','auto'):
        metrics=[r['metrics'] for r in rows if r['mode']==mode and r['metrics']]
        summary[mode]={key:statistics.mean(m[key] for m in metrics if m[key] is not None)
                       for key in ('answer_correct','evidence_complete','citation_precision','took_ms') if metrics}
        summary[mode]['service_errors']=sum(r['http']!=200 for r in rows if r['mode']==mode)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(dict(summary=summary,rows=rows),ensure_ascii=False,indent=2),encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',default='data/qa_reasoning_benchmark.json')
    parser.add_argument('--url',default='http://127.0.0.1:8001')
    parser.add_argument('--output',default='output/qa_reasoning_comparison.json')
    parser.add_argument('--run',action='store_true',help='Explicitly send reviewed questions and images to configured QA provider')
    args=parser.parse_args()
    cases=json.loads(Path(args.benchmark).read_text(encoding='utf-8'))
    validate(cases)
    if args.run: asyncio.run(run(args,cases))
    else: print('60 reviewed cases validated. No API calls made. Use --run to evaluate.')

if __name__=='__main__': main()
