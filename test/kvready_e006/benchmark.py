"""A single bounded paired packet; all detailed records stay in the session."""
import argparse
import asyncio
import json
import math
from pathlib import Path
import statistics
import time
import uuid
import httpx
from workload import schedule

MODES={'off':'late','on':'progress'}


def append(path, record):
    with Path(path).open('a',encoding='utf-8') as f:
        f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')


async def api(client,method,path,**kwargs):
    response=await client.request(method,path,**kwargs)
    response.raise_for_status()
    return response.json()


def complete(s):
    return s.get('failed') is False and not any(s.get('tasks',{}).get(x,0) for x in ('pending','inflight','failed','cancelled')) and s.get('producer_done') and (s['role']=='prepare' or s.get('d_ready'))


def validate_record(r, case, reference=False):
    if not r.get('done') or not r.get('text') or r.get('first_at') is None:
        raise ValueError('Require a complete stream and first content')
    usage=r.get('usage') or {}
    if usage.get('prompt_tokens')!=4096 or usage.get('completion_tokens')!=32:
        raise ValueError('Require 4096 input and 32 generated tokens')
    for key in ('ttft_ms','tpot_ms','elapsed_ms'):
        if not isinstance(r.get(key),(int,float)) or not math.isfinite(r[key]) or r[key]<=0:
            raise ValueError('Require finite positive request metrics')
    if not reference:
        s=r['state'];d=s.get('d_plan') or {};p=s.get('p_plan') or {}
        if not complete(s) or p.get('action')!='LOAD':raise ValueError('Require completed file transfers and P LOAD')
        if (d.get('prefix_blocks'),d.get('total_blocks'),d.get('local_blocks'))!=(case['prefix_tokens']//128,31,0):
            raise ValueError('Require the prepared external prefix and a fresh device cache')
        if p.get('inputs',{}).get('prefix_blocks')!=case['prefix_tokens']//128:
            raise ValueError('P prefix lookup must match the frozen prefix')
        expected_bytes=d['prefix_blocks']*d['block_bytes']
        p_input=p.get('inputs',{})
        if p_input.get('local_blocks')!=0 or p_input.get('load_bytes')!=expected_bytes:
            raise ValueError('Require P local_blocks=0 and a full external prefix load')
        if any(s.get('completed_bytes',{}).get(k)!=expected_bytes for k in ('p_load','d_prefix')):
            raise ValueError('Require complete external prefix bytes on both P and D')
        if len(s.get('file_visible_ranks',[]))!=s['tp_size']:
            raise ValueError('Require public file visibility from every D worker')
        if len(s.get('decode_start_ranks',[]))!=s['tp_size']:
            raise ValueError('Require D first-forward entry from every worker')
    if case.get('expected') and not all(x in r['text'] for x in case['expected']):
        raise ValueError('Answer must contain both prefix and suffix facts')


async def stream(client,c,case,ns,mode,phase,raw,planned=None):
    rid=ns+'-'+case['case_id'];reference=phase=='reference'
    r={'request_id':rid,'case_id':case['case_id'],'namespace':ns,'mode':mode,'phase':phase,
       'family':case['family'],'prefix_tokens':case['prefix_tokens'],'status':'failed'}
    try:
        if planned:await asyncio.sleep(max(0,planned-time.monotonic()))
        r['sent_at']=time.monotonic();r['planned_at']=planned or r['sent_at']
        body={'model':'e006','prompt':case['prompt'],'max_tokens':32,'min_tokens':32,
              'ignore_eos':True,'temperature':0,'seed':17,'stream':True,
              'stream_options':{'include_usage':True},'kvready':{'namespace':ns,'id':rid,'mode':MODES.get(mode,'late')}}
        endpoint='/e006/reference' if reference else '/v1/completions'
        text=[]
        async with client.stream('POST',endpoint,json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith('data:'):continue
                data=line[5:].strip()
                if data=='[DONE]':r['done']=True;continue
                if not data:continue
                event=json.loads(data)
                if event.get('error'):raise ValueError(str(event['error']))
                if event.get('usage'):r['usage']=event['usage']
                for choice in event.get('choices',[]):
                    fragment=choice.get('text') or choice.get('delta',{}).get('content') or ''
                    if fragment:
                        r['last_at']=time.monotonic();r.setdefault('first_at',r['last_at']);text.append(fragment)
        r['completed_at']=time.monotonic();r['text']=''.join(text)
        r['ttft_ms']=1000*(r.get('first_at',r['completed_at'])-r['sent_at'])
        r['elapsed_ms']=1000*(r['completed_at']-r['sent_at'])
        n=(r.get('usage') or {}).get('completion_tokens',0)
        r['tpot_ms']=1000*(r.get('last_at',r['completed_at'])-r.get('first_at',r['completed_at']))/(n-1) if n>1 else None
        if not reference:r['state']=await api(client,'GET','/e006/state/'+rid)
        validate_record(r,case,reference)
        r['status']='complete'
        return r
    except BaseException as exc:
        r['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        append(raw,r)


async def reset(client,raw):
    r=await api(client,'POST','/e006/reset',json={})
    if not all(r.get(x) is True for x in ('ok','p','d')):raise ValueError('Both engines must accept the cache-reset request')
    append(raw,{'phase':'reset','result':r})


async def prepare(client,case,ns,raw):
    rid=ns+'-prepare-'+case['case_id']
    r={'phase':'prepare','request_id':rid,'status':'failed','started_at':time.monotonic()}
    try:
        body={'model':'e006','prompt':case['prompt'][:case['prefix_tokens']],'max_tokens':1,'temperature':0,
              'kvready':{'namespace':ns,'id':rid}}
        value=await api(client,'POST','/e006/prepare',json=body)
        r['state']=value['kvready']['state']
        if not complete(r['state']) or not r['state']['completed_bytes'].get('p_save'):
            raise ValueError('Prefix preparation requires confirmed file saves')
        r['status']='complete'
    except BaseException as exc:
        r['error']=f'{type(exc).__name__}: {exc}';raise
    finally:r['completed_at']=time.monotonic();append(raw,r)


def calibrate(references, warmups, summary):
    tasks=[t for t in summary['tasks'] if t['status']=='complete' and t.get('transfer_ms',0)>0 and t['kind'] in ('p_load','d_prefix','d_new')]
    if not tasks:raise ValueError('Warmup needs completed file reads for calibration')
    bw=sum(t['nbytes'] for t in tasks)/sum(t['transfer_ms'] for t in tasks)
    rate=statistics.median(4096/r['ttft_ms'] for r in references)
    errors=[]
    for r in warmups:
        s=r['state'];events=s['events']
        end=max(e['at_ms'] for e in events if e['event']=='producer_done_ranks')
        elapsed=end-s['created_ms']
        byte_count=sum(t['nbytes'] for t in summary['tasks'] if t['request_id']==r['request_id'] and t['kind'].startswith('p_') and t['status']=='complete')
        estimate=(4096-r['prefix_tokens'])/rate+byte_count/bw
        errors.append(abs(elapsed-estimate))
    values={'storage_bytes_per_ms':bw,'prefill_tokens_per_ms':rate,'margin_ms':max(1,statistics.median(errors))}
    if any(not math.isfinite(v) or v<=0 for v in values.values()):raise ValueError('Calibration requires positive finite coefficients')
    return values


def report(records,option,tasks):
    formal=[r for r in records if r['phase']=='formal']
    expected=16 if option=='both' else 8
    if len(formal)!=expected or any(r['status']!='complete' for r in formal):raise ValueError('Performance summary requires the complete planned packet')
    result={'status':'complete','formal_completed':len(formal),'groups':{},'paired':[],'prefetch':{}}
    for mode in ('off','on'):
        rows=[r for r in formal if r['mode']==mode]
        if not rows:continue
        result['groups'][mode]={'count':len(rows),'median_ttft_ms':statistics.median(r['ttft_ms'] for r in rows),
            'mean_tpot_ms':statistics.mean(r['tpot_ms'] for r in rows),
            'families':{f:statistics.median(r['ttft_ms'] for r in rows if r['family']==f) for f in ('long_prefix','long_suffix')}}
        early=0;waits=[]
        for r in rows:
            events=r['state']['events'];p_done=max(e['at_ms'] for e in events if e['event']=='producer_done_ranks')
            ready=max(e['at_ms'] for e in events if e['event']=='ready_ranks')
            waits.append(max(0,ready-p_done))
            prefix=[t for t in tasks if t['request_id']==r['request_id'] and t['kind']=='d_prefix' and t['status']=='complete']
            if mode=='off' and any(t['granted_ms']<p_done for t in prefix):raise ValueError('Off group started prefix reads before P completion')
            early+=sum(t['nbytes'] for t in prefix if t['completed_ms']<=p_done)
        result['prefetch'][mode]={'early_complete_bytes':early,'median_remaining_wait_ms':statistics.median(waits)}
    if option=='both':
        for rid in sorted({r['case_id'] for r in formal}):
            pair={r['mode']:r for r in formal if r['case_id']==rid}
            result['paired'].append({'case_id':rid,'off_minus_on_ttft_ms':pair['off']['ttft_ms']-pair['on']['ttft_ms']})
        result['median_paired_gain_ms']=statistics.median(p['off_minus_on_ttft_ms'] for p in result['paired'])
    return result


async def execute(c,deadline):
    session=Path(c['session']);raw=session/'requests.jsonl'
    m=json.loads((session/'manifest.json').read_text());prefix=uuid.uuid4().hex
    result={'status':'failed','stage':'warmup'};records=[]
    timeout=httpx.Timeout(c['request_timeout_s'])
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{c['proxy_port']}",timeout=timeout,trust_env=False) as client:
            async def packet():
                await reset(client,raw)
                for case in m['qa']:
                    records.append(await stream(client,c,case,prefix+'-reference','off','reference',raw))
                for mode in ('off','on') if c['d_prefetch']=='both' else (c['d_prefetch'],):
                    ns=prefix+'-warm-'+mode
                    for case in m['qa']:await prepare(client,case,ns,raw)
                    await reset(client,raw)
                    for case in m['qa']:records.append(await stream(client,c,case,ns,mode,'warmup',raw))
                summary=await api(client,'GET','/e006/summary')
                coeff=calibrate(records[:2],records[2:],summary)
                await api(client,'POST','/e006/calibration',json={'calibration':coeff})
                (session/'calibration.json').write_text(json.dumps({'coefficients':coeff,'reference_count':2,'warmup_count':len(records)-2,'scope':'rough service estimates; frozen for formal requests'},indent=2))
                result['stage']='formal'
                for batch,(mode,cases) in enumerate(schedule(m,c['d_prefetch'])):
                    ns=prefix+f'-formal-{batch}-{mode}'
                    for case in cases:await prepare(client,case,ns,raw)
                    await reset(client,raw)
                    # Equal pairs are admitted together. Complete each pair before
                    # the next, keeping exactly two requests active per service.
                    for offset in (0,2):
                        start=time.monotonic()+0.02
                        jobs=[asyncio.create_task(stream(client,c,case,ns,mode,'formal',raw,start)) for case in cases[offset:offset+2]]
                        try:records.extend(await asyncio.gather(*jobs))
                        except BaseException:
                            for job in jobs:job.cancel()
                            await asyncio.gather(*jobs,return_exceptions=True);raise
                summary=await api(client,'GET','/e006/summary')
                (session/'events.json').write_text(json.dumps(summary,ensure_ascii=False),encoding='utf-8')
                return {'status':'packet_complete','stage':'summarize_after_release'}
            result=await asyncio.wait_for(packet(),max(.001,deadline-time.monotonic()))
    except BaseException as exc:
        result.update(status='budget_exhausted' if isinstance(exc,asyncio.TimeoutError) else 'failed',error=f'{type(exc).__name__}: {exc}')
        if deadline-time.monotonic()>.3:
            try:
                async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{c['proxy_port']}",timeout=.25,trust_env=False) as probe:
                    snapshot=await asyncio.wait_for(api(probe,'GET','/e006/summary'),.25)
                    (session/'events.json').write_text(json.dumps(snapshot,ensure_ascii=False),encoding='utf-8')
            except Exception:pass
    finally:
        result['formal_completed']=sum(r['phase']=='formal' and r['status']=='complete' for r in records)
        (session/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return 0 if result['status']=='packet_complete' else 1


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',required=True);ap.add_argument('--deadline',type=float,required=True)
    a=ap.parse_args();raise SystemExit(asyncio.run(execute(json.loads(Path(a.config).read_text()),a.deadline)))
