"""Exercise the whole bounded packet through a deterministic HTTP peer."""
import asyncio
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import httpx
from benchmark import execute, report


class Chunks(httpx.AsyncByteStream):
    def __init__(self, events):self.events=events
    async def __aiter__(self):
        for event in self.events:
            await asyncio.sleep(.02)
            yield ('data: '+json.dumps(event)+'\n\n').encode()
        yield b'data: [DONE]\n\n'


class Peer:
    def __init__(self, cases, fail=False):
        self.cases={c['prompt'][0]:c for c in cases}
        self.states={};self.tasks=[];self.counts={};self.calibration=None;self.fail=fail

    def __call__(self, request):
        path=request.url.path;self.counts[path]=self.counts.get(path,0)+1
        if path=='/e006/reset':return httpx.Response(200,json={'ok':True,'p':True,'d':True})
        if path=='/e006/summary':return httpx.Response(200,json={'tasks':self.tasks})
        if path=='/e006/calibration':
            self.calibration=json.loads(request.content)['calibration']
            return httpx.Response(200,json={'ok':True})
        if path.startswith('/e006/state/'):
            return httpx.Response(200,json=self.states[path.rsplit('/',1)[1]])
        body=json.loads(request.content);case=self.cases[body['prompt'][0]]
        rid=body['kvready']['id'];preparing=path=='/e006/prepare'
        now=time.monotonic()*1000
        prefix_bytes=case['prefix_tokens']//128*512
        state={'failed':False,'tasks':{},'producer_done':True,'d_ready':True,
            'role':'prepare' if preparing else 'pd','tp_size':1,'created_ms':now-3,
            'completed_bytes':{'p_save':4096,'p_load':prefix_bytes,'d_prefix':prefix_bytes},
            'p_plan':{'action':'LOAD','inputs':{'prefix_blocks':case['prefix_tokens']//128,'local_blocks':0,'load_bytes':prefix_bytes}},
            'd_plan':{'prefix_blocks':case['prefix_tokens']//128,'total_blocks':31,'local_blocks':0,'block_bytes':512},
            'file_visible_ranks':[0],'decode_start_ranks':[0],'events':[{'event':'producer_done_ranks','at_ms':now},
                                            {'event':'ready_ranks','at_ms':now+1}]}
        self.states[rid]=state
        if preparing:return httpx.Response(200,json={'kvready':{'state':state}})
        if self.fail is True and '-formal-' in rid:return httpx.Response(500,text='injected file read error')
        if self.fail=='p_local' and '-formal-' in rid:
            state['p_plan']['inputs'].update(local_blocks=1,load_bytes=prefix_bytes-512)
            state['completed_bytes']['p_load']-=512
        for kind in ('p_load','d_prefix'):
            granted=now+.1 if kind=='d_prefix' and body['kvready']['mode']=='late' else now-2
            self.tasks.append({'request_id':rid,'kind':kind,'status':'complete','nbytes':prefix_bytes,
                'transfer_ms':1,'granted_ms':granted,'completed_ms':granted+1})
        content=' '.join(case.get('expected') or ['answer'])
        events=[{'choices':[{'text':content}]},{'choices':[{'text':' end'}]},
                {'choices':[],'usage':{'prompt_tokens':4096,'completion_tokens':32}}]
        return httpx.Response(200,stream=Chunks(events),headers={'content-type':'text/event-stream'})


class HttpPacketTest(unittest.IsolatedAsyncioTestCase):
    async def run_packet(self, failure=False, option='both'):
        cases=[{'case_id':f'case-{i:03d}','prompt':[i]*4096,'prefix_tokens':3072 if i%2==0 else 1024,
                'family':'long_prefix' if i%2==0 else 'long_suffix','expected':['prefix','suffix'] if i>=8 else None} for i in range(10)]
        peer=Peer(cases,failure);client_class=httpx.AsyncClient
        def client(**kwargs):return client_class(transport=httpx.MockTransport(peer),**kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'manifest.json').write_text(json.dumps({'formal':cases[:8],'qa':cases[8:]}))
            c={'session':tmp,'proxy_port':8300,'request_timeout_s':1,'d_prefetch':option}
            with patch('benchmark.httpx.AsyncClient',side_effect=client):
                code=await execute(c,time.monotonic()+10)
            rows=[json.loads(x) for x in (root/'requests.jsonl').read_text().splitlines()]
            result=json.loads((root/'result.json').read_text())
            events=json.loads((root/'events.json').read_text())
        return code,rows,result,events,peer

    async def test_entire_packet_counts_and_frozen_calibration(self):
        code,rows,result,events,peer=await self.run_packet()
        self.assertEqual(code,0);self.assertEqual(result['status'],'packet_complete')
        self.assertEqual(peer.counts['/e006/prepare'],20)
        self.assertEqual(peer.counts['/e006/reference'],2)
        self.assertEqual(peer.counts['/v1/completions'],20)
        self.assertEqual(peer.counts['/e006/calibration'],1)
        formal=[r for r in rows if r['phase']=='formal']
        self.assertEqual([r['mode'] for r in formal],['off']*4+['on']*8+['off']*4)
        summary=report(formal,'both',events['tasks'])
        self.assertEqual(summary['formal_completed'],16)
        self.assertEqual(summary['prefetch']['off']['early_complete_bytes'],0)
        self.assertGreater(summary['prefetch']['on']['early_complete_bytes'],0)

    async def test_first_error_preserves_partial_evidence(self):
        code,rows,result,events,peer=await self.run_packet(True)
        self.assertEqual(code,1);self.assertEqual(result['status'],'failed')
        self.assertTrue(any(r.get('status')=='failed' for r in rows))
        self.assertLess(peer.counts['/e006/prepare'],20)
        self.assertTrue(events['tasks']);self.assertNotIn('groups',result)

    async def test_one_mode_runs_eight_formal_requests(self):
        code,rows,result,events,peer=await self.run_packet(option='on')
        self.assertEqual(code,0)
        formal=[r for r in rows if r['phase']=='formal']
        self.assertEqual(len(formal),8)
        self.assertEqual(set(r['mode'] for r in formal),{'on'})
        self.assertEqual(set(r['mode'] for r in rows if r['phase']=='warmup'),{'on'})

    async def test_accepted_reset_with_p_local_hit_stops_formal_packet(self):
        code,rows,result,events,peer=await self.run_packet(failure='p_local')
        self.assertEqual(code,1)
        self.assertIn('P local_blocks=0',result['error'])
        self.assertEqual(result['formal_completed'],0)
        self.assertNotIn('groups',result)


if __name__=='__main__':unittest.main()
