import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'docs/kvready_e006'))
from common import validate
from launch import build
from prepare import service_configs
from run import Supervisor, summary
from workload import schedule, case
from benchmark import validate_record, report, calibrate


def config():
    return dict(p_devices='6',d_devices='7',p_tp=1,d_tp=1,p_port=8100,d_port=8200,
        proxy_port=8300,p_dist_port=29500,d_dist_port=29600,d_prefetch='both',
        npu_budget_s=180,cleanup_s=15,request_timeout_s=30,cache_buffer_gb=1,kv_cache_gib=2,
        model='/models/Qwen3-4B',session='/session',storage_dir='/session/cache',python=sys.executable,layers=36)


class PacketTest(unittest.TestCase):
    def test_single_and_two_card_binding(self):
        for p,d,tp in [('6','7',1),('3,5','6,7',2)]:
            c=config();c.update(p_devices=p,d_devices=d,p_tp=tp,d_tp=tp)
            for role,ids in [('p',p),('d',d)]:
                cmd,env=build(c,role)
                self.assertEqual(cmd[cmd.index('--tensor-parallel-size')+1],str(tp))
                self.assertEqual(env['ASCEND_RT_VISIBLE_DEVICES'],ids)
                self.assertEqual(env['VLLM_PORT'],str(c[role+'_dist_port']))
            cmd,_=build(c,'proxy');self.assertEqual(cmd[cmd.index('--tp-size')+1],str(tp))

    def test_card_and_port_conflicts_stop_before_launch(self):
        for updates in [dict(d_devices='6'),dict(p_tp=2),dict(p_dist_port=8200),dict(d_dist_port=29550),dict(npu_budget_s=181),dict(cache_buffer_gb=.5)]:
            c=config();c.update(updates)
            with self.assertRaises(ValueError):validate(c)

    def test_modified_ports_regenerate_both_connector_urls(self):
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            c=config();c.update(session=tmp,proxy_port=18400);service_configs(c)
            for role in ('p','d'):
                y=yaml.safe_load((Path(tmp)/f'ucm-{role}.yaml').read_text())
                self.assertEqual(y['kvready']['control_url'],'http://127.0.0.1:18400')
                backend=y['ucm_connectors'][0]['ucm_connector_config']
                self.assertTrue(backend['cache_wait_backend'])
                self.assertTrue(backend['cache_load_backend_only'])
                self.assertEqual(backend['posix_io_engine'],'psync')
                self.assertIs(type(backend['cache_buffer_capacity_gb']),int)

    def test_exact_pairing_and_order(self):
        m={'formal':[{'case_id':str(i)} for i in range(8)]}
        s=schedule(m,'both')
        self.assertEqual([x[0] for x in s],['off','on','on','off'])
        self.assertEqual(s[0][1],s[1][1]);self.assertEqual(s[2][1],s[3][1])
        self.assertEqual(sum(len(x[1]) for x in s),16)
        for mode in ('off','on'):self.assertEqual(sum(len(x[1]) for x in schedule(m,mode)),8)

    def test_invalid_metric_and_partial_packet_preserve_failure(self):
        r={'done':True,'text':'answer','first_at':1,'usage':{'prompt_tokens':4096,'completion_tokens':32},
           'ttft_ms':float('nan'),'tpot_ms':1,'elapsed_ms':2}
        with self.assertRaises(ValueError):validate_record(r,{},True)
        with self.assertRaises(ValueError):report([], 'both', [])

    def test_foreign_processes_are_outside_cleanup_targets(self):
        s=Supervisor(.01)
        p=types.SimpleNamespace(pid=123,wait=lambda timeout:None)
        s.children=[p]
        with patch('run.os.killpg',create=True) as kill,patch('run.group_alive',return_value=False),patch('run.signal.SIGKILL',9,create=True):
            s.stop()
            self.assertEqual({call.args[0] for call in kill.call_args_list},{123})
            self.assertEqual(s.cleanup,'complete')

    def test_budget_stop_closes_admission(self):
        s=Supervisor(.01)
        with patch('run.group_alive',return_value=False):s.stop()
        with self.assertRaises(TimeoutError):s.spawn([],{},None)

    def test_summary_suppresses_partial_performance(self):
        r={'status':'budget_exhausted','groups':{'off':{'median_ttft_ms':3}}}
        self.assertNotIn('off_ttft_ms',summary(r,config()))


if __name__=='__main__':unittest.main()
