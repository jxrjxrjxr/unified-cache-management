"""Build an explicitly bound P, D or coordinator process."""
import argparse
import json
import os
from pathlib import Path
import shlex
from common import ROOT, HCCL, read_config, validate


def build(c, role):
    validate(c)
    env = dict(os.environ)
    env.update(PYTHONPATH=str(ROOT), PYTHONUNBUFFERED='1', ENABLE_UCM_PATCH='1',
               VLLM_SERVER_DEV_MODE='1', NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')
    for k in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy'):
        env.pop(k,None)
    cmd=[c['python'],'-m']
    if role=='proxy':
        return cmd+['ucm.pd.kvready_proxy','--host','127.0.0.1','--port',str(c['proxy_port']),
                    '--prefill-url',f"http://127.0.0.1:{c['p_port']}",
                    '--decode-url',f"http://127.0.0.1:{c['d_port']}",
                    '--tp-size',str(c['p_tp']),'--num-layers',str(c['layers']),
                    '--mode','late','--request-timeout',str(c['request_timeout_s'])],env
    env['ASCEND_RT_VISIBLE_DEVICES']=c[role+'_devices']
    env['VLLM_HOST_IP']='127.0.0.1'
    env['VLLM_PORT']=env['MASTER_PORT']=str(c[role+'_dist_port'])
    for var in HCCL:
        if c.get(role+'_'+var.lower()): env[var]=c[role+'_'+var.lower()]
    transfer={'kv_connector':'KVReadyConnector','kv_role':'kv_both',
              'kv_connector_module_path':'ucm.integration.vllm.kvready_connector',
              'kv_connector_extra_config':{'UCM_CONFIG_FILE':str(Path(c['session'])/f'ucm-{role}.yaml')}}
    return cmd+['vllm.entrypoints.cli.main','serve',c['model'],'--served-model-name','e006',
                '--host','127.0.0.1','--port',str(c[role+'_port']),
                '--tensor-parallel-size',str(c[role+'_tp']),'--distributed-executor-backend','mp',
                '--dtype','bfloat16','--enforce-eager','--enable-prefix-caching','--block-size','128',
                '--max-model-len','4608','--max-num-batched-tokens','8192','--max-num-seqs','2',
                '--kv-cache-memory-bytes',str(int(c['kv_cache_gib']*1024**3)),
                '--kv-transfer-config',json.dumps(transfer)],env


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('role',choices=['p','d','proxy']);ap.add_argument('--config',required=True)
    ap.add_argument('--show',action='store_true');a=ap.parse_args()
    cmd,env=build(read_config(a.config),a.role)
    print(json.dumps({k:v for k,v in env.items() if k in ('ASCEND_RT_VISIBLE_DEVICES','MASTER_PORT','VLLM_PORT') or k.startswith('HCCL_')}))
    print(shlex.join(cmd),flush=True)
    if not a.show: os.execvpe(cmd[0],cmd,env)


if __name__=='__main__': main()
