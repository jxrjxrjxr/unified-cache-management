"""Prepare frozen inputs, file paths and service settings using CPU resources."""
import argparse
import ctypes
import json
from pathlib import Path
import shutil
import sys
from common import ROOT, HCCL, devices, validate, write_json, git, check_ports


def native_check():
    path=ROOT/'ucm/store/cache/libcachestore.so'
    lib=ctypes.CDLL(str(path))
    marker=lib.UcmCacheBackendCompletionVersion
    marker.restype=ctypes.c_int
    if marker()!=1: raise ValueError('Build the E006 Cache library before preparation')
    return str(path.resolve())


def service_configs(c):
    import yaml
    for role in ('p','d'):
        config={'ucm_connectors':[{'ucm_connector_name':'UcmPipelineStore','ucm_connector_config':{
            'store_pipeline':'Cache|Posix','storage_backends':c['storage_dir'],
            'cache_buffer_capacity_gb':c['cache_buffer_gb'],'cache_wait_backend':True,
            'cache_load_backend_only':True,'share_buffer_enable':False,'posix_io_engine':'psync',
            'io_direct':False,'posix_gc_enable':False}}],
            'use_layerwise':True,'enable_event_sync':True,'persist_token_threshold':0,
            'kvready':{'role':role,'control_url':f"http://127.0.0.1:{c['proxy_port']}",'timeout':c['request_timeout_s']}}
        (Path(c['session'])/f'ucm-{role}.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--session',required=True);ap.add_argument('--model',default='/home/models/Qwen3-4B')
    ap.add_argument('--storage-dir');ap.add_argument('--p-devices',default='6');ap.add_argument('--d-devices',default='7')
    for k,d in [('p-port',8100),('d-port',8200),('proxy-port',8300),('p-dist-port',29500),('d-dist-port',29600)]:ap.add_argument('--'+k,type=int,default=d)
    for r in ('p','d'):
        for v in HCCL:ap.add_argument('--'+r+'-'+v.lower().replace('_','-'),default='')
    ap.add_argument('--d-prefetch',choices=['off','on','both'],default='both')
    ap.add_argument('--npu-budget-s',type=float,default=180)
    ap.add_argument('--cleanup-s',type=float,default=15)
    ap.add_argument('--request-timeout-s',type=float,default=30)
    ap.add_argument('--cache-buffer-gb',type=int,default=1)
    ap.add_argument('--kv-cache-gib',type=float,default=2)
    a=ap.parse_args();c=vars(a)
    session=Path(c['session']).resolve();model=Path(c['model']).resolve()
    c.update(session=str(session),model=str(model),root=str(ROOT),python=sys.executable,
             p_tp=len(devices(c['p_devices'])),d_tp=len(devices(c['d_devices'])),
             storage_dir=str(Path(c['storage_dir']).resolve() if c['storage_dir'] else session/'cache'))
    validate(c);check_ports(c)
    if session.exists() or Path(c['storage_dir']).exists():raise ValueError('Choose fresh session and storage directories')
    model_config=json.loads((model/'config.json').read_text())
    if model_config.get('model_type')!='qwen3':raise ValueError('Use the Qwen3-4B model selected in the plan')
    heads=model_config['num_key_value_heads'];dim=model_config['head_dim'];c['layers']=model_config['num_hidden_layers']
    if heads%c['p_tp']:raise ValueError('KV heads must divide evenly across the selected TP')
    token_bytes=4*c['layers']*heads*dim
    c['kv_bytes_per_token']=token_bytes
    c['native_cache']=native_check();c['commit']=git('rev-parse','HEAD')
    c['diff']=git('diff','HEAD','--','ucm','docs/kvready_e006','test/kvready_e006')
    if c['diff']:raise ValueError('Use the delivered committed E006 source for measurement')
    c['storage_budget_bytes']=int(22*4224*token_bytes*1.25)
    storage_parent=Path(c['storage_dir']).parent
    if storage_parent==session:storage_parent=session.parent
    if not storage_parent.exists():raise ValueError('Create the selected storage parent before preparation')
    if shutil.disk_usage(storage_parent).free<c['storage_budget_bytes']:raise ValueError('Provide the estimated free storage capacity')
    sys.path.insert(0,str(ROOT/'test/kvready_e006'))
    from workload import make_manifest
    manifest=make_manifest(model)
    session.mkdir();Path(c['storage_dir']).mkdir()
    service_configs(c)
    write_json(session/'manifest.json',manifest);write_json(session/'config.json',c)
    weight_meta=model/'model.safetensors.index.json'
    weights=json.loads(weight_meta.read_text()).get('metadata',{}).get('total_size',8_000_000_000) if weight_meta.exists() else 8_000_000_000
    write_json(session/'budget.json',{'weight_bytes':weights,'tp':c['p_tp'],
        'estimated_weights_per_card':weights/c['p_tp'],'two_request_kv_bytes_per_card':2*4128*token_bytes/c['p_tp'],
        'allocated_kv_bytes_per_card':c['kv_cache_gib']*1024**3,'workspace_reserve_bytes_per_card':3*1024**3,
        'storage_bytes':c['storage_budget_bytes'],'host_buffer_gib_per_worker':c['cache_buffer_gb'],
        'scope':'admission estimate; runtime allocation and available card memory checked at startup'})
    print('CONFIG_READY '+str(session/'config.json'))


if __name__=='__main__':main()
