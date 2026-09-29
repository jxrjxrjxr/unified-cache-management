"""Supervise one NPU occupancy window, then summarize with CPU resources."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from common import ROOT, read_config, write_json, check_ports, git
from launch import build
from prepare import native_check, service_configs


class Supervisor:
    def __init__(self, cleanup_s):
        self.children=[];self.lock=threading.RLock();self.stopping=False
        self.stop_event=threading.Event();self.cleanup_s=cleanup_s;self.cleanup='pending'

    def spawn(self,command,env,log):
        with self.lock:
            if self.stopping:raise TimeoutError('Occupancy budget entered cleanup')
            p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            self.children.append(p)
            return p

    def stop(self):
        with self.lock:
            if self.stopping:return
            self.stopping=True
            children=list(self.children)
        start=time.monotonic()
        for p in reversed(children):
            try:os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError:pass
        # All groups share one cleanup deadline, including workers whose parent exited.
        grace=start+max(0,self.cleanup_s-5)
        while time.monotonic()<grace and any(group_alive(p.pid) for p in children):time.sleep(.1)
        for p in reversed(children):
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        end=start+self.cleanup_s
        for p in children:
            try:p.wait(timeout=max(.01,end-time.monotonic()))
            except subprocess.TimeoutExpired:pass
        self.cleanup='complete' if all(not group_alive(p.pid) for p in children) else 'attention'
        self.stop_event.set()


def group_alive(pid):
    try:os.killpg(pid,0);return True
    except ProcessLookupError:return False


def healthy(url):
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url,timeout=.5) as response:return response.status==200
    except Exception:return False


def summary(result,c):
    lines=[f"RUN status={result['status']} stage={result.get('stage','complete')} formal={result.get('formal_completed',0)} occupancy_s={result.get('occupancy_s',0):.2f}"]
    groups=result.get('groups',{}) if result['status']=='complete' else {}
    lines.append('PERF '+' '.join(f"{m}_ttft_ms={g['median_ttft_ms']:.3f}" for m,g in groups.items())+f" paired_gain_ms={result.get('median_paired_gain_ms','pending')}")
    pf=result.get('prefetch',{}) if result['status']=='complete' else {}
    lines.append('PREFETCH '+' '.join(f"{m}_early_bytes={v['early_complete_bytes']} {m}_remaining_ms={v['median_remaining_wait_ms']:.3f}" for m,v in pf.items()))
    lines.append(f"RELEASE processes={result.get('cleanup','pending')} device_check={result.get('device_release','pending')} p={c['p_devices']} d={c['d_devices']}")
    if result.get('error'):lines.append('DETAIL '+result['error'].replace('\n',' ')[:220])
    return '\n'.join(lines)+'\n'


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',required=True)
    ap.add_argument('--d-prefetch',choices=['off','on','both']);a=ap.parse_args();c=read_config(a.config)
    if a.d_prefetch:c['d_prefetch']=a.d_prefetch
    if os.name!='posix':raise SystemExit('Run the occupancy window in the existing Linux container')
    session=Path(c['session']);check_ports(c);native_check()
    if git('rev-parse','HEAD')!=c['commit'] or git('diff','HEAD','--','ucm','docs/kvready_e006','test/kvready_e006'):
        raise ValueError('Prepare again from the delivered committed source')
    service_configs(c)
    (session/'run.started').open('x').close()
    effective=session/'effective-config.json';write_json(effective,c)
    supervisor=Supervisor(c['cleanup_s']);logs=[];commands={};envs={};started=None;watcher=None
    result={'status':'failed','stage':'startup'}
    for role in ('p','d','proxy'):
        commands[role],envs[role]=build(c,role)
    write_json(session/'runtime.json',{'commit':c['commit'],'commands':commands,
        'environment':{r:{k:v for k,v in env.items() if k in ('ASCEND_RT_VISIBLE_DEVICES','VLLM_PORT','MASTER_PORT') or k.startswith('HCCL_')} for r,env in envs.items()}})
    try:
        started=time.monotonic();deadline=started+c['npu_budget_s']-c['cleanup_s']
        watcher=threading.Timer(max(0,deadline-time.monotonic()),supervisor.stop);watcher.daemon=True;watcher.start()
        services=[]
        for role in ('proxy','p','d'):
            log=(session/f'{role}.log').open('w',encoding='utf-8');logs.append(log)
            services.append(supervisor.spawn(commands[role],envs[role],log))
        write_json(session/'pids.json',{'groups':[p.pid for p in supervisor.children]})
        urls=[f"http://127.0.0.1:{c[r+'_port']}/health" for r in ('p','d')]+[f"http://127.0.0.1:{c['proxy_port']}/healthcheck"]
        while not all(healthy(u) for u in urls):
            if supervisor.stopping:raise TimeoutError('Startup reached the total occupancy deadline')
            if any(p.poll() is not None for p in services):raise RuntimeError('A service exited during startup')
            time.sleep(.25)
        result['startup_s']=time.monotonic()-started;result['stage']='packet'
        print('SERVICES_READY',flush=True)
        log=(session/'benchmark.log').open('w',encoding='utf-8');logs.append(log)
        p=supervisor.spawn([c['python'],str(ROOT/'test/kvready_e006/benchmark.py'),'--config',str(effective),'--deadline',str(deadline)],envs['proxy'],log)
        write_json(session/'pids.json',{'groups':[p.pid for p in supervisor.children]})
        while p.poll() is None:
            if supervisor.stopping:raise TimeoutError('Packet reached the total occupancy deadline')
            if any(s.poll() is not None for s in services):raise RuntimeError('A service exited during the packet')
            time.sleep(.1)
        if (session/'result.json').exists():
            result.update(json.loads((session/'result.json').read_text()))
        else:raise RuntimeError('Read benchmark.log for the first packet error')
        if p.returncode and result['status']=='packet_complete':raise RuntimeError('Benchmark exit and result must agree')
        if supervisor.stopping:raise TimeoutError('Packet reached the total occupancy deadline')
    except (Exception,KeyboardInterrupt) as exc:
        result.update(status='budget_exhausted' if isinstance(exc,TimeoutError) else 'failed',error=f'{type(exc).__name__}: {exc}')
    finally:
        if watcher:watcher.cancel()
        supervisor.stop();supervisor.stop_event.wait(c['cleanup_s']+.5)
        result['cleanup']=supervisor.cleanup
        result['occupancy_s']=time.monotonic()-started if started else 0
        for log in logs:log.close()
        if supervisor.cleanup!='complete':result['status']='release_attention'
        # Device telemetry is evidence for human confirmation; process exit is recorded separately.
        try:
            probe=subprocess.run(['npu-smi','info'],capture_output=True,text=True,timeout=5)
            (session/'device-after.txt').write_text(probe.stdout+probe.stderr,encoding='utf-8')
            result['device_release']='inspect_device_after' if probe.returncode==0 else 'inspect_manually'
        except (OSError,subprocess.TimeoutExpired):result['device_release']='inspect_manually'
        raw=session/'requests.jsonl'
        if raw.exists():
            rows=[]
            for line in raw.read_text(encoding='utf-8').splitlines():
                try:rows.append(json.loads(line))
                except ValueError:pass
            result['formal_completed']=sum(r.get('phase')=='formal' and r.get('status')=='complete' for r in rows)
            if result['status']=='packet_complete' and result['cleanup']=='complete':
                try:
                    sys.path.insert(0,str(ROOT/'test/kvready_e006'))
                    from benchmark import report
                    events=json.loads((session/'events.json').read_text(encoding='utf-8'))
                    result.update(report([r for r in rows if r.get('phase')=='formal'],c['d_prefetch'],events['tasks']))
                    result['stage']='complete'
                except Exception as exc:
                    result.update(status='failed',stage='report',error=f'{type(exc).__name__}: {exc}')
        write_json(session/'outcome.json',result)
        text=summary(result,c);(session/'summary.txt').write_text(text,encoding='utf-8');print(text,end='')
    return 0 if result['status']=='complete' else 1


if __name__=='__main__':raise SystemExit(main())
