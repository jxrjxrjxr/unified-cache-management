"""Configuration and CPU-only checks shared by E006 entry points."""
import json
import os
from pathlib import Path
import socket
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = '149a96aee094d1c2dcb366e1ef49688909914e12'
HCCL = ('HCCL_IF_BASE_PORT', 'HCCL_HOST_SOCKET_PORT_RANGE', 'HCCL_NPU_SOCKET_PORT_RANGE')


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def devices(value):
    parts = str(value).split(',')
    if len(parts) not in (1, 2) or any(not p.isdecimal() for p in parts):
        raise ValueError('Use one or two physical device IDs for each role')
    ids = [int(x) for x in parts]
    if len(set(ids)) != len(ids):
        raise ValueError('Select distinct physical IDs')
    return ids


def validate(c):
    p, d = devices(c['p_devices']), devices(c['d_devices'])
    if set(p) & set(d) or len(p) != len(d):
        raise ValueError('Use disjoint P/D cards with equal TP')
    for role, ids in [('p', p), ('d', d)]:
        if c[role + '_tp'] != len(ids):
            raise ValueError(role + '_tp must equal the selected device count')
    groups = []
    for key in ['p_port', 'd_port', 'proxy_port', 'p_dist_port', 'd_dist_port']:
        v = c[key]
        if type(v) is not int or not 1024 <= v <= 64900:
            raise ValueError('Ports use integers between 1024 and 64900')
        groups.append(set(range(v, v + (100 if 'dist' in key else 1))))
    if any(a & b for i,a in enumerate(groups) for b in groups[i+1:]):
        raise ValueError('Reserve disjoint service ports and 100-port internal ranges')
    if c['d_prefetch'] not in ('off', 'on', 'both'):
        raise ValueError('Select d_prefetch off, on or both')
    if not 30 <= c['npu_budget_s'] <= 180 or not 5 <= c['cleanup_s'] < c['npu_budget_s']:
        raise ValueError('Use a total NPU budget of 30..180 seconds with cleanup reserved')
    if not 0 < c['request_timeout_s'] <= 30:
        raise ValueError('Use a request timeout up to 30 seconds')
    if type(c['cache_buffer_gb']) is not int or c['cache_buffer_gb'] < 1 or c['kv_cache_gib'] < 1.25:
        raise ValueError('Provide integer GiB host buffers and at least 1.25 GiB device KV')
    # Explicit HCCL ranges use the official numeric range spelling.
    for role in ('p', 'd'):
        for var in HCCL:
            v = str(c.get(role + '_' + var.lower(), ''))
            if v:
                parts = v.split('-') if var.endswith('RANGE') else [v]
                if len(parts) not in (1,2) or any(not x.isdecimal() or not 1024 <= int(x) <= 65535 for x in parts):
                    raise ValueError('Use a numeric HCCL port or start-end range')
                if len(parts)==2 and int(parts[0])>int(parts[1]):
                    raise ValueError('HCCL range end must follow start')


def check_ports(c):
    for key in ('p_port','d_port','proxy_port','p_dist_port','d_dist_port'):
        for port in range(c[key], c[key] + (100 if 'dist' in key else 1)):
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def read_config(path):
    c = json.loads(Path(path).read_text(encoding='utf-8'))
    validate(c)
    return c
