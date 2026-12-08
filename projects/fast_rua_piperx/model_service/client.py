"""Shared Fast-RUA model endpoint for real and observation sessions."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import urllib.request

HERE = Path(__file__).resolve().parent
MODEL = os.environ.get('FAST_RUA_MODEL', 'fast-rua-qwen27b-real')
API_BASE = os.environ.get('FAST_RUA_API_BASE', 'http://127.0.0.1:48710/v1')
SSH_HOST = os.environ.get('FAST_RUA_SSH_HOST', 'h200-llm1')


def tool_schema():
    return json.loads((HERE/'tools.json').read_text(encoding='utf-8'))


def infer(body, api_base=API_BASE, ssh_host=SSH_HOST, timeout=180, direct=False):
    endpoint = api_base.rstrip('/') + '/chat/completions'
    payload = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
    if direct:
        request = urllib.request.Request(endpoint, data=payload, headers={
            'Content-Type': 'application/json', 'Authorization': 'Bearer dummy'})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=timeout) as response:
            return json.load(response)
    worker = (HERE / 'remote_request.py').read_text(encoding='utf-8')
    command = shlex.join(['python3', '-c', worker, endpoint, str(timeout)])
    result = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                             '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=15',
                             '-o', 'ServerAliveCountMax=4', ssh_host, command],
                            input=payload, capture_output=True, timeout=timeout + 30)
    if result.returncode:
        raise RuntimeError('H200 inference request failed: ' + result.stderr.decode('utf-8', errors='replace')[-3000:])
    return json.loads(result.stdout)
