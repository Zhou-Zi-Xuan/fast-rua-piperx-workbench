"""Executed on H200 over SSH stdin; forwards one request to its local inference gateway."""
import sys
import urllib.error
import urllib.request

endpoint, timeout = sys.argv[1], float(sys.argv[2])
request = urllib.request.Request(endpoint, data=sys.stdin.buffer.read(), headers={
    'Content-Type': 'application/json', 'Authorization': 'Bearer dummy'})
try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        sys.stdout.buffer.write(response.read())
except urllib.error.HTTPError as exc:
    sys.stderr.write(f'HTTP {exc.code}: ' + exc.read().decode('utf-8', errors='replace')[:3000])
    raise SystemExit(1)
