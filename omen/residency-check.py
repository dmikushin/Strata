import json
import pathlib
import urllib.request

root = pathlib.Path('/proc')
processes = []
for path in root.iterdir():
    if not path.name.isdigit():
        continue
    try:
        args = (path / 'cmdline').read_bytes().split(b'\0')
        if args[0] == b'/opt/strata-omen/engine-q4/build-q4lite/strata':
            processes.append(path)
    except (OSError, IndexError):
        continue
if len(processes) != 1:
    raise SystemExit(f'residency check: expected one engine, found {len(processes)}')
process = processes[0]
keys = {'VmRSS', 'VmHWM', 'VmLck', 'VmSwap'}
print('Engine PID:', process.name)
for line in (process / 'status').read_text().splitlines():
    if line.split(':')[0] in keys:
        print(line)
print('I/O snapshot:')
print((process / 'io').read_text())
print('Host memory:')
for line in (root / 'meminfo').read_text().splitlines():
    if line.split(':')[0] in {'MemAvailable', 'MemTotal', 'SwapFree'}:
        print(line)
with urllib.request.urlopen('http://127.0.0.1:8098/health') as response:
    print('Health:', json.load(response))
