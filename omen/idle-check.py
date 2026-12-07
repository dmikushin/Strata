import ast
import contextlib
import datetime
import glob
import http.client
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

path=pathlib.Path('/opt/strata-omen/ollama-dflash-router')
ns={'__name__':'router_probe','__file__':str(path)}
exec(compile(path.read_text(),str(path),'exec'),ns)
config=json.loads(pathlib.Path('/opt/strata-omen/models.json').read_text())[0]
cls=ns['BackendSupervisor']
supervisor=cls('strata', ns['Upstream']('127.0.0.1:8098'), '/opt/strata-omen/strata-server', True, 600)
parent=supervisor.backend_pid()
children=[p.name for p in pathlib.Path('/proc').iterdir() if p.name.isdigit() and (p/'cmdline').exists() and (p/'cmdline').read_bytes().startswith(b'/opt/strata-omen/engine-q4/build-q4lite/strata\0')]
assert parent and len(children)==1, (parent,children)
print('Own backend Python PID',parent,'C++ PID',children[0],flush=True)
start=time.monotonic()
assert supervisor.stop('controlled eviction verification')
assert not pathlib.Path('/proc/'+children[0]).exists(), 'C++ child survived eviction'
print('PASS: both processes gone after', round(time.monotonic()-start,2),'seconds',flush=True)
