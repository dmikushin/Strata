import json, pathlib, subprocess, time, urllib.request, urllib.error
ROOT=pathlib.Path('/opt/strata-omen'); OUT=ROOT/'logs/context'; OUT.mkdir(exist_ok=True)
config=ROOT/'strata.json'; backup=OUT/'original-qwen4.json'
if not backup.exists() or b'engine-q4/build-q4lite/strata' not in backup.read_bytes():
    backup.write_bytes(config.read_bytes())
original=backup.read_bytes()
def snapshot():
    ps=[]
    for p in pathlib.Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try:
            if (p/'cmdline').read_bytes().startswith(b'/opt/strata-omen/engine-q4/build-q4lite/strata\0'): ps.append(p)
        except OSError: pass
    d={'time':time.time()}
    mem=dict(x.split(':',1) for x in pathlib.Path('/proc/meminfo').read_text().splitlines())
    d['available_kib']=int(mem['MemAvailable'].split()[0])
    if len(ps)==1:
        d['pid']=int(ps[0].name)
        status=dict(x.split(':',1) for x in (ps[0]/'status').read_text().splitlines())
        for k in ('VmRSS','VmHWM','VmLck','VmSwap'): d[k]=status.get(k,'').strip()
        io=dict(x.split(':',1) for x in (ps[0]/'io').read_text().splitlines()); d['read_bytes']=int(io['read_bytes'])
    d['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free','--format=csv,noheader'],text=True).strip()
    cg=pathlib.Path('/sys/fs/cgroup/system.slice/omen-router.service')
    for k in ('memory.peak','memory.events','memory.swap.current'):
        if (cg/k).exists(): d[k]=(cg/k).read_text().strip()
    return d
url='http://127.0.0.1:11434/v1/chat/completions'
def request(body,path):
    start=time.monotonic()
    req=urllib.request.Request(url,json.dumps(body).encode(),{'Content-Type':'application/json'})
    import socket
    for attempt in range(20):
        try:
            r=urllib.request.urlopen(req)
            break
        except urllib.error.URLError as exc:
            if not isinstance(exc.reason, ConnectionRefusedError): raise
            subprocess.run(['systemctl','is-active','omen-router.service'],check=True,stdout=subprocess.DEVNULL)
            time.sleep(0.1)
    else: raise RuntimeError('Router failed to listen after service restart')
    with r:
        pieces=[]
        with path.open('wb') as log:
            for line in r:
                log.write(line); log.flush()
                if not line.startswith(b'data:'): continue
                raw=line[5:].strip()
                if raw==b'[DONE]': continue
                e=json.loads(raw)
                if 'error' in e: raise RuntimeError(e)
                for c in e.get('choices',[]):
                    s=c.get('delta',{}).get('content')
                    if s: pieces.append(s)
    text=''.join(pieces)
    if not text: raise RuntimeError('No visible answer')
    return {'seconds':time.monotonic()-start,'text':text}
results=[]
try:
    for ctx in (65536,131072,196608,262144):
        subprocess.run(['sudo','systemctl','restart','omen-router.service'],check=True)
        d=json.loads(original); a=d['args']; a[a.index('--max-context')+1]=str(ctx)
        d['log']=str(OUT/f'engine-{ctx}.log'); config.write_text(json.dumps(d,indent=2))
        body={'model':'omen/strata','stream':True,'max_tokens':256,'reasoning_effort':'none','temperature':0,'messages':[{'role':'user','content':'Reply with exactly READY.'}]}
        row={'context':ctx}
        try:
            row.update(request(body,OUT/f'short-{ctx}.sse')); row['memory']=snapshot()
            log=pathlib.Path(d['log']).read_text()
            row['allocation_lines']=[x for x in log.splitlines() if any(s in x for s in ('cache auto:','pinned cache complement ready:','complement ready:','PLE table locked','VRAM free'))]
            row['startup_ok']=row['text'].strip()=='READY' and row['memory']['available_kib']>=4*1024*1024 and row['memory'].get('VmSwap')=='0 kB' and 'pinned cache complement ready:' in log and 'PLE table locked' in log
        except Exception as e:
            row['error']=repr(e); row['startup_ok']=False; row['memory']=snapshot()
        results.append(row); (OUT/'startup-results.json').write_text(json.dumps(results,indent=2)); print(json.dumps(row),flush=True)
        if not row['startup_ok']: break
finally:
    # The sweep rewrote the production config; put it back and give the router its own backend again.
    config.write_bytes(original)
    subprocess.run(['sudo','systemctl','restart','omen-router.service'],check=True)
    print('production config restored; router restarted',flush=True)
print('STARTUP SWEEP COMPLETE: full-depth verification still required',flush=True)
