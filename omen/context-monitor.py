import json,pathlib,time,subprocess
root=pathlib.Path('/opt/strata-omen'); out=root/'logs/context'; ns={};exec((root/'context-sweep.py').read_text().split('results=[]')[0],ns)
with (out/'full-262144-memory.jsonl').open('a') as f:
    while not (out/'full-262144.json').exists():
        s=ns['snapshot']();f.write(json.dumps(s)+'\n');f.flush()
        if s['available_kib']<4*1024*1024 or s.get('VmSwap','0 kB')!='0 kB':
            print('Memory guard: stopping own router to preserve host headroom',json.dumps(s),flush=True)
            subprocess.run(['sudo','systemctl','stop','omen-router.service'],check=True);break
        time.sleep(2)
