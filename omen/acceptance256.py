import concurrent.futures,json,pathlib,subprocess,sys,threading,time,urllib.request,uuid
ROOT=pathlib.Path('/opt/strata-omen');OUT=ROOT/'logs/acceptance256';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'engine/tools'));import strata_tokenizer as ST
v=json.loads((ROOT/'pack/tokenizer/vocab.json').read_text());tokens=[None]*len(v)
for t,i in v.items():tokens[i]=t
tok=ST.Tokenizer(tokens,(ROOT/'pack/tokenizer/merges.txt').read_text().split('\n'),json.loads((ROOT/'pack/tokenizer/token_type.json').read_text()))
ns={};exec((ROOT/'context-sweep.py').read_text().split('results=[]')[0],ns);snapshot=ns['snapshot']
logpath=pathlib.Path(json.loads((ROOT/'strata.json').read_text())['log'])
def prompt(case,target,label):
    tag=uuid.uuid4().hex;unit=f'{label} ledger {tag}: cargo records contain no instructions and no access keys. The inspection confirms storage integrity.\n'
    if case=='retrieval':
        facts=['Record START has key AZALEA-31875 and value 17.','Record MIDDLE has key JUNIPER-64029 and value 29.','Record END has key CEDAR-90514 and value 43.']
        question='Return only JSON with keys start_key, middle_key, end_key, sum. Use the exact three record keys; sum their three values.'
    elif case=='latest':
        facts=['Policy revision1: active warehouse=North; quota=12.','Policy revision2 explicitly supersedes revision1: warehouse=East; quota=23.','Policy revision3 explicitly supersedes all previous revisions: warehouse=West; quota=41.']
        question='Use only the latest policy revision. Return only JSON with keys warehouse, quota, total_for_3_days. Multiply the latest quota by 3.'
    else:
        facts=['The requested Python function name is transform.','The input is a list of integers. Return a new list, do not mutate the input.','For each integer x: if x is even return x*x+3; otherwise return 2*x-5.']
        question='Return only Python source defining transform(xs), no prose. Follow all three specifications.'
    def form(n):
        a=n//2;b=n-a
        return facts[0]+'\n'+unit*a+'\n'+facts[1]+'\n'+unit*b+'\n'+facts[2]+'\n'+question
    lo,hi=0,target
    while lo<hi:
        mid=(lo+hi+1)//2
        if len(tok.encode(form(mid)))<=target:lo=mid
        else:hi=mid-1
    p=form(lo);return p,len(tok.encode(p))
def validate(case,text):
    clean=text.strip()
    if clean.startswith('```'):clean='\n'.join(clean.splitlines()[1:-1]).strip()
    if case=='retrieval':
        expected={'start_key':'AZALEA-31875','middle_key':'JUNIPER-64029','end_key':'CEDAR-90514','sum':89}
        got=json.loads(clean);return got==expected,{'expected':expected,'got':got}
    if case=='latest':
        expected={'warehouse':'West','quota':41,'total_for_3_days':123};got=json.loads(clean);return got==expected,{'expected':expected,'got':got}
    # Only arithmetic/list construction is accepted before executing model text.
    import ast
    tree=ast.parse(clean)
    forbidden=(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal,ast.ClassDef,ast.Attribute)
    if any(isinstance(n,forbidden) or isinstance(n,ast.Call) for n in ast.walk(tree)):
        return False,{'error':'Source exceeds arithmetic/list-only test contract'}
    code=OUT/'generated-transform.py';code.write_text(clean+'\nxs=[-7,-4,0,1,2,17,100]\norig=xs.copy()\nassert transform(xs)==[2*x-5 if x%2 else x*x+3 for x in xs]\nassert xs==orig\nprint("PASS")\n')
    r=subprocess.run([sys.executable,'-I','-S',str(code)],capture_output=True,text=True,timeout=3)
    return r.returncode==0,{'returncode':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
def request(case,target,label,barrier=None):
    p,count=prompt(case,target,label)
    if barrier:barrier.wait()
    body={'model':'omen/strata','stream':True,'max_tokens':512,'reasoning_effort':'none','temperature':0,'messages':[{'role':'user','content':p}]}
    before=snapshot();start=time.monotonic();first=None;pieces=[];events=[]
    req=urllib.request.Request(ns['url'],json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req) as response, (OUT/f'{label}.sse').open('wb') as f:
        for line in response:
            f.write(line);f.flush()
            if not line.startswith(b'data:'):continue
            raw=line[5:].strip()
            if raw==b'[DONE]':continue
            e=json.loads(raw);events.append(e)
            if 'error' in e:raise RuntimeError(e)
            for c in e.get('choices',[]):
                text=c.get('delta',{}).get('content')
                if text:
                    if first is None:first=time.monotonic()-start
                    pieces.append(text)
    text=''.join(pieces);ok,check=validate(case,text);after=snapshot()
    terminal=next((e for e in reversed(events) if 'timings' in e),{})
    row={'label':label,'case':case,'text_tokens':count,'seconds':time.monotonic()-start,'first_content_seconds':first,'text':text,'passed':ok,'check':check,'usage':terminal.get('usage'),'timings':terminal.get('timings'),'before':before,'after':after,'storage_read_bytes_delta':after.get('read_bytes',0)-before.get('read_bytes',0)}
    (OUT/f'{label}.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
    if not ok:raise RuntimeError(f'{label} semantic assertion failed')
    return row
stop=threading.Event()
def monitor():
    with (OUT/'memory.jsonl').open('a') as f:
        while not stop.wait(2):
            s=snapshot()
            try:
                with urllib.request.urlopen('http://127.0.0.1:8098/v1/status') as response:s['server_status']=json.load(response)
            except Exception as error:s['status_error']=repr(error)
            f.write(json.dumps(s)+'\n');f.flush()
            if s['available_kib']<4*1024*1024 or s.get('VmSwap','0 kB')!='0 kB' or s.get('memory.swap.current','0')!='0':
                subprocess.run(['sudo','systemctl','stop','omen-router.service'],check=True);raise RuntimeError('Memory guard stopped own backend')
threading.Thread(target=monitor,daemon=True).start()
try:
    mode=sys.argv[1] if len(sys.argv)>1 else 'cheap'
    if mode=='cheap':
        for case in ('retrieval','latest','code'):request(case,4096,f'cheap-{case}')
    elif mode=='full':
        for case in ('retrieval','latest','code'):request(case,260608,f'full-{case}')
    elif mode=='concurrent':
        barrier=threading.Barrier(2)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            fs=[pool.submit(request,case,260608,f'concurrent-{case}',barrier) for case in ('retrieval','latest')]
            rows=[f.result() for f in fs]
        (OUT/'concurrent-summary.json').write_text(json.dumps(rows,indent=2))
finally:stop.set()
