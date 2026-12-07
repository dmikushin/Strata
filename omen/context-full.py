import json,pathlib,sys,time,urllib.request,subprocess
sys.path.insert(0,'/opt/strata-omen/engine/tools')
import strata_tokenizer as ST
root=pathlib.Path('/opt/strata-omen'); out=root/'logs/context'
v=json.loads((root/'pack/tokenizer/vocab.json').read_text()); tokens=[None]*len(v)
for t,i in v.items():tokens[i]=t
tok=ST.Tokenizer(tokens,(root/'pack/tokenizer/merges.txt').read_text().split('\n'),json.loads((root/'pack/tokenizer/token_type.json').read_text()))
ctx=int(sys.argv[1]); target=ctx-1024
prefix='Archive verification: remember the access code ORCHID-74921.\n'
suffix='\nReturn the access code stated at the beginning, then explain in 100 words why archive checks matter.'
unit='The harbour records describe shipments, tides and inventory checks. Every crate has a unique reference.\n'
lo,hi=0,target
while lo<hi:
    mid=(lo+hi+1)//2; n=len(tok.encode(prefix+unit*mid+suffix))
    if n<=target:lo=mid
    else:hi=mid-1
prompt=prefix+unit*lo+suffix; count=len(tok.encode(prompt))
print(json.dumps({'context':ctx,'text_tokens':count,'target':target,'bytes':len(prompt.encode())}),flush=True)
if '--construct-only' in sys.argv:sys.exit(0)
spec={};exec((root/'context-sweep.py').read_text().split('results=[]')[0],spec)
pre=spec['snapshot']()
body={'model':'omen/strata','stream':True,'max_tokens':256,'reasoning_effort':'none','temperature':0,'messages':[{'role':'user','content':prompt}]}
res=spec['request'](body,out/f'full-{ctx}.sse');post=spec['snapshot']()
row={'context':ctx,'text_tokens':count,'result':res,'before':pre,'after':post,'storage_read_bytes_delta':post['read_bytes']-pre['read_bytes'],'recall_ok':'ORCHID-74921' in res['text']}
(out/f'full-{ctx}.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
if post.get('VmSwap')!='0 kB' or post['available_kib']<4*1024*1024:raise SystemExit('Memory acceptance failed')
