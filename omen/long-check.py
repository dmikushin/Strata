import json
import pathlib
import time
import urllib.request
pid = next(p for p in pathlib.Path('/proc').iterdir() if p.name.isdigit() and (p/'cmdline').exists() and (p/'cmdline').read_bytes().startswith(b'/opt/strata-omen/engine-q4/build-q4lite/strata\0'))
def io():
    return int(dict(line.split(': ',1) for line in (pid/'io').read_text().splitlines())['read_bytes'])
for index in range(3):
    prompt = '\n'.join(f'Archive {index}, record {n}: the harbour shipment contains {n%37} crates and has reference Z{index}-{n}.' for n in range(150))
    body = {'model':'omen/strata', 'stream':False, 'max_tokens':256, 'reasoning_effort':'none', 'temperature':0,
            'messages':[{'role':'user','content':prompt+'\nExplain why archival references must remain unique in 200 words.'}]}
    before = io()
    start = time.monotonic()
    request=urllib.request.Request('http://127.0.0.1:11434/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=900) as r: result=json.load(r)
    text=result['choices'][0]['message'].get('content','')
    assert text, result
    print(json.dumps({'sample':index,'elapsed':time.monotonic()-start,'storage_read_bytes':io()-before,'usage':result.get('usage'),'timings':result.get('timings'),'text_prefix':text[:80]}),flush=True)
