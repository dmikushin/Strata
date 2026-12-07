import json,pathlib
r=pathlib.Path('/opt/strata-omen');out=r/'logs/acceptance256'
rows=[json.loads(p.read_text()) for p in sorted(out.glob('full-*.json'))+sorted(out.glob('concurrent-*.json')) if p.name!='concurrent-summary.json']
mem=[json.loads(x) for x in (out/'memory.jsonl').read_text().splitlines()]
engine=pathlib.Path(json.loads((r/'strata.json').read_text())['log']).read_text()
blob_lines=[x for x in engine.splitlines() if 'blob reads from the file' in x]
s={'tasks':[{'label':x['label'],'passed':x['passed'],'prompt_tokens':x['usage']['prompt_tokens'],'cached_tokens':x['usage']['prompt_tokens_details']['cached_tokens'],'elapsed':x['seconds'],'first_content':x['first_content_seconds'],'timings':x['timings'],'storage_read_bytes_delta':x['storage_read_bytes_delta']} for x in rows], 'memory_samples':len(mem),'minimum_available_gib':min(x['available_kib'] for x in mem)/1048576,'maximum_rss_gib':max(int(x.get('VmRSS','0 kB').split()[0]) for x in mem)/1048576,'swap_values':sorted(set(x.get('VmSwap','0 kB') for x in mem)),'cgroup_swap_values':sorted(set(x.get('memory.swap.current','0') for x in mem)), 'inflight_max':max(x.get('server_status',{}).get('activity',{}).get('in_flight',0) for x in mem),'engine_serving_slots':sorted(set(x.get('server_status',{}).get('concurrency',{}).get('serving',0) for x in mem)),'expert_file_reads_lines':blob_lines[-10:]}
assert all(x['passed'] for x in rows)
assert all('0 blob reads from the file' in x for x in blob_lines)
assert s['swap_values']==['0 kB'] and s['cgroup_swap_values']==['0']
(out/'summary.json').write_text(json.dumps(s,indent=2));print(json.dumps(s),flush=True)
