import json,pathlib,subprocess
r=pathlib.Path('/opt/strata-omen'); out=r/'logs/acceptance256';out.mkdir(exist_ok=True)
p=r/'models.json'; original=p.read_bytes();backup=out/'models-before.json'
if not backup.exists():backup.write_bytes(original)
d=json.loads(original)
mine=[x for x in d if 'omen/strata' in x['names']]
if not mine: raise SystemExit('accept-init: models.json has no model named omen/strata')
wrong=[x for x in mine if x.get('context')!=262144]
if not wrong:
    print('accept-init: context is 262144 for', [x['names'][0] for x in mine], '- nothing to change')
else:
    for x in wrong: x['context']=262144
    p.write_text(json.dumps(d,indent=2)+'\n')
    subprocess.run(['sudo','systemctl','restart','omen-router.service'],check=True)
    print('Router registry context set to 262144; only own router restarted')
