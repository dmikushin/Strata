import json,pathlib,subprocess
r=pathlib.Path('/opt/strata-omen'); out=r/'logs/acceptance256';out.mkdir(exist_ok=True)
p=r/'models.json'; original=p.read_bytes();backup=out/'models-before.json'
if not backup.exists():backup.write_bytes(original)
d=json.loads(original)
mine=[x for x in d if 'omen/strata' in x['names']]
if not mine: raise SystemExit('accept-init: models.json has no model named omen/strata')
wrong=[x for x in mine if x.get('context')!=1048576]
if not wrong:
    print('accept-init: context is 1048576 for', [x['names'][0] for x in mine], '- nothing to change')
else:
    for x in wrong: x['context']=1048576
    p.write_text(json.dumps(d,indent=2)+'\n')
    subprocess.run(['sudo','systemctl','restart','omen-router.service'],check=True)
    print('Router registry context set to 1048576; only own router restarted')
