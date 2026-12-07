import json, pathlib, urllib.request, subprocess, secrets, os, datetime
root=pathlib.Path('/opt/strata-omen')
logs=root/'logs/graceful-restart'; logs.mkdir(exist_ok=True)
def run(*args): return subprocess.check_output(args,text=True)
status=json.load(urllib.request.urlopen('http://127.0.0.1:8098/v1/status'))
connections=run('ss','-Htn','sport = :11434').strip()
assert status['activity']['in_flight']==0 and not connections, (status['activity'],connections)
subprocess.run(['sudo','-n','true'],check=True)
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
backup=root/('ollama-dflash-router.before-graceful-'+stamp)
import shutil
shutil.copy2(root/'ollama-dflash-router',backup)
env=root/'router-admin.env'
fd=os.open(env,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
with os.fdopen(fd,'w') as f:f.write('DFLASH_ADMIN_TOKEN='+secrets.token_urlsafe(48)+'\n')
drop=logs/'admin-environment.conf'
drop.write_text('[Service]\nEnvironmentFile=/opt/strata-omen/router-admin.env\n')
subprocess.run(['sudo','-n','mkdir','-p','/etc/systemd/system/omen-router.service.d'],check=True)
subprocess.run(['sudo','-n','install','-m','644',str(drop),'/etc/systemd/system/omen-router.service.d/admin-environment.conf'],check=True)
os.replace(root/'ollama-dflash-router.reviewed-stage',root/'ollama-dflash-router')
subprocess.run(['sudo','-n','systemctl','daemon-reload'],check=True)
subprocess.run(['sudo','-n','systemctl','restart','omen-router'],check=True)
print(json.dumps({'backup':str(backup),'bootstrap_idle':status['activity'],'router':run('systemctl','show','omen-router','-p','MainPID','-p','ActiveState'),'environment_mode':oct(env.stat().st_mode&0o777)}))
