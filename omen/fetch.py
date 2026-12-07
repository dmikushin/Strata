import concurrent.futures
import hashlib
import json
import pathlib
import subprocess
import urllib.request

repo = 'unsloth/Qwen4-35B-A3B-GGUF'
root = pathlib.Path('/opt/strata-omen/models-q4')
wanted = [
    'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf',
    'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf',
    'MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf',
]
root.mkdir(parents=True, exist_ok=True)
with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}?blobs=true') as response:
    metadata = json.load(response)
revision = metadata['sha']
(root / 'source.json').write_text(json.dumps(metadata, indent=2))
by_name = {item['rfilename']: item for item in metadata['siblings']}
missing = [name for name in wanted if name not in by_name]
if missing:
    raise SystemExit(f'Strata fetch: {repo} does not publish {missing}')
print('source revision:', revision, flush=True)


def download(url, target, resume):
    command = ['curl', '--fail', '--silent', '--show-error', '--location', '--retry', '3', '--output', str(target)]
    if resume:
        command += ['--continue-at', '-']
    subprocess.run(command + [url], check=True)


def sha256_of(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name):
    item = by_name[name]
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f'https://huggingface.co/{repo}/resolve/{revision}/{name}'
    expected = (item.get('lfs') or {}).get('sha256')
    if not target.exists() or target.stat().st_size != item['size']:
        download(url, target, resume=True)
    size = target.stat().st_size
    if size != item['size']:
        raise RuntimeError(f'Strata fetch: {name} is {size} bytes, the repository publishes {item["size"]}')
    if not expected:
        print(name, 'size OK', size, 'no published SHA256', flush=True)
        return
    if sha256_of(target) == expected:
        print(name, 'size OK', size, 'SHA256 OK', flush=True)
        return
    # A file of the right size whose bytes differ was assembled wrongly (a resumed transfer that appended from
    # the wrong offset). Resuming it again would keep the bad bytes, so it is fetched once more from the start.
    print(name, 'checksum mismatch - fetching it again from the start', flush=True)
    target.unlink()
    download(url, target, resume=False)
    size = target.stat().st_size
    if size != item['size'] or sha256_of(target) != expected:
        raise RuntimeError(f'Strata fetch: {name} still does not match the published file after a fresh download')
    print(name, 'size OK', size, 'SHA256 OK after re-download', flush=True)


with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(fetch, wanted))
