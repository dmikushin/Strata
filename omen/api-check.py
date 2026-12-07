import argparse
import json
import pathlib
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument('--url', default='http://127.0.0.1:11434/v1/chat/completions')
parser.add_argument('--model', default='omen/strata')
parser.add_argument('--io-pid', type=int)
args = parser.parse_args()

def reads():
    if args.io_pid is None:
        return None
    return dict(line.split(': ', 1) for line in pathlib.Path(f'/proc/{args.io_pid}/io').read_text().splitlines())

for streaming in (False, True):
    body = {'model': args.model, 'stream': streaming, 'max_tokens': 256,
            'reasoning_effort': 'none', 'temperature': 0,
            'messages': [{'role': 'user', 'content': 'Reply with exactly READY.'}]}
    request = urllib.request.Request(args.url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    before = reads()
    started = time.monotonic()
    first = None
    with urllib.request.urlopen(request, timeout=900) as response:
        if not streaming:
            answer = json.load(response)
            text = answer['choices'][0]['message'].get('content', '')
        else:
            pieces = []
            for raw in response:
                line = raw.decode().strip()
                if not line.startswith('data:') or line[5:].strip() == '[DONE]':
                    continue
                event = json.loads(line[5:])
                for choice in event.get('choices', []):
                    part = choice.get('delta', {}).get('content')
                    if part:
                        if first is None:
                            first = time.monotonic() - started
                        pieces.append(part)
            text = ''.join(pieces)
    after = reads()
    if text.strip() != 'READY':
        raise RuntimeError(f'Omen API check: expected READY, got {text!r}')
    result = {'stream': streaming, 'text': text, 'seconds': time.monotonic()-started, 'first_content_seconds': first}
    if before is not None:
        result['storage_read_bytes_delta'] = int(after['read_bytes'])-int(before['read_bytes'])
    print(json.dumps(result), flush=True)
