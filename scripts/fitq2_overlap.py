# SPDX-License-Identifier: AGPL-3.0-only
"""Measure simultaneous streaming for independent prompts on a local API."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
from urllib.request import Request, urlopen


def stream(endpoint, model, tokens, output, ready):
    request = Request(endpoint.rstrip('/') + '/v1/completions', headers={'Content-Type': 'application/json'},
                      data=json.dumps(dict(model=model, prompt=tokens, max_tokens=output, temperature=0,
                                           stream=True, ignore_eos=True)).encode())
    ready.wait()
    start = time.monotonic()
    first = last = None
    finish = None
    with urlopen(request, timeout=7200) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            payload = line[6:].strip()
            if payload == b'[DONE]':
                break
            chunk = json.loads(payload)
            if 'error' in chunk:
                raise RuntimeError(str(chunk['error']))
            for choice in chunk.get('choices', []):
                if choice.get('text'):
                    last = time.monotonic()
                    if first is None:
                        first = last
                if choice.get('finish_reason'):
                    finish = choice['finish_reason']
    if first is None or finish != 'length':
        raise RuntimeError(f'Expected a length-limited generation with visible output, got {finish}')
    return start, first, last


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('prompts', type=Path, help='JSONL of independent, prescored token-id arrays')
    p.add_argument('--context', type=int, default=1048576)
    p.add_argument('--parallel', type=int, default=16)
    p.add_argument('--output', type=int, default=128)
    p.add_argument('--endpoint', default='http://127.0.0.1:18000')
    p.add_argument('--model', default='deepseek-v4.1-flash-1214')
    a = p.parse_args()
    prompts = [json.loads(s) for s in a.prompts.read_text().splitlines() if s.strip()]
    if not 1 <= a.parallel <= 16 or a.output < 2 or a.context <= a.output:
        p.error('Invalid slot or output budget')
    if len(prompts) != a.parallel or any(not isinstance(q, list) or len(q) != a.context-a.output
                                         or not all(type(t) is int and t >= 0 for t in q) for q in prompts):
        p.error('Provide one token array of length context minus output per slot')
    if len({tuple(q[:128]) for q in prompts}) != a.parallel:
        p.error('Prompts must differ in the first cache block')
    ready = threading.Barrier(a.parallel)
    workers = ThreadPoolExecutor(max_workers=a.parallel)
    with workers:
        times = [workers.submit(stream, a.endpoint, a.model, q, a.output, ready) for q in prompts]
        runs = [f.result() for f in times]
    overlap = min(last for _, _, last in runs) - max(first for _, first, _ in runs)
    print(json.dumps(dict(slots=a.parallel, context=a.context, completed=len(runs),
                          all_decode_overlap_seconds=max(0, overlap),
                          ttft_seconds=[first-start for start, first, _ in runs]), indent=2))
    return 0 if overlap > 0 else 2


if __name__ == '__main__':
    raise SystemExit(main())
