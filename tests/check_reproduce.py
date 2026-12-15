"""Reproduction check: compare the results just made on this computer with the results committed in Git.

    python tests/check_reproduce.py

Run it in a fresh clone after the commands in README section 3 (panoramas, --exp all, the E9 check points).
Every file under results/ that Git tracks is compared with its committed version (HEAD):
    .json, .csv   numbers must agree within 1e-6 (relative); run times ("seconds") are skipped
    .png, .jpg    pixels are compared; the share of pixels that differ by more than 2 grey levels is shown
A file that was not made again is listed as missing.
"""
import csv, io, json, os, subprocess, sys
import numpy as np, cv2

SKIP_KEYS = {'seconds'}
TOL = 1e-6


def committed(path):
    r = subprocess.run(['git', 'show', f'HEAD:{path}'], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def same_value(a, b, where, diffs):
    fa, fb = num(a), num(b)
    if fa is not None and fb is not None and not isinstance(a, bool):
        if abs(fa - fb) > TOL * max(1.0, abs(fa), abs(fb)):
            diffs.append(f'{where}: {b} -> {a}')
        return
    if isinstance(a, str) and isinstance(b, str) and ('/' in a or '\\' in a):
        a, b = os.path.basename(a.replace('\\', '/')), os.path.basename(b.replace('\\', '/'))   # paths differ by folder
    if a != b:
        diffs.append(f'{where}: {b} -> {a}')


def walk(a, b, where, diffs):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in SKIP_KEYS:
                continue
            if k not in a or k not in b:
                diffs.append(f'{where}.{k}: only in one of the two')
            else:
                walk(a[k], b[k], f'{where}.{k}', diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f'{where}: length {len(b)} -> {len(a)}')
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f'{where}[{i}]', diffs)
    else:
        same_value(a, b, where, diffs)


def compare(path, old):
    ext = os.path.splitext(path)[1].lower()
    diffs = []
    if ext == '.json':
        walk(json.load(open(path, encoding='utf-8')), json.loads(old.decode('utf-8')), '', diffs)
    elif ext == '.csv':
        new_rows = list(csv.DictReader(open(path, encoding='utf-8', newline='')))
        old_rows = list(csv.DictReader(io.StringIO(old.decode('utf-8'))))
        walk(new_rows, old_rows, '', diffs)
    elif ext in ('.png', '.jpg', '.jpeg'):
        a = cv2.imread(path, cv2.IMREAD_COLOR)
        b = cv2.imdecode(np.frombuffer(old, np.uint8), cv2.IMREAD_COLOR)
        if a is None or b is None or a.shape != b.shape:
            return 'different', ['image size differs']
        share = float((np.abs(a.astype(int) - b.astype(int)).max(2) > 2).mean())
        return ('same' if share == 0 else 'different'), ([] if share == 0 else [f'{100 * share:.3f}% of pixels differ'])
    else:
        return ('same' if open(path, 'rb').read() == old else 'different'), []
    return ('same' if not diffs else 'different'), diffs


files = subprocess.run(['git', 'ls-files', 'results'], capture_output=True, text=True).stdout.split()
if not files:
    sys.exit('no tracked files under results/: run this inside the Git repository')
count = {'same': 0, 'different': 0, 'missing': 0}
report = []
for path in files:
    old = committed(path)
    if old is None:
        continue
    if not os.path.exists(path):
        count['missing'] += 1; report.append(('missing', path, [])); continue
    state, diffs = compare(path, old)
    count[state] += 1
    if state != 'same':
        report.append((state, path, diffs))

for state, path, diffs in report:
    print(f'[{state}] {path}')
    for d in diffs[:5]:
        print(f'      {d}')
    if len(diffs) > 5:
        print(f'      ... {len(diffs) - 5} more')
print(f"\n{len(files)} files: {count['same']} same, {count['different']} different, {count['missing']} missing")
print('REPRODUCED' if count['different'] == 0 and count['missing'] == 0 else 'see the list above')
