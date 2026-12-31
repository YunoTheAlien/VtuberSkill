"""A new character: one oc.json with the rows that nearly every character has, and first guesses for axis, unit and heights.

Everything it writes is a guess to be checked against the picture (oc.py view with a grid); rows without "cut" are left out until they get strokes."""
import filecmp, json, math, os, shutil
import numpy as np
from . import measure
from .config import ASSETS
from .picture import imread


def figure(a):
    """what is not background: from alpha, else from the colour of the picture's border"""
    if a[..., 3].min() < .5:
        return a[..., 3] > .5
    b = np.concatenate([a[:4, :, :3].reshape(-1, 3), a[:, :4, :3].reshape(-1, 3), a[:, -4:, :3].reshape(-1, 3)])
    return np.abs(a[..., :3] - np.median(b, 0)).max(-1) > .06


def mirror(a, m, top, H, cx, most=.06):
    """axis of the head: the line about which the upper part of the figure looks most like its own mirror image, to a quarter px. Half a px off already
    leaves light fringes on every mirrored part"""
    n = int(.17 * H)
    g = np.where(m[top:top + n], a[top:top + n, :, :3] @ np.array([.3, .59, .11]), 1.).astype(np.float32)
    w = m[top:top + n].astype(np.float32)
    X = np.arange(g.shape[1], dtype=float)

    def off(c):
        i = 2 * c - 1 - X                                           # pixel centres lie at half px
        j = np.clip(np.floor(i).astype(int), 0, len(X) - 2)
        f = (i - j).clip(0, 1)
        q = lambda v: v[:, j] * (1 - f) + v[:, j + 1] * f
        u = np.maximum(w, q(w))
        return float((np.abs(g - q(g)) * u).sum() / max(u.sum(), 1))
    r = np.arange(math.floor(cx - most * H), cx + most * H, 1.)
    b = r[int(np.argmin([off(c) for c in r]))]
    r = np.arange(b - 1.25, b + 1.3, .25)
    return float(r[int(np.argmin([off(c) for c in r]))])


def start(path, picture, views='', name=None):
    if os.path.exists(path):
        raise SystemExit(f'{path} exists; a new character gets a folder of its own')
    d = os.path.dirname(os.path.abspath(path))
    a = imread(picture)
    m = figure(a)
    y, x = np.nonzero(m)
    top, foot, H = int(y.min()), int(y.max()), int(y.max() - y.min())
    if min(top, a.shape[0] - 1 - foot, x.min(), a.shape[1] - 1 - x.max()) < 3:
        print('the figure touches the border of the picture: something may be cut off')
    r = x[(y > top) & (y < top + .14 * H)]
    cx = mirror(a, m, top, H, float((np.quantile(r, .02) + np.quantile(r, .98)) / 2))
    marks, unit, how = measure.read(a, m, cx)

    def rel(f):                                                     # a copy inside the folder: the character stays complete when it is moved, the original is only read
        os.makedirs(os.path.join(d, 'art'), exist_ok=True)
        q, i = os.path.join(d, 'art', os.path.basename(f)), 1
        while os.path.exists(q) and not filecmp.cmp(f, q, False):   # two pictures of one name
            i += 1
            q = os.path.join(d, 'art', f'{i} ' + os.path.basename(f))
        if not os.path.exists(q):
            shutil.copyfile(f, q)
        f = q
        return (f if os.path.splitdrive(f)[0].lower() != os.path.splitdrive(d)[0].lower() else os.path.relpath(f, d)).replace('\\', '/')

    c = dict(name=name or os.path.basename(d).split(' - ')[0], title=(name or os.path.basename(d).split(' - ')[0]) + ' 1', work='work',
             source=dict(neutral=dict(file=rel(picture), holes=[]), views={}), axis=round(cx, 1), unit=unit, marks=marks, texels=4)
    T = {}
    for q in filter(None, views.split(',')):                       # left=path@-30,right=path@30
        n, _, f = q.partition('=')
        f, _, at = f.rpartition('@')
        c['source']['views'][n] = rel(f)
        T[n] = dict(at=float(at), marks=f'views/{n}.json')
        os.makedirs(os.path.join(d, 'views'), exist_ok=True)
        with open(os.path.join(d, 'views', n + '.json'), 'w', encoding='utf8') as g:
            json.dump(dict(at=float(at), anchor=[], feet=[], behind=[], fields={}, strands={}, seeds={}), g, indent=1)
    if T:
        c['turns'] = T
    with open(os.path.join(ASSETS, 'starter.json'), encoding='utf8') as f:
        t = json.load(f)
    c.update({k: v for k, v in t.items() if k not in ('parts', '_about')})
    os.makedirs(d, exist_ok=True)
    L = [' ' + json.dumps(k) + ': ' + json.dumps(v, ensure_ascii=False) for k, v in c.items()]
    L.append(' "parts": [\n' + ',\n'.join('  ' + json.dumps(q, ensure_ascii=False) for q in t['parts']) + '\n ]')
    with open(path, 'w', encoding='utf8', newline='\n') as f:
        f.write('{\n' + ',\n'.join(L) + '\n}\n')
    look = os.path.join(d, 'work', 'look', 'start.png')
    measure.picture(a, marks, unit, cx, how, look)
    by = {}
    for n, h in how.items():
        by.setdefault(h, []).append(n)
    print(f'{path}: {len(t["parts"])} rows, axis {c["axis"]}, unit {c["unit"]}, marks {c["marks"]}')
    print('found by: ' + '; '.join(f'{h}: {", ".join(l)}' for h, l in by.items()))
    print(f'look at {look}: green lines were read from the picture, red ones are estimates. Correct the numbers in oc.json where a line lies wrong, close-ups with: oc.py view "{path}" --box ...')
