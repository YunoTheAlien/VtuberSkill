"""Locks of hair and items (jacket, skirt, boots, tail, belt ...) for an image generator. Every lock swings on its own, so it has to be one complete object, also where others cover it in the
drawing. sheets() shows each lock alone: paint of the drawing kept, the predicted part flat and pale, the complete predicted outline around it.
A generator (or a person) paints the pale parts and smooths the shape; places.json tells where every lock belongs."""
import json, math, os, shutil
import numpy as np
import cv2
from .config import base, side
from .picture import imread, imwrite

GROUP = dict(crown=0, fringe=0, bang=0, flick=1, sidelock=1, hang=1, pigtail=1, nape=2, backhair=2)
PROMPT = ('Edit the first attached picture. It shows {n} separate locks of hair of one anime character on a plain background. They are parts of a layered model that moves, so every lock must be one complete object. '
          'The result is laid over the first picture afterwards: every lock keeps its place, its size, its direction and its overall outline. '
          'Finish every lock inside its dark outline. The pale flat areas were hidden below other hair and have no paint yet: continue the {hair}paint, the strand lines, the soft shading and the highlights of the painted part through them, '
          'so that each lock reads as one smooth piece from its rounded root to its pointed tip. No pale area is left. '
          'Redraw the outline of every lock as one clean, smooth, closed dark line of even thickness; small dents, steps and frayed spots are smoothed out. '
          '{style}Do not add, remove, join, turn or move locks, and do not add extra strands. No text, no numbers, no frame, no shadow on the background. '
          'Transparent background if possible, otherwise plain white. Square picture, largest size available.')
ITEM = ('torso', 'garment', 'arm', 'hand', 'leg', 'skirt', 'hoodback', 'hoodrim', 'hanging', 'animaltail', 'animalear', 'choker', 'neck')
ITEMS = ('Edit the first attached picture. It shows {n} of one anime character, alone on a plain background: {what}. {who}They are parts of a layered model that moves, so each one must be a complete object. '
         'The result is laid over the first picture afterwards: every piece keeps its place, its size, its direction and its overall outline. '
         'Finish every piece inside its dark outline. The pale flat areas were hidden behind something else and have no paint yet: continue the material, the folds, the seams, the pattern and the soft shading of the painted part through them. No pale area is left. '
         'Redraw the outline of every piece as one clean, smooth, closed dark line of even thickness. '
         '{style}Do not add, remove, join, turn or move pieces, no body and no other clothes behind them. No text, no numbers, no frame, no shadow on the background. '
         'Transparent background if possible, otherwise plain white. Square picture, largest size available.')


def items(oc, parts, only=None, least=.08):
    """pieces of clothing and body that hide something, left and right on one sheet. only: just these names, whatever they hide"""
    o = {}
    for n in oc.parts:
        p, c = parts.get(n), oc[n].get('cut') or {}
        if p is None or (only and n not in only and base(n) not in only):
            continue
        if not only:
            m = p['img'][..., 3] > .5
            if oc[n]['role'] not in ITEM or any(q in c for q in ('pick', 'draw', 'repeat', 'slat', 'poly', 'exact')) or m.sum() < .1 * (oc.unit * p['res']) ** 2 or hidden(oc, n, m.shape).sum() < least * m.sum():
                continue
        o.setdefault(base(n), []).append(n)
    return list(o.values())


def names(oc, parts, largest=2.2):
    """single locks in the order of the sheets: bangs, left side, right side, hair behind; masses of hair are left out"""
    o = []
    for n in oc.parts:
        p = parts.get(n)
        if p is None or oc[n]['role'] not in GROUP or p.get('tip') is None:
            continue
        h, w = np.array(p['img'].shape[:2]) / p['res']
        if min(h, w) < largest * oc.unit:
            o.append(n)
    g = lambda n: (GROUP[oc[n]['role']], 0 if GROUP[oc[n]['role']] == 0 else 1 if side(n) == 'r' else 0)
    q = {}
    for n in o:
        q.setdefault(g(n), []).append(n)
    return [q[k] for k in sorted(q)]


def said(n):
    """name of a part in words: "BootTrim.l" -> "boot trim (left side of the picture)\""""
    w = ''.join(' ' + q.lower() if q.isupper() else q for q in base(n)).strip()
    return w + {'l': ' (left side of the picture)', 'r': ' (right side of the picture)'}.get(side(n), '')


def split(groups, most):
    """groups -> sheets of at most `most` locks; what is left over of a group shares a sheet with the next one"""
    o = []
    for g in groups:
        while len(g) > most:
            o.append(g[:most])
            g = g[most:]
        if o and len(o[-1]) + len(g) <= most:
            o[-1] = o[-1] + g
        elif g:
            o.append(g)
    return o


def pack(size, S, gap):
    """places of rectangles (w, h in canonical px) on a square of S px in rows, with the largest common scale that fits
    -> scale, [(x, y) of the upper left corner in px]"""
    order = sorted(range(len(size)), key=lambda i: -size[i][1])

    def rows(s):
        o, x, y, h = [[]], gap, gap, 0
        for i in order:
            w_, h_ = size[i][0] * s + gap, size[i][1] * s + gap
            if x + w_ > S and o[-1]:
                y, x, h = y + h, gap, 0
                o.append([])
            o[-1].append(i)
            x, h = x + w_, max(h, h_)
            if x > S + .5:
                return None
        return o if y + h <= S else None
    lo, hi = .2, 12.
    for _ in range(40):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if rows(m) else (lo, m)
    R, at = rows(lo), [None] * len(size)
    H = [max(size[i][1] for i in r) * lo for r in R]
    fy = (S - sum(H)) / (len(R) + 1)
    y = fy
    for r, h in zip(R, H):
        fx = (S - sum(size[i][0] for i in r) * lo) / (len(r) + 1)
        x = fx
        for i in r:
            at[i] = (x, y + (h - size[i][1] * lo) / 2)
            x += size[i][0] * lo + fx
        y += h + fy
    return lo, at


def hidden(oc, n, shape):
    """mask of the predicted area of a part"""
    f = oc.data('hidden', n + '.png')
    if not os.path.exists(f):
        return np.zeros(shape, bool)
    m = imread(f)[..., 0] > .5
    return m if m.shape == tuple(shape) else np.zeros(shape, bool)


def look(p, hid, flat, ink, line):
    """straight alpha picture of a lock: drawn paint, predicted area flat (None: as painted by the cutter), closed outline (canonical px wide)"""
    a, r = np.asarray(p['img'], np.float32).copy(), p['res']
    c, q, st, _ = cv2.connectedComponentsWithStats((a[..., 3] > .1).astype(np.uint8), connectivity=8)
    if c > 2:                                                       # crumbs beside the lock
        a[..., 3] = np.where(np.isin(q, 1 + np.nonzero(st[1:, cv2.CC_STAT_AREA] > .03 * st[1:, cv2.CC_STAT_AREA].max())[0]), a[..., 3], 0)
    m = np.pad(a[..., 3] > .5, 1)
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] / r
    if flat is not None:
        a[..., :3] = np.where(hid[..., None], flat, a[..., :3])
        near = cv2.GaussianBlur(cv2.dilate(hid.astype(np.uint8), np.ones((r + 1, r + 1), np.uint8)).astype(np.float32), (0, 0), r * .3)
        w = line * (.6 + .4 * near)
        e = np.clip((w - d) * r / 1.5 + .5, 0, 1)[..., None]
        a[..., :3] = a[..., :3] * (1 - e) + ink * e
        a[..., 3] = np.maximum(a[..., 3], (d > 0) * 1.)
    return a


def lay(sheet, a, r, x, y, s):
    """picture with r px per canonical px onto the sheet at x, y with s px per canonical px"""
    f = s / r
    q = np.dstack([a[..., :3] * a[..., 3:], a[..., 3:]]).astype(np.float32)
    if f < 1:
        q = cv2.GaussianBlur(q, (0, 0), .42 / f)
    x0, y0 = int(math.floor(x)) - 1, int(math.floor(y)) - 1
    w, h = int(math.ceil(a.shape[1] * f)) + 3, int(math.ceil(a.shape[0] * f)) + 3
    M = np.array([[f, 0, x - x0 + (f - 1) / 2], [0, f, y - y0 + (f - 1) / 2]], np.float32)
    q = cv2.warpAffine(q, M, (w, h), flags=cv2.INTER_LINEAR)
    b = slice(max(0, y0), min(sheet.shape[0], y0 + h)), slice(max(0, x0), min(sheet.shape[1], x0 + w))
    q = q[b[0].start - y0:b[0].stop - y0, b[1].start - x0:b[1].stop - x0]
    sheet[b] = sheet[b] * (1 - q[..., 3:]) + (np.dstack([q[..., :3], q[..., 3:]]) if sheet.shape[2] == 4 else q[..., :3])


def sheets(oc, folder, style=None, size=1536, most=9, gap=34, line=1.4, single=True, kind='locks', only=None):
    """kind: 'locks' (hair) or 'items' (clothes, tail, boots ...; only: names of parts). Writes locks N.png, now/, single/, overview ....png, places.json and Locks.md into `folder`. style: a picture with well finished locks"""
    from . import parts as store, outline
    from .cut import source, resolve, color
    P = store.load(oc)
    G = split(names(oc, P), most) if kind == 'locks' else items(oc, P, only)
    if not G:
        print('no single locks of hair in this character' if kind == 'locks' else 'no item hides enough to be worth a request; name parts with --only to ask for them all the same')
        return None
    art, ink = oc.c.get('art') or {}, color('ink', oc)
    os.makedirs(folder, exist_ok=True)
    pale = lambda l: np.median(np.concatenate([P[n]['img'][P[n]['img'][..., 3] > .9][::97, :3] for n in l]), 0) * .38 + .62
    J, flat = dict(oc=oc.name, size=size, kind=kind, sheets={}), pale([n for g in G for n in g])
    for i, g in enumerate(G):
        s, at = pack([(P[n]['img'].shape[1] / P[n]['res'], P[n]['img'].shape[0] / P[n]['res']) for n in g], size, gap)
        A, B, L = np.ones((size, size, 3), np.float32), np.ones((size, size, 3), np.float32), {}
        flat = flat if kind == 'locks' else pale(g)                 # every item has its own colour
        for n, (x, y) in zip(g, at):
            p = P[n]
            h = hidden(oc, n, p['img'].shape[:2])
            a = look(p, h, flat, ink, line)
            lay(A, a, p['res'], x, y, s)
            lay(B, look(p, h, None, ink, line), p['res'], x, y, s)
            L[n] = dict(at=[round(x, 3), round(y, 3)], size=[p['img'].shape[1] / p['res'], p['img'].shape[0] / p['res']], ox=p['ox'], oy=p['oy'], predicted=round(float(h.sum() / max((p['img'][..., 3] > .5).sum(), 1)), 2))
            if single:
                imwrite(os.path.join(folder, 'single', n + '.png'), a)
        imwrite(os.path.join(folder, f'{kind} {i + 1}.png'), A)
        imwrite(os.path.join(folder, 'now', f'{kind} {i + 1}.png'), B)
        J['sheets'][f'{kind} {i + 1}.png'] = dict(scale=round(s, 5), locks=L)
    json.dump(J, open(os.path.join(folder, 'places.json'), 'w', encoding='utf8'), indent=1)
    views = {}
    for g in G:
        for n in g:
            views.setdefault((resolve(oc, n) or {}).get('view'), []).append(n)
    over = []
    for v, l in views.items():
        c = np.concatenate([np.concatenate(outline.contour(P[n])) for n in l])
        lo, hi = c.min(0) - 8, c.max(0) + 8
        k = min(2000 / max(hi - lo), 7)
        f = f'overview {v or "front"}.png'
        imwrite(os.path.join(folder, f), outline.overlay(oc, P, l, source(oc, v), (*lo, *hi), k))
        over.append(f)
    st = ''
    if style:
        shutil.copyfile(style, os.path.join(folder, 'style.png'))
        st = 'Quality of line and shading as in the second attached picture, colours as in the first one. '
    hair = (art.get('hair') + ' ') if art.get('hair') else ''
    one = 'lock' if kind == 'locks' else 'piece'
    o = [f'# {oc.name}: ' + ('locks of hair to finish' if kind == 'locks' else 'items to finish'), '',
         ('Every lock swings on its own in the model. It has to be one complete, smooth object from root to tip, also where other hair covers it in the drawing.' if kind == 'locks' else
          'Every piece moves on its own in the model. It has to be one complete object, also where something else covers it in the drawing.'), '',
         f'1. `{kind} N.png`: every {one} alone. Dark line = complete predicted outline. Pale flat area = hidden in the drawing, still to be painted. Everything else = paint of the drawing.',
         '2. ' + ('`style.png`: sample for line and shading.' if style else f'No style sample given; any finished sheet can be attached as a second picture.'),
         '3. ' + ', '.join(f'`{f}`' for f in over) + ': the same outlines on the character, to judge the prediction.',
         f'4. `now/`: every {one} as the tool paints it at present, for comparison.',
         f'5. `single/`: the same one by one with transparent background, if a single {one} works better than a sheet. Save such a result as `<name> done.png`.',
         f'6. `places.json`: where every {one} belongs. It is needed to put the results back; leave it as it is.', '',
         f'For each sheet: attach `{kind} N.png`{" first and `style.png` second" if style else ""}, paste the prompt, save the result in this folder as `{kind} N done.png`. Suggested service for the images: GPT. Any size works as long as the picture stays square and the layout does not change.', '',
         f'Check before saving: same number of {one}s, same places, no pale area left, no gaps, nothing turned or mirrored.', '']
    for i, g in enumerate(G):
        t = PROMPT.format(n=len(g), hair=hair, style=st) if kind == 'locks' else ITEMS.format(n='one piece' if len(g) == 1 else f'{len(g)} separate pieces', what=', '.join(said(n) for n in g), who=art['who'] + ' ' if art.get('who') else '', style=st)
        o += [f'## {kind} {i + 1}', '', f'1. Attach: `{kind} {i + 1}.png`' + (' and `style.png`' if style else ''), f'2. Save as: `{kind} {i + 1} done.png`', f'3. Contains {len(g)}: ' + ', '.join(g), '',
              '```text', t, '```', '']
    f = os.path.join(folder, 'Locks.md' if kind == 'locks' else 'Items.md')
    open(f, 'w', encoding='utf8', newline='\n').write('\n'.join(o))
    print(len(G), 'sheets,', sum(len(g) for g in G), kind + '; scales', [v['scale'] for v in J['sheets'].values()])
    return f
