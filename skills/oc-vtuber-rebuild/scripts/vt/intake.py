"""Artwork that comes back from a generator or a person. Nothing is taken over blindly: a generator shifts, enlarges and recolours what it was
told to leave alone, so every lock and every item is registered to its own request, compared with it and only then stored in <character>/art/locks.
The cutter lays the finished paint under what the picture itself shows (finish.py). stills(): whole pictures of the head (requests.py)."""
import glob, json, os
import numpy as np
import cv2
from .picture import imread, imwrite, cutout

PAD = 6                                                             # canonical px kept around the frame of a lock


def smooth(m, s):
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), s)


def returned(folder, i, pattern=None, kind='locks'):
    """files of the finished sheet i, best first: `locks N rounded.png`, `locks N done.png` in the folder, or patterns with {} for the number,
    several divided by |"""
    c = [q.format(i) for q in pattern.split('|')] if pattern else [os.path.join(folder, f'{kind} {i} {w}.{e}') for w in ('rounded', 'done') for e in ('png', 'webp', 'jpg', 'jpeg')]
    return [f for f in c if os.path.exists(f)]


def frame(a, at, s, size, r, pad=PAD, M=None):
    """the frame of a lock (canonical size w x h, r texels per px, `pad` px more on every side) out of a sheet with s px per canonical px whose
    upper left corner is at `at`. M: 2x3 correction in frame texels. Premultiplied while it is resampled"""
    w, h = int(round((size[0] + 2 * pad) * r)), int(round((size[1] + 2 * pad) * r))
    q = np.dstack([a[..., :3] * a[..., 3:], a[..., 3:]]).astype(np.float32)
    if s < r * .9:                                                  # the sheet is smaller than the part: enlarge smoothly
        f = cv2.INTER_CUBIC
    else:
        f = cv2.INTER_LINEAR
        if s > r * 1.2:
            q = cv2.GaussianBlur(q, (0, 0), .42 * s / r)
    A = np.array([[s / r, 0, at[0] - pad * s + s / r / 2 - .5], [0, s / r, at[1] - pad * s + s / r / 2 - .5], [0, 0, 1]], np.float64)
    if M is not None:
        A = A @ np.vstack([M, [0, 0, 1]])
    q = cv2.warpAffine(q, A[:2].astype(np.float32), (w, h), flags=f | cv2.WARP_INVERSE_MAP).clip(0, 1)
    return np.dstack([(q[..., :3] / np.maximum(q[..., 3:], 1e-3)).clip(0, 1), q[..., 3]])


def mine(a, want):
    """only what covers the wanted shape: the piece that hits it best and others that lie mostly on it (an item may have several)"""
    n, lab, st, _ = cv2.connectedComponentsWithStats((a[..., 3] > .25).astype(np.uint8), connectivity=8)
    if n < 2:
        return a
    hit = np.bincount(lab[want > .5], minlength=n).astype(float)
    hit[0] = 0
    keep = np.isin(lab, [hit.argmax()] + [i for i in range(1, n) if hit[i] > .6 * st[i, cv2.CC_STAT_AREA] and hit[i] > .02 * hit.max()])
    near = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    a = a.copy()
    a[..., 3] *= near & (keep | (lab == 0))
    return a


def iou(a, b):
    a, b = a > .5, b > .5
    return float((a & b).sum() / max((a | b).sum(), 1))


def shift(M, m):
    """mean movement of the texels of a mask"""
    y, x = np.nonzero(m > .5)
    return np.array([(M[0, 0] - 1) * x.mean() + M[0, 1] * y.mean() + M[0, 2], M[1, 0] * x.mean() + (M[1, 1] - 1) * y.mean() + M[1, 2]])


def register(want, got, r, most=6.):
    """affine map from frame texels of the request to frame texels of the returned picture (outline against outline)"""
    M, best = np.eye(2, 3, dtype=np.float32), None
    for s, mode in ((2.5, cv2.MOTION_TRANSLATION), (1.2, cv2.MOTION_AFFINE), (.6, cv2.MOTION_AFFINE)):
        try:
            _, M = cv2.findTransformECC(smooth(want, s * r), smooth(got, s * r), M, mode, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-6), None, 5)
        except cv2.error:
            return np.eye(2, 3, dtype=np.float32), False
    h, w = want.shape
    c = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1.]])
    move = np.abs(c @ M.T - c[:, :2]).max() / r
    return (M, True) if move < most + .06 * max(w, h) / r else (np.eye(2, 3, dtype=np.float32), False)


def sheets(oc, folder, pattern=None, verbose=True):
    """finished lock sheets -> art/locks/<Name>.png with art/locks/places.json. -> {name: report}"""
    J = json.load(open(os.path.join(folder, 'places.json'), encoding='utf8'))
    r, out, rep, tiles = oc.texels, oc.at('art/locks'), {}, []
    note = os.path.join(out, 'places.json')
    have = json.load(open(note, encoding='utf8')) if os.path.exists(note) else {}
    jobs = []
    for i, (f, q) in enumerate(J['sheets'].items(), 1):
        l = returned(folder, i, pattern, J.get('kind', 'locks'))
        if not l:
            print(f'{f}: nothing came back yet')
        for g in l:
            a = imread(g)
            if abs(a.shape[0] / a.shape[1] - 1) > .02:
                print(f'{g}: not square ({a.shape[1]} x {a.shape[0]}), layout not to be trusted, skipped')
                continue
            a = a if a[..., 3].min() < .5 else cutout(a, k=1)
            jobs += [(n, a, a.shape[1] / J['size'], q['scale'], p, g) for n, p in q['locks'].items()]
    for g in sorted(glob.glob(os.path.join(folder, '* done.*'))):    # single locks
        n = os.path.basename(g).rsplit(' done.', 1)[0]
        p = next((q['locks'][n] for q in J['sheets'].values() if n in q['locks']), None)
        if p is not None:
            a = imread(g)
            jobs.append((n, a if a[..., 3].min() < .5 else cutout(a, k=1), 1., a.shape[1] / p['size'][0], {**p, 'at': [0, 0]}, g))
    for n, a, f, scale, p, g in jobs:
        if rep.get(n, {}).get('taken'):                             # a better file had this lock already
            continue
        s = scale * f
        ask = imread(os.path.join(folder, 'single', n + '.png'))
        ask = np.pad(ask, ((PAD * r, PAD * r), (PAD * r, PAD * r), (0, 0)))
        got = mine(frame(a, np.array(p['at']) * f, s, p['size'], r), ask[..., 3])
        got = got[:ask.shape[0], :ask.shape[1]]
        M, ok = register(ask[..., 3], got[..., 3], r)
        first = iou(ask[..., 3], got[..., 3])
        if ok:
            b = mine(frame(a, np.array(p['at']) * f, s, p['size'], r, M=M), ask[..., 3])[:ask.shape[0], :ask.shape[1]]
            ok = iou(ask[..., 3], b[..., 3]) > first
            got = b if ok else got
        v = iou(ask[..., 3], got[..., 3])
        d = np.abs(got[..., :3] - ask[..., :3]).mean(-1)[(got[..., 3] > .9) & (ask[..., 3] > .9)]
        c = cv2.connectedComponentsWithStats((got[..., 3] > .5).astype(np.uint8))[2][1:, cv2.CC_STAT_AREA]
        holes = cv2.connectedComponentsWithStats((got[..., 3] < .5).astype(np.uint8))[0] - 2
        rep[n] = dict(iou=round(v, 3), before=round(first, 3), move=[round(float(q), 2) for q in (shift(M, ask[..., 3]) / r if ok else (0, 0))], colour=round(float(d.mean()), 3), pieces=len(c), holes=max(holes, 0), file=os.path.basename(g))
        own = cv2.connectedComponentsWithStats((ask[..., 3] > .5).astype(np.uint8))[2][1:, cv2.CC_STAT_AREA]
        good = v > .8 and (len(c) == 1 or (c > .01 * c.sum()).sum() <= (own > .01 * own.sum()).sum())
        rep[n]['taken'] = bool(good)
        if good:
            imwrite(os.path.join(out, n + '.png'), got)
            have[n] = dict(ox=p['ox'] - PAD, oy=p['oy'] - PAD, res=r, iou=round(v, 3))
        tiles = [t for t in tiles if t[0] != n] + [(n, ask, got, good)]
    if tiles:
        os.makedirs(out, exist_ok=True)
        json.dump(have, open(note, 'w', encoding='utf8'), indent=0)
        imwrite(os.path.join(out, 'check', J.get('kind', 'locks') + '.png'), board(tiles))
    if verbose:
        for n, q in rep.items():
            print(f'{n:14s} outline {q["before"]:.3f} -> {q["iou"]:.3f}  moved {q["move"]}  colour difference {q["colour"]:.3f}  pieces {q["pieces"]} holes {q["holes"]}  {q["file"]}' + ('' if q['taken'] else '   NOT TAKEN'))
    return rep


UNDER = dict(bare='head', behind='back hair', collar='collar')        # stills that show what lies below something: they become layers (layers.py)


def level(want, got):
    """similarity map from the request to the returned picture. Lines are compared, not colours, and what was to be changed may differ: matched
    points with a vote first, then the edges of everything are brought into cover"""
    g = [cv2.cvtColor((over_white(a) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) for a in (want, got)]
    M, n = np.eye(2, 3, dtype=np.float32), 0
    f = cv2.SIFT_create(4000)
    (p, a), (q, b) = [f.detectAndCompute(v, None) for v in g]
    if a is not None and b is not None and len(b) > 1:
        m = [u[0] for u in cv2.BFMatcher().knnMatch(a, b, k=2) if len(u) == 2 and u[0].distance < .75 * u[1].distance]
        if len(m) > 11:
            A, ok = cv2.estimateAffinePartial2D(np.float32([p[u.queryIdx].pt for u in m]), np.float32([q[u.trainIdx].pt for u in m]), ransacReprojThreshold=3.)
            if A is not None and ok.sum() > 11:
                M, n = A.astype(np.float32), int(ok.sum())
    return M, n


def over_white(a):
    return a[..., :3] * a[..., 3:] + (1 - a[..., 3:])


def stills(oc, folder):
    """whole pictures of the head that came back for Requests.md ("01 bare head.png" ...): laid exactly over their request, tone adapted where nothing
    was to change, stored in art/stills with a sheet to compare. Those that show what lies below something also become layers of the neutral picture"""
    from .picture import cutout
    J = json.load(open(os.path.join(folder, 'frame.json'), encoding='utf8'))
    x, y, x1, _ = J['box']
    ask, size, rows, new = imread(os.path.join(folder, 'inputs', 'head.png')), J['size'], [], []
    out = oc.at('art/stills')
    for f, id_ in J['files'].items():
        g = next((q for e in ('png', 'webp', 'jpg', 'jpeg') for q in [os.path.join(folder, os.path.splitext(f)[0] + '.' + e)] if os.path.exists(q)), None)
        if g is None:
            continue
        a = imread(g)
        if abs(a.shape[0] / a.shape[1] - 1) > .02 or id_ == 'mouths':
            os.makedirs(out, exist_ok=True)
            imwrite(os.path.join(out, os.path.splitext(f)[0] + '.png'), a)
            print(f'{f}: stored as it is' + ('' if id_ == 'mouths' else f', not square ({a.shape[1]} x {a.shape[0]}), so it cannot be laid over the drawing'))
            continue
        a = a if a[..., 3].min() < .5 else cutout(a, k=max(1, a.shape[0] // 900))
        s = a.shape[0] / size
        b = cv2.resize(np.dstack([a[..., :3] * a[..., 3:], a[..., 3:]]), (size, size), interpolation=cv2.INTER_AREA if s > 1 else cv2.INTER_CUBIC).clip(0, 1)
        q = lambda b: np.dstack([(b[..., :3] / np.maximum(b[..., 3:], 1e-3)).clip(0, 1), b[..., 3]])
        turn = id_.startswith(('left', 'right', 'up', 'down'))       # another view: only size and place of the canvas count, the head is meant to move
        M, n = (np.eye(2, 3, dtype=np.float32), 0) if turn else level(ask, q(b))
        way = np.abs(np.array([[0, 0, 1], [size, 0, 1], [0, size, 1], [size, size, 1.]]) @ M.T - [[0, 0], [size, 0], [0, size], [size, size]]).max() / size
        if not turn and (n < 12 or way > .12):
            print(f'{f}: does not fit the drawing ({n} common points, moved by {100 * way:.0f}%), not taken: ask again with "edit the attached picture, change only ..."')
            continue
        b = q(cv2.warpAffine(b, M, (size, size), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=(0, 0, 0, 0)).clip(0, 1))
        d = over_white(ask) - over_white(b)
        same = cv2.blur(np.abs(d).max(-1), (9, 9)) < .12            # nothing was changed there: its tone is the one of the drawing
        same &= over_white(ask).min(-1) < .97
        t = np.median(d[same], 0) if same.sum() > 2000 and not turn else np.zeros(3)
        b[..., :3] = (b[..., :3] + t).clip(0, 1)
        name = os.path.splitext(f)[0]
        imwrite(os.path.join(out, name + '.png'), b)
        rows.append((name, over_white(b)))
        print(f'{f}: {n} common points, moved {100 * way:.1f}%, tone {np.round(t, 3).tolist()}, unchanged {100 * same.mean():.0f}%')
        if id_ in UNDER:
            new.append((UNDER[id_], b))
    if rows:
        k = 420 / size
        w = [np.hstack([cv2.resize(v.astype(np.float32), None, fx=k, fy=k, interpolation=cv2.INTER_AREA) for v in (over_white(ask), b, .5 * b + .5 * over_white(ask))]) for _, b in rows]
        imwrite(os.path.join(out, 'check', 'stills.png'), np.vstack(w))
    if new:
        L = oc.c.get('layers', {}).get('neutral')
        d = oc.at(L['dir'] if L else 'art/layers/neutral')
        for n, b in new:
            g = os.path.join(d, n + '.png')
            if L:                                                   # layers are there already: onto their frame, and never over one of them
                r = 1024 / float(L['size'])
                A = np.float32([[size / (x1 - x) / r, 0, (L['x'] - x) * size / (x1 - x)], [0, size / (x1 - x) / r, (L['y'] - y) * size / (x1 - x)]])
                b = cv2.warpAffine(np.dstack([b[..., :3] * b[..., 3:], b[..., 3:]]), A, (1024, 1024), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP).clip(0, 1)
                b = np.dstack([(b[..., :3] / np.maximum(b[..., 3:], 1e-3)).clip(0, 1), b[..., 3]])
                g = os.path.join(d, n + ' new.png') if os.path.exists(g) else g
            imwrite(g, b)
            print('layer', g)
        if not L:
            print('add to oc.json, then cut again:  "layers": ' + json.dumps({'neutral': dict(dir='art/layers/neutral', x=round(x, 2), y=round(y, 2), size=round(x1 - x, 2))}))
    return rows


def board(tiles, h=150, cols=7):
    """request, returned lock and both outlines over each other"""
    from .picture import over
    o = []
    for n, a, b, good in tiles:
        f = min(h / a.shape[0], 90 / a.shape[1])
        q = [cv2.resize(np.ascontiguousarray(over(z, .55).astype(np.float32)), None, fx=f, fy=f, interpolation=cv2.INTER_AREA) for z in (a, b)]
        e = [cv2.resize(z[..., 3], None, fx=f, fy=f, interpolation=cv2.INTER_AREA) for z in (a, b)]
        q.append(np.dstack([1 - e[1], 1 - .5 * (e[0] + e[1]), 1 - e[0]]))        # only asked for: red, only returned: blue, both: dark
        t = np.ones((h + 16, 3 * 92, 3), np.float32) * (.55 if good else .8)
        for i, z in enumerate(q):
            t[16:16 + z.shape[0], i * 92:i * 92 + z.shape[1]] = z[:h, :90]
        t = (t * 255).astype(np.uint8).copy()
        cv2.putText(t, n, (3, 12), 0, .4, (0, 0, 0), 1, cv2.LINE_AA)
        o.append(t)
    while len(o) % cols:
        o.append(np.full_like(o[0], 140))
    return np.concatenate([np.concatenate(o[i:i + cols], 1) for i in range(0, len(o), cols)])
